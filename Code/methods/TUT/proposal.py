from loguru import logger as log
import torch
import torch.nn as nn

from methods.TUT.losses import EntropyGapConsistencyLoss
from methods.TUT.normalization import (
    TUTBatchNorm1d,
    TUTBatchNorm2d,
    TUTLayerNorm,
    TUTNormBase,
    cfg_get,
)
from methods.TUT.transforms import get_tta_transforms

__all__ = ["TUT", "setup"]

WRAPPED_NORM_TYPES = (TUTBatchNorm1d, TUTBatchNorm2d, TUTLayerNorm)
SOURCE_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)
TRAINABLE_NORM_TYPES = SOURCE_NORM_TYPES + WRAPPED_NORM_TYPES + (TUTNormBase,)


class TUT(nn.Module):
    def __init__(self, cfg, model: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.steps = int(cfg.OPTIM.STEPS)
        assert self.steps > 0, "TUT requires >= 1 step(s) to forward and update"

        self.patience = int(cfg_get(cfg, "ADAPTER.TUT.LOW_UTILITY_COUNT_PATIENCE", 20))
        self.reset_fraction = min(
            max(float(cfg_get(cfg, "ADAPTER.TUT.RESET_FRACTION", 0.01)), 0.0), 1.0
        )

        self.model = configure_model(model, cfg)
        self.model.train()

        self.norm_modules = tuple(
            m for m in self.model.modules() if isinstance(m, WRAPPED_NORM_TYPES)
        )
        self.total_groups = sum(m.num_features for m in self.norm_modules)

        params, _ = collect_params(self.model)
        self.optimizer = self._setup_optimizer(cfg, params)
        self.criterion = EntropyGapConsistencyLoss(
            loss_type=cfg_get(cfg, "ADAPTER.TUT.LOSS_TYPE", "slr"),
            weight_exponent=cfg_get(cfg, "ADAPTER.TUT.WEIGHT_EXPONENT", 1.9),
            slr_gamma=cfg_get(cfg, "ADAPTER.TUT.SUP_SLR_GAMMA", 1e-8),
        )
        self.transforms = get_tta_transforms(cfg=cfg, padding_mode="reflect", cotta_augs=True)
        self.total_excisions = 0

    @staticmethod
    def _setup_optimizer(cfg, params):
        kwargs = {
            "lr": float(cfg.OPTIM.LR),
            "weight_decay": float(cfg.OPTIM.WD),
        }
        if cfg.OPTIM.METHOD == "SGD":
            return torch.optim.SGD(params, momentum=float(cfg.OPTIM.MOMENTUM), **kwargs)
        if cfg.OPTIM.METHOD == "Adam":
            return torch.optim.Adam(params, **kwargs)
        raise ValueError(f"Invalid optimizer method: {cfg.OPTIM.METHOD}")

    def forward(self, x, y=None, adapt: bool = True):
        if not adapt:
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(x)
            self.model.train()
            return outputs
        for _ in range(self.steps):
            outputs = self.forward_and_adapt(x, y)
        return outputs

    def _set_capture(self, view) -> None:
        for module in self.norm_modules:
            module.set_capture(view)

    def _clear_optimizer_state(self, param: nn.Parameter, indices: torch.Tensor) -> None:
        state = self.optimizer.state.get(param)
        if not state:
            return
        for key in ("momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            buf = state.get(key)
            if isinstance(buf, torch.Tensor) and buf.shape == param.shape:
                buf[indices] = 0.0

    @torch.no_grad()
    def _excise_persistent_drift(self) -> None:
        if self.norm_modules and self.reset_fraction > 0.0:
            all_persistence = torch.cat([m.persistence for m in self.norm_modules], dim=0)
            eligible = torch.where(all_persistence >= self.patience)[0]
            max_budget = int(self.reset_fraction * self.total_groups)
            if eligible.numel() > 0 and max_budget > 0:
                budget = min(eligible.numel(), max_budget)
                all_utility = torch.cat([m.utility for m in self.norm_modules], dim=0)
                order = torch.argsort(all_utility[eligible], stable=True)[:budget]
                selected = eligible[order]
                self.total_excisions += int(budget)

                offset = 0
                for module in self.norm_modules:
                    count = module.num_features
                    mask = (selected >= offset) & (selected < offset + count)
                    if mask.any():
                        local_indices = selected[mask] - offset
                        module.restore_channels(local_indices)
                        self._clear_optimizer_state(module.weight, local_indices)
                        self._clear_optimizer_state(module.bias, local_indices)
                    offset += count

        for module in self.norm_modules:
            module.finalize_step()

    @torch.enable_grad()
    def forward_and_adapt(self, x: torch.Tensor, y=None) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=True)
        try:
            self._set_capture("original")
            orig_logits = self.model(x)

            with torch.no_grad():
                aug_x = self.transforms(x)
            self._set_capture("augmented")
            aug_logits = self.model(aug_x)
            self._set_capture(None)

            loss, has_evidence = self.criterion(orig_logits, aug_logits)
            loss.backward()

            for module in self.norm_modules:
                module.update_tu_stats(has_evidence)

            self.optimizer.step()
            self._excise_persistent_drift()
            return orig_logits.detach()
        finally:
            for module in self.norm_modules:
                module.set_capture(None)
                module.clear_taylor_cache()


def _get_named_submodule(model: nn.Module, path: str) -> nn.Module:
    module = model
    for name in path.split("."):
        module = getattr(module, name)
    return module


def _set_named_submodule(model: nn.Module, path: str, value: nn.Module) -> None:
    parent_path, _, name = path.rpartition(".")
    parent = _get_named_submodule(model, parent_path) if parent_path else model
    setattr(parent, name, value)


def collect_params(model: nn.Module):
    params, names = [], []
    for module_name, module in model.named_modules():
        if not isinstance(module, TRAINABLE_NORM_TYPES):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param.requires_grad and param_name in {"weight", "bias"}:
                params.append(param)
                names.append(f"{module_name}.{param_name}")
    return params, names


def configure_model(model: nn.Module, cfg) -> nn.Module:
    model.eval()
    model.requires_grad_(False)

    norm_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, SOURCE_NORM_TYPES)
    ]
    for name in norm_names:
        source = _get_named_submodule(model, name)
        if isinstance(source, nn.BatchNorm2d):
            enhanced = TUTBatchNorm2d(source, cfg=cfg)
        elif isinstance(source, nn.BatchNorm1d):
            enhanced = TUTBatchNorm1d(source, cfg=cfg)
        elif isinstance(source, nn.LayerNorm):
            enhanced = TUTLayerNorm(source, cfg=cfg)
        else:
            raise RuntimeError(f"Unsupported normalization type for TUT: {type(source)}")

        enhanced.requires_grad_(True)
        _set_named_submodule(model, name, enhanced)

    return model


def setup(model: nn.Module, cfg):
    log.info("Setup TTA method: TUT")
    return TUT(cfg, model)
