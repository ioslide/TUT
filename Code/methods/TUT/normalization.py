from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cfg_get(cfg, path: str, default):
    current = cfg
    for key in path.split("."):
        if not hasattr(current, key):
            return default
        current = getattr(current, key)
    return current


class TUTNormBase(nn.Module):
    def __init__(self, norm_layer: nn.Module, cfg):
        super().__init__()
        if isinstance(norm_layer, nn.LayerNorm):
            if len(norm_layer.normalized_shape) != 1:
                raise RuntimeError(
                    f"TUT LayerNorm requires 1-D normalized_shape, got {norm_layer.normalized_shape}"
                )
            self.num_features = int(norm_layer.normalized_shape[0])
            self.channel_first = False
        else:
            self.num_features = int(norm_layer.num_features)
            self.channel_first = True

        self.eps = float(norm_layer.eps)
        momentum = getattr(norm_layer, "momentum", None)
        self.momentum = float(momentum) if momentum is not None else 0.1

        self.activation_momentum = min(
            max(float(cfg_get(cfg, "ADAPTER.TUT.ACT_EMA_MOMENTUM", 0.1)), 0.0), 1.0
        )
        self._source_anchor_mu = min(max(float(cfg_get(cfg, "ADAPTER.TUT.MU", 0.99)), 0.0), 1.0)

        if (
            getattr(norm_layer, "track_running_stats", False)
            and getattr(norm_layer, "running_mean", None) is not None
            and getattr(norm_layer, "running_var", None) is not None
        ):
            running_mean = norm_layer.running_mean.detach().clone()
            running_var = norm_layer.running_var.detach().clone()
        else:
            running_mean = torch.zeros(self.num_features)
            running_var = torch.ones(self.num_features)
        self.register_buffer("global_mean", running_mean)
        self.register_buffer("global_var", running_var)

        has_affine = getattr(norm_layer, "affine", getattr(norm_layer, "elementwise_affine", False))
        if has_affine and norm_layer.weight is not None and norm_layer.bias is not None:
            weight = norm_layer.weight.detach().clone()
            bias = norm_layer.bias.detach().clone()
        else:
            weight = torch.ones(self.num_features)
            bias = torch.zeros(self.num_features)
        self.weight = nn.Parameter(weight.clone())
        self.bias = nn.Parameter(bias.clone())
        self.register_buffer("initial_weight", weight)
        self.register_buffer("initial_bias", bias)

        self.register_buffer("mean_activation", bias.clone())
        self.register_buffer("tu_ema", torch.zeros(self.num_features))
        self.register_buffer("tu_var", torch.zeros(self.num_features))
        self.register_buffer("utility", torch.ones(self.num_features))
        self.register_buffer("persistence", torch.zeros(self.num_features))

        self._capture_view = None
        self._cached_views = {}

    def set_capture(self, view) -> None:
        self._capture_view = view

    def clear_taylor_cache(self) -> None:
        self._cached_views.clear()

    def _pool_activation(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.channel_first:
            if tensor.dim() == 4:
                return tensor.mean(dim=(2, 3))
            if tensor.dim() == 3:
                return tensor.mean(dim=2)
            if tensor.dim() == 2:
                return tensor
            raise RuntimeError(f"Unsupported channel-first tensor shape: {tuple(tensor.shape)}")
        if tensor.dim() == 2:
            return tensor
        if tensor.dim() >= 3:
            reduce_dims = tuple(range(1, tensor.dim() - 1))
            return tensor.mean(dim=reduce_dims)
        raise RuntimeError(f"Unsupported LayerNorm tensor shape: {tuple(tensor.shape)}")

    @staticmethod
    def _min_max_normalize(tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.detach()
        minimum = tensor.min()
        return (tensor - minimum) / (tensor.max() - minimum + 1e-6)

    def _capture_activation(self, output: torch.Tensor) -> torch.Tensor:
        view = self._capture_view
        if view is None or not (self.training and output.requires_grad):
            return output

        observation = [self._pool_activation(output.detach()), None]
        self._cached_views.setdefault(view, []).append(observation)

        def save_gradient(gradient: torch.Tensor):
            observation[1] = self._pool_activation(gradient.detach())

        output.register_hook(save_gradient)
        return output

    def _momentum_batch_norm(
        self, x: torch.Tensor, reduce_dims: Tuple[int, ...], view_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        self.global_mean = self.global_mean.detach()
        self.global_var = self.global_var.detach()
        if self.training:
            batch_var, batch_mean = torch.var_mean(x, dim=reduce_dims, unbiased=False)
            mean = self.momentum * self.global_mean + (1.0 - self.momentum) * batch_mean
            var = self.momentum * self.global_var + (1.0 - self.momentum) * batch_var
            self.global_mean.mul_(1.0 - self.momentum).add_(mean.detach(), alpha=self.momentum)
            self.global_var.mul_(1.0 - self.momentum).add_(var.detach(), alpha=self.momentum)
        else:
            mean, var = self.global_mean, self.global_var

        inv_std = torch.rsqrt(var + self.eps)
        scale = self.weight * inv_std
        shift = self.bias - mean * scale
        output = x * scale.view(*view_shape) + shift.view(*view_shape)
        return self._capture_activation(output)

    @torch.no_grad()
    def update_tu_stats(self, has_evidence: torch.Tensor) -> None:
        if not self._cached_views:
            return

        batch_tu = torch.zeros_like(self.tu_ema)
        for view_observations in self._cached_views.values():
            for activation, gradient in view_observations:
                if gradient is not None:
                    batch_tu -= (gradient * (activation - self.mean_activation)).sum(dim=0)

        self.tu_ema.mul_(0.5).add_(batch_tu, alpha=0.5)

        residual = batch_tu - self.tu_ema
        self.tu_var.mul_(0.5).add_(residual.square(), alpha=0.5)

        self.utility.copy_(self._min_max_normalize(self.tu_ema))

        low_mask = has_evidence & ((self.tu_ema + self.tu_var.sqrt()) <= 0)
        self.persistence[low_mask] += 1.0
        self.persistence[~low_mask] = (self.persistence[~low_mask] - 0.5).clamp_min(0.0)

        original = self._cached_views.get("original", [])
        if original:
            batch_orig = torch.cat([activation for activation, _ in original], dim=0)
            self.mean_activation.mul_(1.0 - self.activation_momentum).add_(
                batch_orig.mean(dim=0), alpha=self.activation_momentum
            )

    @torch.no_grad()
    def restore_channels(self, indices: torch.Tensor) -> None:
        self.weight[indices] = self.initial_weight[indices]
        self.bias[indices] = self.initial_bias[indices]
        self.persistence[indices] = 0.0

    @torch.no_grad()
    def finalize_step(self) -> None:
        mu = self._source_anchor_mu
        if mu < 1.0:
            self.weight.copy_((1.0 - mu) * self.initial_weight + mu * self.weight)
            self.bias.copy_((1.0 - mu) * self.initial_bias + mu * self.bias)


class TUTBatchNorm1d(TUTNormBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            return self._momentum_batch_norm(x, reduce_dims=(0, 2), view_shape=(1, -1, 1))
        if x.dim() == 2:
            return self._momentum_batch_norm(x, reduce_dims=(0,), view_shape=(1, -1))
        raise RuntimeError(f"Unsupported TUTBatchNorm1d input shape: {tuple(x.shape)}")


class TUTBatchNorm2d(TUTNormBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._momentum_batch_norm(x, reduce_dims=(0, 2, 3), view_shape=(1, -1, 1, 1))


class TUTLayerNorm(TUTNormBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.layer_norm(x, (self.num_features,), self.weight, self.bias, self.eps)
        return self._capture_activation(output)
