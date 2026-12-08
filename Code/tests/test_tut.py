import glob
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from conf import get_cfg
from methods.TUT.losses import EntropyGapConsistencyLoss
from methods.TUT.proposal import setup


def _make_tut_cfg(**overrides):
    cfg = get_cfg()
    cfg.merge_from_file("configs/adapter/imagenet/TUT.yaml")
    cfg.merge_from_file("configs/dataset/imagenet.yaml")
    cfg.merge_from_file("configs/order/imagenet/0.yaml")
    cfg.merge_from_file("configs/models/resnet50.yaml")
    for key, value in overrides.items():
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = getattr(node, part)
        setattr(node, parts[-1], value)
    cfg.freeze()
    return cfg


def _make_tiny_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(inplace=False),
        nn.Conv2d(8, 12, kernel_size=3, padding=1),
        nn.BatchNorm2d(12),
        nn.ReLU(inplace=False),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(12, 10),
    )


def test_all_yaml_configs_merge_cleanly():
    yaml_files = sorted(glob.glob("configs/**/*.yaml", recursive=True))
    assert yaml_files, "Expected YAML configuration files under configs/"
    for path in yaml_files:
        cfg = get_cfg()
        cfg.merge_from_file(path)


def test_tut_runs_purely_source_free():
    torch.manual_seed(0)
    cfg = _make_tut_cfg()
    tut = setup(_make_tiny_cnn(), cfg)
    assert tut.total_groups == 20

    for module in tut.norm_modules:
        assert torch.allclose(module.mean_activation, module.initial_bias)

    x = torch.rand(4, 3, 224, 224)
    out = tut(x)
    assert out.shape == (4, 10)
    assert not out.requires_grad


@pytest.mark.parametrize("loss_type", ["slr", "ce"])
def test_tut_forward_eval_and_criterion(loss_type):
    torch.manual_seed(0)
    cfg = _make_tut_cfg(**{"ADAPTER.TUT.LOSS_TYPE": loss_type, "ADAPTER.TUT.MU": 1.0})
    tut = setup(_make_tiny_cnn(), cfg)

    x = torch.rand(4, 3, 224, 224)
    out = tut(x)
    assert out.shape == (4, 10)
    assert not out.requires_grad
    assert tut.criterion.pi_sum.shape == (10,)
    assert tut.criterion._steps == 1
    assert torch.isclose(tut.criterion.pi_sum.sum(), torch.tensor(1.0), atol=1e-4)

    eval_out = tut(x, adapt=False)
    assert eval_out.shape == (4, 10)
    assert tut.model.training


def test_ecl_criterion_evidence_indicator():
    criterion = EntropyGapConsistencyLoss(loss_type="slr", weight_exponent=1.9)
    orig = torch.tensor([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], requires_grad=True)
    same = orig.detach().clone().requires_grad_(True)
    noisy = torch.zeros_like(orig, requires_grad=True)

    _, no_ev = criterion(orig, same)
    _, has_ev = criterion(orig, noisy)
    assert not bool(no_ev)
    assert bool(has_ev)


def test_global_budget_tie_breaking_and_momentum_clearing():
    torch.manual_seed(0)
    cfg = _make_tut_cfg(
        **{
            "ADAPTER.TUT.LOW_UTILITY_COUNT_PATIENCE": 2,
            "ADAPTER.TUT.RESET_FRACTION": 0.25,
            "ADAPTER.TUT.MU": 1.0,
        }
    )
    tut = setup(_make_tiny_cnn(), cfg)

    tut(torch.rand(4, 3, 224, 224))

    for module in tut.norm_modules:
        module.persistence.fill_(5.0)
        module.utility.fill_(0.2)
        with torch.no_grad():
            module.weight.add_(0.5)
            module.bias.add_(-0.25)

    tut.total_excisions = 0
    tut._excise_persistent_drift()

    assert tut.total_excisions == 5
    first, second = tut.norm_modules
    assert torch.all(first.persistence[:5] == 0.0)
    assert torch.all(first.persistence[5:] == 5.0)
    assert torch.all(second.persistence == 5.0)

    assert torch.allclose(first.weight[:5], first.initial_weight[:5])
    assert torch.allclose(first.bias[:5], first.initial_bias[:5])
    assert not torch.allclose(first.weight[5:], first.initial_weight[5:])

    w_buf = tut.optimizer.state[first.weight]["momentum_buffer"]
    b_buf = tut.optimizer.state[first.bias]["momentum_buffer"]
    assert torch.all(w_buf[:5] == 0.0)
    assert torch.all(b_buf[:5] == 0.0)


def test_evidence_gate_disables_accumulation_without_positive_gap():
    cfg = _make_tut_cfg(**{"ADAPTER.TUT.MU": 1.0})
    tut = setup(_make_tiny_cnn(), cfg)

    module = tut.norm_modules[0]
    module.persistence.fill_(3.0)
    module._cached_views["original"] = [
        [torch.ones(2, module.num_features), torch.ones(2, module.num_features)]
    ]
    module.update_tu_stats(torch.tensor(False))
    assert torch.allclose(module.persistence, torch.full((module.num_features,), 2.5))


def test_tut_supports_bn1d_and_layernorm_models():
    cfg = _make_tut_cfg(**{"ADAPTER.TUT.MU": 1.0})
    cfg.defrost()
    cfg.INPUT.SIZE = (16, 16)
    cfg.freeze()

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 16 * 16, 16),
        nn.BatchNorm1d(16),
        nn.ReLU(inplace=False),
        nn.LayerNorm(16),
        nn.Linear(16, 5),
    )

    tut = setup(model, cfg)
    assert tut.total_groups == 32
    out = tut(torch.rand(2, 3, 16, 16))
    assert out.shape == (2, 5)


def test_lcs_write_rows_multiround_details(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("lcs_module", Path("L-CS.py"))
    lcs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lcs)

    base_info = {
        "method": "TUT",
        "dataset": "imagenet",
        "model": "resnet50",
        "batch_size": 64,
        "seed": 0,
        "order": 0,
    }
    summary = dict(base_info)
    details = []
    for round_index in range(3):
        detail = dict(base_info, round=round_index, motion_blur=42.5, Avg=42.5)
        summary[f"round_{round_index}"] = 42.5
        details.append(detail)

    detail_csv = tmp_path / "detail.csv"
    summary_csv = tmp_path / "summary.csv"
    lcs.write_rows(detail_csv, details)
    lcs.write_rows(summary_csv, [summary])
    assert detail_csv.is_file()
    assert summary_csv.is_file()
