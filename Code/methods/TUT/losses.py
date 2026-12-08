from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.jit.script
def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def _softmax_clamp(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=1).clamp(0.0, 0.99)


def _minmax_normalize(values: torch.Tensor) -> torch.Tensor:
    minimum = values.min()
    return (values - minimum) / (values.max() - minimum + 1e-6)


class SupSoftLikelihoodRatio(nn.Module):
    def __init__(self, gamma: float = 1e-8):
        super().__init__()
        self.gamma = float(gamma)
        self.eps = 1e-5

    def forward(self, logits: torch.Tensor, target_logits: torch.Tensor) -> torch.Tensor:
        probs = _softmax_clamp(logits)
        target_probs = _softmax_clamp(target_logits)
        ratio = target_probs * (1.0 - self.gamma) / (1.0 - target_probs + self.eps) + self.gamma
        return -(probs * ratio.log() / (1.0 - self.gamma)).sum(1)


class EntropyGapConsistencyLoss(nn.Module):
    def __init__(
        self,
        loss_type: str = "slr",
        weight_exponent: float = 1.9,
        slr_gamma: float = 1e-8,
    ):
        super().__init__()
        self.loss_type = str(loss_type).lower()
        if self.loss_type not in {"slr", "ce"}:
            raise ValueError(f"Unsupported ADAPTER.TUT.LOSS_TYPE={self.loss_type!r}; use 'slr' or 'ce'")
        self.weight_exponent = float(weight_exponent)
        self.slr = SupSoftLikelihoodRatio(slr_gamma)
        self.register_buffer("pi_sum", torch.empty(0), persistent=False)
        self._steps = 0

    @torch.no_grad()
    def _compute_sample_weights(
        self, orig_logits: torch.Tensor, entropy_gap: torch.Tensor
    ) -> torch.Tensor:
        probs = orig_logits.softmax(dim=1)
        pi_batch = probs.mean(dim=0)
        if self.pi_sum.numel() != pi_batch.numel() or self.pi_sum.device != pi_batch.device:
            self.pi_sum = pi_batch.clone()
            self._steps = 1
        else:
            self.pi_sum.add_(pi_batch)
            self._steps += 1
        pi_mean = self.pi_sum / self._steps

        sample_balance = (probs * torch.rsqrt(pi_mean + 1e-4)).sum(dim=1)
        score = _minmax_normalize(torch.sqrt(F.relu(entropy_gap))) * _minmax_normalize(sample_balance)
        return (1.0 + torch.exp(score)).pow(self.weight_exponent)

    def forward(
        self, orig_logits: torch.Tensor, aug_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_orig = softmax_entropy(orig_logits)
        h_aug = softmax_entropy(aug_logits)
        entropy_gap = h_aug - h_orig

        has_evidence = (entropy_gap.detach() > 0).any()
        weights = self._compute_sample_weights(orig_logits, entropy_gap)

        if self.loss_type == "slr":
            per_sample = self.slr(orig_logits, orig_logits) + self.slr(orig_logits, aug_logits)
        else:
            cross_entropy = -(orig_logits.softmax(dim=1) * aug_logits.log_softmax(dim=1)).sum(dim=1)
            per_sample = h_orig + cross_entropy

        return (weights * per_sample).mean(), has_evidence
