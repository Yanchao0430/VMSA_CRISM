from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassConditionalDiagnosticIntervalGate(nn.Module):
    """
    Diagnostic interval gate with three sources of interval emphasis:
    1) a weak global prior,
    2) a class-conditional prior induced by current class logits,
    3) a sample-adaptive term from CR interval responses.

    This is intentionally lightweight and designed to replace the previous
    single global 7-D interval weight vector.
    """

    def __init__(
        self,
        interval_lengths: list[int],
        num_classes: int,
        sample_hidden: int = 32,
        global_mix: float = 0.15,
        class_mix: float = 0.40,
        sample_mix: float = 0.45,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.interval_lengths = [int(x) for x in interval_lengths]
        self.num_intervals = len(self.interval_lengths)
        self.num_classes = int(num_classes)
        self.temperature = float(temperature)

        mix = torch.tensor([global_mix, class_mix, sample_mix], dtype=torch.float32)
        mix = mix / mix.sum().clamp_min(1e-6)
        self.register_buffer('mix', mix)

        self.global_logits = nn.Parameter(torch.zeros(self.num_intervals))
        self.class_interval_logits = nn.Parameter(torch.zeros(self.num_classes, self.num_intervals))
        self.sample_mlp = nn.Sequential(
            nn.Linear(self.num_intervals, sample_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(sample_hidden, self.num_intervals),
        )
        self._last_interval_weights = None
        self._last_band_weights = None
        self._last_raw_response = None

    def _interval_response(self, x_cr: torch.Tensor) -> torch.Tensor:
        # x_cr: [B, 1, C, H, W]
        parts = []
        start = 0
        for n in self.interval_lengths:
            seg = x_cr[:, :, start:start+n, :, :]
            parts.append(seg.abs().mean(dim=(1, 2, 3, 4)))
            start += n
        resp = torch.stack(parts, dim=1)
        return resp

    def _expand_to_bands(self, interval_weights: torch.Tensor) -> torch.Tensor:
        chunks = []
        for i, n in enumerate(self.interval_lengths):
            chunks.append(interval_weights[:, i:i+1].repeat(1, n))
        return torch.cat(chunks, dim=1)

    def forward(self, x_cr: torch.Tensor, class_logits: torch.Tensor | None = None):
        raw_resp = self._interval_response(x_cr)
        resp_norm = raw_resp / raw_resp.sum(dim=1, keepdim=True).clamp_min(1e-6)

        global_w = torch.softmax(self.global_logits / self.temperature, dim=0)
        global_w = global_w.unsqueeze(0).expand(x_cr.shape[0], -1)

        if class_logits is None:
            class_w = global_w
        else:
            cls_prob = torch.softmax(class_logits.detach(), dim=1)
            cls_table = torch.softmax(self.class_interval_logits / self.temperature, dim=1)
            class_w = cls_prob @ cls_table

        sample_w = torch.softmax(self.sample_mlp(resp_norm) / self.temperature, dim=1)

        interval_w = (
            self.mix[0] * global_w +
            self.mix[1] * class_w +
            self.mix[2] * sample_w
        )
        interval_w = interval_w / interval_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        band_w = self._expand_to_bands(interval_w)
        x_g = x_cr * band_w[:, None, :, None, None]

        self._last_interval_weights = interval_w
        self._last_band_weights = band_w
        self._last_raw_response = raw_resp
        return x_g

    def interval_weights(self) -> torch.Tensor:
        if self._last_interval_weights is None:
            return torch.softmax(self.global_logits / self.temperature, dim=0)
        return self._last_interval_weights.mean(dim=0)

    def band_weights(self) -> torch.Tensor:
        if self._last_band_weights is None:
            g = torch.softmax(self.global_logits / self.temperature, dim=0).unsqueeze(0)
            return self._expand_to_bands(g).squeeze(0)
        return self._last_band_weights.mean(dim=0)

    def class_interval_table(self) -> torch.Tensor:
        return torch.softmax(self.class_interval_logits / self.temperature, dim=1)

    def regularization(self) -> torch.Tensor:
        # Keep the global prior from collapsing to one interval and keep class priors distinct.
        g = torch.softmax(self.global_logits, dim=0)
        ent = -(g * g.clamp_min(1e-6).log()).sum() / max(1, self.num_intervals)

        cls = torch.softmax(self.class_interval_logits, dim=1)
        centered = cls - cls.mean(dim=0, keepdim=True)
        diversity = -(centered.pow(2).mean())
        return -0.05 * ent + 0.02 * diversity
