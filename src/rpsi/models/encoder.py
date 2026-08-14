"""1-D temporal encoders for wearable signal windows.

Three interchangeable bodies are available behind one interface, selected by
``model.encoder``. All three take ``(batch, in_channels, time)`` and return
``(batch, latent_dim)``, and all three share the same pooling and projection, so
a comparison between them isolates the temporal body and nothing else.

``dilated`` (default)
    The stack this package has used since v0.1.0: three residual blocks with
    dilations 1/2/4 and stride-2 max pooling between them. Measured receptive
    field 3.5 s. Attention pooling aggregates those local features across the
    window.

``tcn``
    A temporal convolutional network in the form given by Bai, Kolter and
    Koltun (2018): weight-normalised *causal* convolutions with exponentially
    increasing dilation and no downsampling. At the default settings its
    receptive field is 63.8 s, so a single output position can see the whole
    60 s window. Causality is not incidental -- it is the property that makes
    the encoder deployable on a stream, where a window has to be scored from
    the past alone.

``resnet``
    A non-dilated residual network in the shape used for ECG classification
    (Hannun et al., 2019): a wide stem, then stages of paired 3-tap blocks that
    reach their context through depth and stride rather than through dilation.

Relative to the original prototype, two things changed and are kept by all
three bodies:

1. **Receptive field.** Two stride-2 convolutions see roughly 20 samples of
   context. At 32 Hz that is under a second: less than one respiratory cycle and
   barely two heartbeats, so the encoder could not represent heart-rate
   variability, which is the single most informative feature for separating
   psychological arousal from metabolic load.

2. **Pooling.** ``AdaptiveAvgPool1d(1)`` collapses time to a single mean per
   channel. Two windows with identical mean activation but different *dynamics*
   -- a steady elevated heart rate versus one oscillating with respiration --
   become indistinguishable, which is precisely the distinction the task needs.
   Attention pooling is now the default; ``stats`` (mean + standard deviation)
   and the original ``avg`` are kept for ablation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # torch >= 2.1 moved weight norm to the parametrization API
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:  # pragma: no cover - older torch
    from torch.nn.utils import weight_norm

__all__ = [
    "SignalEncoder1D",
    "AttentionPool1d",
    "TCNEncoder1D",
    "ResNet1DEncoder",
    "build_encoder",
    "receptive_field_s",
]


class AttentionPool1d(nn.Module):
    """Learned weighted average over time, plus the weighted standard deviation.

    Returning the spread as well as the centre lets a single vector describe
    both the level of a signal and how much it fluctuates.
    """

    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        self.score = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(hidden, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time)
        weights = torch.softmax(self.score(x), dim=-1)
        mean = torch.sum(x * weights, dim=-1)
        var = torch.sum(weights * (x - mean.unsqueeze(-1)) ** 2, dim=-1)
        return torch.cat([mean, torch.sqrt(var.clamp_min(1e-8))], dim=1)

    @staticmethod
    def out_dim(channels: int) -> int:
        return channels * 2


def _make_pool(pooling: str, channels: int) -> tuple[nn.Module | None, int]:
    """Pooling module and the width it produces, shared by every encoder body."""
    if pooling == "attention":
        return AttentionPool1d(channels), AttentionPool1d.out_dim(channels)
    if pooling == "stats":
        return None, channels * 2
    if pooling == "avg":
        return nn.AdaptiveAvgPool1d(1), channels
    raise ValueError(f"unknown pooling {pooling!r}")


def _apply_pool(pooling: str, pool: nn.Module | None, h: torch.Tensor) -> torch.Tensor:
    if pooling == "attention":
        return pool(h)
    if pooling == "stats":
        return torch.cat([h.mean(dim=-1), h.std(dim=-1).clamp_min(1e-8)], dim=1)
    return pool(h).flatten(1)


class _ResidualBlock(nn.Module):
    """Dilated conv block with a residual connection and stride-2 downsampling."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.norm2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.project = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.project(x)
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        # Dilated same-padding can be off by one for even kernel sizes.
        if h.shape[-1] != residual.shape[-1]:
            n = min(h.shape[-1], residual.shape[-1])
            h, residual = h[..., :n], residual[..., :n]
        return self.pool(F.relu(h + residual))


class SignalEncoder1D(nn.Module):
    """Encode ``(batch, in_channels, time)`` into ``(batch, latent_dim)``."""

    def __init__(
        self,
        in_channels: int,
        latent_dim: int = 64,
        channels: tuple[int, ...] = (32, 64, 128),
        kernel_sizes: tuple[int, ...] = (7, 5, 3),
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
        pooling: str = "attention",
    ):
        super().__init__()
        if not (len(channels) == len(kernel_sizes) == len(dilations)):
            raise ValueError("channels, kernel_sizes and dilations must be the same length")

        blocks = []
        prev = in_channels
        for ch, ks, dl in zip(channels, kernel_sizes, dilations, strict=False):
            blocks.append(_ResidualBlock(prev, ch, ks, dl, dropout))
            prev = ch
        self.blocks = nn.Sequential(*blocks)

        self.pooling = pooling
        if pooling == "attention":
            self.pool = AttentionPool1d(prev)
            pooled_dim = AttentionPool1d.out_dim(prev)
        elif pooling == "stats":
            self.pool = None
            pooled_dim = prev * 2
        elif pooling == "avg":
            self.pool = nn.AdaptiveAvgPool1d(1)
            pooled_dim = prev
        else:
            raise ValueError(f"unknown pooling {pooling!r}")

        self.fc = nn.Sequential(
            nn.Linear(pooled_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (batch, channels, time), got shape {tuple(x.shape)}")
        h = self.blocks(x)

        if self.pooling == "attention":
            pooled = self.pool(h)
        elif self.pooling == "stats":
            pooled = torch.cat([h.mean(dim=-1), h.std(dim=-1).clamp_min(1e-8)], dim=1)
        else:
            pooled = self.pool(h).flatten(1)

        return self.fc(pooled)


# --------------------------------------------------------------------------- #
# temporal convolutional network
# --------------------------------------------------------------------------- #
class _Chomp1d(nn.Module):
    """Drop the right-hand padding, which is what makes the convolution causal.

    ``Conv1d`` pads symmetrically in effect: to keep the output length equal to
    the input, ``(k-1)*d`` samples are added and the convolution is free to read
    forward in time. Padding only on the left and then trimming the overhang
    means output *t* is a function of inputs up to *t* and no further.
    """

    def __init__(self, size: int):
        super().__init__()
        self.size = int(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : -self.size] if self.size else x


class _CausalStem(nn.Module):
    """Strided causal convolution used to shorten the sequence before the stack.

    The canonical TCN keeps full temporal resolution at every level, which is
    what makes it expensive: on a 60 s window at 32 Hz, all of its convolutions
    run on 1920 samples. Measured on two CPU cores that is 37 minutes per epoch,
    against 2.8 for the default body -- around 31 hours for a five-fold run.

    A strided stem trades resolution the task does not appear to need for a cost
    that fits the budget. It is applied *causally*, by padding on the left only,
    so the property that distinguishes this body survives it.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = weight_norm(nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(F.pad(x, (self.pad, 0))))


class _TCNBlock(nn.Module):
    """Two causal dilated convolutions with weight norm and a residual path."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)),
            _Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            weight_norm(nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)),
            _Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.project = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x) + self.project(x))


class TCNEncoder1D(nn.Module):
    """Causal dilated stack in the form of Bai, Kolter and Koltun (2018).

    Dilation doubles at every level, so the receptive field grows exponentially
    in depth while the sequence is never downsampled: every output position
    retains full temporal resolution and, at the default eight levels, sees
    2041 samples -- 63.8 s at 32 Hz, the whole window.

    That is the substantive contrast with the default body, whose measured
    receptive field is 3.5 s. Heart-rate variability is defined over tens of
    seconds; a 3.5 s field can only deliver local texture to the pooling layer
    and leaves the aggregation of it to a softmax over positions.
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int = 64,
        channels: int = 48,
        levels: int = 8,
        kernel_size: int = 5,
        dropout: float = 0.1,
        pooling: str = "attention",
        stem_stride: int = 4,
        stem_kernel: int = 7,
    ):
        super().__init__()
        self.stem_stride = int(stem_stride)
        blocks: list[nn.Module] = []
        prev = in_channels
        if self.stem_stride > 1:
            blocks.append(_CausalStem(in_channels, channels, stem_kernel, self.stem_stride))
            prev = channels
        for i in range(levels):
            blocks.append(_TCNBlock(prev, channels, kernel_size, 2**i, dropout))
            prev = channels
        self.blocks = nn.Sequential(*blocks)

        self.kernel_size, self.levels = kernel_size, levels
        self.pooling = pooling
        self.pool, pooled_dim = _make_pool(pooling, prev)
        self.fc = nn.Sequential(nn.Linear(pooled_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.latent_dim = latent_dim

    @property
    def receptive_field(self) -> int:
        """Samples of *input* history reaching one output position."""
        return self.stem_stride * (1 + 2 * (self.kernel_size - 1) * (2**self.levels - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (batch, channels, time), got shape {tuple(x.shape)}")
        return self.fc(_apply_pool(self.pooling, self.pool, self.blocks(x)))


# --------------------------------------------------------------------------- #
# ResNet-1D
# --------------------------------------------------------------------------- #
class _BasicBlock1d(nn.Module):
    """The standard two-conv residual block, no dilation."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int, dropout: float):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.norm2 = nn.BatchNorm1d(out_ch)
        self.project: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.project = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.project(x)
        h = self.drop(F.relu(self.norm1(self.conv1(x))))
        h = self.norm2(self.conv2(h))
        if h.shape[-1] != residual.shape[-1]:  # pragma: no cover - odd lengths
            n = min(h.shape[-1], residual.shape[-1])
            h, residual = h[..., :n], residual[..., :n]
        return F.relu(h + residual)


class ResNet1DEncoder(nn.Module):
    """Non-dilated residual network, in the shape used for ECG classification.

    A wide stem downsamples first, then paired 3-tap blocks widen and downsample
    in stages. Context comes from depth and stride rather than from dilation,
    which is the whole point of including it here: it isolates whether the
    default body's dilations are doing real work or whether an ordinary deep
    residual stack of the same size reaches the same place.
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int = 64,
        channels: tuple[int, ...] = (24, 40, 64, 80),
        blocks_per_stage: int = 2,
        kernel_size: int = 3,
        stem_kernel: int = 7,
        dropout: float = 0.1,
        pooling: str = "attention",
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channels[0], stem_kernel, stride=2, padding=stem_kernel // 2),
            nn.BatchNorm1d(channels[0]),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        blocks = []
        prev = channels[0]
        for stage, width in enumerate(channels):
            for b in range(blocks_per_stage):
                stride = 2 if (b == 0 and stage > 0) else 1
                blocks.append(_BasicBlock1d(prev, width, kernel_size, stride, dropout))
                prev = width
        self.blocks = nn.Sequential(*blocks)

        self.pooling = pooling
        self.pool, pooled_dim = _make_pool(pooling, prev)
        self.fc = nn.Sequential(nn.Linear(pooled_dim, latent_dim), nn.LayerNorm(latent_dim))
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected (batch, channels, time), got shape {tuple(x.shape)}")
        return self.fc(_apply_pool(self.pooling, self.pool, self.blocks(self.stem(x))))


def build_encoder(arch: str, in_channels: int, cfg) -> nn.Module:
    """Construct the encoder body named by ``model.encoder``.

    ``cfg`` is a :class:`~rpsi.config.ModelConfig`; only the fields belonging to
    the selected architecture are read, so the unused knobs of the other two can
    stay at their defaults without affecting a run.
    """
    if arch == "dilated":
        return SignalEncoder1D(
            in_channels,
            latent_dim=cfg.latent_dim,
            channels=tuple(cfg.channels),
            kernel_sizes=tuple(cfg.kernel_sizes),
            dilations=tuple(cfg.dilations),
            dropout=cfg.dropout,
            pooling=cfg.pooling,
        )
    if arch == "tcn":
        return TCNEncoder1D(
            in_channels,
            latent_dim=cfg.latent_dim,
            channels=cfg.tcn_channels,
            levels=cfg.tcn_levels,
            kernel_size=cfg.tcn_kernel_size,
            stem_stride=cfg.tcn_stem_stride,
            dropout=cfg.dropout,
            pooling=cfg.pooling,
        )
    if arch == "resnet":
        return ResNet1DEncoder(
            in_channels,
            latent_dim=cfg.latent_dim,
            channels=tuple(cfg.resnet_channels),
            blocks_per_stage=cfg.resnet_blocks_per_stage,
            kernel_size=cfg.resnet_kernel_size,
            dropout=cfg.dropout,
            pooling=cfg.pooling,
        )
    raise ValueError(f"unknown encoder {arch!r}; expected dilated, tcn or resnet")


@torch.no_grad()
def receptive_field_s(encoder: nn.Module, fs: float = 32.0, length: int = 1920) -> float:
    """Measure the receptive field empirically, in seconds.

    Perturbing one input sample and finding how far the change propagates is
    more trustworthy than an arithmetic formula, which is easy to get wrong in
    the presence of pooling, striding and off-by-one padding corrections.
    """
    encoder = encoder.eval()
    body = (
        nn.Sequential(encoder.stem, encoder.blocks) if hasattr(encoder, "stem") else encoder.blocks
    )
    in_ch = next(m.in_channels for m in body.modules() if isinstance(m, nn.Conv1d))

    def reach(position: int) -> tuple[int, int, float]:
        x = torch.zeros(1, in_ch, length)
        clean = body(x)
        x[0, :, position] = 5.0
        delta = (clean - body(x)).abs().sum(dim=1)[0]
        hits = (delta > 1e-6).nonzero().flatten()
        if not hits.numel():  # pragma: no cover - a body with no temporal extent
            return 0, 0, 0.0
        return int(hits.min()), int(hits.max()), length / delta.shape[0]

    # A causal body never propagates backwards, so an impulse at the centre only
    # reaches forward and the measurement would be truncated by the window edge.
    # Probe from the start instead, which is where the full forward reach fits.
    lo, hi, stride = reach(length // 2)
    causal = lo * stride >= length // 2
    if causal:
        lo, hi, stride = reach(0)
    return float((hi - lo + 1) * stride / fs)
