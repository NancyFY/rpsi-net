"""The multimodal contrastive physics-informed model.

Two encoders view the same window through different sensors -- one autonomic
(BVP, EDA), one mechanical (accelerometer) -- and a regression head reads the
Relative Physiological Strain Index off their joint representation.

The forward signature is unchanged from the original prototype: it returns
``(z_physio_normalised, z_kinematic_normalised, rpsi)`` and unpacks as a
three-tuple, so existing call sites keep working. It is a ``NamedTuple`` so the
fields can also be reached by name.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .encoder import build_encoder

__all__ = ["MultimodalContrastivePINN", "ModelOutput", "GradientReversal"]


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


class GradientReversal(nn.Module):
    """Identity forwards, sign-flipped gradient backwards.

    Lets one head be trained to *succeed* at a task while the encoder feeding it
    is trained to make that task *impossible*. Used here to strip recording
    identity out of the representation.
    """

    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradReverse.apply(x, self.lambd)


class ModelOutput(NamedTuple):
    z_physio: torch.Tensor
    """L2-normalised physiology embedding, for the contrastive term."""
    z_kinematic: torch.Tensor
    """L2-normalised kinematics embedding."""
    rpsi: torch.Tensor
    """Predicted index in ``[0, 1]``, shape ``(batch, 1)``."""


class MultimodalContrastivePINN(nn.Module):
    def __init__(
        self,
        latent_dim: int = 64,
        n_physio_channels: int = 2,
        n_kinematic_channels: int = 3,
        config: ModelConfig | None = None,
        n_aux: int = 0,
    ):
        super().__init__()
        cfg = config or ModelConfig(latent_dim=latent_dim)
        latent_dim = cfg.latent_dim

        # Both encoders use the same body type; only the input width differs.
        # ``build_encoder`` returns a ``SignalEncoder1D`` for the default arch,
        # so the documented construction path is unchanged.
        self.physio_encoder = build_encoder(cfg.encoder, n_physio_channels, cfg)
        self.kin_encoder = build_encoder(cfg.encoder, n_kinematic_channels, cfg)

        # Projection heads used only for the contrastive objective. Contrasting
        # on a dedicated projection rather than on the representation itself
        # keeps the alignment pressure from erasing information the regression
        # head needs -- notably the absolute signal amplitudes, which L2
        # normalisation would otherwise discard.
        self.physio_projector = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim)
        )
        self.kin_projector = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim)
        )

        # Per-window HRV and arousal scalars enter at the head. They are cheap,
        # physiologically canonical, and previously were computed for the physics
        # residuals but never shown to the model at all.
        #
        # They pass through a small learned projection first. That projection is
        # what makes them reachable by the adversary below: a gradient reversal
        # applied to a raw input tensor changes nothing, because a leaf with no
        # parameters has nothing to update. Interposing a projection gives the
        # reversal a set of weights it can actually push on, so condition
        # identity can be removed from the aux path the same way it is removed
        # from the encoder path.
        self.n_aux = int(n_aux)
        self.aux_dim = self.n_aux
        self.aux_proj: nn.Module = nn.Identity()
        if self.n_aux and cfg.aux_projection:
            self.aux_proj = nn.Sequential(
                nn.Linear(self.n_aux, cfg.aux_hidden),
                nn.ReLU(),
                nn.Linear(cfg.aux_hidden, self.aux_dim),
            )
        self.rpsi_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + self.aux_dim, cfg.head_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, cfg.head_hidden // 2),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden // 2, 1),
            nn.Sigmoid(),
        )
        # Adversary: predicts the condition from the representation through a
        # gradient reversal, so the encoder is pushed to make pre-protocol
        # baseline windows of the two conditions indistinguishable.
        #
        # It reads exactly what the regression head reads -- the joint embedding
        # *and* the auxiliary scalars. An adversary that sees only the embedding
        # polices only half the input: the aux vector would remain an unpoliced
        # path from recording identity to the prediction. Measured on the v0.2.0
        # run, the aux scalars alone identified the condition on pre-protocol
        # baseline windows at AUROC 0.625, entirely bypassing the reversal.
        self.grad_reverse = GradientReversal(1.0)
        self.adversary = nn.Sequential(
            nn.Linear(latent_dim * 2 + self.aux_dim, cfg.head_hidden // 2),
            nn.ReLU(),
            nn.Linear(cfg.head_hidden // 2, 1),
        )
        self.config = cfg

    def _encode(
        self,
        physio_signals: torch.Tensor,
        acc_signals: torch.Tensor,
        aux: torch.Tensor | None,
    ) -> tuple[ModelOutput, torch.Tensor]:
        """Shared body: encode once, return the public output and the head input.

        The second element is exactly the vector the regression head reads, so
        the adversary can be pointed at the same thing -- no input the head uses
        is left outside the adversary's view.
        """
        z_p = self.physio_encoder(physio_signals)
        z_k = self.kin_encoder(acc_signals)

        z_p_proj = F.normalize(self.physio_projector(z_p), p=2, dim=1)
        z_k_proj = F.normalize(self.kin_projector(z_k), p=2, dim=1)

        # The head sees the unnormalised representations on purpose: magnitude
        # carries the distinction between a resting and an exercising window.
        joint = torch.cat((z_p, z_k), dim=1)
        head_in = joint
        if self.n_aux:
            if aux is None:
                aux = joint.new_zeros((joint.shape[0], self.n_aux))
            head_in = torch.cat((joint, self.aux_proj(aux)), dim=1)

        rpsi = self.rpsi_head(head_in)
        return ModelOutput(z_p_proj, z_k_proj, rpsi), head_in

    def forward(
        self,
        physio_signals: torch.Tensor,
        acc_signals: torch.Tensor,
        aux: torch.Tensor | None = None,
    ) -> ModelOutput:
        return self._encode(physio_signals, acc_signals, aux)[0]

    def forward_with_adversary(
        self,
        physio_signals: torch.Tensor,
        acc_signals: torch.Tensor,
        aux: torch.Tensor | None = None,
    ) -> tuple[ModelOutput, torch.Tensor]:
        """``forward`` plus the gradient-reversed condition logit.

        Kept off ``forward`` deliberately: ``forward`` returns a three-tuple and
        existing call sites unpack it as one, a contract this package documents
        and tests. Training uses this method; inference never needs the logit.
        The encoders run once and both results are derived from that pass.
        """
        out, head_in = self._encode(physio_signals, acc_signals, aux)
        return out, self.adversary(self.grad_reverse(head_in))

    @torch.no_grad()
    def predict(
        self,
        physio_signals: torch.Tensor,
        acc_signals: torch.Tensor,
        aux: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.eval()
        return self.forward(physio_signals, acc_signals, aux).rpsi.squeeze(-1)

    @classmethod
    def from_config(
        cls, config: ModelConfig, n_physio: int, n_kin: int, n_aux: int = 0
    ) -> MultimodalContrastivePINN:
        return cls(
            latent_dim=config.latent_dim,
            n_physio_channels=n_physio,
            n_kinematic_channels=n_kin,
            config=config,
            n_aux=n_aux,
        )
