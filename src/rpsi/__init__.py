"""rpsi-net: Relative Physiological Strain Index from wrist wearables.

A multimodal contrastive + physics-informed pipeline that separates
psychological stress from physical exertion in Empatica E4 recordings.
"""

from .config import Config
from .losses import ContrastivePhysioLoss
from .models.encoder import SignalEncoder1D
from .models.mcpinn import ModelOutput, MultimodalContrastivePINN

__version__ = "0.3.0"

__all__ = [
    "Config",
    "ContrastivePhysioLoss",
    "SignalEncoder1D",
    "MultimodalContrastivePINN",
    "ModelOutput",
    "__version__",
]
