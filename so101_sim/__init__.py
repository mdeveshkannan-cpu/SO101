"""MuJoCo simulation of the SO-101 follower arm with an STS3215 (12 V) servo model."""

from .params import PRESETS, ServoParams, load_params
from .sim import JOINTS, SO101Sim

__all__ = ["JOINTS", "PRESETS", "SO101Sim", "ServoParams", "load_params"]
__version__ = "0.1.0"
