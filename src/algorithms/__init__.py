# -*- coding: utf-8 -*-
"""
DOA Estimation Algorithms

This package contains implementations of various DOA estimation algorithms:
- SHD-LRA: Spherical Harmonics Domain Low-Rank Approximation
- SHD-WLRA: Weighted Low-Rank Approximation (for extreme conditions)
- SHD-SGR/SHD-SRSS: Sub-Grid Refinement (proposed method)
- RMUSIC: Relative Sound Pressure based MUSIC
- SHD-RMUSIC: Spherical Harmonics Domain RMUSIC
- Classical methods: PWD, DAS, SHMUSIC, SHMVDR, SHMLE
"""

from .shd_lra import SHD_LRA, compute_MDP, compute_MDP_norm, create_MDP_dictionary
from .shd_wlra import SHD_WLRA
from .shd_srss import SHD_SRSS, SHD_SGR
from .rmusic import RMUSIC, SHD_RMUSIC, calculate_relative_sound_pressure
from .classical import ssl_SHmethod_broad

__all__ = [
    'SHD_LRA', 'compute_MDP', 'compute_MDP_norm', 'create_MDP_dictionary',
    'SHD_WLRA', 'SHD_SRSS', 'SHD_SGR',
    'RMUSIC', 'SHD_RMUSIC', 'calculate_relative_sound_pressure',
    'ssl_SHmethod_broad',
]
