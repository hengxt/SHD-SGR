# -*- coding: utf-8 -*-
"""
DOA Estimation Package

This package implements various Direction of Arrival (DOA) estimation algorithms
in the spherical harmonics domain for spherical microphone arrays.

Implemented Algorithms:
- SHD-LRA: Spherical Harmonics Domain Low-Rank Approximation
- RMUSIC: Relative Sound Pressure based MUSIC
- SHD-RMUSIC: Spherical Harmonics Domain RMUSIC
- Classical methods: PWD, DAS, SHMUSIC, SHMVDR, SHMLE

References:
[1] "Acoustic Source Localization in the Spherical Harmonics Domain 
     Exploiting Low-Rank Approximations"
[2] "Multiple Source Direction of Arrival Estimations Using Relative 
     Sound Pressure Based MUSIC"
[3] "HOMULA-RIR: A Room Impulse Response Dataset for Teleconferencing 
     and Spatial Audio Applications"
"""

from .core import (
    # Utility functions
    soundread, sph2cart, cart2sph, SphHarmonic,
    calc_bn_rigid, calc_bn_open, add_noise,
    # Metrics
    calc_angular_error, compute_metrics,
    # Room simulation
    setRoom_experiment,
)

from .algorithms import (
    SHD_LRA, SHD_WLRA, SHD_SRSS, RMUSIC, SHD_RMUSIC,
    ssl_SHmethod_broad,
)

from .microphone_array import (
    Microphone, MicrophoneArray, EigenmikeEM32, CubeMicArray,
    get_spatial_mic_geometry,
)

from .plotting import plot_SSL_results

__version__ = '1.0.0'
__all__ = [
    # Core utilities
    'soundread', 'sph2cart', 'cart2sph', 'SphHarmonic',
    'calc_bn_rigid', 'calc_bn_open', 'add_noise',
    'calc_angular_error', 'compute_metrics',
    'setRoom_experiment',
    # Algorithms
    'SHD_LRA', 'SHD_WLRA', 'SHD_SRSS', 'RMUSIC', 'SHD_RMUSIC', 'ssl_SHmethod_broad',
    # Microphone arrays
    'Microphone', 'MicrophoneArray', 'EigenmikeEM32', 'CubeMicArray',
    'get_spatial_mic_geometry',
    # Plotting
    'plot_SSL_results',
]
