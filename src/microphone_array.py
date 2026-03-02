# -*- coding: utf-8 -*-
"""
Microphone Array Definitions

This module contains microphone array class definitions:
- Microphone: Base microphone class
- MicrophoneArray: Base array class
- EigenmikeEM32: 32-channel rigid spherical array
- CubeMicArray: 8-channel cubic array
- Spatial Mic geometry utilities
"""

import numpy as np


class Microphone:
    """Base microphone class."""
    
    def __init__(self, name: str = 'Generic', version: str = '1.0', 
                 direct: str = 'Omnidirectional'):
        """
        Initialize microphone.
        
        Parameters:
        -----------
        name : str
            Name of the microphone
        version : str
            Version string
        direct : str
            Directivity pattern
        """
        self._micname = name
        self._ver = version
        self._directivity = direct

    def getname(self) -> str:
        """Get microphone name."""
        return self._micname

    def setname(self, name: str):
        """Set microphone name."""
        self._micname = name

    def getversion(self) -> str:
        """Get version string."""
        return self._ver

    def setversion(self, version: str):
        """Set version string."""
        self._ver = version


class MicrophoneArray(Microphone):
    """Base microphone array class."""
    
    def __init__(self, name: str, typ: str, version: str, direct: str):
        """
        Initialize microphone array.
        
        Parameters:
        -----------
        name : str
            Array name
        typ : str
            Array type (e.g., 'Rigid Spherical', 'Open Spherical')
        version : str
            Version string
        direct : str
            Directivity pattern
        """
        super().__init__(name, version, direct)
        self._arraytype = typ

    def gettype(self) -> str:
        """Get array type."""
        return self._arraytype

    def settype(self, typ: str):
        """Set array type."""
        self._arraytype = typ


class EigenmikeEM32(MicrophoneArray):
    """
    Eigenmike EM32: 32-channel rigid spherical microphone array.
    
    Specifications:
    - 32 omnidirectional MEMS microphones
    - Radius: 4.2 cm
    - Supports up to 4th order spherical harmonics
    """
    
    def __init__(self):
        super().__init__('Eigenmike 32', 'Rigid Spherical', '17.0', 'Omni')
        self._numelements = 32
        self._radius = 4.2e-2  # 4.2 cm
        
        # Microphone positions (theta: elevation, phi: azimuth) in radians
        self._thetas = np.array([
            69.0, 90.0, 111.0, 90.0, 32.0, 55.0, 90.0, 125.0, 148.0, 125.0, 
            90.0, 55.0, 21.0, 58.0, 121.0, 159.0, 69.0, 90.0, 111.0, 90.0, 
            32.0, 55.0, 90.0, 125.0, 148.0, 125.0, 90.0, 55.0, 21.0, 58.0,
            122.0, 159.0
        ]) / 180.0 * np.pi

        self._phis = np.array([
            0.0, 32.0, 0.0, 328.0, 0.0, 45.0, 69.0, 45.0, 0.0, 315.0,
            291.0, 315.0, 91.0, 90.0, 90.0, 89.0, 180.0, 212.0, 180.0, 148.0, 
            180.0, 225.0, 249.0, 225.0, 180.0, 135.0, 111.0, 135.0, 269.0, 270.0, 
            270.0, 271.0
        ]) / 180.0 * np.pi

        self._weights = np.ones(32)

    def returnArrayStruct(self) -> dict:
        """Return array properties as dictionary."""
        return {
            'name': self._micname,
            'type': self._arraytype,
            'thetas': self._thetas,
            'phis': self._phis,
            'radius': self._radius,
            'weights': self._weights,
            'numelements': self._numelements,
            'directivity': self._directivity
        }
    
    def get_spherical_coords(self) -> np.ndarray:
        """
        Get microphone positions in spherical coordinates.
        
        Returns:
        --------
        np.ndarray
            Shape (32, 3) with columns [r, theta, phi]
        """
        mic_pos_sph = np.zeros((self._numelements, 3))
        for i, (theta, phi) in enumerate(zip(self._thetas, self._phis)):
            mic_pos_sph[i] = [self._radius, theta, phi]
        return mic_pos_sph
    
    def get_cartesian_coords(self) -> np.ndarray:
        """
        Get microphone positions in Cartesian coordinates.
        
        Returns:
        --------
        np.ndarray
            Shape (32, 3) with columns [x, y, z]
        """
        mic_pos_car = np.zeros((self._numelements, 3))
        for i, (theta, phi) in enumerate(zip(self._thetas, self._phis)):
            mic_pos_car[i] = [
                self._radius * np.sin(theta) * np.cos(phi),
                self._radius * np.sin(theta) * np.sin(phi),
                self._radius * np.cos(theta)
            ]
        return mic_pos_car


class CubeMicArray(MicrophoneArray):
    """
    Cubic microphone array with 8 microphones at cube vertices.
    """
    
    def __init__(self, side_length: float = 0.16):
        """
        Initialize cubic array.
        
        Parameters:
        -----------
        side_length : float
            Side length of cube in meters (default 16 cm)
        """
        super().__init__('Cube Mic Array', 'Open Spherical', '1.0', 'Omni')
        self._numelements = 8
        
        half_side = side_length / 2
        mic_positions = np.array([
            [-half_side, -half_side, -half_side],
            [half_side, -half_side, -half_side],
            [half_side, half_side, -half_side],
            [-half_side, half_side, -half_side],
            [-half_side, -half_side, half_side],
            [half_side, -half_side, half_side],
            [half_side, half_side, half_side],
            [-half_side, half_side, half_side]
        ])

        # Convert to spherical coordinates
        r = np.linalg.norm(mic_positions, axis=1)
        theta = np.arccos(mic_positions[:, 2] / r)
        phi = np.arctan2(mic_positions[:, 1], mic_positions[:, 0])

        self._thetas = theta
        self._phis = phi
        self._radius = half_side * np.sqrt(3)
        self._weights = np.ones(self._numelements)
    
    def get_spherical_coords(self) -> np.ndarray:
        """Get microphone positions in spherical coordinates."""
        mic_pos_sph = np.zeros((self._numelements, 3))
        for i, (theta, phi) in enumerate(zip(self._thetas, self._phis)):
            mic_pos_sph[i] = [self._radius, theta, phi]
        return mic_pos_sph


def get_spatial_mic_geometry() -> np.ndarray:
    """
    Get Spatial Mic (Voyage Audio) standard geometry.
    
    The Spatial Mic is an 8-microphone array supporting 2nd order Ambisonics,
    based on a square antiprism geometry.
    
    Returns:
    --------
    np.ndarray
        Microphone positions in spherical coordinates, shape (8, 3)
        Columns: [r, theta, phi]
    """
    radius = 0.015  # 1.5 cm
    
    # Upper and lower squares, rotated 45 degrees
    theta_up = np.radians(55)
    theta_down = np.radians(125)
    
    mic_pos_sph = np.array([
        [radius, theta_up, np.radians(0)],
        [radius, theta_up, np.radians(90)],
        [radius, theta_up, np.radians(180)],
        [radius, theta_up, np.radians(270)],
        [radius, theta_down, np.radians(45)],
        [radius, theta_down, np.radians(135)],
        [radius, theta_down, np.radians(225)],
        [radius, theta_down, np.radians(315)],
    ])
    
    return mic_pos_sph


def compute_mic_spherical_coords(mic_pos_cart: np.ndarray) -> tuple:
    """
    Compute spherical coordinates relative to array center.
    
    Parameters:
    -----------
    mic_pos_cart : np.ndarray
        Microphone Cartesian coordinates, shape (num_mics, 3)
    
    Returns:
    --------
    tuple
        (mic_pos_sph, center) where mic_pos_sph has shape (num_mics, 3)
    """
    center = np.mean(mic_pos_cart, axis=0)
    rel_pos = mic_pos_cart - center
    
    r = np.linalg.norm(rel_pos, axis=1)
    theta = np.arccos(rel_pos[:, 2] / (r + 1e-10))
    phi = np.arctan2(rel_pos[:, 1], rel_pos[:, 0]) % (2 * np.pi)
    
    mic_pos_sph = np.stack((r, theta, phi), axis=-1)
    
    # Use nominal radius if computed radius is too small
    avg_radius = np.mean(mic_pos_sph[:, 0])
    if avg_radius < 0.005:
        mic_pos_sph[:, 0] = 0.015
    
    return mic_pos_sph, center
