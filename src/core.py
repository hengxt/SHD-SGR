# -*- coding: utf-8 -*-
"""
Core utilities for DOA estimation.

This module contains common functions used across all DOA algorithms:
- Coordinate transformations
- Spherical harmonics computation
- Mode strength (bn) calculation
- Room simulation
- Metrics computation
"""

import numpy as np
import scipy.special as sp
from scipy.special import factorial, lpmv
import soundfile as sf
import pyroomacoustics as pra
import os
from typing import List, Tuple, Optional, Union


# ============== Audio I/O ==============

def soundread(sound_filepath: str) -> Tuple[np.ndarray, int, int]:
    """
    Read audio file and return signal, sample rate, and number of channels.
    
    Parameters:
    -----------
    sound_filepath : str
        Path to audio file
    
    Returns:
    --------
    tuple
        (signal, sample_rate, num_channels)
    """
    mic_signals, fs = sf.read(sound_filepath, dtype='float32')
    if len(mic_signals.shape) == 1:
        num_channels = 1
    else:
        num_channels = mic_signals.shape[1] if mic_signals.ndim > 1 else 1
    return mic_signals, fs, num_channels


# ============== Coordinate Transformations ==============

def sph2cart(r: float, theta: float, phi: float) -> np.ndarray:
    """
    Convert spherical coordinates to Cartesian coordinates.
    
    Parameters:
    -----------
    r : float
        Radius
    theta : float
        Elevation angle (0 at north pole, pi at south pole)
    phi : float
        Azimuth angle
    
    Returns:
    --------
    np.ndarray
        Cartesian coordinates [x, y, z]
    """
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.array([x, y, z])


def cart2sph(coords: np.ndarray) -> np.ndarray:
    """
    Convert Cartesian coordinates to spherical coordinates.
    
    Parameters:
    -----------
    coords : np.ndarray
        Cartesian coordinates, shape (N, 3) or (3,)
    
    Returns:
    --------
    np.ndarray
        Spherical coordinates (r, theta, phi), shape (N, 3) or (3,)
    """
    if coords.ndim == 1:
        coords = coords[None, :]
    
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    theta = np.arccos(z / (r + 1e-10))
    phi = np.arctan2(y, x) % (2 * np.pi)
    
    result = np.stack((r, theta, phi), axis=-1)
    return result.squeeze()


# ============== Spherical Harmonics ==============

def SphHarmonic(n: int, theta: float, phi: float) -> np.ndarray:
    """
    Calculate spherical harmonics Y_nm(theta, phi) for order n.
    
    Using the convention:
    Y_nm = sqrt((2n+1)/(4*pi) * (n-|m|)!/(n+|m|)!) * P_n^|m|(cos(theta)) * exp(i*m*phi)
    
    Parameters:
    -----------
    n : int
        Order of spherical harmonic
    theta : float
        Elevation angle
    phi : float
        Azimuth angle
    
    Returns:
    --------
    np.ndarray
        Array of size (2n+1) containing Y_nm for m = -n to n
    """
    y = np.zeros(2 * n + 1, dtype=complex)
    for m in range(-n, n + 1):
        norm = np.sqrt((2 * n + 1) / (4 * np.pi) * factorial(n - abs(m)) / factorial(n + abs(m)))
        exp_term = np.exp(1j * m * phi)
        if m >= 0:
            y[m + n] = norm * lpmv(m, n, np.cos(theta)) * exp_term
        else:
            fm = -m
            y[m + n] = norm * lpmv(fm, n, np.cos(theta)) * ((-1) ** fm) * exp_term
    return y


def compute_sh_matrix(N: int, mic_theta: np.ndarray, mic_phi: np.ndarray) -> np.ndarray:
    """
    Compute spherical harmonics matrix for microphone positions.
    
    Parameters:
    -----------
    N : int
        Maximum SH order
    mic_theta : np.ndarray
        Elevation angles of microphones
    mic_phi : np.ndarray
        Azimuth angles of microphones
    
    Returns:
    --------
    np.ndarray
        SH matrix, shape ((N+1)^2, num_mics)
    """
    num_mics = len(mic_theta)
    C = (N + 1) ** 2
    Y_nm = np.zeros((C, num_mics), dtype=complex)
    
    for m in range(num_mics):
        idx = 0
        for n in range(N + 1):
            sh = SphHarmonic(n, mic_theta[m], mic_phi[m])
            Y_nm[idx:idx + 2*n + 1, m] = sh
            idx += 2 * n + 1
    
    return Y_nm


# ============== Mode Strength (bn) Calculation ==============

def calc_bn_rigid(n_max: int, ka: float) -> np.ndarray:
    """
    Calculate bn(ka) for rigid sphere configuration.
    
    For rigid sphere:
    bn = jn(ka) - jn'(ka)/hn'(ka) * hn(ka)
    
    Parameters:
    -----------
    n_max : int
        Maximum order
    ka : float
        Wavenumber times radius
    
    Returns:
    --------
    np.ndarray
        Array of bn values for n = 0 to n_max
    """
    bn = np.zeros(n_max + 1, dtype=complex)
    for n in range(n_max + 1):
        jn_ka = sp.spherical_jn(n, ka)
        jn_ka_der = sp.spherical_jn(n, ka, derivative=True)
        yn_ka = sp.spherical_yn(n, ka)
        yn_ka_der = sp.spherical_yn(n, ka, derivative=True)
        
        hn2_ka = jn_ka - 1j * yn_ka
        hn2_ka_der = jn_ka_der - 1j * yn_ka_der
        
        if np.abs(hn2_ka_der) > 1e-10:
            bn[n] = jn_ka - jn_ka_der / hn2_ka_der * hn2_ka
        else:
            bn[n] = jn_ka
    return bn


def calc_bn_open(n_max: int, ka: float) -> np.ndarray:
    """
    Calculate bn(ka) for open sphere configuration.
    
    For open sphere: bn = jn(ka)
    
    Parameters:
    -----------
    n_max : int
        Maximum order
    ka : float
        Wavenumber times radius
    
    Returns:
    --------
    np.ndarray
        Array of bn values for n = 0 to n_max
    """
    bn = np.zeros(n_max + 1, dtype=complex)
    for n in range(n_max + 1):
        bn[n] = sp.spherical_jn(n, ka)
    return bn


def calc_bn(ka: float, n_max: int, sphere_config: str = 'rigid') -> np.ndarray:
    """
    Calculate bn(ka) for specified sphere configuration.
    
    Parameters:
    -----------
    ka : float
        Wavenumber times radius
    n_max : int
        Maximum order
    sphere_config : str
        'rigid' or 'open'
    
    Returns:
    --------
    np.ndarray
        Array of bn values
    """
    if sphere_config == 'rigid':
        return calc_bn_rigid(n_max, ka)
    else:
        return calc_bn_open(n_max, ka)


def expand_bn(bn: np.ndarray, N: int) -> np.ndarray:
    """
    Expand bn array to match SH coefficient indices.
    
    Parameters:
    -----------
    bn : np.ndarray
        bn values for each order, shape (N+1,)
    N : int
        Maximum SH order
    
    Returns:
    --------
    np.ndarray
        Expanded bn, shape ((N+1)^2,)
    """
    C = (N + 1) ** 2
    bn_expanded = np.zeros(C, dtype=complex)
    idx = 0
    for n in range(N + 1):
        bn_expanded[idx:idx + 2*n + 1] = bn[n]
        idx += 2 * n + 1
    return bn_expanded


# ============== Signal Processing ==============

def add_noise(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add white Gaussian noise to signal at specified SNR.
    
    Parameters:
    -----------
    signal : np.ndarray
        Input signal
    snr_db : float
        Signal-to-noise ratio in dB
    
    Returns:
    --------
    np.ndarray
        Noisy signal
    """
    signal_power = np.mean(np.abs(signal) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power) * np.random.randn(*signal.shape)
    return signal + noise


def detect_signal_type(signal: np.ndarray, fs: int, threshold_ratio: float = 0.5) -> Tuple[str, Optional[float]]:
    """
    Determine if the signal is single frequency or broadband.
    
    Parameters:
    -----------
    signal : np.ndarray
        Input signal
    fs : int
        Sampling rate
    threshold_ratio : float
        Ratio threshold for peak detection
    
    Returns:
    --------
    tuple
        ("Single", frequency) or ("Multiple", None)
    """
    A = np.fft.fft(signal)
    A = A[:len(A) // 2]
    magnitude = np.abs(A)
    
    max_index = np.argmax(magnitude)
    threshold = threshold_ratio * magnitude[max_index]
    
    magnitude_copy = magnitude.copy()
    magnitude_copy[max_index] = 0
    second_peak = np.max(magnitude_copy)
    
    if second_peak < threshold:
        frequency = max_index * fs / (len(A) * 2)
        return "Single", frequency
    else:
        return "Multiple", None


# ============== Room Simulation ==============

def setRoom_experiment(room_dim: np.ndarray, mic_pos_car: np.ndarray, 
                       source_pos_car_list: List[np.ndarray], signal_list: List[np.ndarray],
                       typ: str, rt60_tgt: Optional[float] = None, 
                       output_dir: str = 'Data/Experiment',
                       fs: int = 8000) -> Tuple:
    """
    Set up room simulation for experiments.
    
    Parameters:
    -----------
    room_dim : np.ndarray
        Room dimensions [length, width, height] in meters
    mic_pos_car : np.ndarray
        Microphone positions in Cartesian coordinates, shape (num_mics, 3)
    source_pos_car_list : list
        List of source positions in Cartesian coordinates
    signal_list : list
        List of source signals
    typ : str
        'Anechoic' or 'Reverb'
    rt60_tgt : float
        Target RT60 for reverberant room
    output_dir : str
        Output directory for wav files
    fs : int
        Sampling frequency
    
    Returns:
    --------
    tuple
        (room, rt60_est)
    """
    mic_pos_car_T = mic_pos_car.T if mic_pos_car.shape[0] > mic_pos_car.shape[1] else mic_pos_car
    if mic_pos_car_T.shape[0] != 3:
        mic_pos_car_T = mic_pos_car_T.T
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if typ == "Anechoic":
        room = pra.AnechoicRoom(fs=fs)
        room.add_microphone_array(mic_pos_car_T)
        for source_pos_car, signal in zip(source_pos_car_list, signal_list):
            room.add_source(source_pos_car, signal=signal, delay=0)
        room.simulate()
        room.mic_array.to_wav(os.path.join(output_dir, 'Array_output0.wav'), 
                              norm=True, bitdepth=np.float32)
        return room, None
    
    elif typ == "Reverb":
        e_absorption, max_order = pra.inverse_sabine(rt60_tgt, room_dim)
        room = pra.ShoeBox(room_dim, fs=fs, materials=pra.Material(e_absorption), 
                          max_order=max_order)
        room.add_microphone_array(mic_pos_car_T)
        for source_pos_car, signal in zip(source_pos_car_list, signal_list):
            room.add_source(source_pos_car, signal=signal, delay=0)
        room.simulate()
        room.mic_array.to_wav(os.path.join(output_dir, 'Array_output0.wav'), 
                              norm=True, bitdepth=np.float32)
        rt60_est = np.mean(room.measure_rt60())
        return room, rt60_est


# ============== Metrics ==============

def calc_angular_error(est_positions: List[Tuple[float, float]], 
                       real_positions: List[Tuple[float, float]]) -> float:
    """
    Calculate mean angular error between estimated and real positions.
    
    Uses great circle distance for proper angular error calculation.
    
    Parameters:
    -----------
    est_positions : list of tuples
        Estimated positions (theta_deg, phi_deg)
    real_positions : list of tuples
        Real positions (theta_deg, phi_deg)
    
    Returns:
    --------
    float
        Mean angular error in degrees
    """
    errors = []
    for est_pos in est_positions:
        min_err = float('inf')
        for real_pos in real_positions:
            theta1, phi1 = np.radians(est_pos[0]), np.radians(est_pos[1])
            theta2, phi2 = np.radians(real_pos[0]), np.radians(real_pos[1])
            
            x1 = np.sin(theta1) * np.cos(phi1)
            y1 = np.sin(theta1) * np.sin(phi1)
            z1 = np.cos(theta1)
            x2 = np.sin(theta2) * np.cos(phi2)
            y2 = np.sin(theta2) * np.sin(phi2)
            z2 = np.cos(theta2)
            
            dot_product = np.clip(x1*x2 + y1*y2 + z1*z2, -1, 1)
            angular_dist = np.degrees(np.arccos(dot_product))
            
            min_err = min(min_err, angular_dist)
        errors.append(min_err)
    
    return np.mean(errors)


def compute_metrics(errors: List[float], threshold: float = 10.0) -> Tuple[float, float]:
    """
    Compute Probability of Detection (PD) and RMSE.
    
    PD: Percentage of estimates with error < threshold
    RMSE: Root mean squared error of non-anomalous estimates
    
    Parameters:
    -----------
    errors : list
        List of angular errors in degrees
    threshold : float
        Threshold for non-anomalous detection (default 10°)
    
    Returns:
    --------
    tuple
        (PD, RMSE) where PD is in [0, 1] and RMSE is in degrees
    """
    if len(errors) == 0:
        return 0.0, np.nan
    
    errors = np.array(errors)
    non_anomalous = errors[errors < threshold]
    
    pd = len(non_anomalous) / len(errors)
    
    if len(non_anomalous) > 0:
        rmse = np.sqrt(np.mean(non_anomalous ** 2))
    else:
        rmse = np.nan
    
    return pd, rmse


# ============== Peak Finding ==============

def find_peaks_2d(spectrum: np.ndarray, num_peaks: int, resolution: float,
                  min_separation_deg: float = 20.0) -> List[Tuple[float, float]]:
    """
    Find the top num_peaks peaks in a 2D spectrum with minimum separation.
    
    Parameters:
    -----------
    spectrum : np.ndarray
        2D pseudo-spectrum
    num_peaks : int
        Number of peaks to find
    resolution : float
        Angular resolution in degrees
    min_separation_deg : float
        Minimum angular separation between peaks in degrees
    
    Returns:
    --------
    peaks : list of tuples
        List of (theta_deg, phi_deg) for each peak
    """
    spectrum_copy = spectrum.copy()
    peaks = []
    
    min_separation = int(min_separation_deg / resolution)
    
    for _ in range(num_peaks):
        max_idx = np.unravel_index(np.argmax(spectrum_copy), spectrum_copy.shape)
        theta_deg = max_idx[0] * resolution
        phi_deg = max_idx[1] * resolution
        peaks.append((theta_deg, phi_deg))
        
        t_min = max(0, max_idx[0] - min_separation)
        t_max = min(spectrum_copy.shape[0], max_idx[0] + min_separation)
        p_min = max(0, max_idx[1] - min_separation)
        p_max = min(spectrum_copy.shape[1], max_idx[1] + min_separation)
        spectrum_copy[t_min:t_max, p_min:p_max] = -np.inf
        
        # Handle wrap-around for phi
        if p_min == 0:
            spectrum_copy[t_min:t_max, -min_separation:] = -np.inf
        if p_max == spectrum_copy.shape[1]:
            spectrum_copy[t_min:t_max, :min_separation] = -np.inf
    
    return peaks
