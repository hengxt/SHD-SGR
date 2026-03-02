# -*- coding: utf-8 -*-
"""
RMUSIC: Relative Sound Pressure Based MUSIC Algorithm

Implementation based on the paper:
"Multiple Source Direction of Arrival Estimations Using Relative Sound Pressure Based MUSIC"

This module implements:
1. RMUSIC - Relative Sound Pressure based MUSIC in spatial domain
2. SHD-RMUSIC - Spherical Harmonics Domain RMUSIC with frequency smoothing
"""

import numpy as np
from typing import List, Tuple, Optional

from ..core import (
    SphHarmonic, calc_bn_rigid, calc_bn_open, sph2cart,
    compute_sh_matrix, find_peaks_2d
)
from ..plotting import plot_SSL_results


# ============== Relative Sound Pressure ==============

def calculate_relative_sound_pressure(P: np.ndarray, method: str = 'cpsd') -> np.ndarray:
    """
    Calculate relative sound pressure Q from measured pressure P.
    
    According to the paper (Eq. 5, 6, 12):
    Q(x_j, k) = P(x_j, k) / P(x_o, k)
    
    For rigid arrays, approximate P(x_o) as average of all microphones (Eq. 6).
    Using CPSD method for noise robustness (Eq. 12):
    Q = S_pj_po / S_po_po
    
    Parameters:
    -----------
    P : np.ndarray
        Sound pressure at each microphone, shape (num_mics,)
    method : str
        'direct' - direct division
        'cpsd' - cross power spectral density method (more robust)
    
    Returns:
    --------
    np.ndarray
        Relative sound pressure
    """
    P = P.reshape(-1)
    P_o = np.mean(P)
    
    if method == 'direct':
        Q = P / (P_o + 1e-10)
    else:
        S_pj_po = P * np.conj(P_o)
        S_po_po = np.abs(P_o) ** 2
        Q = S_pj_po / (S_po_po + 1e-10)
    
    return Q


# ============== RMUSIC Algorithm ==============

def RMUSIC(mic_signals: np.ndarray, fs: int, mic_pos_sph: np.ndarray, 
           num_sources: int, sphere_config: str = 'rigid', 
           resolution: float = 1.0, freq_range: Optional[Tuple[float, float]] = None,
           plot_result: bool = True, Theta_real: Optional[List[float]] = None, 
           Phi_real: Optional[List[float]] = None) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    RMUSIC: Relative Sound Pressure based MUSIC algorithm.
    
    Key steps:
    1. Calculate relative sound pressure Q = S_pj_po / S_po_po (Eq. 12)
    2. Compute covariance matrix S_Q for each frequency (Eq. 26)
    3. SVD to get noise subspace (Eq. 28)
    4. Calculate pseudo-spectrum for each frequency (Eq. 24)
    5. Average pseudo-spectrum over frequency band (Eq. 25)
    
    Parameters:
    -----------
    mic_signals : np.ndarray
        Multi-channel microphone recordings, shape (num_samples, num_mics)
    fs : int
        Sampling frequency
    mic_pos_sph : np.ndarray
        Spherical coordinates of microphones [r, theta, phi]
    num_sources : int
        Number of sound sources to localize
    sphere_config : str
        'rigid' or 'open' sphere configuration
    resolution : float
        Angular resolution in degrees for DOA search
    freq_range : tuple
        (freq_low, freq_high) in Hz
    plot_result : bool
        Whether to plot the pseudo-spectrum
    Theta_real, Phi_real : list
        Real source positions for plotting
    
    Returns:
    --------
    out : np.ndarray
        Pseudo-spectrum in dB
    source_positions : list of tuples
        Estimated (theta, phi) in degrees
    """
    c = 343
    radius = mic_pos_sph[0, 0]
    num_mics = mic_pos_sph.shape[0]
    Mic_Theta = mic_pos_sph[:, 1]
    Mic_Phi = mic_pos_sph[:, 2]
    
    # STFT parameters
    K = 1024
    hop = K // 2
    N = 4
    
    # Frequency range
    if freq_range is None:
        f_max = N * c / (2 * np.pi * radius)
        f_min = f_max / 2
        freq_low = int(f_min * K / fs)
        freq_up = int(f_max * K / fs)
    else:
        freq_low = int(freq_range[0] * K / fs)
        freq_up = int(freq_range[1] * K / fs)
    
    freq_low = max(1, freq_low)
    freq_up = min(K // 2 - 1, freq_up)
    num_freq = freq_up - freq_low + 1
    
    # Pre-compute microphone positions in Cartesian
    mic_pos_cart = np.array([sph2cart(radius, Mic_Theta[m], Mic_Phi[m]) 
                            for m in range(num_mics)])
    
    # Search grid
    theta_grid = np.arange(0, np.pi + resolution / 180 * np.pi, resolution / 180 * np.pi)
    phi_grid = np.arange(0, 2 * np.pi, resolution / 180 * np.pi)
    
    # Find valid frames
    num_samples = mic_signals.shape[0]
    num_frames = (num_samples - K) // hop + 1
    
    valid_frames = []
    for frame_idx in range(num_frames):
        frame_start = frame_idx * hop
        frame_energy = np.sum(mic_signals[frame_start:frame_start + K, :] ** 2)
        if frame_energy > 1e-6:
            valid_frames.append(frame_start)
    
    if len(valid_frames) == 0:
        raise ValueError("No valid frames found")
    
    num_avg_frames = min(20, len(valid_frames))
    
    # Initialize pseudo-spectrum accumulator
    P_music_total = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
    
    # Process each frequency bin
    for k in range(freq_low, freq_up + 1):
        freq_hz = k * fs / K
        k_wave = 2 * np.pi * freq_hz / c
        
        # Accumulate covariance matrix over frames
        S_Q_k = np.zeros((num_mics, num_mics), dtype=complex)
        
        for frame_idx in range(num_avg_frames):
            frame_start = valid_frames[frame_idx * len(valid_frames) // num_avg_frames]
            
            window = np.hanning(K)
            X_k = np.zeros(num_mics, dtype=complex)
            for m in range(num_mics):
                x_frame = mic_signals[frame_start:frame_start + K, m] * window
                X_k[m] = np.fft.fft(x_frame)[k]
            
            # Calculate relative sound pressure
            Q_k = calculate_relative_sound_pressure(X_k)
            Q_k = Q_k.reshape(-1, 1)
            S_Q_k += Q_k @ Q_k.conj().T
        
        S_Q_k /= num_avg_frames
        S_Q_k += 1e-10 * np.eye(num_mics)
        
        # SVD to get noise subspace
        U, sigma, Vh = np.linalg.svd(S_Q_k)
        U_n = U[:, num_sources:]
        
        # Calculate pseudo-spectrum
        for t_idx, theta_s in enumerate(theta_grid):
            sin_theta = np.sin(theta_s)
            cos_theta = np.cos(theta_s)
            
            for p_idx, phi_s in enumerate(phi_grid):
                k_dir = np.array([np.cos(phi_s) * sin_theta,
                                  np.sin(phi_s) * sin_theta,
                                  cos_theta])
                
                a = np.exp(1j * k_wave * mic_pos_cart @ k_dir)
                a = a / (np.linalg.norm(a) + 1e-10)
                
                denom = np.linalg.norm(U_n.conj().T @ a) ** 2
                P_music_total[t_idx, p_idx] += 1.0 / (denom + 1e-10)
    
    P_music_total /= num_freq
    
    out = 10 * np.log10(P_music_total + 1e-10)
    out = out - np.max(out)
    
    source_positions = find_peaks_2d(out, num_sources, resolution)
    
    if plot_result:
        if Theta_real is None:
            Theta_real = []
        if Phi_real is None:
            Phi_real = []
        plot_SSL_results(out, Theta_real, Phi_real, "2D", "RMUSIC", 
                        "Multiple", sphere_config, source_est=source_positions)
    
    return out, source_positions


# ============== SHD-RMUSIC Algorithm ==============

def SHD_RMUSIC(mic_signals: np.ndarray, fs: int, mic_pos_sph: np.ndarray, 
               num_sources: int, sphere_config: str = 'rigid',
               resolution: float = 1.0, freq_range: Optional[Tuple[float, float]] = None,
               plot_result: bool = True, Theta_real: Optional[List[float]] = None, 
               Phi_real: Optional[List[float]] = None) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    SHD-RMUSIC: Spherical Harmonics Domain RMUSIC with frequency smoothing.
    
    Key steps:
    1. Calculate relative sound pressure Q (Eq. 12)
    2. Transform to SH domain: beta_nm (Eq. 32)
    3. Frequency smoothing: average covariance over frequencies (Eq. 33, 41)
    4. SVD to get noise subspace
    5. Calculate pseudo-spectrum using SH steering vector (Eq. 36, 38)
    
    Parameters:
    -----------
    mic_signals : np.ndarray
        Multi-channel microphone recordings
    fs : int
        Sampling frequency
    mic_pos_sph : np.ndarray
        Spherical coordinates of microphones
    num_sources : int
        Number of sound sources
    sphere_config : str
        'rigid' or 'open'
    resolution : float
        Angular resolution in degrees
    freq_range : tuple
        (freq_low, freq_high) in Hz
    plot_result : bool
        Whether to plot
    Theta_real, Phi_real : list
        Real source positions
    
    Returns:
    --------
    out : np.ndarray
        Pseudo-spectrum in dB
    source_positions : list of tuples
        Estimated positions
    """
    c = 343
    radius = mic_pos_sph[0, 0]
    num_mics = mic_pos_sph.shape[0]
    Mic_Theta = mic_pos_sph[:, 1]
    Mic_Phi = mic_pos_sph[:, 2]
    
    K = 1024
    hop = K // 2
    N = 4
    num_sh = (N + 1) ** 2
    
    if freq_range is None:
        f_max = N * c / (2 * np.pi * radius)
        f_min = f_max / 2
        freq_low = int(f_min * K / fs)
        freq_up = int(f_max * K / fs)
    else:
        freq_low = int(freq_range[0] * K / fs)
        freq_up = int(freq_range[1] * K / fs)
    
    freq_low = max(1, freq_low)
    freq_up = min(K // 2 - 1, freq_up)
    num_freq = freq_up - freq_low + 1
    
    # Find valid frames
    num_samples = mic_signals.shape[0]
    num_frames = (num_samples - K) // hop + 1
    
    valid_frames = []
    for frame_idx in range(num_frames):
        frame_start = frame_idx * hop
        frame_energy = np.sum(mic_signals[frame_start:frame_start + K, :] ** 2)
        if frame_energy > 1e-6:
            valid_frames.append(frame_start)
    
    if len(valid_frames) == 0:
        raise ValueError("No valid frames found")
    
    num_avg_frames = min(20, len(valid_frames))
    
    # Calculate SH matrix
    Y_nm = compute_sh_matrix(N, Mic_Theta, Mic_Phi)
    
    # Frequency smoothing: accumulate covariance
    S_beta_total = np.zeros((num_sh, num_sh), dtype=complex)
    
    for frame_idx in range(num_avg_frames):
        frame_start = valid_frames[frame_idx * len(valid_frames) // num_avg_frames]
        
        window = np.hanning(K)
        X = np.zeros((K, num_mics), dtype=complex)
        for m in range(num_mics):
            x_frame = mic_signals[frame_start:frame_start + K, m] * window
            X[:, m] = np.fft.fft(x_frame)
        
        for k in range(freq_low, freq_up + 1):
            P_k = X[k, :]
            Q_k = calculate_relative_sound_pressure(P_k)
            
            beta_nm = 4 * np.pi / num_mics * Y_nm.conj() @ Q_k
            beta_nm = beta_nm.reshape(-1, 1)
            S_beta_total += beta_nm @ beta_nm.conj().T
    
    S_beta_total /= (num_freq * num_avg_frames)
    S_beta_total += 1e-8 * np.eye(num_sh)
    
    # SVD
    U, sigma, Vh = np.linalg.svd(S_beta_total)
    U_n = U[:, num_sources:]
    
    # Search grid
    theta_grid = np.arange(0, np.pi + resolution / 180 * np.pi, resolution / 180 * np.pi)
    phi_grid = np.arange(0, 2 * np.pi, resolution / 180 * np.pi)
    
    # Calculate pseudo-spectrum
    P_music = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
    
    for t_idx, theta_s in enumerate(theta_grid):
        for p_idx, phi_s in enumerate(phi_grid):
            y_nm = np.zeros(num_sh, dtype=complex)
            idx = 0
            for n in range(N + 1):
                sh = SphHarmonic(n, theta_s, phi_s)
                y_nm[idx:idx + 2*n + 1] = 4 * np.pi * (1j) ** n * sh.conj()
                idx += 2 * n + 1
            
            y_nm = y_nm / (np.linalg.norm(y_nm) + 1e-10)
            
            denom = np.linalg.norm(U_n.conj().T @ y_nm) ** 2
            P_music[t_idx, p_idx] = 1.0 / (denom + 1e-10)
    
    out = 10 * np.log10(P_music + 1e-10)
    out = out - np.max(out)
    
    source_positions = find_peaks_2d(out, num_sources, resolution)
    
    if plot_result:
        if Theta_real is None:
            Theta_real = []
        if Phi_real is None:
            Phi_real = []
        plot_SSL_results(out, Theta_real, Phi_real, "2D", "SHD-RMUSIC",
                        "Multiple", sphere_config, source_est=source_positions)
    
    return out, source_positions
