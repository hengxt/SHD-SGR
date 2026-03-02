# -*- coding: utf-8 -*-
"""
SHD-LRA: Spherical Harmonics Domain Low-Rank Approximation

Implementation based on the paper:
"Acoustic Source Localization in the Spherical Harmonics Domain 
 Exploiting Low-Rank Approximations"

Algorithm Steps:
1. Extract SH coefficients for each frequency bin
2. Normalize coefficients to match ideal MDP norm (Eq. 14-16)
3. Arrange normalized coefficients into matrix A_tau (Eq. 7)
4. SVD to get rank-1 approximation (Eq. 17-19)
5. Extract MDP estimate from first left singular vector (Eq. 20)
6. Pattern matching with MDP dictionary (Eq. 21)
"""

import numpy as np
from typing import List, Tuple, Optional

from ..core import (
    SphHarmonic, calc_bn_rigid, calc_bn_open, expand_bn,
    compute_sh_matrix, find_peaks_2d
)
from ..plotting import plot_SSL_results


# ============== Modal Directional Pattern (MDP) ==============

def compute_MDP(theta: float, phi: float, N: int) -> np.ndarray:
    """
    Compute the Modal Directional Pattern (MDP) for a given direction (Eq. 11).
    
    alpha_N(x_hat) = [alpha_tilde_00, alpha_tilde_1-1, ..., alpha_tilde_NN]^T
    where alpha_tilde_nm = 4*pi * i^n * Y_nm^*(x_hat)
    
    Parameters:
    -----------
    theta : float
        Elevation angle
    phi : float
        Azimuth angle
    N : int
        Maximum SH order
    
    Returns:
    --------
    np.ndarray
        MDP vector of size (N+1)^2
    """
    C = (N + 1) ** 2
    alpha_N = np.zeros(C, dtype=complex)
    
    idx = 0
    for n in range(N + 1):
        sh = SphHarmonic(n, theta, phi)
        alpha_N[idx:idx + 2*n + 1] = 4 * np.pi * (1j) ** n * sh.conj()
        idx += 2 * n + 1
    
    return alpha_N


def compute_MDP_norm(N: int) -> float:
    """
    Compute the norm of MDP which is DOA-independent (Eq. 12).
    
    ||alpha_N|| = sqrt(4*pi) * (N + 1)
    
    Parameters:
    -----------
    N : int
        Maximum SH order
    
    Returns:
    --------
    float
        MDP norm
    """
    return np.sqrt(4 * np.pi) * (N + 1)


def create_MDP_dictionary(N: int, theta_grid: np.ndarray, 
                          phi_grid: np.ndarray) -> dict:
    """
    Create a dictionary of pre-computed MDPs for all candidate directions.
    
    Parameters:
    -----------
    N : int
        Maximum SH order
    theta_grid : np.ndarray
        Elevation angles in radians
    phi_grid : np.ndarray
        Azimuth angles in radians
    
    Returns:
    --------
    dict
        Dictionary with keys (theta_idx, phi_idx) and values as MDP vectors
    """
    mdp_dict = {}
    for t_idx, theta in enumerate(theta_grid):
        for p_idx, phi in enumerate(phi_grid):
            mdp_dict[(t_idx, p_idx)] = compute_MDP(theta, phi, N)
    return mdp_dict


def normalize_sh_coefficients(a_N: np.ndarray, N: int) -> np.ndarray:
    """
    Normalize SH coefficients to match ideal MDP norm (Eq. 14-16).
    
    Under W-disjoint orthogonality assumption, each frequency bin is dominated
    by a single source. We normalize to match the ideal MDP norm.
    
    Parameters:
    -----------
    a_N : np.ndarray
        SH coefficients for one frequency, shape (C,)
    N : int
        Maximum SH order
    
    Returns:
    --------
    np.ndarray
        Normalized SH coefficients
    """
    mdp_norm = np.sqrt(4 * np.pi) * (N + 1)
    a_norm = np.linalg.norm(a_N)
    
    if a_norm > 1e-10:
        return a_N / a_norm * mdp_norm
    else:
        return a_N


# ============== Main Algorithm ==============

def SHD_LRA(mic_signals: np.ndarray, fs: int, mic_pos_sph: np.ndarray, 
            num_sources: int = 1, sphere_config: str = 'rigid',
            resolution: float = 1.0, freq_range: Optional[Tuple[float, float]] = None,
            N_order: int = 3, plot_result: bool = True,
            Theta_real: Optional[List[float]] = None, 
            Phi_real: Optional[List[float]] = None) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    SHD-LRA: Spherical Harmonics Domain Low-Rank Approximation for DOA estimation.
    
    Parameters:
    -----------
    mic_signals : np.ndarray
        Multi-channel microphone recordings, shape (num_samples, num_mics)
    fs : int
        Sampling frequency
    mic_pos_sph : np.ndarray
        Spherical coordinates of microphones [r, theta, phi], shape (num_mics, 3)
    num_sources : int
        Number of sound sources to localize
    sphere_config : str
        'rigid' or 'open' sphere configuration
    resolution : float
        Angular resolution in degrees for DOA search
    freq_range : tuple
        (freq_low, freq_high) in Hz. If None, uses 1-2.5 kHz
    N_order : int
        Maximum SH order (default 3 for 1-2.5 kHz range)
    plot_result : bool
        Whether to plot the pseudo-spectrum
    Theta_real, Phi_real : list
        Real source positions for plotting (optional)
    
    Returns:
    --------
    out : np.ndarray
        Pseudo-spectrum (negative squared error)
    source_positions : list of tuples
        Estimated (theta_deg, phi_deg) for each source
    """
    c = 343  # Speed of sound
    radius = mic_pos_sph[0, 0]
    num_mics = mic_pos_sph.shape[0]
    Mic_Theta = mic_pos_sph[:, 1]
    Mic_Phi = mic_pos_sph[:, 2]
    
    N = N_order
    C = (N + 1) ** 2
    
    # STFT parameters
    K = 512
    hop = K // 2
    
    # Frequency range
    if freq_range is None:
        freq_low_hz = 1000
        freq_high_hz = 2500
    else:
        freq_low_hz, freq_high_hz = freq_range
    
    freq_low = max(1, int(freq_low_hz * K / fs))
    freq_up = min(K // 2 - 1, int(freq_high_hz * K / fs))
    num_freq = freq_up - freq_low + 1
    
    # Pre-compute SH basis functions
    Y_nm = compute_sh_matrix(N, Mic_Theta, Mic_Phi)
    
    # Search grid
    theta_grid = np.arange(0, np.pi + resolution / 180 * np.pi, resolution / 180 * np.pi)
    phi_grid = np.arange(0, 2 * np.pi, resolution / 180 * np.pi)
    
    # Pre-compute MDP dictionary
    mdp_dict = create_MDP_dictionary(N, theta_grid, phi_grid)
    mdp_norm = compute_MDP_norm(N)
    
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
        raise ValueError("No valid frames found in the signal")
    
    num_process_frames = min(20, len(valid_frames))
    
    # Accumulate pseudo-spectrum
    P_total = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
    
    for frame_start in valid_frames[:num_process_frames]:
        # Apply window and FFT
        window = np.hanning(K)
        X = np.zeros((K, num_mics), dtype=complex)
        for m in range(num_mics):
            x_frame = mic_signals[frame_start:frame_start + K, m] * window
            X[:, m] = np.fft.fft(x_frame)
        
        # Build matrix A_tau
        A_tau = np.zeros((C, num_freq), dtype=complex)
        
        for k_idx, k in enumerate(range(freq_low, freq_up + 1)):
            freq_hz = k * fs / K
            ka = 2 * np.pi * freq_hz / c * radius
            
            # Calculate bn
            if sphere_config == 'rigid':
                bn_k = calc_bn_rigid(N, ka)
            else:
                bn_k = calc_bn_open(N, ka)
            
            bn_expanded = expand_bn(bn_k, N)
            
            # Get pressure and compute SH coefficients
            P_k = X[k, :]
            p_nm = 4 * np.pi / num_mics * Y_nm.conj() @ P_k
            
            # Divide by bn
            alpha_nm = np.zeros(C, dtype=complex)
            for i in range(C):
                if np.abs(bn_expanded[i]) > 1e-10:
                    alpha_nm[i] = p_nm[i] / bn_expanded[i]
            
            # Normalize
            alpha_bar = normalize_sh_coefficients(alpha_nm, N)
            A_tau[:, k_idx] = alpha_bar
        
        # SVD for low-rank approximation
        U, sigma, Vh = np.linalg.svd(A_tau, full_matrices=False)
        u1 = U[:, 0]
        
        # DOA mapping via pattern matching
        for t_idx in range(len(theta_grid)):
            for p_idx in range(len(phi_grid)):
                mdp_candidate = mdp_dict[(t_idx, p_idx)]
                
                # Try both signs due to SVD sign ambiguity
                alpha_hat_pos = mdp_norm * u1
                alpha_hat_neg = mdp_norm * (-u1)
                
                error_pos = np.linalg.norm(alpha_hat_pos - mdp_candidate) ** 2
                error_neg = np.linalg.norm(alpha_hat_neg - mdp_candidate) ** 2
                error = min(error_pos, error_neg)
                
                P_total[t_idx, p_idx] += -error
    
    # Average over frames
    P_total /= num_process_frames
    out = P_total - np.max(P_total)
    
    # Find peaks
    source_positions = find_peaks_2d(out, num_sources, resolution)
    
    # Plot results
    if plot_result:
        if Theta_real is None:
            Theta_real = []
        if Phi_real is None:
            Phi_real = []
        plot_SSL_results(out, Theta_real, Phi_real, "2D", "SHD-LRA",
                        "Multiple", sphere_config, source_est=source_positions)
    
    return out, source_positions
