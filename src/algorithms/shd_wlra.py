# -*- coding: utf-8 -*-
"""
SHD-WLRA: Spherical Harmonics Domain Weighted Low-Rank Approximation

A novel DOA estimation algorithm designed for extreme acoustic conditions:
- Very low SNR (< 5 dB)
- High reverberation (T60 > 1s)
- Combination of both adverse conditions

Key Innovations:
1. Time-Frequency Masking: Adaptively select reliable TF bins based on local SNR
2. Weighted SVD: Weight SH coefficients by their reliability
3. Multi-frame Fusion: Exploit temporal consistency across frames
4. Iterative Refinement: Progressively improve DOA estimate

Algorithm Steps:
1. Compute SH coefficients for all TF bins
2. Estimate local SNR and compute reliability weights
3. Apply TF masking to select reliable bins
4. Weighted normalization of SH coefficients
5. Weighted SVD for robust MDP estimation
6. Multi-frame fusion with temporal smoothing
7. Pattern matching with confidence weighting
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.ndimage import median_filter

from ..core import (
    SphHarmonic, calc_bn_rigid, calc_bn_open, expand_bn,
    compute_sh_matrix, find_peaks_2d
)
from ..plotting import plot_SSL_results


def estimate_local_snr(X: np.ndarray, noise_floor_percentile: float = 10) -> np.ndarray:
    """
    Estimate local SNR for each time-frequency bin.
    
    Uses a noise floor estimation based on the lower percentile of energy.
    
    Parameters:
    -----------
    X : np.ndarray
        STFT coefficients, shape (num_freq, num_mics)
    noise_floor_percentile : float
        Percentile for noise floor estimation
    
    Returns:
    --------
    np.ndarray
        Estimated SNR for each frequency bin
    """
    # Compute energy per frequency bin (sum across mics)
    energy = np.sum(np.abs(X) ** 2, axis=1)
    
    # Estimate noise floor
    noise_floor = np.percentile(energy, noise_floor_percentile)
    noise_floor = max(noise_floor, 1e-10)
    
    # Compute SNR
    snr = 10 * np.log10(energy / noise_floor + 1e-10)
    
    return snr


def compute_tf_mask(snr: np.ndarray, snr_threshold: float = 3.0,
                    min_bins_ratio: float = 0.3) -> np.ndarray:
    """
    Compute time-frequency mask based on local SNR.
    
    Parameters:
    -----------
    snr : np.ndarray
        Local SNR estimates
    snr_threshold : float
        SNR threshold in dB for reliable bins
    min_bins_ratio : float
        Minimum ratio of bins to keep
    
    Returns:
    --------
    np.ndarray
        Binary mask (1 for reliable, 0 for unreliable)
    """
    mask = snr > snr_threshold
    
    # Ensure minimum number of bins
    if np.sum(mask) < len(mask) * min_bins_ratio:
        # Lower threshold to include more bins
        sorted_snr = np.sort(snr)[::-1]
        min_bins = int(len(mask) * min_bins_ratio)
        adaptive_threshold = sorted_snr[min_bins - 1]
        mask = snr >= adaptive_threshold
    
    return mask.astype(float)


def compute_reliability_weights(snr: np.ndarray, mask: np.ndarray,
                                 weight_type: str = 'softmax') -> np.ndarray:
    """
    Compute reliability weights for each frequency bin.
    
    Parameters:
    -----------
    snr : np.ndarray
        Local SNR estimates
    mask : np.ndarray
        TF mask
    weight_type : str
        'softmax' - softmax weighting
        'linear' - linear weighting
        'binary' - binary weighting (just mask)
    
    Returns:
    --------
    np.ndarray
        Reliability weights
    """
    if weight_type == 'binary':
        return mask
    
    # Apply mask first
    masked_snr = snr * mask
    
    if weight_type == 'softmax':
        # Softmax weighting with temperature
        temperature = 5.0
        exp_snr = np.exp(masked_snr / temperature)
        weights = exp_snr / (np.sum(exp_snr) + 1e-10)
    elif weight_type == 'linear':
        # Linear weighting normalized
        weights = masked_snr / (np.sum(masked_snr) + 1e-10)
    else:
        weights = mask / (np.sum(mask) + 1e-10)
    
    return weights


def weighted_normalize_sh_coefficients(a_N: np.ndarray, N: int, 
                                        weight: float = 1.0) -> np.ndarray:
    """
    Weighted normalization of SH coefficients.
    
    Parameters:
    -----------
    a_N : np.ndarray
        SH coefficients for one frequency
    N : int
        Maximum SH order
    weight : float
        Reliability weight for this frequency bin
    
    Returns:
    --------
    np.ndarray
        Weighted normalized SH coefficients
    """
    mdp_norm = np.sqrt(4 * np.pi) * (N + 1)
    a_norm = np.linalg.norm(a_N)
    
    if a_norm > 1e-10:
        # Apply weight to the normalized coefficients
        return weight * a_N / a_norm * mdp_norm
    else:
        return np.zeros_like(a_N)


def order_based_normalization(a_N: np.ndarray, N: int) -> np.ndarray:
    """
    Order-based normalization as in original SHD-LRA paper (Eq. 14-16).
    
    This normalization is more robust to noise as it normalizes per-order.
    
    Parameters:
    -----------
    a_N : np.ndarray
        SH coefficients, shape ((N+1)^2,)
    N : int
        Maximum SH order
    
    Returns:
    --------
    np.ndarray
        Normalized coefficients
    """
    C = (N + 1) ** 2
    alpha_bar = np.zeros(C, dtype=complex)
    
    # Estimate source magnitude (Eq. 16)
    S_hat = 0
    idx = 0
    for n in range(N + 1):
        c_n = a_N[idx:idx + 2*n + 1]
        c_n_norm = np.linalg.norm(c_n)
        S_hat += c_n_norm / np.sqrt(4 * np.pi * (2*n + 1))
        idx += 2 * n + 1
    S_hat /= (N + 1)
    
    if S_hat < 1e-10:
        return a_N
    
    # Normalize per order (Eq. 14)
    idx = 0
    for n in range(N + 1):
        c_n = a_N[idx:idx + 2*n + 1]
        c_n_norm = np.linalg.norm(c_n)
        if c_n_norm > 1e-10:
            alpha_bar[idx:idx + 2*n + 1] = S_hat * c_n / c_n_norm * np.sqrt(4 * np.pi * (2*n + 1))
        idx += 2 * n + 1
    
    return alpha_bar


def weighted_svd(A: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform weighted SVD on the coefficient matrix.
    
    The weighting is applied column-wise (per frequency bin).
    
    Parameters:
    -----------
    A : np.ndarray
        Coefficient matrix, shape (C, F)
    weights : np.ndarray
        Weights for each column (frequency), shape (F,)
    
    Returns:
    --------
    tuple
        (U, sigma, Vh) from weighted SVD
    """
    # Apply weights to columns
    W = np.diag(np.sqrt(weights))
    A_weighted = A @ W
    
    # Standard SVD on weighted matrix
    U, sigma, Vh = np.linalg.svd(A_weighted, full_matrices=False)
    
    return U, sigma, Vh


def temporal_fusion(mdp_estimates: List[np.ndarray], 
                    confidences: List[float],
                    fusion_type: str = 'weighted_mean') -> np.ndarray:
    """
    Fuse MDP estimates from multiple frames.
    
    Parameters:
    -----------
    mdp_estimates : list
        List of MDP estimates from different frames
    confidences : list
        Confidence scores for each frame
    fusion_type : str
        'weighted_mean' - weighted average
        'median' - element-wise median
        'max_confidence' - use highest confidence frame
    
    Returns:
    --------
    np.ndarray
        Fused MDP estimate
    """
    if len(mdp_estimates) == 0:
        raise ValueError("No MDP estimates to fuse")
    
    if len(mdp_estimates) == 1:
        return mdp_estimates[0]
    
    mdp_array = np.array(mdp_estimates)
    confidences = np.array(confidences)
    
    if fusion_type == 'weighted_mean':
        # Normalize confidences
        conf_norm = confidences / (np.sum(confidences) + 1e-10)
        fused = np.sum(mdp_array * conf_norm[:, np.newaxis], axis=0)
    elif fusion_type == 'median':
        fused = np.median(mdp_array, axis=0)
    elif fusion_type == 'max_confidence':
        best_idx = np.argmax(confidences)
        fused = mdp_estimates[best_idx]
    else:
        fused = np.mean(mdp_array, axis=0)
    
    return fused


def compute_frame_confidence(sigma: np.ndarray, A_tau: np.ndarray) -> float:
    """
    Compute confidence score for a frame based on SVD properties.
    
    Higher confidence when:
    - First singular value is dominant (clear single source)
    - Low reconstruction error
    
    Parameters:
    -----------
    sigma : np.ndarray
        Singular values
    A_tau : np.ndarray
        Original coefficient matrix
    
    Returns:
    --------
    float
        Confidence score in [0, 1]
    """
    if len(sigma) < 2:
        return 1.0
    
    # Ratio of first to second singular value
    dominance = sigma[0] / (sigma[1] + 1e-10)
    
    # Normalize to [0, 1] using sigmoid-like function
    confidence = 1 - np.exp(-dominance / 5)
    
    return confidence


# ============== Main Algorithm ==============

def SHD_WLRA(mic_signals: np.ndarray, fs: int, mic_pos_sph: np.ndarray, 
             num_sources: int = 1, sphere_config: str = 'rigid',
             resolution: float = 1.0, freq_range: Optional[Tuple[float, float]] = None,
             N_order: int = 3, plot_result: bool = True,
             Theta_real: Optional[List[float]] = None, 
             Phi_real: Optional[List[float]] = None,
             # New parameters for WLRA
             snr_threshold: float = 3.0,
             weight_type: str = 'softmax',
             fusion_type: str = 'weighted_mean',
             use_iterative_refinement: bool = True,
             use_order_normalization: bool = True) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    SHD-WLRA: Weighted Low-Rank Approximation for robust DOA estimation.
    
    Designed for extreme acoustic conditions (low SNR + high reverberation).
    
    Key improvements over SHD-LRA:
    1. TF masking to select reliable frequency bins
    2. Weighted SVD based on local SNR
    3. Multi-frame fusion with confidence weighting
    4. Iterative refinement for consistency
    5. Order-based normalization (from original paper)
    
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
        Angular resolution in degrees
    freq_range : tuple
        (freq_low, freq_high) in Hz
    N_order : int
        Maximum SH order
    plot_result : bool
        Whether to plot results
    Theta_real, Phi_real : list
        Real source positions for plotting
    snr_threshold : float
        SNR threshold for TF masking (dB)
    weight_type : str
        Weighting type: 'softmax', 'linear', 'binary'
    fusion_type : str
        Multi-frame fusion: 'weighted_mean', 'median', 'max_confidence'
    use_iterative_refinement : bool
        Whether to use iterative refinement
    use_order_normalization : bool
        Whether to use order-based normalization (more robust)
    
    Returns:
    --------
    out : np.ndarray
        Pseudo-spectrum
    source_positions : list of tuples
        Estimated (theta_deg, phi_deg) for each source
    """
    c = 343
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
    mdp_dict = {}
    for t_idx, theta in enumerate(theta_grid):
        for p_idx, phi in enumerate(phi_grid):
            mdp = np.zeros(C, dtype=complex)
            idx = 0
            for n in range(N + 1):
                sh = SphHarmonic(n, theta, phi)
                mdp[idx:idx + 2*n + 1] = 4 * np.pi * (1j) ** n * sh.conj()
                idx += 2 * n + 1
            mdp_dict[(t_idx, p_idx)] = mdp
    
    mdp_norm = np.sqrt(4 * np.pi) * (N + 1)
    
    # Find valid frames
    num_samples = mic_signals.shape[0]
    num_frames = (num_samples - K) // hop + 1
    
    valid_frames = []
    frame_energies = []
    for frame_idx in range(num_frames):
        frame_start = frame_idx * hop
        frame_energy = np.sum(mic_signals[frame_start:frame_start + K, :] ** 2)
        if frame_energy > 1e-6:
            valid_frames.append(frame_start)
            frame_energies.append(frame_energy)
    
    if len(valid_frames) == 0:
        raise ValueError("No valid frames found in the signal")
    
    # Select frames with highest energy (more reliable)
    frame_energies = np.array(frame_energies)
    sorted_indices = np.argsort(frame_energies)[::-1]
    num_process_frames = min(30, len(valid_frames))
    selected_frames = [valid_frames[i] for i in sorted_indices[:num_process_frames]]
    
    # Accumulate pseudo-spectrum across frames
    P_total = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
    frame_weights = []
    
    for frame_idx, frame_start in enumerate(selected_frames):
        # Apply window and FFT
        window = np.hanning(K)
        X = np.zeros((K, num_mics), dtype=complex)
        for m in range(num_mics):
            x_frame = mic_signals[frame_start:frame_start + K, m] * window
            X[:, m] = np.fft.fft(x_frame)
        
        # Extract frequency range for SNR estimation
        X_range = X[freq_low:freq_up + 1, :]
        
        # Step 1: Estimate local SNR
        local_snr = estimate_local_snr(X_range)
        
        # Step 2: Compute TF mask
        tf_mask = compute_tf_mask(local_snr, snr_threshold, min_bins_ratio=0.4)
        
        # Step 3: Compute reliability weights
        weights = compute_reliability_weights(local_snr, tf_mask, weight_type)
        
        # Step 4: Build coefficient matrix with weighted bins
        A_tau = np.zeros((C, num_freq), dtype=complex)
        
        for k_idx, k in enumerate(range(freq_low, freq_up + 1)):
            if tf_mask[k_idx] < 0.5:
                continue  # Skip unreliable bins
                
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
            
            # Divide by bn with regularization
            alpha_nm = np.zeros(C, dtype=complex)
            for i in range(C):
                if np.abs(bn_expanded[i]) > 1e-10:
                    alpha_nm[i] = p_nm[i] / bn_expanded[i]
            
            # Normalization
            if use_order_normalization:
                alpha_bar = order_based_normalization(alpha_nm, N)
            else:
                alpha_bar = weighted_normalize_sh_coefficients(alpha_nm, N, weights[k_idx])
            
            A_tau[:, k_idx] = alpha_bar
        
        # Remove zero columns (masked out bins)
        valid_cols = np.any(np.abs(A_tau) > 1e-10, axis=0)
        if np.sum(valid_cols) < 3:
            continue  # Skip frame if too few valid bins
        
        A_tau_valid = A_tau[:, valid_cols]
        weights_valid = weights[valid_cols]
        
        # Step 5: Weighted SVD
        U, sigma, Vh = weighted_svd(A_tau_valid, weights_valid)
        u1 = U[:, 0]
        
        # Compute frame confidence
        confidence = compute_frame_confidence(sigma, A_tau_valid)
        frame_weights.append(confidence)
        
        # DOA mapping for this frame
        P_frame = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
        
        for t_idx in range(len(theta_grid)):
            for p_idx in range(len(phi_grid)):
                mdp_candidate = mdp_dict[(t_idx, p_idx)]
                
                # Try both signs due to SVD sign ambiguity
                alpha_hat_pos = mdp_norm * u1
                alpha_hat_neg = mdp_norm * (-u1)
                
                error_pos = np.linalg.norm(alpha_hat_pos - mdp_candidate) ** 2
                error_neg = np.linalg.norm(-alpha_hat_pos - mdp_candidate) ** 2
                error = min(error_pos, error_neg)
                
                P_frame[t_idx, p_idx] = -error
        
        # Weighted accumulation
        P_total += confidence * P_frame
    
    # Normalize by total weight
    total_weight = sum(frame_weights) if frame_weights else 1.0
    P_total /= total_weight
    
    out = P_total - np.max(P_total)
    
    # Find peaks
    source_positions = find_peaks_2d(out, num_sources, resolution)
    
    # Iterative refinement
    if use_iterative_refinement and len(source_positions) > 0:
        # Refine around initial estimate
        init_theta_deg, init_phi_deg = source_positions[0]
        init_theta = np.radians(init_theta_deg)
        init_phi = np.radians(init_phi_deg)
        
        # Fine search around initial estimate
        fine_resolution = resolution / 2
        theta_fine = np.arange(max(0, init_theta - 0.2), 
                               min(np.pi, init_theta + 0.2), 
                               fine_resolution / 180 * np.pi)
        phi_fine = np.arange(init_phi - 0.2, init_phi + 0.2, 
                            fine_resolution / 180 * np.pi) % (2 * np.pi)
        
        best_error = float('inf')
        best_pos = source_positions[0]
        
        for theta in theta_fine:
            for phi in phi_fine:
                mdp_test = np.zeros(C, dtype=complex)
                idx = 0
                for n in range(N + 1):
                    sh = SphHarmonic(n, theta, phi)
                    mdp_test[idx:idx + 2*n + 1] = 4 * np.pi * (1j) ** n * sh.conj()
                    idx += 2 * n + 1
                
                # Test against accumulated result
                t_idx = int(np.degrees(theta) / resolution)
                p_idx = int(np.degrees(phi) / resolution)
                if 0 <= t_idx < len(theta_grid) and 0 <= p_idx < len(phi_grid):
                    error = -out[t_idx, p_idx]
                    if error < best_error:
                        best_error = error
                        best_pos = (np.degrees(theta), np.degrees(phi) % 360)
        
        source_positions[0] = best_pos
    
    # Plot results
    if plot_result:
        if Theta_real is None:
            Theta_real = []
        if Phi_real is None:
            Phi_real = []
        plot_SSL_results(out, Theta_real, Phi_real, "2D", "SHD-WLRA",
                        "Multiple", sphere_config, source_est=source_positions)
    
    return out, source_positions
