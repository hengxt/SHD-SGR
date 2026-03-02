# -*- coding: utf-8 -*-
"""
Classical DOA Estimation Methods in Spherical Harmonics Domain

This module implements classical SSL algorithms:
- PWD: Plane Wave Decomposition
- DAS: Delay and Sum
- SHMUSIC: Spherical Harmonics MUSIC
- SHMVDR: Spherical Harmonics MVDR
- SHMLE: Spherical Harmonics Maximum Likelihood Estimation
"""

import numpy as np
import scipy.special as sp
from typing import List, Tuple, Optional

from ..core import SphHarmonic, calc_bn_rigid, calc_bn_open, detect_signal_type
from ..plotting import plot_SSL_results


def ssl_SHmethod_broad(mic_signals: np.ndarray, fs: int, mic_pos_sph: np.ndarray,
                       Theta_l: float, Phi_l: float, method: str, 
                       sphere_config: str, plot_method: str, resolution: float = 1.0,
                       num_sources: int = 1) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    Classical SSL algorithms in the spherical domain for broadband signals.
    
    Parameters:
    -----------
    mic_signals : np.ndarray
        Received signals from microphone array, shape (num_samples, num_mics)
    fs : int
        Sampling frequency
    mic_pos_sph : np.ndarray
        Spherical coordinates of microphones [r, theta, phi]
    Theta_l : float or list
        Real source elevation(s) in radians
    Phi_l : float or list
        Real source azimuth(s) in radians
    method : str
        Algorithm: 'PWD', 'DAS', 'SHMUSIC', 'SHMVDR', 'SHMLE'
    sphere_config : str
        'rigid' or 'open'
    plot_method : str
        '2D' or '3D'
    resolution : float
        Angular resolution in degrees
    num_sources : int
        Number of sound sources
    
    Returns:
    --------
    out : np.ndarray
        Pseudo-spectrum
    source_positions : list of tuples
        Estimated (theta_deg, phi_deg) positions
    """
    # Convert to lists if needed
    if not isinstance(Theta_l, list):
        Theta_l = [Theta_l]
    if not isinstance(Phi_l, list):
        Phi_l = [Phi_l]
    
    c = 343
    radius = mic_pos_sph[0, 0]
    num_mics = mic_pos_sph.shape[0]
    K = 2048
    Mic_Theta = mic_pos_sph[:, 1]
    Mic_Phi = mic_pos_sph[:, 2]
    
    signal_single_channel = mic_signals[:, 0]
    signal_type, freq = detect_signal_type(signal_single_channel, fs, 0.9)
    
    theta = np.arange(0, np.pi, resolution / 180 * np.pi)
    phi = np.arange(0, 2 * np.pi, resolution / 180 * np.pi)
    
    N = 4  # SH order for broadband
    
    # Calculate frequency range
    freq_up = round(K * c * N / (fs * 2 * np.pi * radius))
    freq_low = round(freq_up / 2) + 1
    
    # Find valid frames
    FrameNumber = mic_signals.shape[0] // K
    flags = []
    for num in range(FrameNumber + 1):
        if np.sum(mic_signals[(num - 1) * K:num * K, 0] ** 2) > 10 * 1e-5:
            flags.append((num - 1) * K + 1)
    
    if len(flags) == 0:
        raise ValueError("No valid frames found")
    
    # Calculate bn for all frequencies
    if sphere_config == "rigid":
        bn = np.zeros(((N + 1) ** 2, freq_up), dtype=complex)
        for k in range(freq_up):
            ka = 2 * np.pi * k / K * fs / c * radius
            for n in range(N + 1):
                jn_ka = sp.spherical_jn(n, ka)
                jn_ka_der = sp.spherical_jn(n, ka, derivative=True)
                yn_ka = sp.spherical_yn(n, ka)
                yn_ka_der = sp.spherical_yn(n, ka, derivative=True)
                hn2_ka = jn_ka - 1j * yn_ka
                hn2_ka_der = jn_ka_der - 1j * yn_ka_der
                bn[n ** 2:(n + 1) ** 2, k] = 4 * np.pi * (1j) ** n * (jn_ka - jn_ka_der / hn2_ka_der * hn2_ka)
    else:
        bn = np.zeros(((N + 1) ** 2, freq_up), dtype=complex)
        for k in range(freq_up):
            ka = 2 * np.pi * k / K * fs / c * radius
            for n in range(N + 1):
                bn[n ** 2:(n + 1) ** 2, k] = 4 * np.pi * (1j) ** n * sp.spherical_jn(n, ka)
    
    # Calculate SH matrix
    Y_nm = np.zeros(((N + 1) ** 2, num_mics), dtype=complex)
    for n in range(N + 1):
        for m in range(num_mics):
            Y_nm[n ** 2:(n + 1) ** 2, m] = SphHarmonic(n, Mic_Theta[m], Mic_Phi[m])
    
    # FFT
    x_p = np.zeros((K, num_mics), dtype=complex)
    X = np.zeros((K, num_mics), dtype=complex)
    for m in range(num_mics):
        x_p[:, m] = mic_signals[flags[min(10, len(flags)-1)]:(flags[min(10, len(flags)-1)] + K), m]
        X[:, m] = np.fft.fft(x_p[:, m])
    
    # SH transform
    p_nm = np.zeros((freq_up, (N + 1) ** 2), dtype=complex)
    for k in range(int(freq_low - 1), int(freq_up)):
        p_nm[k, :] = 4 * np.pi / num_mics * X[k + 1, :].dot(Y_nm.T.conj())
    p_nm = p_nm.T
    
    # Apply selected method
    if method == "PWD":
        Out = np.zeros((len(theta), len(phi)), dtype=complex)
        D_nm = np.zeros(((N + 1) ** 2, 1), dtype=complex)
        for num1 in range(len(theta)):
            for num2 in range(len(phi)):
                temp = 0
                for n in range(N + 1):
                    D_nm[n ** 2:(n + 1) ** 2, 0] = SphHarmonic(n, theta[num1], phi[num2])
                for k in range(int(freq_low - 1), int(freq_up)):
                    a_nm = np.diag(1 / bn[:, k]) @ p_nm[:, k]
                    temp += np.linalg.norm(D_nm.T @ a_nm)
                Out[num1, num2] = temp
        out = 20 * np.log10(np.abs(Out))
        
    elif method == "DAS":
        Out = np.zeros((len(theta), len(phi)), dtype=complex)
        for num1 in range(len(theta)):
            for num2 in range(len(phi)):
                temp = 0
                D_nm = np.zeros(((N + 1) ** 2, 1), dtype=complex)
                for n in range(N + 1):
                    D_nm[n ** 2:(n + 1) ** 2, 0] = SphHarmonic(n, theta[num1], phi[num2]).conj()
                for k in range(int(freq_low - 1), int(freq_up)):
                    d_nm = np.diag(bn[:, k]) @ D_nm
                    temp += np.linalg.norm(d_nm.T.conj() @ p_nm[:, k])
                Out[num1, num2] = temp
        out = 20 * np.log10(np.abs(Out))
        
    elif method == "SHMVDR":
        lambda_reg = 1e-2
        P_mvdr = np.zeros((len(theta), len(phi)), dtype=complex)
        for num1 in range(len(theta)):
            for num2 in range(len(phi)):
                temp = 0
                y_nm = np.zeros(((N + 1) ** 2), dtype=complex)
                for n in range(N + 1):
                    y_nm[n ** 2:(n + 1) ** 2] = SphHarmonic(n, theta[num1], phi[num2]).conj()
                for k in range(int(freq_low - 1), int(freq_up)):
                    U_nm = np.diag(bn[:, k]) @ y_nm
                    U_nm = U_nm[:, np.newaxis]
                    sphCOV = np.outer(p_nm[:, k], p_nm[:, k].T.conj())
                    sphCOV += lambda_reg * np.eye(sphCOV.shape[0])
                    invA_b = np.linalg.solve(sphCOV, U_nm)
                    b_invA_b = np.dot(U_nm.T.conj(), invA_b)
                    w_mvdr = invA_b / b_invA_b
                    temp += np.linalg.norm(w_mvdr.T.conj() @ sphCOV @ w_mvdr)
                P_mvdr[num1, num2] = temp
        out = 10 * np.log10(np.abs(P_mvdr))
        
    elif method == "SHMUSIC":
        Out = np.zeros((len(theta), len(phi)), dtype=complex)
        for num1 in range(len(theta)):
            for num2 in range(len(phi)):
                temp = 0
                y_nm = np.zeros(((N + 1) ** 2), dtype=complex)
                for n in range(N + 1):
                    y_nm[n ** 2:(n + 1) ** 2] = SphHarmonic(n, theta[num1], phi[num2])
                for k in range(int(freq_low - 1), int(freq_up)):
                    a_nm = np.diag(1 / bn[:, k]) @ p_nm[:, k]
                    S = np.outer(a_nm, a_nm.T.conj())
                    D, V = np.linalg.eigh(S)
                    i = np.argsort(D)
                    E = V[:, i[:-num_sources]]
                    temp += np.linalg.norm(y_nm.T @ E @ E.T.conj() @ y_nm.conj())
                Out[num1, num2] = temp
        out = -10 * np.log10(np.abs(Out))
        
    elif method == "SHMLE":
        Out = np.zeros((len(theta), len(phi)), dtype=complex)
        for num1 in range(len(theta)):
            for num2 in range(len(phi)):
                temp = 0
                P_nm = np.zeros((N + 1) ** 2, dtype=complex)
                for n in range(N + 1):
                    P_nm[n ** 2:(n + 1) ** 2] = SphHarmonic(n, theta[num1], phi[num2])
                for k in range(int(freq_low - 1), int(freq_up)):
                    d_nm = np.diag(bn[:, k]) @ np.conj(P_nm)
                    d_nm = d_nm[:, np.newaxis]
                    temp += np.linalg.norm(p_nm[:, k] - d_nm @ np.linalg.pinv(d_nm) @ p_nm[:, k]) ** 2
                Out[num1, num2] = temp
        out = -10 * np.log10(np.abs(Out))
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Normalize and find peaks
    out = out - np.max(out)
    out = np.clip(out, -10, None)
    
    # Find peaks
    indices = []
    out_copy = np.copy(out)
    for _ in range(num_sources):
        max_index = np.argmax(out_copy)
        indices.append(np.unravel_index(max_index, out_copy.shape))
        out_copy[indices[-1]] = -np.inf
    
    source_positions = [(i * resolution, j * resolution) for i, j in indices]
    
    # Plot
    plot_SSL_results(out, Theta_l, Phi_l, plot_method, method, 
                    signal_type, sphere_config, source_est=source_positions)
    
    return out, source_positions
