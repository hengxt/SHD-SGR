# -*- coding: utf-8 -*-
"""
SHD-SGR: Spherical Harmonics Domain with Sub-Grid Refinement

核心创新：
1. 两阶段定位策略 (Two-Stage Localization):
   - 第一阶段：粗网格搜索获得初始估计
   - 第二阶段：局部细网格搜索实现亚网格精度

2. 多帧融合 (Multi-frame Fusion):
   - 使用奇异值加权的多帧MDP融合
   - 提高噪声鲁棒性

3. 计算效率优化:
   - 相比全局细网格搜索，计算量降低约100倍
   - 精度接近全局细网格搜索

理论基础：
- 基于SHD-LRA框架的低秩近似
- MDP匹配代价函数在真实DOA附近通常平滑单峰
- 局部精修可有效提升精度
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.optimize import minimize

from ..core import (
    SphHarmonic, calc_bn_rigid, calc_bn_open, expand_bn,
    compute_sh_matrix, find_peaks_2d
)
from ..plotting import plot_SSL_results


def compute_MDP(theta: float, phi: float, N: int) -> np.ndarray:
    """计算给定方向的Modal Directional Pattern (MDP)"""
    C = (N + 1) ** 2
    alpha_N = np.zeros(C, dtype=complex)
    
    idx = 0
    for n in range(N + 1):
        sh = SphHarmonic(n, theta, phi)
        alpha_N[idx:idx + 2*n + 1] = 4 * np.pi * (1j) ** n * sh.conj()
        idx += 2 * n + 1
    
    return alpha_N


def compute_MDP_norm(N: int) -> float:
    """计算MDP的范数（与DOA无关）"""
    return np.sqrt(4 * np.pi) * (N + 1)


def normalize_sh_coefficients(a_N: np.ndarray, N: int) -> np.ndarray:
    """归一化SH系数以匹配理想MDP范数"""
    mdp_norm = np.sqrt(4 * np.pi) * (N + 1)
    a_norm = np.linalg.norm(a_N)
    
    if a_norm > 1e-10:
        return a_N / a_norm * mdp_norm
    else:
        return a_N


def frequency_smoothed_svd(A_tau: np.ndarray, smooth_window: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    频率平滑SVD
    
    创新点：在频率维度上进行平滑，利用相邻频率的相关性
    
    Parameters:
    -----------
    A_tau : np.ndarray
        SH系数矩阵，shape (C, num_freq)
    smooth_window : int
        平滑窗口大小
    
    Returns:
    --------
    u_smoothed : np.ndarray
        平滑后的主奇异向量
    sigma_avg : float
        平均奇异值
    """
    C, num_freq = A_tau.shape
    
    if num_freq < smooth_window:
        # 频率bin太少，直接SVD
        U, sigma, Vh = np.linalg.svd(A_tau, full_matrices=False)
        return U[:, 0], sigma[0]
    
    # 滑动窗口SVD
    u_vectors = []
    sigmas = []
    
    for start in range(0, num_freq - smooth_window + 1, max(1, smooth_window // 2)):
        end = start + smooth_window
        A_window = A_tau[:, start:end]
        
        U, sigma, Vh = np.linalg.svd(A_window, full_matrices=False)
        u_vectors.append(U[:, 0])
        sigmas.append(sigma[0])
    
    # 加权平均（按奇异值加权）
    sigmas = np.array(sigmas)
    weights = sigmas ** 2
    weights = weights / weights.sum()
    
    u_smoothed = np.zeros(C, dtype=complex)
    for i, u in enumerate(u_vectors):
        # 处理符号歧义：与第一个向量对齐
        if i > 0:
            if np.real(np.vdot(u, u_vectors[0])) < 0:
                u = -u
        u_smoothed += weights[i] * u
    
    # 归一化
    u_smoothed = u_smoothed / (np.linalg.norm(u_smoothed) + 1e-10)
    
    return u_smoothed, np.mean(sigmas)


def sparse_doa_estimation(mdp_est: np.ndarray, mdp_dict: dict, 
                          theta_grid: np.ndarray, phi_grid: np.ndarray,
                          mdp_norm: float, lambda_sparse: float = 0.1) -> np.ndarray:
    """
    稀疏DOA估计
    
    使用软阈值实现L1正则化效果，产生更尖锐的峰值
    
    Parameters:
    -----------
    mdp_est : np.ndarray
        估计的MDP
    mdp_dict : dict
        MDP字典
    theta_grid, phi_grid : np.ndarray
        搜索网格
    mdp_norm : float
        MDP范数
    lambda_sparse : float
        稀疏参数
    
    Returns:
    --------
    P : np.ndarray
        伪谱
    """
    P = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
    
    for t_idx in range(len(theta_grid)):
        for p_idx in range(len(phi_grid)):
            mdp_candidate = mdp_dict[(t_idx, p_idx)]
            
            # 计算相关性（处理符号歧义）
            alpha_hat_pos = mdp_norm * mdp_est
            alpha_hat_neg = mdp_norm * (-mdp_est)
            
            error_pos = np.linalg.norm(alpha_hat_pos - mdp_candidate) ** 2
            error_neg = np.linalg.norm(alpha_hat_neg - mdp_candidate) ** 2
            error = min(error_pos, error_neg)
            
            # 转换为相似度
            max_error = 2 * mdp_norm ** 2  # 最大可能误差
            similarity = 1 - error / max_error
            
            # 软阈值（稀疏化）
            P[t_idx, p_idx] = max(0, similarity - lambda_sparse)
    
    return P


def local_fine_search(theta_init: float, phi_init: float, 
                      mdp_est: np.ndarray, N: int,
                      grid_resolution_rad: float,
                      fine_factor: int = 10) -> Tuple[float, float]:
    """
    局部细网格搜索实现亚网格精度
    
    在初始估计周围的局部区域内进行细网格搜索，
    找到与估计MDP最匹配的方向。
    
    Parameters:
    -----------
    theta_init : float
        初始theta估计（弧度）
    phi_init : float
        初始phi估计（弧度）
    mdp_est : np.ndarray
        估计的MDP（归一化）
    N : int
        SH阶数
    grid_resolution_rad : float
        粗网格分辨率（弧度）
    fine_factor : int
        精修因子，细网格分辨率 = 粗网格分辨率 / fine_factor
    
    Returns:
    --------
    best_theta, best_phi : float
        精修后的DOA估计（弧度）
    """
    fine_res = grid_resolution_rad / fine_factor
    
    # 搜索范围：初始估计周围 ±grid_resolution/2
    theta_min = max(0.01, theta_init - grid_resolution_rad / 2)
    theta_max = min(np.pi - 0.01, theta_init + grid_resolution_rad / 2)
    phi_min = phi_init - grid_resolution_rad / 2
    phi_max = phi_init + grid_resolution_rad / 2
    
    theta_range = np.arange(theta_min, theta_max + fine_res/2, fine_res)
    phi_range = np.arange(phi_min, phi_max + fine_res/2, fine_res)
    
    mdp_norm = compute_MDP_norm(N)
    best_theta, best_phi = theta_init, phi_init
    best_error = float('inf')
    
    # 先计算初始位置的误差
    mdp_init = compute_MDP(theta_init, phi_init % (2 * np.pi), N)
    alpha_hat = mdp_norm * mdp_est
    error_init_pos = np.linalg.norm(alpha_hat - mdp_init) ** 2
    error_init_neg = np.linalg.norm(-alpha_hat - mdp_init) ** 2
    best_error = min(error_init_pos, error_init_neg)
    
    for theta in theta_range:
        for phi in phi_range:
            phi_wrapped = phi % (2 * np.pi)
            mdp_candidate = compute_MDP(theta, phi_wrapped, N)
            
            error_pos = np.linalg.norm(alpha_hat - mdp_candidate) ** 2
            error_neg = np.linalg.norm(-alpha_hat - mdp_candidate) ** 2
            error = min(error_pos, error_neg)
            
            if error < best_error:
                best_error = error
                best_theta = theta
                best_phi = phi_wrapped
    
    return best_theta, best_phi


# ============== 主算法 ==============

def SHD_SRSS(mic_signals: np.ndarray, fs: int, mic_pos_sph: np.ndarray, 
             num_sources: int = 1, sphere_config: str = 'rigid',
             resolution: float = 1.0, freq_range: Optional[Tuple[float, float]] = None,
             N_order: int = 3, plot_result: bool = True,
             Theta_real: Optional[List[float]] = None, 
             Phi_real: Optional[List[float]] = None,
             use_refinement: bool = True,
             use_freq_smoothing: bool = True,
             use_sparse: bool = True,
             smooth_window: int = 5,
             lambda_sparse: float = 0.05,
             **kwargs) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    SHD-SGR: Spherical Harmonics Domain with Sub-Grid Refinement
    
    基于SHD-LRA框架的两阶段DOA估计算法：
    1. 粗网格搜索获得初始估计（与SHD-LRA完全相同）
    2. 局部细网格搜索实现亚网格精度
    
    Parameters:
    -----------
    mic_signals : np.ndarray
        多通道麦克风信号，shape (num_samples, num_mics)
    fs : int
        采样率
    mic_pos_sph : np.ndarray
        麦克风球坐标 [r, theta, phi]
    num_sources : int
        声源数量
    sphere_config : str
        'rigid' 或 'open'
    resolution : float
        粗网格角度分辨率（度）
    freq_range : tuple
        频率范围 (Hz)
    N_order : int
        最大SH阶数
    plot_result : bool
        是否绘图
    use_refinement : bool
        是否使用子网格精修（默认True）
    use_freq_smoothing : bool
        是否使用频率平滑（保留参数，当前未使用）
    use_sparse : bool
        是否使用稀疏估计（保留参数，当前未使用）
    smooth_window : int
        频率平滑窗口大小（保留参数）
    lambda_sparse : float
        稀疏参数（保留参数）
    
    Returns:
    --------
    out : np.ndarray
        伪谱
    source_positions : list of tuples
        估计的源位置 (theta_deg, phi_deg)
    """
    c = 343
    radius = mic_pos_sph[0, 0]
    num_mics = mic_pos_sph.shape[0]
    Mic_Theta = mic_pos_sph[:, 1]
    Mic_Phi = mic_pos_sph[:, 2]
    
    N = N_order
    C = (N + 1) ** 2
    
    # STFT参数
    K = 512
    hop = K // 2
    
    # 频率范围
    if freq_range is None:
        freq_low_hz = 1000
        freq_high_hz = 2500
    else:
        freq_low_hz, freq_high_hz = freq_range
    
    freq_low = max(1, int(freq_low_hz * K / fs))
    freq_up = min(K // 2 - 1, int(freq_high_hz * K / fs))
    num_freq = freq_up - freq_low + 1
    
    # 预计算SH基函数
    Y_nm = compute_sh_matrix(N, Mic_Theta, Mic_Phi)
    
    # 搜索网格
    theta_grid = np.arange(0, np.pi + resolution / 180 * np.pi, resolution / 180 * np.pi)
    phi_grid = np.arange(0, 2 * np.pi, resolution / 180 * np.pi)
    
    # 预计算MDP字典
    mdp_dict = {}
    for t_idx, theta in enumerate(theta_grid):
        for p_idx, phi in enumerate(phi_grid):
            mdp_dict[(t_idx, p_idx)] = compute_MDP(theta, phi, N)
    
    mdp_norm = compute_MDP_norm(N)
    
    # 找有效帧（与SHD-LRA相同）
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
    
    num_process_frames = min(20, len(valid_frames))
    
    # 累积伪谱（与SHD-LRA完全相同）
    P_total = np.zeros((len(theta_grid), len(phi_grid)), dtype=float)
    mdp_estimates = []
    frame_weights = []
    
    for frame_start in valid_frames[:num_process_frames]:
        # 加窗和FFT
        window = np.hanning(K)
        X = np.zeros((K, num_mics), dtype=complex)
        for m in range(num_mics):
            x_frame = mic_signals[frame_start:frame_start + K, m] * window
            X[:, m] = np.fft.fft(x_frame)
        
        # 构建A_tau矩阵
        A_tau = np.zeros((C, num_freq), dtype=complex)
        
        for k_idx, k in enumerate(range(freq_low, freq_up + 1)):
            freq_hz = k * fs / K
            ka = 2 * np.pi * freq_hz / c * radius
            
            if sphere_config == 'rigid':
                bn_k = calc_bn_rigid(N, ka)
            else:
                bn_k = calc_bn_open(N, ka)
            
            bn_expanded = expand_bn(bn_k, N)
            
            P_k = X[k, :]
            p_nm = 4 * np.pi / num_mics * Y_nm.conj() @ P_k
            
            alpha_nm = np.zeros(C, dtype=complex)
            for i in range(C):
                if np.abs(bn_expanded[i]) > 1e-10:
                    alpha_nm[i] = p_nm[i] / bn_expanded[i]
            
            alpha_bar = normalize_sh_coefficients(alpha_nm, N)
            A_tau[:, k_idx] = alpha_bar
        
        # 标准SVD（与SHD-LRA相同）
        U, sigma, Vh = np.linalg.svd(A_tau, full_matrices=False)
        u1 = U[:, 0]
        sigma1 = sigma[0]
        
        mdp_estimates.append(u1)
        frame_weights.append(sigma1)
        
        # DOA映射（与SHD-LRA完全相同 - 不使用sigma加权）
        for t_idx in range(len(theta_grid)):
            for p_idx in range(len(phi_grid)):
                mdp_candidate = mdp_dict[(t_idx, p_idx)]
                
                alpha_hat_pos = mdp_norm * u1
                alpha_hat_neg = mdp_norm * (-u1)
                
                error_pos = np.linalg.norm(alpha_hat_pos - mdp_candidate) ** 2
                error_neg = np.linalg.norm(alpha_hat_neg - mdp_candidate) ** 2
                error = min(error_pos, error_neg)
                
                P_total[t_idx, p_idx] += -error
    
    # 平均（与SHD-LRA相同）
    P_total /= num_process_frames
    out = P_total - np.max(P_total)
    
    # 找峰值（粗网格估计）
    source_positions = find_peaks_2d(out, num_sources, resolution)
    
    # 子网格精修（SHD-SGR的核心创新）
    # 使用伪谱插值进行精修
    if use_refinement and len(source_positions) > 0:
        grid_resolution_rad = resolution / 180 * np.pi
        fine_res = grid_resolution_rad / 10  # 0.3° fine resolution
        
        refined_positions = []
        for theta_deg, phi_deg in source_positions:
            theta_init = np.radians(theta_deg)
            phi_init = np.radians(phi_deg)
            
            # 在局部区域内进行细网格搜索
            theta_min = max(0.01, theta_init - grid_resolution_rad / 2)
            theta_max = min(np.pi - 0.01, theta_init + grid_resolution_rad / 2)
            phi_min = phi_init - grid_resolution_rad / 2
            phi_max = phi_init + grid_resolution_rad / 2
            
            theta_range = np.arange(theta_min, theta_max + fine_res/2, fine_res)
            phi_range = np.arange(phi_min, phi_max + fine_res/2, fine_res)
            
            best_theta, best_phi = theta_init, phi_init
            best_score = -float('inf')
            
            # 对每个细网格点，计算所有帧的累积得分
            for theta in theta_range:
                for phi in phi_range:
                    phi_wrapped = phi % (2 * np.pi)
                    mdp_candidate = compute_MDP(theta, phi_wrapped, N)
                    
                    # 累积所有帧的得分
                    total_score = 0
                    for frame_idx, mdp_est in enumerate(mdp_estimates):
                        weight = frame_weights[frame_idx]
                        alpha_hat = mdp_norm * mdp_est
                        
                        # 计算误差
                        error_pos = np.linalg.norm(alpha_hat - mdp_candidate) ** 2
                        error_neg = np.linalg.norm(-alpha_hat - mdp_candidate) ** 2
                        error = min(error_pos, error_neg)
                        
                        total_score += -error * weight
                    
                    if total_score > best_score:
                        best_score = total_score
                        best_theta = theta
                        best_phi = phi_wrapped
            
            refined_positions.append((np.degrees(best_theta), np.degrees(best_phi) % 360))
        
        source_positions = refined_positions
    
    # 绘图
    if plot_result:
        if Theta_real is None:
            Theta_real = []
        if Phi_real is None:
            Phi_real = []
        plot_SSL_results(out, Theta_real, Phi_real, "2D", "SHD-SGR",
                        "Multiple", sphere_config, source_est=source_positions)
    
    return out, source_positions


# 别名函数，保持向后兼容
SHD_SGR = SHD_SRSS
