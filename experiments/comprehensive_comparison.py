# -*- coding: utf-8 -*-
"""
综合对比实验 - 响应审稿意见 (多进程并行版本)

关键改进：
1. 蒙特卡洛实验次数增加到100次
2. 添加全局细网格SHD-LRA基线（0.3°分辨率）
3. 多SNR条件测试 (5, 10, 15, 20 dB)
4. 多混响条件测试 (0.2, 0.4, 0.6 s)
5. 计算时间对比
6. 使用多进程并行加速（8核）
"""

import numpy as np
import os
import sys
import time
from scipy import stats
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_single_trial(run_idx, snr, rt60, resolution, seed_base):
    """
    运行单次实验（用于并行处理）
    
    Parameters:
    -----------
    run_idx : int
        实验索引
    snr : float
        信噪比
    rt60 : float
        混响时间
    resolution : float
        网格分辨率
    seed_base : int
        随机种子基数
    
    Returns:
    --------
    dict : 各方法的误差和计算时间
    """
    # 延迟导入，避免多进程问题
    from src import (
        EigenmikeEM32, soundread, setRoom_experiment, add_noise,
        calc_angular_error, SHD_LRA, SHD_SRSS, RMUSIC, SHD_RMUSIC
    )
    
    np.random.seed(seed_base + run_idx)
    
    # Setup
    MicArray32 = EigenmikeEM32()
    mic_pos_sph = MicArray32.get_spherical_coords()
    mic_pos_car = MicArray32.get_cartesian_coords()
    
    room_dim = np.array([6, 5, 3])
    ori_coor = room_dim / 2
    
    fs = 16000
    duration = 1.5
    output_dir = f'Data/MonteCarlo/run_{run_idx}'
    os.makedirs(output_dir, exist_ok=True)
    
    results = {
        'run_idx': run_idx,
        'SHD-SRSS': {'error': np.nan, 'time': np.nan},
        'SHD-LRA': {'error': np.nan, 'time': np.nan},
        'SHD-LRA-Fine': {'error': np.nan, 'time': np.nan},
        'RMUSIC': {'error': np.nan, 'time': np.nan},
        'SHD-RMUSIC': {'error': np.nan, 'time': np.nan}
    }
    
    try:
        # 生成随机非网格点位置
        base_theta = np.random.uniform(30, 150)
        base_phi = np.random.uniform(0, 360)
        
        theta_offset = np.random.uniform(0.3, 0.7) * resolution * np.random.choice([-1, 1])
        phi_offset = np.random.uniform(0.3, 0.7) * resolution * np.random.choice([-1, 1])
        
        source_theta_deg = base_theta + theta_offset
        source_phi_deg = (base_phi + phi_offset) % 360
        
        source_theta = np.radians(source_theta_deg)
        source_phi = np.radians(source_phi_deg)
        
        source_pos_car = 1.5 * np.array([
            np.sin(source_theta) * np.cos(source_phi),
            np.sin(source_theta) * np.sin(source_phi),
            np.cos(source_theta)
        ]) + ori_coor
        
        mic_pos_car_cal = mic_pos_car + ori_coor
        real_positions = [(source_theta_deg, source_phi_deg)]
        
        # 生成信号
        t = np.linspace(0, duration, int(duration * fs))
        signal = np.random.randn(len(t)) * 0.3
        for f in [400, 800, 1200, 1600, 2000]:
            signal += 0.15 * np.sin(2 * np.pi * f * t + np.random.rand() * 2 * np.pi)
        
        # 创建房间
        room, _ = setRoom_experiment(room_dim, mic_pos_car_cal,
                                     [source_pos_car], [signal],
                                     "Reverb", rt60_tgt=rt60, 
                                     output_dir=output_dir, fs=fs)
        
        # 加载信号并添加噪声
        file_path = os.path.join(output_dir, 'Array_output0.wav')
        mic_signals, fs_loaded, _ = soundread(file_path)
        if mic_signals.ndim == 1:
            mic_signals = mic_signals.reshape(-1, 1)
        mic_signals = add_noise(mic_signals, snr)
        
        resolution_fine = 0.3
        
        # 1. SHD-SRSS (粗网格 + 子网格精修)
        try:
            t0 = time.time()
            _, est = SHD_SRSS(mic_signals, fs_loaded, mic_pos_sph, 
                             num_sources=1, sphere_config='rigid',
                             resolution=resolution, N_order=3, 
                             plot_result=False, use_refinement=True)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['SHD-SRSS'] = {'error': error, 'time': t1-t0}
        except:
            pass
        
        # 2. SHD-LRA (粗网格)
        try:
            t0 = time.time()
            _, est = SHD_LRA(mic_signals, fs_loaded, mic_pos_sph, 
                            num_sources=1, sphere_config='rigid',
                            resolution=resolution, N_order=3, 
                            plot_result=False)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['SHD-LRA'] = {'error': error, 'time': t1-t0}
        except:
            pass
        
        # 3. SHD-LRA-Fine (全局细网格)
        try:
            t0 = time.time()
            _, est = SHD_LRA(mic_signals, fs_loaded, mic_pos_sph, 
                            num_sources=1, sphere_config='rigid',
                            resolution=resolution_fine, N_order=3, 
                            plot_result=False)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['SHD-LRA-Fine'] = {'error': error, 'time': t1-t0}
        except:
            pass
        
        # 4. RMUSIC
        try:
            t0 = time.time()
            _, est = RMUSIC(mic_signals, fs_loaded, mic_pos_sph,
                           num_sources=1, sphere_config='rigid',
                           resolution=resolution, plot_result=False)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['RMUSIC'] = {'error': error, 'time': t1-t0}
        except:
            pass
        
        # 5. SHD-RMUSIC
        try:
            t0 = time.time()
            _, est = SHD_RMUSIC(mic_signals, fs_loaded, mic_pos_sph,
                               num_sources=1, sphere_config='rigid',
                               resolution=resolution, plot_result=False)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['SHD-RMUSIC'] = {'error': error, 'time': t1-t0}
        except:
            pass
            
    except Exception as e:
        pass
    
    return results


def run_monte_carlo_parallel(num_runs: int = 100, snr: float = 15, 
                              rt60: float = 0.3, resolution: float = 3.0,
                              seed: int = 42, n_workers: int = 8):
    """
    使用多进程并行运行蒙特卡洛实验
    
    Parameters:
    -----------
    num_runs : int
        实验次数
    snr : float
        信噪比 (dB)
    rt60 : float
        混响时间 (s)
    resolution : float
        网格分辨率 (度)
    seed : int
        随机种子
    n_workers : int
        并行工作进程数
    """
    print("=" * 70)
    print(f"蒙特卡洛实验 (N={num_runs}, SNR={snr}dB, RT60={rt60}s)")
    print(f"使用 {n_workers} 个CPU核心并行计算")
    print("=" * 70)
    
    start_time = time.time()
    
    # 创建部分函数，固定参数
    worker_func = partial(run_single_trial, 
                          snr=snr, rt60=rt60, 
                          resolution=resolution, seed_base=seed)
    
    # 并行执行
    all_results = {
        'SHD-SRSS': {'errors': [], 'times': []},
        'SHD-LRA': {'errors': [], 'times': []},
        'SHD-LRA-Fine': {'errors': [], 'times': []},
        'RMUSIC': {'errors': [], 'times': []},
        'SHD-RMUSIC': {'errors': [], 'times': []}
    }
    
    with Pool(processes=n_workers) as pool:
        # 使用imap_unordered获取结果并显示进度
        results_iter = pool.imap_unordered(worker_func, range(num_runs))
        
        completed = 0
        for result in results_iter:
            completed += 1
            elapsed = time.time() - start_time
            eta = elapsed / completed * (num_runs - completed)
            print(f"\r进度: {completed}/{num_runs} ({100*completed/num_runs:.0f}%) | "
                  f"已用时: {elapsed:.0f}s | 预计剩余: {eta:.0f}s", end="", flush=True)
            
            # 收集结果
            for method in ['SHD-SRSS', 'SHD-LRA', 'SHD-LRA-Fine', 'RMUSIC', 'SHD-RMUSIC']:
                all_results[method]['errors'].append(result[method]['error'])
                all_results[method]['times'].append(result[method]['time'])
    
    print(f"\n总耗时: {time.time() - start_time:.1f}s")
    
    return all_results


def analyze_results_comprehensive(results: dict, alpha: float = 0.05):
    """综合统计分析"""
    print("\n" + "=" * 80)
    print("统计分析结果")
    print("=" * 80)
    
    methods = list(results.keys())
    
    # 基本统计量
    print(f"\n{'方法':<15} {'N':<6} {'MAE':<8} {'Std':<8} {'Median':<8} {'95%CI':<18} {'Time(ms)':<10}")
    print("-" * 80)
    
    stats_dict = {}
    for method in methods:
        errors = np.array([e for e in results[method]['errors'] if not np.isnan(e)])
        times = np.array([t for t in results[method]['times'] if not np.isnan(t)])
        n = len(errors)
        
        if n > 0:
            mean = np.mean(errors)
            std = np.std(errors, ddof=1)
            median = np.median(errors)
            mean_time = np.mean(times) * 1000  # 转换为毫秒
            
            # 95% 置信区间
            se = std / np.sqrt(n)
            ci_low = mean - 1.96 * se
            ci_high = mean + 1.96 * se
            
            stats_dict[method] = {
                'n': n, 'mean': mean, 'std': std, 'median': median,
                'ci_low': ci_low, 'ci_high': ci_high, 'errors': errors,
                'mean_time': mean_time
            }
            
            print(f"{method:<15} {n:<6} {mean:<8.2f} {std:<8.2f} {median:<8.2f} "
                  f"[{ci_low:.2f}, {ci_high:.2f}]  {mean_time:<10.1f}")
    
    # 检测概率
    print(f"\n{'方法':<15} {'PD(<5°)':<12} {'PD(<10°)':<12} {'PD(<3°)':<12}")
    print("-" * 55)
    
    for method in methods:
        if method in stats_dict:
            errors = stats_dict[method]['errors']
            pd_3 = np.mean(errors < 3) * 100
            pd_5 = np.mean(errors < 5) * 100
            pd_10 = np.mean(errors < 10) * 100
            print(f"{method:<15} {pd_5:<12.1f}% {pd_10:<12.1f}% {pd_3:<12.1f}%")
    
    # 配对t检验
    print("\n" + "=" * 80)
    print("配对t检验: SHD-SRSS vs 基线方法")
    print("=" * 80)
    
    if 'SHD-SRSS' in stats_dict:
        srss_errors = stats_dict['SHD-SRSS']['errors']
        
        for baseline in ['SHD-LRA', 'SHD-LRA-Fine', 'RMUSIC', 'SHD-RMUSIC']:
            if baseline in stats_dict:
                base_errors = stats_dict[baseline]['errors']
                
                n_common = min(len(srss_errors), len(base_errors))
                srss_sample = srss_errors[:n_common]
                base_sample = base_errors[:n_common]
                
                # 配对t检验
                t_stat, p_value = stats.ttest_rel(srss_sample, base_sample)
                
                # 效应量 (Cohen's d)
                diff = srss_sample - base_sample
                cohens_d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-10)
                
                # 判断显著性
                if p_value < alpha:
                    if np.mean(srss_sample) < np.mean(base_sample):
                        sig = "显著更好 ✓"
                    else:
                        sig = "显著更差 ✗"
                else:
                    sig = "无显著差异"
                
                print(f"\nSHD-SRSS vs {baseline}:")
                print(f"  差异: {np.mean(diff):+.3f}° | t={t_stat:.3f} | p={p_value:.4f} | d={cohens_d:.3f}")
                print(f"  结论: {sig}")
    
    # 计算效率对比
    print("\n" + "=" * 80)
    print("计算效率对比")
    print("=" * 80)
    
    if 'SHD-LRA' in stats_dict and 'SHD-LRA-Fine' in stats_dict and 'SHD-SRSS' in stats_dict:
        time_coarse = stats_dict['SHD-LRA']['mean_time']
        time_fine = stats_dict['SHD-LRA-Fine']['mean_time']
        time_srss = stats_dict['SHD-SRSS']['mean_time']
        
        print(f"\nSHD-LRA (3°网格):        {time_coarse:.1f} ms")
        print(f"SHD-LRA-Fine (0.3°网格): {time_fine:.1f} ms")
        print(f"SHD-SRSS (3°+精修):      {time_srss:.1f} ms")
        if time_coarse > 0:
            print(f"\n精修相对粗网格额外开销: {(time_srss/time_coarse - 1)*100:.1f}%")
        if time_fine > 0:
            print(f"精修相对细网格节省时间: {(1 - time_srss/time_fine)*100:.1f}%")
    
    return stats_dict


def run_multi_condition_experiments_parallel(n_workers: int = 8):
    """运行多条件实验（并行版本）"""
    
    # 实验条件
    snr_values = [5, 10, 15, 20]
    rt60_values = [0.2, 0.4, 0.6]
    num_runs = 50  # 每个条件50次
    
    all_condition_results = {}
    
    # SNR变化实验 (固定RT60=0.3s)
    print("\n" + "=" * 80)
    print("实验1: SNR变化 (RT60=0.3s)")
    print("=" * 80)
    
    for snr in snr_values:
        print(f"\n--- SNR = {snr} dB ---")
        results = run_monte_carlo_parallel(num_runs=num_runs, snr=snr, 
                                           rt60=0.3, seed=42+snr, n_workers=n_workers)
        all_condition_results[f'SNR_{snr}'] = results
        
        # 简要统计
        for method in ['SHD-SRSS', 'SHD-LRA', 'SHD-LRA-Fine']:
            errors = [e for e in results[method]['errors'] if not np.isnan(e)]
            if errors:
                print(f"  {method}: MAE={np.mean(errors):.2f}°, PD(<5°)={np.mean(np.array(errors)<5)*100:.0f}%")
    
    # RT60变化实验 (固定SNR=15dB)
    print("\n" + "=" * 80)
    print("实验2: RT60变化 (SNR=15dB)")
    print("=" * 80)
    
    for rt60 in rt60_values:
        print(f"\n--- RT60 = {rt60} s ---")
        results = run_monte_carlo_parallel(num_runs=num_runs, snr=15, 
                                           rt60=rt60, seed=42+int(rt60*100), n_workers=n_workers)
        all_condition_results[f'RT60_{rt60}'] = results
        
        for method in ['SHD-SRSS', 'SHD-LRA', 'SHD-LRA-Fine']:
            errors = [e for e in results[method]['errors'] if not np.isnan(e)]
            if errors:
                print(f"  {method}: MAE={np.mean(errors):.2f}°, PD(<5°)={np.mean(np.array(errors)<5)*100:.0f}%")
    
    return all_condition_results


if __name__ == "__main__":
    import sys
    
    # 检测CPU核心数
    n_cpus = min(8, cpu_count())
    print(f"检测到 {cpu_count()} 个CPU核心，将使用 {n_cpus} 个进行并行计算")
    
    if len(sys.argv) > 1 and sys.argv[1] == '--full':
        # 完整实验
        print("\n运行完整蒙特卡洛实验 (100次)...")
        results = run_monte_carlo_parallel(num_runs=100, snr=15, rt60=0.3, n_workers=n_cpus)
        stats_dict = analyze_results_comprehensive(results)
        
        print("\n\n运行多条件实验...")
        multi_results = run_multi_condition_experiments_parallel(n_workers=n_cpus)
        
    elif len(sys.argv) > 1 and sys.argv[1] == '--multi':
        # 仅多条件实验
        print("\n运行多条件实验...")
        multi_results = run_multi_condition_experiments_parallel(n_workers=n_cpus)
        
    else:
        # 快速测试
        print("\n运行快速测试 (20次)...")
        results = run_monte_carlo_parallel(num_runs=20, snr=15, rt60=0.3, n_workers=n_cpus)
        stats_dict = analyze_results_comprehensive(results)
