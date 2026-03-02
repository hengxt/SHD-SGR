# -*- coding: utf-8 -*-
"""
Extended test for SHD-SGR algorithm - 30 random positions
"""

import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (
    EigenmikeEM32, soundread, setRoom_experiment, add_noise,
    calc_angular_error,
    SHD_LRA, SHD_SRSS, RMUSIC, SHD_RMUSIC
)


def test_extended():
    """Test with 30 random off-grid positions."""
    print("=" * 70)
    print("SHD-SGR 扩展测试 (30个随机非网格点位置)")
    print("=" * 70)
    
    # Setup
    MicArray32 = EigenmikeEM32()
    mic_pos_sph = MicArray32.get_spherical_coords()
    mic_pos_car = MicArray32.get_cartesian_coords()
    
    room_dim = np.array([6, 5, 3])
    ori_coor = room_dim / 2
    
    resolution = 3.0
    fs = 16000
    duration = 1
    output_dir = 'Data/Test'
    os.makedirs(output_dir, exist_ok=True)
    
    # Results storage
    results = {'SHD-SGR': [], 'SHD-LRA': [], 'RMUSIC': [], 'SHD-RMUSIC': []}
    times = {'SHD-SGR': [], 'SHD-LRA': []}
    
    num_tests = 20
    np.random.seed(42)
    
    print(f"\n搜索网格分辨率: {resolution}°")
    print(f"测试位置数: {num_tests}")
    print("-" * 70)
    
    for i in range(num_tests):
        # Generate random off-grid position
        base_theta = np.random.uniform(30, 150)
        base_phi = np.random.uniform(0, 360)
        
        # Add offset to ensure off-grid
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
        
        # Generate signal
        t = np.linspace(0, duration, duration * fs)
        signal = np.random.randn(len(t)) * 0.3
        for f in [500, 1000, 1500, 2000]:
            signal += 0.2 * np.sin(2 * np.pi * f * t + np.random.rand() * 2 * np.pi)
        
        # Create room
        room, _ = setRoom_experiment(room_dim, mic_pos_car_cal,
                                     [source_pos_car], [signal],
                                     "Reverb", rt60_tgt=0.3, 
                                     output_dir=output_dir, fs=fs)
        
        # Load signals
        file_path = os.path.join(output_dir, 'Array_output0.wav')
        mic_signals, fs_loaded, _ = soundread(file_path)
        if mic_signals.ndim == 1:
            mic_signals = mic_signals.reshape(-1, 1)
        mic_signals = add_noise(mic_signals, 15)
        
        print(f"\r测试 {i+1}/{num_tests}: θ={source_theta_deg:.1f}°, φ={source_phi_deg:.1f}°", end="")
        
        # Test SHD-SGR
        try:
            t0 = time.time()
            _, est = SHD_SRSS(mic_signals, fs_loaded, mic_pos_sph, 
                             num_sources=1, sphere_config='rigid',
                             resolution=resolution, N_order=3, 
                             plot_result=False, use_refinement=True)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['SHD-SGR'].append(error)
            times['SHD-SGR'].append(t1-t0)
        except:
            results['SHD-SGR'].append(np.nan)
        
        # Test SHD-LRA
        try:
            t0 = time.time()
            _, est = SHD_LRA(mic_signals, fs_loaded, mic_pos_sph, 
                            num_sources=1, sphere_config='rigid',
                            resolution=resolution, N_order=3, 
                            plot_result=False)
            t1 = time.time()
            error = calc_angular_error(est, real_positions)
            results['SHD-LRA'].append(error)
            times['SHD-LRA'].append(t1-t0)
        except:
            results['SHD-LRA'].append(np.nan)
        
        # Test RMUSIC
        try:
            _, est = RMUSIC(mic_signals, fs_loaded, mic_pos_sph,
                           num_sources=1, sphere_config='rigid',
                           resolution=resolution, plot_result=False)
            error = calc_angular_error(est, real_positions)
            results['RMUSIC'].append(error)
        except:
            results['RMUSIC'].append(np.nan)
        
        # Test SHD-RMUSIC
        try:
            _, est = SHD_RMUSIC(mic_signals, fs_loaded, mic_pos_sph,
                               num_sources=1, sphere_config='rigid',
                               resolution=resolution, plot_result=False)
            error = calc_angular_error(est, real_positions)
            results['SHD-RMUSIC'].append(error)
        except:
            results['SHD-RMUSIC'].append(np.nan)
    
    # Summary
    print("\n\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)
    print(f"\n{'方法':<15} {'MAE':<10} {'Std':<10} {'Max':<10} {'<3°':<10} {'<5°':<10}")
    print("-" * 65)
    
    for method_name in ['SHD-SGR', 'SHD-LRA', 'RMUSIC', 'SHD-RMUSIC']:
        errors = np.array([e for e in results[method_name] if not np.isnan(e)])
        if len(errors) > 0:
            mae = np.mean(errors)
            std = np.std(errors)
            max_err = np.max(errors)
            pd_3 = np.mean(errors < 3.0) * 100
            pd_5 = np.mean(errors < 5.0) * 100
            print(f"{method_name:<15} {mae:.2f}°{'':<5} {std:.2f}°{'':<5} {max_err:.2f}°{'':<5} {pd_3:.1f}%{'':<5} {pd_5:.1f}%")
    
    # Time comparison
    print("\n计算时间对比:")
    for method_name in ['SHD-SGR', 'SHD-LRA']:
        if times[method_name]:
            avg_time = np.mean(times[method_name]) * 1000
            print(f"  {method_name}: {avg_time:.1f} ms")
    
    # Statistical test
    from scipy import stats
    sgr_errors = np.array([e for e in results['SHD-SGR'] if not np.isnan(e)])
    lra_errors = np.array([e for e in results['SHD-LRA'] if not np.isnan(e)])
    
    if len(sgr_errors) > 0 and len(lra_errors) > 0:
        n = min(len(sgr_errors), len(lra_errors))
        t_stat, p_value = stats.ttest_rel(sgr_errors[:n], lra_errors[:n])
        print(f"\n配对t检验 (SHD-SGR vs SHD-LRA):")
        print(f"  差异: {np.mean(sgr_errors[:n]) - np.mean(lra_errors[:n]):+.3f}°")
        print(f"  t={t_stat:.3f}, p={p_value:.4f}")
    
    print("\n" + "=" * 70)
    
    return results


if __name__ == "__main__":
    results = test_extended()
