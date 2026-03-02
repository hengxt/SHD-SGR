# -*- coding: utf-8 -*-
"""
Controlled test for SHD-SGR - specifically testing off-grid positions
"""

import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (
    EigenmikeEM32, soundread, setRoom_experiment, add_noise,
    calc_angular_error, SHD_LRA, SHD_SRSS
)


def controlled_test():
    """Test with controlled off-grid positions at exactly 1.5° from grid."""
    print("=" * 70)
    print("SHD-SGR 控制实验 (精确1.5°偏离网格)")
    print("=" * 70)
    
    # Setup
    MicArray32 = EigenmikeEM32()
    mic_pos_sph = MicArray32.get_spherical_coords()
    mic_pos_car = MicArray32.get_cartesian_coords()
    
    room_dim = np.array([6, 5, 3])
    ori_coor = room_dim / 2
    
    resolution = 3.0
    fs = 16000
    duration = 1.5
    output_dir = 'Data/Test'
    os.makedirs(output_dir, exist_ok=True)
    
    # Test positions: exactly 1.5° offset from grid points (maximum off-grid)
    # Grid points: 0, 3, 6, 9, ... degrees
    # Test at: 1.5, 4.5, 7.5, ... degrees (maximum distance from grid)
    test_positions = [
        (61.5, 121.5),   # 1.5° from (60, 120)
        (91.5, 181.5),   # 1.5° from (90, 180)
        (121.5, 241.5),  # 1.5° from (120, 240)
        (46.5, 301.5),   # 1.5° from (45, 300)
        (76.5, 61.5),    # 1.5° from (75, 60)
        (106.5, 151.5),  # 1.5° from (105, 150)
        (136.5, 211.5),  # 1.5° from (135, 210)
        (31.5, 271.5),   # 1.5° from (30, 270)
    ]
    
    results = {'SHD-SGR': [], 'SHD-LRA': []}
    times = {'SHD-SGR': [], 'SHD-LRA': []}
    
    print(f"\n网格分辨率: {resolution}°")
    print(f"测试位置偏离网格: 1.5° (最大偏离)")
    print(f"测试位置数: {len(test_positions)}")
    print("-" * 70)
    
    for i, (source_theta_deg, source_phi_deg) in enumerate(test_positions):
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
        np.random.seed(i + 100)
        t = np.linspace(0, duration, int(duration * fs))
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
        
        print(f"\n位置 {i+1}: θ={source_theta_deg:.1f}°, φ={source_phi_deg:.1f}°")
        
        # Test SHD-LRA
        t0 = time.time()
        _, est_lra = SHD_LRA(mic_signals, fs_loaded, mic_pos_sph, 
                            num_sources=1, sphere_config='rigid',
                            resolution=resolution, N_order=3, 
                            plot_result=False)
        t1 = time.time()
        error_lra = calc_angular_error(est_lra, real_positions)
        results['SHD-LRA'].append(error_lra)
        times['SHD-LRA'].append(t1-t0)
        print(f"  SHD-LRA:  {error_lra:.2f}° (est: θ={est_lra[0][0]:.1f}°, φ={est_lra[0][1]:.1f}°)")
        
        # Test SHD-SGR
        t0 = time.time()
        _, est_sgr = SHD_SRSS(mic_signals, fs_loaded, mic_pos_sph, 
                             num_sources=1, sphere_config='rigid',
                             resolution=resolution, N_order=3, 
                             plot_result=False, use_refinement=True)
        t1 = time.time()
        error_sgr = calc_angular_error(est_sgr, real_positions)
        results['SHD-SGR'].append(error_sgr)
        times['SHD-SGR'].append(t1-t0)
        print(f"  SHD-SGR:  {error_sgr:.2f}° (est: θ={est_sgr[0][0]:.1f}°, φ={est_sgr[0][1]:.1f}°)")
        
        improvement = error_lra - error_sgr
        print(f"  改进: {improvement:+.2f}°")
    
    # Summary
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)
    
    lra_errors = np.array(results['SHD-LRA'])
    sgr_errors = np.array(results['SHD-SGR'])
    
    print(f"\n{'方法':<15} {'MAE':<10} {'Std':<10} {'Max':<10} {'<3°':<10}")
    print("-" * 55)
    print(f"{'SHD-LRA':<15} {np.mean(lra_errors):.2f}°{'':<5} {np.std(lra_errors):.2f}°{'':<5} "
          f"{np.max(lra_errors):.2f}°{'':<5} {np.mean(lra_errors<3)*100:.0f}%")
    print(f"{'SHD-SGR':<15} {np.mean(sgr_errors):.2f}°{'':<5} {np.std(sgr_errors):.2f}°{'':<5} "
          f"{np.max(sgr_errors):.2f}°{'':<5} {np.mean(sgr_errors<3)*100:.0f}%")
    
    print(f"\n平均改进: {np.mean(lra_errors - sgr_errors):.2f}°")
    print(f"改进百分比: {(1 - np.mean(sgr_errors)/np.mean(lra_errors))*100:.1f}%")
    
    # Time comparison
    print(f"\n计算时间:")
    print(f"  SHD-LRA: {np.mean(times['SHD-LRA'])*1000:.0f} ms")
    print(f"  SHD-SGR: {np.mean(times['SHD-SGR'])*1000:.0f} ms")
    print(f"  额外开销: {(np.mean(times['SHD-SGR'])/np.mean(times['SHD-LRA'])-1)*100:.1f}%")
    
    print("\n" + "=" * 70)
    
    return results


if __name__ == "__main__":
    results = controlled_test()
