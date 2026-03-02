# -*- coding: utf-8 -*-
"""
Plotting utilities for DOA estimation results.

This module contains functions for visualizing:
- DOA estimation results (2D/3D pseudo-spectra)
- Microphone array geometry
- Signal waveforms and spectra
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Optional, Tuple


def plot_SSL_results(out: np.ndarray, Theta_l_rad_list: List[float], 
                     Phi_l_rad_list: List[float], plot_type: str, method: str, 
                     signal_type: str, sphere_config: str,
                     vmin_value: Optional[float] = None, 
                     vmax_value: Optional[float] = None, 
                     source_est: Optional[List[Tuple[float, float]]] = None):
    """
    Plot SSL algorithm results.
    
    Parameters:
    -----------
    out : np.ndarray
        Pseudo-spectrum output from algorithm
    Theta_l_rad_list : list
        Real source elevations in radians
    Phi_l_rad_list : list
        Real source azimuths in radians
    plot_type : str
        '2D' or '3D'
    method : str
        Algorithm name for title
    signal_type : str
        Signal type description
    sphere_config : str
        Sphere configuration
    vmin_value, vmax_value : float
        Color scale limits
    source_est : list of tuples
        Estimated source positions (theta_deg, phi_deg)
    """
    Theta_l_deg_list = [angle * 180 / np.pi for angle in Theta_l_rad_list]
    Phi_l_deg_list = [angle * 180 / np.pi for angle in Phi_l_rad_list]
    
    if plot_type == "2D":
        plt.figure(figsize=(10, 8), dpi=150)
        im = plt.imshow(out, origin='lower', extent=[0, 360, 0, 180], 
                       aspect='auto', cmap='jet', vmin=vmin_value, vmax=vmax_value)
        cb = plt.colorbar(im, label='[dB]')
        cb.ax.tick_params(labelsize=14)
        cb.set_label('[dB]', size=18)
        plt.xlabel(r'$\phi$ [deg]', fontsize=18)
        plt.ylabel(r'$\theta$ [deg]', fontsize=18)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.title(f'{method} - {signal_type} ({sphere_config})', fontsize=16)
        
        # Plot real source positions
        for Theta_l_deg, Phi_l_deg in zip(Theta_l_deg_list, Phi_l_deg_list):
            plt.plot(Phi_l_deg, Theta_l_deg, 'bx', markersize=12, 
                    markeredgewidth=3, label='Real Source')
        
        # Plot estimated positions
        if source_est is not None:
            for idx, est in enumerate(source_est):
                label = 'Estimated Source' if idx == 0 else ""
                plt.plot(est[1], est[0], 'ro', markersize=12, 
                        fillstyle='none', markeredgewidth=3, label=label)
        
        plt.legend(loc='upper right', fontsize=12)
        plt.tight_layout()
        plt.show()

    elif plot_type == "3D":
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        phi, theta = np.meshgrid(np.linspace(0, 2 * np.pi, out.shape[1]), 
                                 np.linspace(0, np.pi, out.shape[0]))
        phi_deg = np.rad2deg(phi)
        theta_deg = np.rad2deg(theta)

        surface = ax.plot_surface(phi_deg, theta_deg, out, cmap='jet')
        cb = fig.colorbar(surface, label='[dB]', shrink=0.5, aspect=5)
        cb.ax.tick_params(labelsize=14)
        cb.set_label('[dB]', size=16)
        ax.set_xlabel('Phi [deg]', fontsize=14)
        ax.set_ylabel('Theta [deg]', fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.set_title(f'{method} - {signal_type}', fontsize=14)

        for Theta_l_deg, Phi_l_deg in zip(Theta_l_deg_list, Phi_l_deg_list):
            ax.scatter3D(Phi_l_deg, Theta_l_deg, np.max(out), 
                        color='blue', s=100, marker='x', label='Real Source')

        if source_est is not None:
            for idx, est in enumerate(source_est):
                label = 'Estimated Source' if idx == 0 else ""
                ax.scatter3D(est[1], est[0], np.max(out), 
                            color='red', s=100, marker='o', 
                            facecolors='none', label=label)

        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_microphone_array(mic_pos_sph: np.ndarray, title: str = "Microphone Array"):
    """
    Plot 3D visualization of microphone array.
    
    Parameters:
    -----------
    mic_pos_sph : np.ndarray
        Microphone positions in spherical coordinates [r, theta, phi]
    title : str
        Plot title
    """
    R = mic_pos_sph[0, 0]
    num_mics = len(mic_pos_sph)
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Draw coordinate axes
    ax.quiver(0, 0, 0, 2 * R, 0, 0, color='r', arrow_length_ratio=0.1)
    ax.text(2 * R, 0, 0, 'x', color='r', fontsize=12)
    ax.quiver(0, 0, 0, 0, 2 * R, 0, color='g', arrow_length_ratio=0.1)
    ax.text(0, 2 * R, 0, 'y', color='g', fontsize=12)
    ax.quiver(0, 0, 0, 0, 0, 2 * R, color='b', arrow_length_ratio=0.1)
    ax.text(0, 0, 2 * R, 'z', color='b', fontsize=12)
    
    # Calculate microphone positions in Cartesian
    mic_x = R * np.sin(mic_pos_sph[:, 1]) * np.cos(mic_pos_sph[:, 2])
    mic_y = R * np.sin(mic_pos_sph[:, 1]) * np.sin(mic_pos_sph[:, 2])
    mic_z = R * np.cos(mic_pos_sph[:, 1])
    
    # Plot microphones
    ax.scatter(mic_x, mic_y, mic_z, c='blue', s=50, marker='o')
    
    # Draw sphere
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    x = R * np.cos(u) * np.sin(v)
    y = R * np.sin(u) * np.sin(v)
    z = R * np.cos(v)
    ax.plot_surface(x, y, z, color='cyan', alpha=0.2)
    
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])
    
    plt.tight_layout()
    plt.show()


def plot_wave(signal: np.ndarray, fs: int, title: str = "Waveform"):
    """
    Plot signal waveform in time domain.
    
    Parameters:
    -----------
    signal : np.ndarray
        Signal samples
    fs : int
        Sampling rate
    title : str
        Plot title
    """
    time = np.arange(len(signal)) / fs
    
    plt.figure(figsize=(10, 4))
    plt.plot(time, signal)
    plt.title(title)
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_spectrum(signal: np.ndarray, fs: int, title: str = "Spectrum"):
    """
    Plot signal spectrum in frequency domain.
    
    Parameters:
    -----------
    signal : np.ndarray
        Signal samples
    fs : int
        Sampling rate
    title : str
        Plot title
    """
    fft_result = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1 / fs)
    magnitude_db = 20 * np.log10(np.abs(fft_result) + 1e-10)
    
    plt.figure(figsize=(10, 4))
    plt.plot(freqs, magnitude_db)
    plt.title(title)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Magnitude [dB]')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_comparison_results(results: dict, snr_values: List[float], 
                           rt60_values: List[float], 
                           save_path: str = 'comparison_results.png'):
    """
    Plot comparison results for multiple methods.
    
    Parameters:
    -----------
    results : dict
        Results organized by method, RT60, and SNR
    snr_values : list
        SNR values tested
    rt60_values : list
        RT60 values tested
    save_path : str
        Path to save figure
    """
    from ..core import compute_metrics
    
    methods = list(results.keys())
    num_rt60 = len(rt60_values)
    
    fig, axes = plt.subplots(2, num_rt60, figsize=(5*num_rt60, 10))
    
    colors = {'SHD-LRA': 'blue', 'RMUSIC': 'orange', 'SHD-RMUSIC': 'green'}
    markers = {'SHD-LRA': 'o', 'RMUSIC': 's', 'SHD-RMUSIC': '^'}
    
    for col, rt60 in enumerate(rt60_values):
        ax_pd = axes[0, col] if num_rt60 > 1 else axes[0]
        ax_pd.set_title(f'$T_{{60}}$ = {rt60} s', fontsize=14)
        ax_pd.set_xlabel('SNR [dB]', fontsize=12)
        if col == 0:
            ax_pd.set_ylabel('Probability of Detection', fontsize=12)
        ax_pd.set_ylim([0, 1.05])
        ax_pd.grid(True, alpha=0.3)
        
        ax_rmse = axes[1, col] if num_rt60 > 1 else axes[1]
        ax_rmse.set_xlabel('SNR [dB]', fontsize=12)
        if col == 0:
            ax_rmse.set_ylabel('DOA RMSE [deg]', fontsize=12)
        ax_rmse.grid(True, alpha=0.3)
        
        for method in methods:
            pds = []
            rmses = []
            
            for snr in snr_values:
                errors = results[method][rt60][snr]
                if len(errors) > 0:
                    pd, rmse = compute_metrics(errors)
                    pds.append(pd)
                    rmses.append(rmse if not np.isnan(rmse) else 0)
                else:
                    pds.append(0)
                    rmses.append(0)
            
            color = colors.get(method, 'gray')
            marker = markers.get(method, 'o')
            ax_pd.plot(snr_values, pds, marker=marker, linestyle='-', 
                      label=method, color=color, markersize=8, linewidth=2)
            ax_rmse.plot(snr_values, rmses, marker=marker, linestyle='-',
                        label=method, color=color, markersize=8, linewidth=2)
        
        if col == num_rt60 - 1:
            ax_pd.legend(loc='lower right', fontsize=10)
            ax_rmse.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()
    print(f"Results saved to {save_path}")
