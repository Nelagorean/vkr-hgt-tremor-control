"""
Feature extraction from EEG epochs.

Pipeline:
  1. Bandpass filter 1-45 Hz (Butterworth order 4)
  2. Notch filter at 50 Hz (Q=30)
  3. Extract 15 features per channel (7 temporal + 8 spectral)
"""

import numpy as np
from scipy.signal import welch, butter, filtfilt, iirnotch


def extract_node_features(epoch_data, sampling_rate=160):
    """
    Extract 15-dimensional feature vector per channel.

    Features:
      Temporal (7):  mean, std, RMS, peak-to-peak, zero_crossings, skewness, kurtosis
      Spectral (8): power in delta/theta/alpha/beta/gamma bands,
                    alpha_ratio, beta_ratio, dominant_freq

    Parameters
    ----------
    epoch_data : np.ndarray, shape (n_channels, n_time)
        EEG epoch
    sampling_rate : int
        Sampling rate in Hz

    Returns
    -------
    features : np.ndarray, shape (n_channels, 15)
    """
    nyquist = sampling_rate / 2.0
    b_bp, a_bp = butter(N=4, Wn=[1.0 / nyquist, 45.0 / nyquist], btype="band")
    b_notch, a_notch = iirnotch(w0=50.0 / nyquist, Q=30.0)

    def _preprocess(signal):
        # Zero-phase filtering preserves temporal features
        filtered = filtfilt(b_bp, a_bp, signal)
        filtered = filtfilt(b_notch, a_notch, filtered)
        return filtered

    node_features = []
    for ch in range(epoch_data.shape[0]):
        signal = _preprocess(epoch_data[ch])

        # Temporal features
        mean_val = np.mean(signal)
        std_val = np.std(signal)
        rms_val = np.sqrt(np.mean(signal ** 2))
        peak_to_peak = np.max(signal) - np.min(signal)

        if std_val > 0:
            skewness = np.mean(((signal - mean_val) / std_val) ** 3)
            kurtosis = np.mean(((signal - mean_val) / std_val) ** 4) - 3
        else:
            skewness = kurtosis = 0.0

        zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)

        # Spectral features (Welch's method)
        freqs, psd = welch(signal, fs=sampling_rate, nperseg=min(128, len(signal)))

        delta = np.sum(psd[(freqs >= 0.5) & (freqs <= 4)])
        theta = np.sum(psd[(freqs >= 4)   & (freqs <= 8)])
        alpha = np.sum(psd[(freqs >= 8)   & (freqs <= 13)])
        beta  = np.sum(psd[(freqs >= 13)  & (freqs <= 30)])
        gamma = np.sum(psd[(freqs >= 30)  & (freqs <= 45)])

        total = delta + theta + alpha + beta + gamma
        alpha_ratio = alpha / total if total > 0 else 0.0
        beta_ratio  = beta  / total if total > 0 else 0.0
        dominant_freq = freqs[np.argmax(psd)] if len(psd) > 0 else 0.0

        node_features.append([
            mean_val, std_val, rms_val, peak_to_peak, zero_crossings,
            skewness, kurtosis,
            delta, theta, alpha, beta, gamma,
            alpha_ratio, beta_ratio, dominant_freq,
        ])

    return np.array(node_features, dtype=np.float32)
