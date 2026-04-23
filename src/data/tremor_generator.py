"""
Tremor signal generator for controller simulation.

Calibrated on PADS (Parkinson's Disease Smartwatch Dataset) characteristics:
- Base frequency: 4-6 Hz (classical Parkinson's rest tremor)
- Rest amplitude: 0.15-0.35 (normalized)
- Action multiplier: 1.5-2.0 (tremor amplification during voluntary movement)
"""

import numpy as np


def generate_tremor_signal_multiphase(phases, sampling_rate=100):
    """
    Generate multi-phase tremor signal with varying intentions.

    Parameters
    ----------
    phases : list of tuples (start_time, end_time, class_id, is_action)
        Each tuple defines one phase of the session.
    sampling_rate : int
        Sampling rate of accelerometer in Hz.

    Returns
    -------
    t : np.ndarray
        Time vector.
    tremor : np.ndarray
        Normalized tremor signal in [-1, 1].
    ground_truth : np.ndarray
        True class label for each time point.
    metadata : dict
        Tremor generation parameters.
    """
    total_duration = max(p[1] for p in phases)
    t = np.linspace(0, total_duration, int(total_duration * sampling_rate))

    # Parkinson tremor parameters
    base_freq = np.random.uniform(4.0, 6.0)
    rest_amplitude = np.random.uniform(0.15, 0.35)
    action_multiplier = np.random.uniform(1.5, 2.0)
    noise_std = 0.04

    # Basic tremor: fundamental + harmonic + noise
    tremor = rest_amplitude * np.sin(2 * np.pi * base_freq * t)
    tremor += rest_amplitude * 0.3 * np.sin(4 * np.pi * base_freq * t)
    tremor += noise_std * np.random.randn(len(t))

    # Ground truth labels (default: rest)
    ground_truth = np.full(len(t), 4, dtype=np.int64)

    # Amplify tremor during active movement phases
    for start, end, class_id, is_action in phases:
        mask = (t >= start) & (t < end)
        ground_truth[mask] = class_id
        if is_action:
            tremor[mask] *= action_multiplier

    # Normalize to [-1, 1]
    max_abs = max(abs(tremor.max()), abs(tremor.min()))
    if max_abs > 0:
        tremor = tremor / max_abs

    metadata = {
        "base_frequency": base_freq,
        "rest_amplitude": rest_amplitude,
        "action_multiplier": action_multiplier,
        "total_duration": total_duration,
    }
    return t, tremor, ground_truth, metadata
