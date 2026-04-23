"""
Synthetic EEG signal generator with subject variability and realistic artifacts.

Calibrated on PhysioNet EEG Motor Movement/Imagery Dataset characteristics.
Generates 22-channel EEG recordings following the 10-20 electrode placement system
at 160 Hz sampling rate for 5 motor command classes.
"""

import numpy as np


class PhysioNetSignalGenerator:
    """
    Generates synthetic EEG signals for 5 motor command classes with:
      - 25 virtual subjects (individual variability profiles)
      - 5 types of realistic EEG artifacts
      - Physiologically motivated spatial patterns for each motor class
    """

    MOVEMENT_CLASSES = {
        0: "Hand Close",      # Сжатие
        1: "Hand Open",       # Разжатие
        2: "Rotate Right",    # Поворот вправо
        3: "Rotate Left",     # Поворот влево
        4: "Rest",            # Покой
    }

    def __init__(self, sampling_rate=160, duration=2.0, n_channels=22,
                 n_subjects=25, random_seed=42):
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.n_samples = int(sampling_rate * duration)
        self.n_channels = n_channels
        self.n_subjects = n_subjects
        np.random.seed(random_seed)

        # Spatial patterns per class, range [0.15, 0.85]
        # Values represent spatial distribution of motor activity across channels
        self.spatial_patterns = {
            0: [0.85, 0.78, 0.71, 0.64, 0.57, 0.50, 0.43, 0.36, 0.29, 0.22, 0.15,
                0.22, 0.29, 0.36, 0.43, 0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.50],
            1: [0.15, 0.22, 0.29, 0.36, 0.43, 0.50, 0.57, 0.64, 0.71, 0.78, 0.85,
                0.85, 0.78, 0.71, 0.64, 0.57, 0.50, 0.43, 0.36, 0.29, 0.22, 0.15],
            2: [0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.78, 0.71, 0.64, 0.57, 0.50,
                0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.78, 0.71, 0.64, 0.57, 0.50],
            3: [0.50, 0.43, 0.36, 0.29, 0.22, 0.15, 0.22, 0.29, 0.36, 0.43, 0.50,
                0.50, 0.43, 0.36, 0.29, 0.22, 0.15, 0.22, 0.29, 0.36, 0.43, 0.50],
            4: [0.10] * 22,
        }

        self.subject_profiles = self._generate_subject_profiles()

    def _generate_subject_profiles(self):
        """Create individual parameter profiles for virtual subjects."""
        profiles = []
        for _ in range(self.n_subjects):
            profile = {
                "channel_gain":   np.random.normal(1.0, 0.12, self.n_channels).clip(0.7, 1.3),
                "channel_offset": np.random.normal(0.0, 0.04, self.n_channels),
                "noise_level":    np.random.uniform(0.18, 0.30),
                "tremor_gain":    np.random.uniform(0.7, 1.3),
                "alpha_peak_freq": np.random.uniform(9.0, 12.0),
                "baseline_drift_amp": np.random.uniform(0.0, 0.10),
            }
            profiles.append(profile)
        return profiles

    # ----- Base rhythms -----

    def _alpha(self, t, amplitude=0.5, peak_freq=None):
        freq = peak_freq if peak_freq is not None else np.random.uniform(8, 13)
        return amplitude * np.sin(2 * np.pi * freq * t)

    def _beta(self, t, amplitude=0.3):
        return amplitude * np.sin(2 * np.pi * np.random.uniform(13, 30) * t)

    def _theta(self, t, amplitude=0.2):
        return amplitude * np.sin(2 * np.pi * np.random.uniform(4, 8) * t)

    def _add_tremor(self, signal, intensity=0.25):
        t = np.linspace(0, self.duration, self.n_samples)
        tremor_freq = np.random.uniform(4, 7)
        modulation = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
        return signal + intensity * modulation * np.sin(2 * np.pi * tremor_freq * t)

    # ----- EEG Artifacts -----

    def _add_eye_blink(self, signals):
        """Eye blink: low-freq spike on frontal channels."""
        t = np.linspace(0, self.duration, self.n_samples)
        for _ in range(np.random.randint(1, 3)):
            center = np.random.uniform(0.2, self.duration - 0.2)
            width = np.random.uniform(0.15, 0.35)
            amp = np.random.uniform(0.4, 0.8)
            blink = amp * np.exp(-((t - center) ** 2) / (2 * (width / 3) ** 2))
            for ch in range(min(6, self.n_channels)):
                signals[ch] += blink * (1.0 - ch * 0.15)
        return signals

    def _add_muscle_artifact(self, signals):
        """EMG: high-frequency noise burst on random channels."""
        t = np.linspace(0, self.duration, self.n_samples)
        n_affected = np.random.randint(1, 3)
        channels = np.random.choice(self.n_channels, n_affected, replace=False)
        burst_start = np.random.uniform(0, self.duration - 0.3)
        burst_duration = np.random.uniform(0.3, 1.0)
        mask = ((t >= burst_start) & (t <= burst_start + burst_duration)).astype(float)
        for ch in channels:
            emg = np.random.randn(self.n_samples) * np.random.uniform(0.2, 0.4)
            emg *= np.sin(2 * np.pi * np.random.uniform(25, 42) * t)
            signals[ch] += emg * mask
        return signals

    def _add_line_noise(self, signals, freq=50.0):
        """Power line interference at 50 Hz on all channels."""
        t = np.linspace(0, self.duration, self.n_samples)
        amplitude = np.random.uniform(0.05, 0.15)
        signals += amplitude * np.sin(2 * np.pi * freq * t + np.random.uniform(0, 2 * np.pi))
        return signals

    def _add_baseline_drift(self, signals, amp):
        """Slow baseline drift (<0.5 Hz)."""
        if amp <= 0:
            return signals
        t = np.linspace(0, self.duration, self.n_samples)
        for ch in range(self.n_channels):
            freq = np.random.uniform(0.1, 0.5)
            phase = np.random.uniform(0, 2 * np.pi)
            signals[ch] += amp * np.sin(2 * np.pi * freq * t + phase)
        return signals

    def _add_electrode_pop(self, signals):
        """Sharp voltage spike on a single channel."""
        ch = np.random.randint(0, self.n_channels)
        pop_sample = np.random.randint(10, self.n_samples - 10)
        pop_amp = np.random.uniform(0.5, 1.0) * np.random.choice([-1, 1])
        decay_length = np.random.randint(15, 40)
        for i in range(min(decay_length, self.n_samples - pop_sample)):
            signals[ch, pop_sample + i] += pop_amp * np.exp(-i / (decay_length / 3))
        return signals

    # ----- Main generation -----

    def generate_sample(self, movement_class, subject_id, add_tremor=True):
        """Generate a single EEG epoch for given class and subject."""
        t = np.linspace(0, self.duration, self.n_samples)
        pattern = np.array(self.spatial_patterns[movement_class])
        profile = self.subject_profiles[subject_id]

        subject_pattern = pattern * profile["channel_gain"] + profile["channel_offset"]
        subject_pattern = subject_pattern.clip(0.0, 1.5)

        signals = []
        for ch in range(self.n_channels):
            p = subject_pattern[ch]
            base = (self._alpha(t, amplitude=0.3 * p, peak_freq=profile["alpha_peak_freq"])
                    + self._beta(t, amplitude=0.4)
                    + self._theta(t, amplitude=0.15))
            if movement_class != 4:
                base += 0.5 * p * self._beta(t, amplitude=0.5)

            signal = base + np.random.randn(self.n_samples) * profile["noise_level"]
            if add_tremor and movement_class != 4:
                intensity = np.random.uniform(0.15, 0.35) * profile["tremor_gain"]
                signal = self._add_tremor(signal, intensity=intensity)
            signals.append(signal)

        signals = np.array(signals)

        # Apply artifacts with realistic probabilities
        if np.random.random() < 0.20:
            signals = self._add_eye_blink(signals)
        if np.random.random() < 0.15:
            signals = self._add_muscle_artifact(signals)
        if np.random.random() < 0.50:
            signals = self._add_line_noise(signals, freq=50.0)
        signals = self._add_baseline_drift(signals, amp=profile["baseline_drift_amp"])
        if np.random.random() < 0.03:
            signals = self._add_electrode_pop(signals)

        return signals, movement_class

    def generate_dataset(self, samples_per_class=60, tremor_probability=0.5):
        """
        Generate full dataset.

        Returns
        -------
        X : np.ndarray, shape (n_samples, n_channels, n_time)
            EEG epochs
        y : np.ndarray, shape (n_samples,)
            Class labels
        tremor_info : list of int
            1 if sample contains tremor, 0 otherwise
        subject_ids : np.ndarray
            Virtual subject ID per sample (for LOSO cross-validation)
        """
        X, y, tremor_info, subject_ids = [], [], [], []

        print(f"\nGenerating {samples_per_class * 5} samples "
              f"({self.n_subjects} virtual subjects)...")
        for class_id in range(5):
            print(f"  Class '{self.MOVEMENT_CLASSES[class_id]}'...")
            for _ in range(samples_per_class):
                subj = np.random.randint(0, self.n_subjects)
                add_tremor = np.random.random() < tremor_probability
                signals, label = self.generate_sample(
                    class_id, subject_id=subj, add_tremor=add_tremor
                )
                X.append(signals)
                y.append(class_id)
                tremor_info.append(1 if add_tremor else 0)
                subject_ids.append(subj)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)
        subject_ids = np.array(subject_ids, dtype=np.int64)

        print(f"\n[OK] Generated {X.shape[0]} samples")
        print(f"     Samples with tremor: {np.sum(tremor_info)} "
              f"({100 * np.mean(tremor_info):.1f}%)")
        print(f"     Unique subjects: {len(np.unique(subject_ids))}")
        return X, y, tremor_info, subject_ids
