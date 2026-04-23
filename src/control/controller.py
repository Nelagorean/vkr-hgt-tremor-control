"""
Adaptive manipulator controller.

Selects compensation profile based on HGT-predicted motor intention,
then computes servo commands considering current tremor intensity.
Also includes utility to simulate HGT predictions with realistic error rate.
"""

import numpy as np

from .profiles import COMPENSATION_PROFILES


class AdaptiveManipulatorController:
    """
    Class-aware tremor compensation controller.

    Unlike fixed-gain compensation, this controller selects an active profile
    from COMPENSATION_PROFILES based on the HGT-predicted class, making the
    system adapt its strategy to the patient's intention.
    """

    def __init__(self, compensation_profiles=None, max_servo_angle=180):
        self.profiles = compensation_profiles or COMPENSATION_PROFILES
        self.max_servo_angle = max_servo_angle

    def compute_control_action(self, raw_tremor, predicted_class):
        """
        Compute servo command for one time step.

        Parameters
        ----------
        raw_tremor : float
            Instantaneous tremor value from accelerometer (normalized).
        predicted_class : int
            HGT-predicted motor intention (0..4).

        Returns
        -------
        dict with:
          compensation_factor : final C_final coefficient
          servo_angle         : servo angle in degrees
          filtered_command    : tremor-compensated command
          active_profile      : name of active profile
          predicted_class     : input class
        """
        profile = self.profiles[predicted_class]
        tremor_intensity = abs(raw_tremor)

        # C_final = min(max(base + g_int * |tau|, 0.1), max_factor)
        final_factor = profile["base"] + profile["intensity_gain"] * tremor_intensity
        final_factor = min(max(final_factor, 0.1), profile["max_factor"])

        servo_angle = int(final_factor * self.max_servo_angle)
        filtered_command = raw_tremor * (1 - final_factor)

        return {
            "compensation_factor": final_factor,
            "servo_angle": servo_angle,
            "filtered_command": filtered_command,
            "active_profile": profile["name"],
            "predicted_class": predicted_class,
        }


def simulate_hgt_prediction(true_class, accuracy=0.933, n_classes=5):
    """
    Simulate HGT prediction with empirically measured accuracy.

    With probability `accuracy` returns the true class,
    otherwise returns a random other class.
    """
    if np.random.random() < accuracy:
        return true_class
    wrong_classes = [c for c in range(n_classes) if c != true_class]
    return int(np.random.choice(wrong_classes))
