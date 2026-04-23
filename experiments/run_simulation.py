"""
Adaptive controller simulation.

Simulates 15-second session with 5 motor phases (3 seconds each).
Uses empirical HGT accuracy to inject realistic classifier errors.

Usage:
    python experiments/run_simulation.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.tremor_generator import generate_tremor_signal_multiphase
from src.control.controller import AdaptiveManipulatorController, simulate_hgt_prediction
from src.control.profiles import COMPENSATION_PROFILES


# Empirical accuracy of HGT on test set (from full_pipeline.py)
HGT_ACCURACY = 0.9333

# Session scenario: 5 phases × 3 seconds each
# (start_time, end_time, class_id, is_action)
PHASES = [
    (0.0,  3.0, 4, False),   # Rest
    (3.0,  6.0, 0, True),    # Hand Close
    (6.0,  9.0, 1, True),    # Hand Open
    (9.0, 12.0, 2, True),    # Rotate Right
    (12.0, 15.0, 3, True),   # Rotate Left
]

CLASS_NAMES = {
    0: "HandClose", 1: "HandOpen",
    2: "RotateR",   3: "RotateL", 4: "Rest",
}


def main():
    print("\n[1/3] Generating tremor signal...")
    np.random.seed(42)
    t, tremor, ground_truth, metadata = generate_tremor_signal_multiphase(
        PHASES, sampling_rate=100
    )
    print(f"  Base freq: {metadata['base_frequency']:.2f} Hz")
    print(f"  Rest amplitude: {metadata['rest_amplitude']:.3f}")
    print(f"  Duration: {metadata['total_duration']:.1f} s")
    print(f"  Using HGT accuracy: {HGT_ACCURACY:.4f}")

    # Pre-compute prediction points and expected error positions
    prediction_points = [i for i in range(0, len(t), 10) if i % 25 == 0]
    n_predictions = len(prediction_points)
    n_errors_expected = int(round(n_predictions * (1 - HGT_ACCURACY)))
    error_indices = set(np.random.choice(n_predictions, n_errors_expected, replace=False))
    print(f"\n  Total HGT predictions: {n_predictions}")
    print(f"  Injected errors (at accuracy {HGT_ACCURACY}): {n_errors_expected}")

    # ---------------- Run simulation ----------------

    print("\n[2/3] Running controller simulation...")
    controller = AdaptiveManipulatorController(
        compensation_profiles=COMPENSATION_PROFILES, max_servo_angle=180,
    )

    results = []
    prediction_counter = 0
    current_prediction = 4  # start with 'Rest'

    for i in range(0, len(t), 10):  # 100 ms control step
        current_time = t[i]
        current_tremor = tremor[i]
        true_class = int(ground_truth[i])

        # HGT issues new prediction every 250 ms
        if i % 25 == 0:
            if prediction_counter in error_indices:
                wrong_classes = [c for c in range(5) if c != true_class]
                current_prediction = int(np.random.choice(wrong_classes))
            else:
                current_prediction = true_class
            prediction_counter += 1

        action = controller.compute_control_action(current_tremor, current_prediction)

        results.append({
            "time": current_time,
            "raw_tremor": current_tremor,
            "compensation": action["compensation_factor"],
            "filtered": action["filtered_command"],
            "servo_angle": action["servo_angle"],
            "true_class": true_class,
            "predicted_class": current_prediction,
            "is_correct": current_prediction == true_class,
        })

    # ---------------- Statistics per class ----------------

    print("\n[3/3] Compensation statistics per class:")
    print(f"  {'Class':<12} | {'N':<4} | {'C_final':<9} | {'Angle':<8} | "
          f"{'Efficiency':<10} | {'HGT Correct':<12}")
    print("  " + "-" * 72)

    for class_id in range(5):
        subset = [r for r in results if r["true_class"] == class_id]
        if not subset:
            continue
        n = len(subset)
        avg_comp = np.mean([r["compensation"] for r in subset])
        avg_angle = np.mean([r["servo_angle"] for r in subset])
        efficiency = np.mean([
            abs(r["raw_tremor"] - r["filtered"]) / (abs(r["raw_tremor"]) + 1e-6) * 100
            for r in subset
        ])
        correct_pct = 100 * np.mean([r["is_correct"] for r in subset])
        print(f"  {CLASS_NAMES[class_id]:<12} | {n:<4} | {avg_comp:<9.3f} | "
              f"{avg_angle:<8.1f} | {efficiency:<10.1f}% | {correct_pct:<12.1f}%")

    total_correct = 100 * np.mean([r["is_correct"] for r in results])
    overall_eff = np.mean([
        abs(r["raw_tremor"] - r["filtered"]) / (abs(r["raw_tremor"]) + 1e-6) * 100
        for r in results
    ])
    print("  " + "-" * 72)
    print(f"  {'TOTAL':<12} | {len(results):<4} | {'-':<9} | {'-':<8} | "
          f"{overall_eff:<10.1f}% | {total_correct:<12.1f}%")


if __name__ == "__main__":
    main()
