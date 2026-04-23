"""
Compensation profiles for the adaptive manipulator controller.

Each profile defines three parameters:
  - base:       baseline compensation coefficient (when tremor intensity = 0)
  - g_int:      sensitivity coefficient (linear response to |tremor|)
  - max_factor: upper bound on C_final (prevents over-compensation)

Physiological rationale:
  - Rest (class 4):         any movement is involuntary, aggressive filtering
  - Hand open/close (0,1):  fine motor, moderate filtering to preserve intent
  - Rotate left/right (2,3): large voluntary movement, gentle filtering
"""


COMPENSATION_PROFILES = {
    0: {  # Hand Close (Сжатие)
        "name": "Hand Close",
        "base": 0.70,
        "intensity_gain": 0.8,
        "max_factor": 0.92,
    },
    1: {  # Hand Open (Разжатие)
        "name": "Hand Open",
        "base": 0.70,
        "intensity_gain": 0.8,
        "max_factor": 0.92,
    },
    2: {  # Rotate Right (Поворот вправо)
        "name": "Rotate Right",
        "base": 0.55,
        "intensity_gain": 0.6,
        "max_factor": 0.85,
    },
    3: {  # Rotate Left (Поворот влево)
        "name": "Rotate Left",
        "base": 0.55,
        "intensity_gain": 0.6,
        "max_factor": 0.85,
    },
    4: {  # Rest (Покой)
        "name": "Rest",
        "base": 0.85,
        "intensity_gain": 1.2,
        "max_factor": 0.98,
    },
}
