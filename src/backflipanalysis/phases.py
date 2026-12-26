import pandas as pd
import numpy as np

def detect_set(df_knee, min_flexion=30, tolerance=5, initial_frames=10):
    """
    Detects the beginning and end of the set phase.

    Returns:
        tuple: (set_start, set_end)
    """

    # Estimate standing knee angle
    initial_angle = df_knee["angle"].iloc[:initial_frames].median()

    # Angular velocity
    velocity = np.gradient(df_knee["angle"], df_knee["time"])

    # Local minima
    candidates = np.where(
        (velocity[:-1] < 0) & (velocity[1:] >= 0)
    )[0] + 1

    # First significant knee flexion
    for idx in candidates:

        flexion = initial_angle - df_knee["angle"].iloc[idx]

        if flexion >= min_flexion:

            set_end = int(df_knee["frame"].iloc[idx])

            # Last frame close to standing position
            standing = df_knee[
                (df_knee["frame"] < set_end) &
                (df_knee["angle"] >= initial_angle - tolerance)
            ]

            set_start = (
                int(standing["frame"].iloc[-1])
                if not standing.empty else None
            )

            return set_start, set_end

    return None, None



def detect_takeoff(df_foot, set_end, k=2, min_displacement=0.02, initial_frames=10):
    """
    Detects the end of the takeoff phase, defined as the first frame
    where both the heel and toe leave the ground.

    Input:
        - df_mp: a pd.DataFrame containing MediaPipe keypoints
        - set_end: frame corresponding to the end of the set
        - k: multiplier for the estimated noise
        - min_displacement: minimum vertical displacement
        - initial_frames: number of frames used to estimate ground position

    Outputs: int or None, frame corresponding to takeoff
    """

    toe_data = df_foot[df_foot["keypoint"] == "right_foot_index"].set_index("frame")["y"]
    heel_data = df_foot[df_foot["keypoint"] == "right_heel"].set_index("frame")["y"]

    # Ground reference
    toe = toe_data.iloc[:initial_frames].median()
    heel = heel_data.iloc[:initial_frames].median()

    # Noise estimation using MAD
    toe_noise = np.median(np.abs(toe_data.iloc[:initial_frames] - toe))
    heel_noise = np.median(np.abs(heel_data.iloc[:initial_frames] - heel))

    # Adaptive thresholds
    toe_threshold = max(k * toe_noise, min_displacement)
    heel_threshold = max(k * heel_noise, min_displacement)

    # Airborne detection
    toe_airborne = (toe - toe_data) > toe_threshold
    heel_airborne = (heel - heel_data) > heel_threshold

    airborne = toe_airborne & heel_airborne

    # First airborne frame after the set
    candidates = airborne[airborne & (airborne.index > set_end)]

    if not candidates.empty:
        return int(candidates.index[0])

    return None