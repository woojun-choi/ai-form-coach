"""Input representations used in the experiments.

All functions take a keypoint window of shape (T, 33, 3) (MediaPipe world
coordinates, y up) and return a (T, F) float32 array.

  raw     : the 99 coordinates as they come out of MediaPipe (baseline input)
  norm    : body-centred coordinates - hip centre at the origin, scaled by
            torso length, rotated so the hips face the same direction
            -> removes person size and camera direction
  angles  : joint angles + form-specific measures (knee spacing, trunk lean,
            body line), the quantities a coach looks at
  norm+angles : concatenation of the two
"""
import numpy as np

# MediaPipe BlazePose indices
NOSE = 0
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

# left/right swap used for mirror augmentation
MIRROR = np.arange(33)
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]:
    MIRROR[a], MIRROR[b] = b, a


def _angle(a, b, c):
    """Angle ABC in degrees for arrays of shape (T, 3)."""
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def normalize(seq):
    """Hip-centred, torso-length scaled, yaw-aligned copy of seq (T, 33, 3)."""
    seq = seq.astype(np.float64).copy()
    hip = (seq[:, L_HIP] + seq[:, R_HIP]) / 2
    sh = (seq[:, L_SH] + seq[:, R_SH]) / 2
    seq -= hip[:, None]
    torso = np.linalg.norm(sh - hip, axis=-1).mean()
    seq /= torso + 1e-8

    # rotate about the vertical (y) axis so the mean hip line points along +x
    hip_vec = (seq[:, R_HIP] - seq[:, L_HIP]).mean(0)
    yaw = np.arctan2(hip_vec[2], hip_vec[0])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return seq @ rot.T


def angle_features(seq):
    """Coach-style measures per frame -> (T, 16)."""
    p = seq
    hip = (p[:, L_HIP] + p[:, R_HIP]) / 2
    sh = (p[:, L_SH] + p[:, R_SH]) / 2
    ank = (p[:, L_ANK] + p[:, R_ANK]) / 2
    up = np.array([0.0, 1.0, 0.0])

    trunk = sh - hip
    trunk_lean = np.degrees(np.arccos(np.clip(
        trunk @ up / (np.linalg.norm(trunk, axis=-1) + 1e-8), -1, 1)))

    knee_w = np.linalg.norm(p[:, L_KNEE] - p[:, R_KNEE], axis=-1)
    ank_w = np.linalg.norm(p[:, L_ANK] - p[:, R_ANK], axis=-1)
    hip_w = np.linalg.norm(p[:, L_HIP] - p[:, R_HIP], axis=-1)

    feats = [
        _angle(p[:, L_HIP], p[:, L_KNEE], p[:, L_ANK]),     # knee flexion
        _angle(p[:, R_HIP], p[:, R_KNEE], p[:, R_ANK]),
        _angle(p[:, L_SH], p[:, L_HIP], p[:, L_KNEE]),      # hip flexion
        _angle(p[:, R_SH], p[:, R_HIP], p[:, R_KNEE]),
        _angle(p[:, L_SH], p[:, L_EL], p[:, L_WR]),         # elbow
        _angle(p[:, R_SH], p[:, R_EL], p[:, R_WR]),
        _angle(p[:, L_EL], p[:, L_SH], p[:, L_HIP]),        # shoulder
        _angle(p[:, R_EL], p[:, R_SH], p[:, R_HIP]),
        _angle(sh, hip, ank),                               # body line (push-up sag)
        _angle(p[:, NOSE], sh, hip),                        # head / upper back
        trunk_lean,                                         # trunk vs vertical
        knee_w / (ank_w + 1e-8),                            # knee cave (squat)
        knee_w / (hip_w + 1e-8),
        _angle(p[:, L_KNEE], p[:, L_ANK], p[:, L_FOOT]),    # ankle / shin
        _angle(p[:, R_KNEE], p[:, R_ANK], p[:, R_FOOT]),
        (p[:, L_WR, 1] + p[:, R_WR, 1]) / 2 - sh[:, 1],     # hands above shoulders
    ]
    out = np.stack(feats, -1)
    out[:, :11] /= 180.0
    out[:, 13:15] /= 180.0
    return out.astype(np.float32)


def make_features(window, kind):
    """window: (T, 33, 3) -> (T, F)."""
    T = len(window)
    if kind == "raw":
        return window.reshape(T, -1).astype(np.float32)
    norm = normalize(window)
    if kind == "norm":
        return norm.reshape(T, -1).astype(np.float32)
    if kind == "angles":
        return angle_features(norm)
    if kind == "norm+angles":
        return np.concatenate([norm.reshape(T, -1), angle_features(norm)], -1).astype(np.float32)
    raise ValueError(kind)


def mirror(window):
    """Left-right mirrored copy (x -> -x, left/right joints swapped)."""
    out = window[:, MIRROR].copy()
    out[..., 0] *= -1
    return out
