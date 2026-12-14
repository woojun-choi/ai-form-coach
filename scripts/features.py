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


def lengthen(clip, n):
    """Indices to build windows of n x 30 frames from consecutive 30-frame windows.

    With stride 15, windows i and i+2 of the same clip are back to back, so
    concatenating i, i+2, ..., i+2(n-1) gives a gap-free window n times longer.
    clip: clip id of every 30-frame window (windows of a clip are consecutive).
    Returns an (M, n) index array; row k = the windows to concatenate.
    """
    rows = []
    for i in range(len(clip)):
        last = i + 2 * (n - 1)
        if last < len(clip) and clip[last] == clip[i]:
            rows.append([i + 2 * j for j in range(n)])
    return np.asarray(rows, dtype=int).reshape(-1, n)


def join_windows(X, rows):
    """X: (N, 30, ...) windows, rows from lengthen() -> (M, 30 n, ...)."""
    return np.concatenate([X[rows[:, j]] for j in range(rows.shape[1])], axis=1)


# ------------------------------------------------ synthetic mistakes (training only)
def _rotate(points, center, axis, angle):
    """Rodrigues rotation of points (..., 3) about `axis` (3,) through `center` (3,)."""
    k = axis / (np.linalg.norm(axis) + 1e-8)
    v = points - center
    cos, sin = np.cos(angle), np.sin(angle)
    return center + v * cos + np.cross(k, v) * sin + np.outer((v @ k), k).reshape(v.shape) * (1 - cos)


def _frame_axes(w):
    """Per-window lateral (left->right hip) and facing direction, both horizontal."""
    lat = (w[:, R_HIP] - w[:, L_HIP]).mean(0)
    lat[1] = 0
    lat /= np.linalg.norm(lat) + 1e-8
    face = (w[:, NOSE] - (w[:, L_SH] + w[:, R_SH]) / 2).mean(0)
    face[1] = 0
    face -= (face @ lat) * lat
    face /= np.linalg.norm(face) + 1e-8
    return lat, face


def _knee_cave(w, knees, strength):
    lat, _ = _frame_axes(w)
    hip_w = np.linalg.norm(w[:, R_HIP] - w[:, L_HIP], axis=-1)
    out = w.copy()
    for knee, hip, ank, sign in [(L_KNEE, L_HIP, L_ANK, 1), (R_KNEE, R_HIP, R_ANK, -1)]:
        if knee not in knees:
            continue
        flex = np.clip((180 - _angle(w[:, hip], w[:, knee], w[:, ank])) / 90, 0, 1)
        out[:, knee] += sign * lat * (strength * hip_w * flex)[:, None]
    return out


def synthesize_mistake(w, exercise, rng):
    """Turn a CORRECT window (T, 33, 3; world coords, y up) into a plausible
    version of that exercise's mistake by moving the joints that define it."""
    hip = (w[:, L_HIP] + w[:, R_HIP]) / 2
    sh = (w[:, L_SH] + w[:, R_SH]) / 2
    torso = np.linalg.norm(sh - hip, axis=-1).mean()
    upper = np.arange(0, 23)  # head, shoulders, arms, hands
    if exercise == "squat":                      # both knees collapse inward
        return _knee_cave(w, (L_KNEE, R_KNEE), rng.uniform(0.4, 0.8))
    if exercise == "bss":                        # front knee (foot on the floor) caves in
        front = L_KNEE if w[:, L_ANK, 1].mean() < w[:, R_ANK, 1].mean() else R_KNEE
        return _knee_cave(w, (front,), rng.uniform(0.4, 0.8))
    if exercise == "pushup":                     # hips sag toward the floor
        out = w.copy()
        d = rng.uniform(0.15, 0.35) * torso
        out[:, [L_HIP, R_HIP], 1] -= d
        out[:, [L_KNEE, R_KNEE], 1] -= d / 2
        return out
    lat, _ = _frame_axes(w)
    # anterior (chest-side) direction of the trunk: nose offset minus its trunk component
    trunk = (sh - hip).mean(0)
    trunk /= np.linalg.norm(trunk) + 1e-8
    ant = (w[:, NOSE] - sh).mean(0)
    ant -= (ant @ trunk) * trunk
    ant /= np.linalg.norm(ant) + 1e-8

    def bend(pivot, angle, toward):
        """rotate the upper body about `pivot` so the shoulders move along `toward`"""
        c, s0 = pivot.mean(0), sh.mean(0)
        sign = 1 if (_rotate(s0, c, lat, angle) - s0) @ toward > 0 else -1
        out = w.copy()
        for t in range(len(w)):
            out[t, upper] = _rotate(w[t, upper], pivot[t], lat, sign * angle)
        return out

    if exercise == "ohp":                        # upper body leans back (lumbar arch)
        return bend(hip, np.radians(rng.uniform(10, 22)), -ant)
    if exercise == "deadlift":                   # upper back rounds: shoulders curl toward the chest side
        return bend(hip + 0.45 * (sh - hip), np.radians(rng.uniform(15, 30)), ant)
    raise ValueError(exercise)
