"""Shared feature code.

The SAME functions are used for public training data, your own test data, and
the live controller. If these ever diverge you are measuring a pipeline
mismatch, not generalization.

Two feature families:
  * pose   - one frame -> hand shape (63 floats)          [HaGRIDv2]
  * motion - ~1 s of frames -> swipe / zoom trajectory    [Jester, IPN Hand]
"""
import numpy as np

FEATURE_VERSION = 3  # v3: full-landmark motion features (see motion_features)
N_LANDMARKS = 21
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9

# Motion windows are defined in SECONDS and resampled to a fixed rate, so a
# 12 fps dataset (Jester) and a 30 fps webcam produce comparable features.
MOTION_WINDOW_S = 1.0
MOTION_HZ = 12
MOTION_POINTS = int(round(MOTION_WINDOW_S * MOTION_HZ)) + 1   # 13
MAX_GAP_S = 0.25          # longest tracking dropout we interpolate over


# --------------------------------------------------------------------------
# Pose features
# --------------------------------------------------------------------------
def _to_pixels(landmarks, img_w, img_h):
    pts = np.asarray(landmarks, dtype=np.float32).reshape(N_LANDMARKS, 3).copy()
    pts[:, 0] *= img_w
    pts[:, 1] *= img_h
    pts[:, 2] *= img_w        # MediaPipe z is on roughly the same scale as x
    return pts


def pose_features(landmarks, handedness, img_w, img_h):
    """21 MediaPipe landmarks -> position/scale/hand-invariant vector (63,).

    Left hands are mirrored so every hand looks like a right hand.
    Returns None if the hand is degenerate.
    """
    pts = _to_pixels(landmarks, img_w, img_h)
    pts -= pts[WRIST]
    if handedness == "Left":
        pts[:, 0] *= -1
    scale = np.linalg.norm(pts[MIDDLE_MCP, :2])
    if scale < 1e-6:
        return None
    return (pts / scale).reshape(-1).astype(np.float32)


def augment_pose(X, rng, copies=2, max_rot_deg=15.0, scale_jitter=0.08, noise=0.02):
    """Small in-plane rotations, scale jitter and point noise (pose only)."""
    out = [X]
    pts = X.reshape(len(X), N_LANDMARKS, 3)
    for _ in range(copies):
        theta = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, size=len(X)))
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        p = pts.copy()
        x, y = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0] = c * x - s * y
        p[..., 1] = s * x + c * y
        p *= rng.uniform(1 - scale_jitter, 1 + scale_jitter, size=(len(X), 1, 1))
        p += rng.normal(0, noise, size=p.shape)
        out.append(p.reshape(len(X), -1).astype(np.float32))
    return np.concatenate(out)


# --------------------------------------------------------------------------
# Motion features
# --------------------------------------------------------------------------
PALM_IDX = [0, 5, 9, 13, 17]          # wrist + finger MCPs
TIP_IDX = [4, 8, 12, 16, 20]
INDEX_MCP, PINKY_MCP, MIDDLE_TIP = 5, 17, 12
N_BASE = 4                            # [wrist_x, wrist_y, scale, pinch] columns of a sample


def motion_sample(landmarks, img_w, img_h):
    """One frame -> 4 + 63 floats:
    [wrist_x_px, wrist_y_px, hand_scale_px, pinch_px] + 21 landmarks (x_px, y_px, z_px).

    The first 4 columns (the v2 sample) drive window selection (motion_activity);
    the landmarks feed motion_features. Motion uses raw IMAGE-space direction
    (no mirroring), so live frames must be fed to MediaPipe un-flipped, exactly
    like the training videos.
    """
    pts = _to_pixels(landmarks, img_w, img_h)
    scale = np.linalg.norm(pts[MIDDLE_MCP, :2] - pts[WRIST, :2])
    pinch = np.linalg.norm(pts[THUMB_TIP, :2] - pts[INDEX_TIP, :2])
    return np.concatenate([[pts[WRIST, 0], pts[WRIST, 1], scale, pinch],
                           pts.reshape(-1)]).astype(np.float32)


def resample_window(times, samples, t_end, window_s=MOTION_WINDOW_S,
                    hz=MOTION_HZ, max_gap_s=MAX_GAP_S):
    """Interpolate an irregular track onto a fixed time grid ending at t_end.

    times   : (n,) seconds, increasing (frames with no hand simply missing)
    samples : (n, d) from motion_sample
    Returns (round(window_s * hz) + 1, d) - MOTION_POINTS for the default
    window - or None if the window isn't covered well enough.
    """
    times = np.asarray(times, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.float32)
    t0 = t_end - window_s
    m = (times >= t0 - max_gap_s) & (times <= t_end + 1e-9)
    t, s = times[m], samples[m]
    if len(t) < 3:
        return None
    if t[0] > t0 + max_gap_s or t[-1] < t_end - max_gap_s:
        return None
    if np.max(np.diff(t)) > max_gap_s:
        return None
    grid = t0 + np.arange(int(round(window_s * hz)) + 1) / hz
    return np.stack([np.interp(grid, t, s[:, k]) for k in range(s.shape[1])],
                    axis=1).astype(np.float32)


# Names of the summary block at the end of the v3 feature vector (tests, analysis).
MOTION_SUMMARY_NAMES = [
    "palm_net_x", "palm_net_y", "palm_path", "palm_straight",
    "index_net_x", "index_net_y", "index_path", "index_straight",
    "index_rel_net_x", "index_rel_net_y", "index_rel_path", "index_rel_straight",
    "palm_peak_speed", "index_peak_speed", "index_rel_peak_speed", "palm_motion_time",
    "open_net", "open_range", "open_start",
    "spread_net", "spread_max", "spread_min", "spread_start",
    "pinch_net", "pinch_max", "pinch_min", "pinch_start",
    "rot_net", "rot_range", "size_range", "facing_mean", "facing_range",
]


def _speed(xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=1) * MOTION_HZ      # hand-lengths / s


def _path_stats(d):
    path = np.linalg.norm(np.diff(d, axis=0), axis=1).sum()
    # straightness floor of 0.05 hand-lengths: no movement -> ~0, not 0/0 noise
    return [d[-1, 0], d[-1, 1], path, np.linalg.norm(d[-1]) / (path + 0.05)]


def motion_features(window):
    """(MOTION_POINTS, 67) resampled window -> v3 feature vector.

    Units: hand-lengths (median wrist->middle-MCP length over the window),
    seconds and radians, so camera distance, resolution and frame rate drop out.
    Per time step (13): image trajectories of wrist, palm centre, index and
    middle fingertips (relative to window start); index/middle tips relative to
    the wrist; hand openness; thumb-index-middle spread; pinch change; in-plane
    rotation; apparent hand size; palm facing; speed profiles. Then a summary.
    """
    base = window[:, :N_BASE]
    scale = float(np.median(base[:, 2]))
    if scale < 1e-6:
        return None
    P = window[:, N_BASE:].reshape(len(window), N_LANDMARKS, 3).astype(np.float64) / scale
    xy = P[:, :, :2]
    wrist, palm = xy[:, WRIST], xy[:, PALM_IDX].mean(1)
    idx_tip, mid_tip = xy[:, INDEX_TIP], xy[:, MIDDLE_TIP]

    traj = [a - a[0] for a in (wrist, palm, idx_tip, mid_tip)]          # image motion
    rel = [idx_tip - wrist, mid_tip - wrist]                             # finger flick
    openness = np.linalg.norm(xy[:, TIP_IDX] - palm[:, None], axis=2).mean(1)
    tri = xy[:, [THUMB_TIP, INDEX_TIP, MIDDLE_TIP]]                      # zoom = 3-finger spread
    spread = (np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1) + np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
              + np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1)) / 3
    pinch = np.linalg.norm(xy[:, THUMB_TIP] - xy[:, INDEX_TIP], axis=1)
    v = xy[:, MIDDLE_MCP] - wrist                                        # in-plane rotation
    ang = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    rot = ang - ang[0]
    size = base[:, 2] / scale                                            # foreshortening
    n = np.cross(P[:, INDEX_MCP] - P[:, WRIST], P[:, PINKY_MCP] - P[:, WRIST])
    facing = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-9)        # 1 = palm to camera
    sp_palm, sp_idx, sp_rel = _speed(palm), _speed(idx_tip), _speed(rel[0])

    summary = np.array(
        _path_stats(traj[1]) + _path_stats(traj[2]) + _path_stats(rel[0] - rel[0][0])
        + [sp_palm.max(), sp_idx.max(), sp_rel.max(),
           # speed-weighted mean time of palm motion (s from window start; 0.5 = centred)
           float((np.arange(len(sp_palm)) + 0.5) @ sp_palm / (sp_palm.sum() + 1e-6)) / MOTION_HZ,
           openness[-1] - openness[0], np.ptp(openness), openness[0],
           spread[-1] - spread[0], spread.max() - spread[0], spread.min() - spread[0], spread[0],
           pinch[-1] - pinch[0], pinch.max() - pinch[0], pinch.min() - pinch[0], pinch[0],
           rot[-1], np.ptp(rot), np.ptp(size), facing.mean(), np.ptp(facing)])
    seq = np.concatenate([t.ravel() for t in traj] + [r.ravel() for r in rel]
                         + [openness, spread - spread[0], pinch - pinch[0], rot, size, facing,
                            sp_palm, sp_idx, sp_rel])
    return np.concatenate([seq, summary]).astype(np.float32)


def motion_summary(features):
    """Named view of the summary block of a motion feature vector."""
    return dict(zip(MOTION_SUMMARY_NAMES, features[-len(MOTION_SUMMARY_NAMES):]))


def motion_activity(window):
    """Scalar 'how much is happening' - picks the gesture part of a clip.

    Deliberately uses only the base columns with the v2 formula (wrist path +
    3 x pinch range), so window selection does not change with the features.
    """
    base = window[:, :N_BASE]
    scale = float(np.median(base[:, 2]))
    if scale < 1e-6:
        return -1.0
    xy = (base[:, :2] - base[0, :2]) / scale
    path = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    pinch = base[:, 3] / np.maximum(base[:, 2], 1e-6)
    dpinch = pinch - pinch[0]
    return float(path + 3.0 * (dpinch.max() - dpinch.min()))
