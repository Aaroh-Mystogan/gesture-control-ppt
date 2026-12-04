"""Tests for the parts that don't need a camera or datasets.

  python -m pytest tests
"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import (MOTION_POINTS, motion_features, motion_sample,  # noqa: E402
                      motion_summary, pose_features, resample_window)
from gating import SWIPE_ACTIONS, Gate, GateConfig  # noqa: E402

RNG = np.random.default_rng(0)
HAND = RNG.uniform(0.3, 0.7, size=(21, 3)).astype(np.float32)


def fake_hand(cx, cy, size=0.1, pinch=0.5):
    """Hand centered at (cx, cy) normalized; pinch = thumb-index gap in hand-lengths."""
    lm = (HAND - 0.5) * size
    lm[:, 0] += cx
    lm[:, 1] += cy
    lm[0, :2] = [cx, cy]                      # wrist
    lm[9, :2] = [cx, cy - size]               # middle MCP -> scale = size
    lm[4, :2] = [cx + 0.2 * size, cy - 0.8 * size]
    lm[8, :2] = lm[4, :2] + [pinch * size, 0]
    return lm


def test_pose_invariant_to_position_scale_and_mirroring():
    a = pose_features(fake_hand(0.3, 0.4, 0.10), "Right", 640, 480)
    b = pose_features(fake_hand(0.6, 0.5, 0.15), "Right", 640, 480)
    assert a.shape == (63,)
    assert np.allclose(a[0::3], b[0::3], atol=1e-4)   # x
    assert np.allclose(a[1::3], b[1::3], atol=1e-4)   # y
    left = fake_hand(0.3, 0.4, 0.10)
    left[:, 0] = 0.6 - left[:, 0]              # mirror image of the same hand
    c = pose_features(left, "Left", 640, 480)
    assert np.allclose(a, c, atol=1e-4)


def track(fps, duration, fn):
    t = np.arange(0, duration, 1 / fps)
    return t, np.array([motion_sample(fn(tt), 640, 480) for tt in t])


def swipe(tt):        # moves right 0.3 of the frame between 0.2 s and 0.8 s
    x = 0.35 + 0.3 * np.clip((tt - 0.2) / 0.6, 0, 1)
    return fake_hand(x, 0.5)


def zoom(tt):         # pinch opens from touching to wide
    return fake_hand(0.5, 0.5, pinch=0.05 + 0.9 * np.clip(tt, 0, 1))


def test_frame_rate_independence():
    f12 = motion_features(resample_window(*track(12, 1.01, swipe), t_end=1.0))
    f30 = motion_features(resample_window(*track(30, 1.01, swipe), t_end=1.0))
    assert f12.shape == f30.shape
    assert np.abs(f12 - f30).max() < 0.3      # same gesture, same features


def test_swipe_and_zoom_signatures():
    sw = motion_features(resample_window(*track(30, 1.01, swipe), t_end=1.0))
    zm = motion_features(resample_window(*track(30, 1.01, zoom), t_end=1.0))
    s, z = motion_summary(sw), motion_summary(zm)
    assert s["palm_net_x"] > 1.5 and s["palm_straight"] > 0.9 and abs(s["pinch_net"]) < 0.05
    assert abs(s["rot_net"]) < 0.05 and abs(s["open_net"]) < 0.05
    assert z["pinch_net"] > 0.8 and z["spread_net"] > 0.3 and abs(z["palm_net_x"]) < 0.05


def test_gap_rejected():
    t, s = track(30, 1.01, swipe)
    keep = (t < 0.3) | (t > 0.7)               # 0.4 s dropout
    assert resample_window(t[keep], s[keep], 1.0) is None
    assert resample_window(t, s, 1.0).shape == (MOTION_POINTS, s.shape[1])


def run_gate(frames, cfg=None):
    g = Gate(cfg or GateConfig(motion_actions=dict(SWIPE_ACTIONS)))
    return [a for t, p, m in frames if (a := g.update(t, p, m))]


def test_swipe_fires_once_with_palm():
    frames = [(i / 30, ("palm", 0.95), ("swipe_left", 0.95)) for i in range(30)]
    assert run_gate(frames) == ["next"]       # cooldown blocks repeats


def test_swipe_blocked_without_palm():
    frames = [(i / 30, ("no_gesture", 0.9), ("swipe_left", 0.95)) for i in range(30)]
    assert run_gate(frames) == []
    cfg = GateConfig(use_pose_gate=False, motion_actions=dict(SWIPE_ACTIONS))
    assert run_gate(frames, cfg) == ["next"]  # ablation: gate off


def test_static_pose_needs_hold_and_latches():
    short = [(i / 30, ("fist", 0.95), ("none", 0.9)) for i in range(15)]   # 0.5 s
    assert run_gate(short) == []
    long = [(i / 30, ("fist", 0.95), ("none", 0.9)) for i in range(150)]   # 5 s
    assert run_gate(long) == ["erase"]                             # latched


def test_flickering_talking_hands_do_not_fire():
    labels = ["fist", "palm", "no_gesture", "like"]
    frames = [(i / 30, (labels[RNG.integers(4)], 0.85),
               (["none", "swipe_left", "zoom_in"][RNG.integers(3)], 0.85))
              for i in range(300)]
    # labels flip every frame, so 0.15 s of consistent motion almost never happens
    # (mechanism test: pinned to 0.8 / 0.15 s, independent of the chosen operating point)
    assert len(run_gate(frames, GateConfig(motion_threshold=0.8, motion_confirm_s=0.15))) <= 1


# ---------------- IPN Hand extraction helpers ----------------
from extract_ipn import gesture_windows, negative_windows, parse_annotations  # noqa: E402


def test_parse_annotations_with_and_without_header(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("video,label,id,t_start,t_end,frames\n"
                 "1CM1_1_R_#217,D0X,1,1,24,24\n"
                 "1CM1_1_R_#217,G05,8,25,60,36\n")
    rows = parse_annotations(p)
    assert rows == [{"video": "1CM1_1_R_#217", "label": "D0X", "start": 1, "end": 24},
                    {"video": "1CM1_1_R_#217", "label": "G05", "start": 25, "end": 60}]


def test_ipn_window_selection_finds_the_swipe():
    def fn(tt):  # still, then swipe between 3.0 and 3.5 s, then still
        return fake_hand(0.35 + 0.3 * np.clip((tt - 3.0) / 0.5, 0, 1), 0.5)
    t, s = track(30, 6.0, fn)
    ws = gesture_windows(t, s, 3.0, 3.5)
    assert len(ws) == 3
    assert motion_summary(motion_features(ws[0]))["palm_net_x"] > 1.5   # best window holds the swipe
    neg = negative_windows(t, s, 0.0, 2.9, random.Random(0))
    assert neg and all(abs(motion_summary(motion_features(w))["palm_net_x"]) < 0.05 for w in neg)


# ---------------- sharding + merging ----------------
import pytest  # noqa: E402

from extract_ipn import shard_slice  # noqa: E402
import merge_shards  # noqa: E402


@pytest.mark.parametrize("n_videos,k", [(200, 7), (200, 1), (10, 3), (5, 8), (0, 3)])
def test_shards_disjoint_and_cover_everything(n_videos, k):
    videos = [f"{random.Random(j).randint(1, 99)}CM{j}_x_R_#{j}" for j in range(n_videos)]
    random.Random(1).shuffle(videos)                    # input order must not matter
    shards = [shard_slice(videos, i, k) for i in range(1, k + 1)]
    flat = [v for s in shards for v in s]
    assert len(flat) == len(set(flat)) == n_videos      # disjoint, nothing lost
    assert set(flat) == set(videos)
    assert flat == sorted(videos)                       # concat in order == unsharded order
    assert max(map(len, shards)) - min(map(len, shards)) <= 1


def _fake_shard(path, i, k, version=None, n=4):
    from features import FEATURE_VERSION
    np.savez_compressed(path / f"motion_all_{i}of{k}.npz",
                        X=np.full((n, 3), i, np.float32), y=np.array(["none"] * n),
                        source_label=np.array(["D0X"] * n), groups=np.array([f"s{i}"] * n),
                        kind="motion", feature_version=version or FEATURE_VERSION,
                        window_s=1.0, hz=12, videos=np.array([f"v{i}"]), shard=np.array([i, k]))


def test_merge_concatenates_in_shard_order(tmp_path):
    for i in (2, 1, 3):
        _fake_shard(tmp_path, i, 3)
    k, paths = merge_shards.find_shards(tmp_path, "motion_all")
    out, videos, _ = merge_shards.merge(paths)
    assert k == 3 and list(videos) == ["v1", "v2", "v3"]
    assert out["X"][:, 0].tolist() == [1] * 4 + [2] * 4 + [3] * 4
    assert str(out["kind"]) == "motion"


def test_merge_refuses_missing_shard_or_version_mismatch(tmp_path):
    _fake_shard(tmp_path, 1, 3)
    _fake_shard(tmp_path, 3, 3)
    with pytest.raises(SystemExit, match="missing"):
        merge_shards.find_shards(tmp_path, "motion_all")
    _fake_shard(tmp_path, 2, 3, version=999)
    _, paths = merge_shards.find_shards(tmp_path, "motion_all")
    with pytest.raises(SystemExit, match="feature_version"):
        merge_shards.merge(paths)


# ---------------- event replay == live controller loop ----------------
class _FakeMotionModel:
    """predict_proba from features: rightward net motion -> swipe_right."""
    classes_ = np.array(["none", "swipe_left", "swipe_right", "zoom_in", "zoom_out"])

    def predict_proba(self, X):
        from features import MOTION_POINTS
        net_x = np.asarray(X)[:, 2 * (MOTION_POINTS - 1)]       # wrist trajectory, last x
        p = np.zeros((len(X), 5))
        conf = np.clip(0.3 + 0.4 * np.abs(net_x), 0, 0.99)
        cls = np.where(net_x > 0, 2, 1)
        p[np.arange(len(X)), cls] = conf
        p[:, 0] += 1 - conf
        return p


def _fake_track(fps=30.0, dur=12.0):
    def fn(tt):
        x = 0.3
        for s in (2.0, 5.0, 5.9, 9.0):                          # swipes, two close together
            x += (0.3 if s != 9.0 else -0.3) * np.clip((tt - s) / 0.4, 0, 1)
        return fake_hand(x, 0.5)
    t = np.arange(int(dur * fps)) / fps
    keep = ~((t > 7.0) & (t < 7.5))                             # tracking dropout
    lms = np.array([fn(tt) for tt in t[keep]], np.float32)
    return {"times": t[keep], "landmarks": lms, "handedness": np.array(["Right"] * len(lms)),
            "width": 640, "height": 480, "fps": fps, "n_frames": len(t), "video": "fake"}


@pytest.mark.parametrize("window_s", [1.0, 2.0])
def test_event_replay_matches_controller_loop(window_s):
    from collections import deque
    from evaluate_ipn_events import VideoReplay
    MOTION_WINDOW_S = window_s
    track, model = _fake_track(), _FakeMotionModel()
    for cfg in (GateConfig(motion_threshold=0.5, use_pose_gate=False, motion_actions=dict(SWIPE_ACTIONS)),
                GateConfig(motion_threshold=0.7, motion_confirm_s=0.0, use_pose_gate=False, motion_actions=dict(SWIPE_ACTIONS),
                           cooldown_s=0.3)):
        # literal copy of controller.py's loop (minus camera / pose)
        gate, buf, expected = Gate(cfg, window_s=MOTION_WINDOW_S), deque(), []
        have = dict(zip(np.round(track["times"] * track["fps"]).astype(int), track["landmarks"]))
        for i in range(track["n_frames"]):
            t = i / track["fps"]
            if i in have:
                buf.append((t, motion_sample(have[i], 640, 480)))
            while buf and buf[0][0] < t - MOTION_WINDOW_S - 0.5:
                buf.popleft()
            motion = None
            if len(buf) >= 3:
                win = resample_window([a for a, _ in buf], [b for _, b in buf], t, window_s)
                if win is not None:
                    p = model.predict_proba(motion_features(win)[None])[0]
                    motion = (model.classes_[p.argmax()], float(p.max()))
            action = gate.update(t, None, motion)
            if action:
                expected.append((t, action))
                buf.clear()
        got = VideoReplay(track, model, model.classes_, window_s).run(cfg)
        assert len(expected) >= 2
        assert got == expected


def test_motion_features_scale_and_rate_invariant():
    def big(tt):                       # same swipe, hand twice as large, shifted
        lm = swipe(tt)
        return (lm - 0.5) * 2 + 0.5
    f1 = motion_features(resample_window(*track(30, 1.01, swipe), t_end=1.0))
    f2 = motion_features(resample_window(*track(30, 1.01, big), t_end=1.0))
    f3 = motion_features(resample_window(*track(15, 1.01, swipe), t_end=1.0))
    assert np.isfinite(f1).all()
    assert np.allclose(f1, f2, atol=1e-3)            # camera distance drops out
    assert np.abs(f1 - f3).max() < 0.5               # frame rate (mostly) drops out


def test_rotation_feature_sign():
    def turn(sign):
        def fn(tt):
            a = sign * np.deg2rad(60) * np.clip(tt, 0, 1)
            lm = fake_hand(0.5, 0.5).copy()
            c = lm[0, :2].copy()
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            lm[:, :2] = (lm[:, :2] - c) @ R.T + c
            return lm
        return fn
    cw = motion_summary(motion_features(resample_window(*track(30, 1.01, turn(1)), t_end=1.0)))
    ccw = motion_summary(motion_features(resample_window(*track(30, 1.01, turn(-1)), t_end=1.0)))
    assert cw["rot_net"] > 0.9 and ccw["rot_net"] < -0.9


def test_guided_session_scoring():
    from webcam_motion_test import GuidedSession
    actions = dict(SWIPE_ACTIONS)
    s = GuidedSession(["swipe_left", "swipe_right"], reps=2, style="ipn", actions=actions, seed=1)
    n = len(s.trials)
    plan = {}                    # per trial index: what fires mid-'go'
    for k, g in enumerate(s.trials):
        plan[k] = {0: actions.get(g), 1: None, 2: "prev"}.get(k % 3)
    t, fired = 0.0, set()
    while not s.done and t < 200:
        k = s.k
        act = None
        if s.phase == "go" and t - s.t_phase > 1.0 and k not in fired:
            act, _ = plan[k], fired.add(k)
        s.update(t, {"swipe_left": 0.9, "swipe_right": 0.4}, act)
        t += 1 / 30
    assert s.done and len(s.results) == n
    for k, r in enumerate(s.results):
        want, got = actions.get(r["target"]), plan[k]
        if r["target"] == "none":
            assert r["outcome"] == ("ok" if got is None else "false_trigger")
        elif got is None:
            assert r["outcome"] == "miss"
        else:
            assert r["outcome"] == ("hit" if got == want else "wrong")
    rows = s.summary()
    assert rows["swipe_left"]["median_peak_p"] == 0.9
    assert sum(r["trials"] for r in rows.values()) == n


def _motion_frames(t0, t1, label, fps=30):
    return [(t, None, (label, 0.95)) for t in np.arange(t0, t1, 1 / fps)]


def test_opposite_action_blocked_after_action():
    cfg = GateConfig(use_pose_gate=False, motion_actions=dict(SWIPE_ACTIONS))  # cooldown 1.0, block 1.5
    g = Gate(cfg)
    fired = lambda frames: [(round(t, 2), a) for t, p, m in frames if (a := g.update(t, p, m))]
    assert [a for _, a in fired(_motion_frames(0.0, 0.5, "swipe_left"))] == ["next"]
    # return stroke at 1.1-1.45 s: past the 1 s cooldown but inside the 1.5 s block
    assert fired(_motion_frames(1.1, 1.45, "swipe_right")) == []
    # same direction again after the cooldown is fine
    assert [a for _, a in fired(_motion_frames(1.5, 1.8, "swipe_left"))] == ["next"]
    # opposite after the block expires (last action at ~1.67 s) fires
    assert [a for _, a in fired(_motion_frames(3.3, 3.6, "swipe_right"))] == ["prev"]


def test_opposite_block_can_be_switched_off():
    g = Gate(GateConfig(use_pose_gate=False, use_opposite_block=False, motion_actions=dict(SWIPE_ACTIONS)))
    acts = [a for t, p, m in _motion_frames(0.0, 0.5, "swipe_left") + _motion_frames(1.1, 1.45, "swipe_right")
            if (a := g.update(t, p, m))]
    assert acts == ["next", "prev"]


def test_zoom_classes_fire_no_action():
    """Gesture set = next / previous / highlight / erase: the CNN's zoom classes map to nothing."""
    g = Gate(GateConfig(use_pose_gate=False, motion_actions=dict(SWIPE_ACTIONS)))
    assert [a for t, p, m in _motion_frames(0.0, 2.0, "zoom_in") if (a := g.update(t, p, m))] == []


def test_app_gestures_are_held_poses_without_motion():
    g = Gate(GateConfig())
    hold = lambda t0, lab: [(t0 + i / 30, (lab, 0.95), ("swipe_left", 0.99)) for i in range(45)]
    acts = [a for t, p, m in hold(0.0, "two_right") + hold(2.0, "two_left") + hold(4.0, "fist")
            if (a := g.update(t, p, m))]
    assert acts == ["next", "prev", "erase"]      # motion predictions are ignored by default


# ---------------- mirror augmentation + sequence model ----------------
def _swipe_window(window_s=1.5):
    return resample_window(*track(30, window_s + 0.01, swipe), t_end=window_s, window_s=window_s)


def test_mirror_window_flips_direction_only():
    from motion_models import mirror_labels, mirror_window
    w = _swipe_window()
    a, b = motion_summary(motion_features(w)), motion_summary(motion_features(mirror_window(w)))
    assert a["palm_net_x"] > 1.0 and np.isclose(b["palm_net_x"], -a["palm_net_x"], atol=1e-4)
    assert np.isclose(b["rot_net"], -a["rot_net"], atol=1e-4)
    for k in ("open_net", "pinch_net", "spread_net", "palm_path", "facing_mean"):
        assert np.isclose(a[k], b[k], atol=1e-4), k
    assert np.array_equal(mirror_window(mirror_window(w)), w)
    assert list(mirror_labels(["swipe_left", "swipe_right", "zoom_in", "none"])) == \
        ["swipe_right", "swipe_left", "zoom_in", "none"]


def test_torch_classifier_roundtrip():
    pytest.importorskip("torch")
    import io
    import joblib
    from motion_models import TorchMotionClassifier, model_input
    rng = np.random.default_rng(0)
    w = _swipe_window()
    X = np.stack([(w + rng.normal(0, 1, w.shape)).ravel() for _ in range(40)]).astype(np.float32)
    y = np.array(["none", "swipe_left", "swipe_right", "zoom_in", "zoom_out"] * 8)
    m = TorchMotionClassifier(epochs=1, device="cpu").fit(X, y)
    p = m.predict_proba(X[:3])
    assert p.shape == (3, 5) and np.allclose(p.sum(1), 1, atol=1e-5)
    buf = io.BytesIO()
    joblib.dump(m, buf)
    buf.seek(0)
    assert np.allclose(joblib.load(buf).predict_proba(X[:3]), p, atol=1e-6)
    assert model_input(m, w).shape == (w.size,)              # raw window in, not features
