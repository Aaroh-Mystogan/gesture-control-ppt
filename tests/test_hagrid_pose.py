import json

import numpy as np

import extract_hagrid_pose as hp


def test_clockwise_rotation_turns_thumbs_up_to_image_right():
    img = np.zeros((40, 40, 3), np.uint8)
    img[2:8, 18:22] = 255                      # a mark at the TOP (thumb of a thumbs-up)
    r = hp.rotate(img, 90)
    ys, xs = np.nonzero(r[..., 0])
    assert xs.min() > 30                       # ... is now at the RIGHT
    img2 = np.zeros((40, 40, 3), np.uint8)
    img2[32:38, 18:22] = 255                   # thumbs DOWN mark at the bottom
    ys, xs = np.nonzero(hp.rotate(img2, 90)[..., 0])
    assert xs.max() < 10                       # -> LEFT after clockwise rotation


def test_label_mapping_matches_live_convention():
    # un-flipped webcam: the person's own LEFT is IMAGE RIGHT
    assert hp.TARGETS["like"] == ("thumb_left", 90)       # thumb -> image right -> previous
    assert hp.TARGETS["dislike"] == ("thumb_right", 90)   # thumb -> image left  -> next
    assert hp.TARGETS["ok"] == ("ok", 0) and hp.TARGETS["fist"] == ("fist", 0)


def test_crop_is_centred_square_with_padding():
    img = np.zeros((100, 80, 3), np.uint8)
    img[45:55, 35:45] = 200                                    # 10 px box at the centre
    c, side = hp.crop_box(img, [35 / 80, 45 / 100, 10 / 80, 10 / 100], pad=1.0, out=64)
    assert c.shape == (64, 64, 3) and abs(side - 20) < 1e-6
    assert c[32, 32, 0] == 200 and c[2, 2, 0] == 0             # box in the middle
    c2, _ = hp.crop_box(img, [0.0, 0.0, 0.1, 0.1], pad=3.0, out=32)   # off the edge: black pad
    assert c2.shape == (32, 32, 3)


def test_jobs_sources_and_caps(tmp_path):
    ann = tmp_path / "ann_train_val"
    ann.mkdir()
    box = [0.4, 0.4, 0.1, 0.1]
    mk = lambda cls, n: {f"{cls}{i:03d}": {"bboxes": [box, box], "labels": ["no_gesture", cls],
                                           "leading_hand": "left", "user_id": f"u{i % 3}"}
                         for i in range(n)}
    for cls, n in (("like", 4), ("dislike", 3), ("ok", 2), ("fist", 2), ("palm", 10)):
        (ann / f"{cls}.json").write_text(json.dumps(mk(cls, n)))
    jobs = hp.build_jobs(tmp_path, none_cap=5, no_gesture_cap=6, max_per_class=0, seed=0)
    from collections import Counter
    c = Counter((j[0], j[1], j[2]) for j in jobs)
    assert c[("like", "thumb_left", 90)] == 4 and c[("dislike", "thumb_right", 90)] == 3
    assert c[("like_upright", "none", 0)] == 4                  # upright thumbs = none
    assert c[("palm", "none", 0)] == 5                          # capped
    assert c[("no_gesture", "none", 0)] == 6                    # capped, relaxed second hands
    assert jobs == hp.build_jobs(tmp_path, 5, 6, 0, 0)          # deterministic
