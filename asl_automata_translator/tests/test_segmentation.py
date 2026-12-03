from recognition.segmentation import DynamicGestureSegmenter, StaticGestureSegmenter
from core.config import load_settings
from detection.features import wrist_speed
from tests.helpers import absent, path_frames, still

CFG = load_settings()


def run_static(frames_labels, cfg=None):
    seg = StaticGestureSegmenter(cfg or CFG["static_segmentation"])
    out = []
    for t, present, lab, speed in frames_labels:
        c = seg.update(t, present, lab, 0.9, speed)
        if c:
            out.append((round(t, 2), c.label))
    return out, seg


def seq(label, t0, dur, present=True, speed=0.0):
    return [(t0 + i / 30, present, label if present else None, speed) for i in range(int(dur * 30))]


def test_held_gesture_emits_once():
    out, _ = run_static(seq("A", 0, 3.0))
    assert [l for _, l in out] == ["A"]


def test_commit_only_after_min_duration():
    out, _ = run_static(seq("A", 0, 0.2))
    assert out == []


def test_cooldown_and_label_change():
    out, _ = run_static(seq("A", 0, 1.0) + seq("B", 1.0, 1.0))
    assert [l for _, l in out] == ["A", "B"]


def test_double_letter_needs_release_or_bounce():
    held, _ = run_static(seq("L", 0, 3.0))
    gap, _ = run_static(seq("L", 0, 1.0) + seq(None, 1.0, 0.4, present=False) + seq("L", 1.4, 1.0))
    bounce, _ = run_static(seq("L", 0, 1.0) + seq("L", 1.0, 0.15, speed=3.0) + seq("L", 1.15, 1.0))
    assert len(held) == 1 and len(gap) == 2 and len(bounce) == 2


def test_motion_blocks_commit_and_flicker_is_voted_out():
    moving, _ = run_static(seq("A", 0, 2.0, speed=3.0))
    assert moving == []
    flick = [(i / 30, True, "A" if i % 7 else "B", 0.0) for i in range(60)]
    out, _ = run_static(flick)
    assert all(l == "A" for _, l in out)


def test_low_confidence_never_commits():
    seg = StaticGestureSegmenter(CFG["static_segmentation"])
    res = [seg.update(i / 30, True, "A", 0.3, 0.0) for i in range(90)]
    assert not any(res)


def test_short_dropout_tolerated():
    out, _ = run_static(seq("A", 0, 1.0) + seq(None, 1.0, 0.1, present=False) + seq("A", 1.1, 1.5))
    assert len(out) == 1


def test_dynamic_segment_ends_on_absence():
    seg = DynamicGestureSegmenter(CFG["dynamic_segmentation"])
    frames = path_frames(0.0, [(0, 0), (6, 0), (0, 0)]) + absent(2.0, 1.0)
    prev, clips = None, []
    for f in frames:
        c = seg.update(f, wrist_speed(prev, f)); prev = f
        if c:
            seg.resolve(True, f.t); clips.append(c)
    assert len(clips) == 1 and clips[0].reason == "absent" and len(clips[0].frames) > 10


def test_dynamic_still_hand_does_not_restart_until_motion():
    seg = DynamicGestureSegmenter(CFG["dynamic_segmentation"])
    frames = path_frames(0.0, [(0, 0), (6, 0)]) + still(1.0, 4.0, x=0.3 + 0.6 * 0.1 / 1.3333 * 1.3333, y=0.3)
    prev, clips = None, []
    for f in frames:
        c = seg.update(f, wrist_speed(prev, f)); prev = f
        if c:
            seg.resolve(True, f.t); clips.append(c)
    assert len(clips) == 1                       # ended by 'still'; the held hand did not create a second clip


def test_max_length_caps_clip():
    seg = DynamicGestureSegmenter(CFG["dynamic_segmentation"])
    frames = path_frames(0.0, [(0, 0), (30, 0), (0, 0), (30, 0)], speed_palms_per_s=8)
    prev, clips = None, []
    for f in frames:
        c = seg.update(f, wrist_speed(prev, f)); prev = f
        if c:
            clips.append(c)
    assert clips and clips[0].reason == "max"
