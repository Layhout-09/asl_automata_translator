"""Dataset collection tool (OpenCV window).

Examples
  python -m dataset.collect --participant P01 --set letters --clips 10
  python -m dataset.collect --participant P01 --set signs --clips 10
  python -m dataset.collect --participant P01 --set dynamic_letters --clips 10
  python -m dataset.collect --participant P01 --set idle --clips 5
  python -m dataset.collect --participant P01 --labels A B C --kind static --clips 5

Keys:  SPACE start/stop (static clips stop automatically)   S skip label
       D delete last clip   Q quit
Static clips: hold the handshape for --seconds while moving it slightly (rotate, shift,
change distance) to give the classifier variety. Dynamic clips: raise hand(s), perform
the sign once, SPACE again (or lower the hands / wait for the 4 s limit).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2

from camera.capture import CameraError, CameraStream
from core.config import load_settings, resolve
from detection.drawing import draw_hands
from detection.hand_detector import DetectorUnavailable, HandDetector
from recognition.labels import DYNAMIC_LETTERS, IDLE_LABEL, STATIC_LETTERS, VOCABULARY
from .io import save_recording

SETS = {"letters": ("static", STATIC_LETTERS), "signs": ("dynamic", VOCABULARY),
        "dynamic_letters": ("dynamic", DYNAMIC_LETTERS), "idle": ("idle", [IDLE_LABEL])}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True, help="e.g. P01 (use a new ID per person)")
    ap.add_argument("--set", choices=SETS, help="predefined label set")
    ap.add_argument("--labels", nargs="+", help="explicit labels (with --kind)")
    ap.add_argument("--kind", choices=["static", "dynamic", "idle"])
    ap.add_argument("--clips", type=int, default=10, help="clips per label")
    ap.add_argument("--seconds", type=float, default=2.0, help="static clip length")
    ap.add_argument("--max-seconds", type=float, default=4.0, help="dynamic clip limit")
    ap.add_argument("--dominant", choices=["Left", "Right"], default=None)
    a = ap.parse_args(argv)
    if a.set:
        kind, labels = SETS[a.set]
    elif a.labels and a.kind:
        kind, labels = a.kind, a.labels
    else:
        ap.error("give --set, or --labels together with --kind")
    st = load_settings()
    dominant = a.dominant or st["signer"]["dominant_hand"]
    if kind == "idle":
        a.seconds = max(a.seconds, 10.0)
    try:
        cam = CameraStream(st["camera"]["index"], st["camera"]["width"], st["camera"]["height"], st["camera"]["mirror"])
        cam.open()
        d = st["detector"]
        det = HandDetector(resolve(d["model_path"]), d["max_hands"], d["min_detection_confidence"],
                           d["min_presence_confidence"], d["min_tracking_confidence"], d["min_hand_score"])
    except (CameraError, DetectorUnavailable) as exc:
        print(f"ERROR: {exc}")
        return 1
    win = "ASL data collection"
    quit_all = False
    try:
        for label in labels:
            done, last_path = 0, None
            while done < a.clips and not quit_all:
                recording, frames, t_rec0, skip = False, [], 0.0, False
                while True:
                    ok, img, t = cam.read()
                    if not ok:
                        print("Camera read failed"); return 1
                    hf = det.detect(img, t)
                    if recording:
                        frames.append(hf)
                    vis = draw_hands(img.copy(), hf)
                    status = "REC" if recording else "ready"
                    cv2.putText(vis, f"{a.participant} | {label} [{kind}] clip {done + 1}/{a.clips} | {status}",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if recording else (0, 255, 255), 2)
                    cv2.putText(vis, "SPACE start/stop  S skip  D delete last  Q quit", (10, vis.shape[0] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    cv2.imshow(win, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        quit_all = True; break
                    if key == ord("s"):
                        skip = True; break
                    if key == ord("d") and last_path and Path(last_path).exists():
                        Path(last_path).unlink(); last_path = None; done = max(0, done - 1); print("deleted last clip")
                    if key == 32:
                        if not recording:
                            recording, frames, t_rec0 = True, [], t
                        else:
                            break
                    limit = a.seconds if kind in ("static", "idle") else a.max_seconds
                    if recording and t - t_rec0 >= limit:
                        break
                if quit_all or skip:
                    break
                if not frames:
                    continue
                shifted = [type(f)(f.t - frames[0].t, f.hands) for f in frames]
                with_hand = sum(1 for f in shifted if f.hands) / len(shifted)
                if kind != "idle" and with_hand < 0.6:
                    print(f"  rejected: hand visible in only {with_hand:.0%} of frames (need 60%). Try again.")
                    continue
                last_path = save_recording(a.participant, label, kind, shifted, dominant,
                                           (st["camera"]["width"], st["camera"]["height"]), st["camera"]["index"])
                done += 1
                print(f"  saved {label} {done}/{a.clips}: {len(shifted)} frames, hand in {with_hand:.0%}")
            if quit_all:
                break
    finally:
        cam.close(); det.close(); cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
