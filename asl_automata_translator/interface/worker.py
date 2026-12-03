"""Background thread: camera -> detector -> pipeline -> annotated frame -> queue.
The Tk GUI never touches the camera or the models, so it stays responsive."""
from __future__ import annotations

import queue
import threading
from typing import Optional

from camera.capture import CameraError, CameraStream
from core.config import load_settings, resolve
from detection.drawing import draw_hands
from detection.hand_detector import DetectorUnavailable, HandDetector
from translation.pipeline import TranslationPipeline


class ProcessingWorker(threading.Thread):
    """Posts tuples to `out`: ("status", camera_ok, detector_backend) | ("frame", bgr, snapshot)
    | ("error", message) | ("stopped",)."""

    def __init__(self, pipeline: TranslationPipeline, out: "queue.Queue", settings: Optional[dict] = None) -> None:
        super().__init__(daemon=True)
        self.pipeline, self.out = pipeline, out
        self.st = settings or load_settings()
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()

    def _post(self, item) -> None:
        try:
            self.out.put_nowait(item)
        except queue.Full:
            try:
                self.out.get_nowait()
                self.out.put_nowait(item)
            except (queue.Empty, queue.Full):
                pass

    def run(self) -> None:
        cam = det = None
        try:
            c, d = self.st["camera"], self.st["detector"]
            cam = CameraStream(c["index"], c["width"], c["height"], c["mirror"])
            cam.open()
            det = HandDetector(resolve(d["model_path"]), d["max_hands"], d["min_detection_confidence"],
                               d["min_presence_confidence"], d["min_tracking_confidence"], d["min_hand_score"])
            self._post(("status", True, det.backend))
            fails = 0
            while not self._halt.is_set():
                ok, img, t = cam.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        raise CameraError("Camera stopped delivering frames (unplugged or in use elsewhere?).")
                    continue
                fails = 0
                hf = det.detect(img, t)
                self.pipeline.process(hf)
                draw_hands(img, hf)
                self._post(("frame", img, self.pipeline.snapshot()))
        except (CameraError, DetectorUnavailable) as exc:
            self._post(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001
            self._post(("error", f"Unexpected error: {exc!r}"))
        finally:
            if cam:
                cam.close()
            if det:
                det.close()
            self._post(("status", False, ""))
            self._post(("stopped",))
