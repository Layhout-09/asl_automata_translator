"""Entry point.  python main.py           -> desktop application
                python main.py --check   -> environment check (no GUI)"""
import argparse
import logging
import sys


def check() -> int:
    from core.config import load_settings, resolve
    st = load_settings()
    ok = True
    for mod in ("cv2", "mediapipe", "numpy", "sklearn", "joblib", "matplotlib", "networkx", "graphviz", "PIL", "tkinter"):
        try:
            __import__(mod); print(f"[ok]      {mod}")
        except ImportError as exc:
            ok = False; print(f"[MISSING] {mod}: {exc}")
    from diagrams.render import graphviz_available
    print("[ok]      Graphviz 'dot' program" if graphviz_available() else "[missing] Graphviz 'dot' program (diagrams in the GUI need it)")
    for label, p in (("hand model", st["detector"]["model_path"]), ("static model", st["models"]["static"]), ("dynamic model", st["models"]["dynamic"])):
        print(f"[{'ok' if resolve(p).exists() else 'missing'}]".ljust(10), f"{label}: {p}")
    try:
        from camera.capture import CameraStream
        print("cameras found:", CameraStream.list_cameras() or "none")
    except Exception as exc:  # noqa: BLE001
        print("camera check failed:", exc)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--debug", action="store_true", help="log automaton transitions")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.debug else logging.INFO, format="%(name)s: %(message)s")
    if a.check:
        return check()
    from interface.app import run
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
