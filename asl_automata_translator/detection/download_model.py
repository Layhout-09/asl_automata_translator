"""Download the MediaPipe hand landmarker model: python -m detection.download_model"""
import sys
import urllib.request

from core.config import MODELS_DIR

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    dest = MODELS_DIR / "hand_landmarker.task"
    if dest.exists():
        print(f"Already present: {dest}")
        return 0
    print(f"Downloading {URL}")
    try:
        urllib.request.urlretrieve(URL, dest)
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {exc}\nDownload it manually from the URL above and save it as {dest}")
        return 1
    print(f"Saved {dest} ({dest.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
