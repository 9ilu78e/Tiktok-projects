import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from ultralytics import YOLO


class DetectionWorker(QThread):
    frame_ready = Signal(QImage, object, object, float)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        source: int | str,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.35,
    ) -> None:
        super().__init__()
        self.source = source
        self.model_path = model_path
        self.confidence = confidence
        self._paused = threading.Event()
        self._paused.set()

    def pause(self) -> None:
        self._paused.clear()

    def resume(self) -> None:
        self._paused.set()

    def run(self) -> None:
        capture: cv2.VideoCapture | None = None
        try:
            self.status_changed.emit("Loading YOLO model…")
            model = YOLO(self.model_path)

            if isinstance(self.source, int):
                capture = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            else:
                capture = cv2.VideoCapture(self.source)

            if not capture.isOpened():
                raise RuntimeError(
                    "Could not open this source. Check webcam permissions or "
                    "choose another file/device."
                )

            is_image = isinstance(self.source, str) and Path(self.source).suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
            }
            self.status_changed.emit("Live detection" if isinstance(self.source, int) else "Processing source")
            last_frame_time = time.perf_counter()
            image_frame: np.ndarray | None = None
            image_detections: list[dict[str, Any]] = []

            while not self.isInterruptionRequested():
                if not self._paused.wait(0.1):
                    continue
                if self.isInterruptionRequested():
                    break

                if is_image and image_frame is not None:
                    time.sleep(0.05)
                    continue

                ok, frame = capture.read()
                if not ok:
                    if is_image:
                        raise RuntimeError("The selected image could not be read.")
                    self.status_changed.emit("Source ended")
                    break

                results = model.predict(
                    source=frame,
                    conf=self.confidence,
                    imgsz=640,
                    verbose=False,
                )
                result = results[0]
                detections: list[dict[str, Any]] = []
                if result.boxes is not None:
                    names = result.names
                    for box in result.boxes:
                        class_id = int(box.cls[0].item())
                        score = float(box.conf[0].item())
                        x1, y1, x2, y2 = (
                            int(value) for value in box.xyxy[0].tolist()
                        )
                        detections.append(
                            {
                                "name": str(names[class_id]),
                                "confidence": score,
                                "box": [x1, y1, x2, y2],
                            }
                        )

                annotated = result.plot()
                now = time.perf_counter()
                fps = 1.0 / max(now - last_frame_time, 1e-6)
                last_frame_time = now

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    channels * width,
                    QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(image, annotated.copy(), detections, fps)

                if is_image:
                    image_frame = frame
                    image_detections = detections
                    self.status_changed.emit("Image analyzed")

        except Exception as error:
            self.error_occurred.emit(str(error))
        finally:
            if capture is not None:
                capture.release()


def save_detection(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    image_path = output_dir / f"detection_{stamp}.jpg"
    json_path = output_dir / f"detection_{stamp}.json"
    if not cv2.imwrite(str(image_path), frame):
        raise OSError(f"Could not save detection image: {image_path}")
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {"saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "detections": detections},
            file,
            indent=2,
        )
    return image_path, json_path
