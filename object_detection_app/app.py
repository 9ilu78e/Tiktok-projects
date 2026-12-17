from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from detector import DetectionWorker, save_detection


class DetectionWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Object Vision | Real-time AI detection")
        self.resize(1280, 800)
        self.setMinimumSize(900, 600)

        self.worker: DetectionWorker | None = None
        self.latest_frame: np.ndarray | None = None
        self.latest_detections: list[dict[str, Any]] = []
        self.model_path = "yolo11n.pt"
        self.paused = False

        self._build_ui()
        self._set_style()
        self._start_source(0)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(26, 22, 26, 20)
        root_layout.setSpacing(18)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel("OBJECT VISION")
        title.setObjectName("title")
        subtitle = QLabel("REAL-TIME AI DETECTION")
        subtitle.setObjectName("subtitle")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header.addLayout(brand)
        header.addStretch()
        self.source_status = QLabel("CONNECTING TO CAMERA")
        self.source_status.setObjectName("status")
        header.addWidget(self.source_status)
        root_layout.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(18)
        self.video_panel = QFrame()
        self.video_panel.setObjectName("videoPanel")
        video_layout = QVBoxLayout(self.video_panel)
        video_layout.setContentsMargins(10, 10, 10, 10)
        self.video_view = QLabel("Starting camera…")
        self.video_view.setObjectName("videoView")
        self.video_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_view.setMinimumSize(560, 360)
        video_layout.addWidget(self.video_view, 1)
        content.addWidget(self.video_panel, 1)

        sidebar = QVBoxLayout()
        sidebar.setSpacing(12)
        self.count_card = self._metric_card("OBJECTS DETECTED", "0", "countValue")
        self.fps_card = self._metric_card("PROCESSING SPEED", "0 FPS", "fpsValue")
        sidebar.addWidget(self.count_card)
        sidebar.addWidget(self.fps_card)

        controls = QFrame()
        controls.setObjectName("card")
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(16, 16, 16, 16)
        controls_layout.setSpacing(10)
        controls_title = QLabel("CONTROLS")
        controls_title.setObjectName("sectionTitle")
        controls_layout.addWidget(controls_title)

        self.pause_button = QPushButton("Ⅱ   Pause detection")
        self.pause_button.clicked.connect(self._toggle_pause)
        controls_layout.addWidget(self.pause_button)
        self.camera_button = QPushButton("◉   Use webcam")
        self.camera_button.clicked.connect(lambda: self._start_source(0))
        controls_layout.addWidget(self.camera_button)
        self.image_button = QPushButton("▧   Open image")
        self.image_button.clicked.connect(self._open_image)
        controls_layout.addWidget(self.image_button)
        self.video_button = QPushButton("▶   Open video")
        self.video_button.clicked.connect(self._open_video)
        controls_layout.addWidget(self.video_button)
        self.model_button = QPushButton("⚙   Select YOLO weights")
        self.model_button.clicked.connect(self._select_model)
        controls_layout.addWidget(self.model_button)
        self.save_button = QPushButton("↓   Save detection")
        self.save_button.setObjectName("saveButton")
        self.save_button.clicked.connect(self._save_detection)
        controls_layout.addWidget(self.save_button)
        self.quit_button = QPushButton("×   Quit")
        self.quit_button.setObjectName("quitButton")
        self.quit_button.clicked.connect(self.close)
        controls_layout.addWidget(self.quit_button)
        sidebar.addWidget(controls)

        confidence_card = QFrame()
        confidence_card.setObjectName("card")
        confidence_layout = QVBoxLayout(confidence_card)
        confidence_layout.setContentsMargins(16, 13, 16, 13)
        confidence_header = QHBoxLayout()
        confidence_title = QLabel("CONFIDENCE THRESHOLD")
        confidence_title.setObjectName("sectionTitle")
        self.confidence_value = QLabel("35%")
        self.confidence_value.setObjectName("accentText")
        confidence_header.addWidget(confidence_title)
        confidence_header.addStretch()
        confidence_header.addWidget(self.confidence_value)
        confidence_layout.addLayout(confidence_header)
        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(10, 90)
        self.confidence_slider.setValue(35)
        self.confidence_slider.valueChanged.connect(
            lambda value: self.confidence_value.setText(f"{value}%")
        )
        confidence_layout.addWidget(self.confidence_slider)
        sidebar.addWidget(confidence_card)
        sidebar.addStretch()
        content.addLayout(sidebar, 0)
        root_layout.addLayout(content, 1)

        footer = QLabel(
            "YOLO11 NANO  ·  LOCAL INFERENCE  ·  Press Esc to quit"
        )
        footer.setObjectName("footer")
        root_layout.addWidget(footer)
        self.setCentralWidget(root)

    def _metric_card(self, heading: str, value: str, value_name: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 13, 16, 13)
        label = QLabel(heading)
        label.setObjectName("sectionTitle")
        value_label = QLabel(value)
        value_label.setObjectName(value_name)
        layout.addWidget(label)
        layout.addWidget(value_label)
        if value_name == "countValue":
            self.count_value = value_label
        else:
            self.fps_value = value_label
        return card

    def _set_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #0b1017; color: #e7edf5;
                font-family: "Segoe UI"; }
            #title { color: #f0f5fc; font-size: 24px; font-weight: 800;
                letter-spacing: 2px; }
            #subtitle, #footer { color: #7e8da1; font-size: 10px;
                letter-spacing: 1.5px; }
            #status { color: #50e3a4; background: #10251e; padding: 8px 12px;
                border-radius: 8px; font-size: 10px; font-weight: 700; }
            #videoPanel, #card { background: #121a24; border: 1px solid #202c3b;
                border-radius: 12px; }
            #videoView { background: #080c12; border-radius: 8px;
                color: #8290a2; font-size: 15px; }
            #sectionTitle { color: #8393a8; font-size: 10px; font-weight: 700;
                letter-spacing: 1px; }
            #countValue { color: #50e3a4; font-size: 31px; font-weight: 700; }
            #fpsValue { color: #f0f5fc; font-size: 24px; font-weight: 700; }
            #accentText { color: #50e3a4; font-size: 12px; font-weight: 700; }
            QPushButton { text-align: left; color: #d7e0eb; background: #192330;
                border: 1px solid #263446; border-radius: 7px; padding: 10px 12px;
                font-size: 12px; }
            QPushButton:hover { background: #233346; border-color: #3e607b; }
            QPushButton:disabled { color: #586779; }
            #saveButton { color: #07130f; background: #50e3a4; border: none;
                font-weight: 700; }
            #saveButton:hover { background: #6cf0b7; }
            #quitButton { color: #e89595; }
            QSlider::groove:horizontal { background: #263446; height: 4px;
                border-radius: 2px; }
            QSlider::handle:horizontal { background: #50e3a4; width: 14px;
                margin: -5px 0; border-radius: 7px; }
            """
        )

    def _stop_worker(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.resume()
            if not self.worker.wait(5000):
                QMessageBox.warning(
                    self,
                    "Detection still running",
                    "The current inference is taking longer than expected. "
                    "Wait for it to finish before changing sources.",
                )
                return
            self.worker = None

    def _start_source(self, source: int | str) -> None:
        self._stop_worker()
        if self.worker is not None:
            return
        self.latest_frame = None
        self.latest_detections = []
        self.paused = False
        self.pause_button.setText("Ⅱ   Pause detection")
        self.count_value.setText("0")
        self.fps_value.setText("0 FPS")
        self.video_view.setText("Loading model and opening source…")
        worker = DetectionWorker(
            source,
            self.model_path,
            self.confidence_slider.value() / 100,
        )
        worker.frame_ready.connect(self._update_frame)
        worker.status_changed.connect(self._update_status)
        worker.error_occurred.connect(self._show_error)
        worker.finished.connect(self._worker_finished)
        self.worker = worker
        worker.start()

    def _update_frame(
        self,
        image: QImage,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        fps: float,
    ) -> None:
        self.latest_frame = frame
        self.latest_detections = detections
        self.video_view.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.video_view.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self.count_value.setText(str(len(detections)))
        self.fps_value.setText(f"{fps:.1f} FPS")

    def _update_status(self, status: str) -> None:
        self.source_status.setText(status.upper())

    def _show_error(self, message: str) -> None:
        self.source_status.setText("DETECTION ERROR")
        self.video_view.setText(message)
        QMessageBox.warning(self, "Object detection", message)

    def _worker_finished(self) -> None:
        if self.source_status.text() not in ("SOURCE ENDED", "DETECTION ERROR"):
            self.source_status.setText("STOPPED")
        if self.worker is not None and self.worker.isFinished():
            self.worker = None

    def _toggle_pause(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            return
        self.paused = not self.paused
        if self.paused:
            self.worker.pause()
            self.pause_button.setText("▶   Resume detection")
            self.source_status.setText("PAUSED")
        else:
            self.worker.resume()
            self.pause_button.setText("Ⅱ   Pause detection")
            self.source_status.setText("LIVE DETECTION")

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "", "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        )
        if path:
            self._start_source(path)

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.wmv)"
        )
        if path:
            self._start_source(path)

    def _select_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO weights", "", "YOLO weights (*.pt)"
        )
        if path:
            self.model_path = path
            self._start_source(0)

    def _save_detection(self) -> None:
        if self.latest_frame is None:
            QMessageBox.information(self, "Nothing to save", "Wait for a detection frame first.")
            return
        try:
            image_path, json_path = save_detection(
                self.latest_frame,
                self.latest_detections,
                Path(__file__).resolve().parent / "detections",
            )
        except OSError as error:
            QMessageBox.critical(self, "Save failed", str(error))
            return
        QMessageBox.information(
            self,
            "Detection saved",
            f"Annotated image:\n{image_path}\n\nDetection data:\n{json_path}",
        )

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_worker()
        if self._stop_worker is None:
            event.accept()
        else:
            event.ignore()
