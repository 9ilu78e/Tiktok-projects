"""Draw in the air with a webcam, OpenCV, and MediaPipe Hands."""

from __future__ import annotations

import sys
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision


WINDOW_NAME = "Gesture Draw"
OUTPUT_DIR = Path("drawings")
MODEL_PATH = Path.home() / ".gesture_draw" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
BRUSH_SIZES = (4, 8, 12, 18)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
PALETTE = (
    ("White", (245, 245, 245)),
    ("Yellow", (0, 220, 255)),
    ("Cyan", (255, 220, 40)),
    ("Pink", (210, 80, 255)),
    ("Red", (70, 80, 255)),
    ("Green", (90, 220, 100)),
)
HEADER_COLOR = (24, 29, 40)
TEXT_COLOR = (238, 242, 248)
MUTED_COLOR = (155, 166, 182)
ACCENT_COLOR = (80, 190, 255)


def finger_is_up(landmarks: list[Any], tip: int, joint: int) -> bool:
    return landmarks[tip].y < landmarks[joint].y


def get_gesture(landmarks: list[Any]) -> str:
    """Classify the drawing, navigation, and multi-finger erase poses."""
    fingers = (
        finger_is_up(landmarks, 8, 6),
        finger_is_up(landmarks, 12, 10),
        finger_is_up(landmarks, 16, 14),
        finger_is_up(landmarks, 20, 18),
    )
    extended_count = sum(fingers)
    if extended_count >= 3:
        return "erase"
    if extended_count == 2 and fingers[0] and fingers[1]:
        return "navigate"
    if extended_count == 1 and fingers[0]:
        return "draw"
    return "idle"


def ensure_hand_model() -> Path:
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(".download")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
            with temporary_path.open("wb") as model_file:
                shutil.copyfileobj(response, model_file)
        if temporary_path.stat().st_size == 0:
            raise OSError("The downloaded hand model is empty.")
        temporary_path.replace(MODEL_PATH)
    except (OSError, urllib.error.URLError) as error:
        if temporary_path.exists():
            temporary_path.unlink()
        raise RuntimeError(
            "Could not download the MediaPipe hand model. Check your internet "
            f"connection and try again. Details: {error}"
        ) from error
    return MODEL_PATH


def draw_hand_landmarks(frame: np.ndarray, landmarks: list[Any]) -> None:
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (90, 190, 245), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 3, (245, 248, 255), -1, cv2.LINE_AA)


def build_toolbar(width: int) -> tuple[list[dict[str, Any]], float, int]:
    scale = max(0.6, min(1.0, width / 960.0))
    header_height = int(90 * scale)
    controls: list[dict[str, Any]] = []

    for index, (name, _) in enumerate(PALETTE):
        controls.append(
            {
                "key": f"color_{index}",
                "kind": "color",
                "name": name,
                "center": (int((205 + index * 36) * scale), int(44 * scale)),
                "radius": max(8, int(13 * scale)),
            }
        )

    for key, label, left in (
        ("brush_down", "-", 420),
        ("brush_up", "+", 454),
        ("eraser", "ERASE", 500),
        ("save", "SAVE", 592),
        ("clear", "CLEAR", 684),
    ):
        controls.append(
            {
                "key": key,
                "kind": "button",
                "label": label,
                "rect": (
                    int(left * scale),
                    int(25 * scale),
                    int((left + (34 if key.startswith("brush") else 82)) * scale),
                    int(64 * scale),
                ),
            }
        )
    return controls, scale, header_height


def toolbar_target(
    point: tuple[int, int], controls: list[dict[str, Any]]
) -> str | None:
    x, y = point
    for control in controls:
        if control["kind"] == "color":
            cx, cy = control["center"]
            if (x - cx) ** 2 + (y - cy) ** 2 <= (control["radius"] + 9) ** 2:
                return control["key"]
        else:
            left, top, right, bottom = control["rect"]
            if left <= x <= right and top <= y <= bottom:
                return control["key"]
    return None


def clear_canvas(ink: np.ndarray, alpha: np.ndarray) -> None:
    ink.fill(0)
    alpha.fill(0)


def save_canvas(ink: np.ndarray, alpha: np.ndarray) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"drawing_{datetime.now():%Y%m%d_%H%M%S}.png"
    output_path = OUTPUT_DIR / filename
    white_background = np.full_like(ink, 255)
    opacity = alpha[:, :, None].astype(np.float32) / 255.0
    image = (ink * opacity + white_background * (1.0 - opacity)).astype(np.uint8)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not write image to {output_path}")
    return output_path


def draw_toolbar(
    frame: np.ndarray,
    controls: list[dict[str, Any]],
    scale: float,
    header_height: int,
    selected_color: int,
    brush_size: int,
    eraser_selected: bool,
    status: str,
) -> None:
    width = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (width, header_height), HEADER_COLOR, -1)
    cv2.putText(
        frame,
        "GESTURE DRAW",
        (int(16 * scale), int(29 * scale)),
        cv2.FONT_HERSHEY_DUPLEX,
        0.58 * scale,
        TEXT_COLOR,
        max(1, int(1.3 * scale)),
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Index: draw   Two fingers: menu",
        (int(16 * scale), int(63 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39 * scale,
        MUTED_COLOR,
        1,
        cv2.LINE_AA,
    )

    for index, (_, color) in enumerate(PALETTE):
        control = controls[index]
        center = control["center"]
        radius = control["radius"]
        if index == selected_color and not eraser_selected:
            cv2.circle(frame, center, radius + 5, ACCENT_COLOR, 2, cv2.LINE_AA)
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius, (245, 245, 245), 1, cv2.LINE_AA)

    for control in controls[len(PALETTE) :]:
        left, top, right, bottom = control["rect"]
        active = control["key"] == "eraser" and eraser_selected
        fill = (62, 79, 101) if active else (40, 48, 63)
        border = ACCENT_COLOR if active else (75, 88, 108)
        cv2.rectangle(frame, (left, top), (right, bottom), fill, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (left, top), (right, bottom), border, 1, cv2.LINE_AA)
        label = control["label"]
        if control["key"].startswith("brush"):
            label = f"{label} {brush_size}"
        text_size = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.43 * scale, 1
        )[0]
        text_x = left + max(3, (right - left - text_size[0]) // 2)
        text_y = top + (bottom - top + text_size[1]) // 2
        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43 * scale,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

    status_x = int(780 * scale)
    status_y = int(80 * scale)
    if status_x < width - int(8 * scale):
        cv2.putText(
            frame,
            status[:32],
            (status_x, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36 * scale,
            MUTED_COLOR,
            1,
            cv2.LINE_AA,
        )


def run_app(camera_index: int = 0) -> None:
    model_path = ensure_hand_model()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Could not open webcam {camera_index}. Check that it is connected "
            "and not being used by another application."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ink: np.ndarray | None = None
    alpha: np.ndarray | None = None
    previous_point: tuple[int, int] | None = None
    smoothed_point: tuple[float, float] | None = None
    selected_color = 1
    brush_index = 1
    eraser_selected = False
    status = "Ready"
    status_expires = 0.0
    clear_started: float | None = None
    clear_latched = False
    candidate_target: str | None = None
    candidate_started = 0.0
    clicked_target: str | None = None

    def show_status(message: str, duration: float = 2.5) -> None:
        nonlocal status, status_expires
        status = message
        status_expires = time.monotonic() + duration

    def activate_toolbar(key: str) -> None:
        nonlocal selected_color, brush_index, eraser_selected
        if key.startswith("color_"):
            selected_color = int(key.split("_", 1)[1])
            eraser_selected = False
            show_status(f"Color: {PALETTE[selected_color][0]}")
        elif key == "brush_down":
            brush_index = max(0, brush_index - 1)
            show_status(f"Brush size: {BRUSH_SIZES[brush_index]}")
        elif key == "brush_up":
            brush_index = min(len(BRUSH_SIZES) - 1, brush_index + 1)
            show_status(f"Brush size: {BRUSH_SIZES[brush_index]}")
        elif key == "eraser":
            eraser_selected = not eraser_selected
            show_status("Eraser selected" if eraser_selected else "Drawing selected")
        elif key == "clear":
            if ink is not None and alpha is not None:
                clear_canvas(ink, alpha)
            show_status("Canvas cleared")
        elif key == "save":
            if ink is not None and alpha is not None:
                try:
                    saved_path = save_canvas(ink, alpha)
                except OSError as error:
                    print(f"Save failed: {error}", file=sys.stderr)
                    show_status(f"Save failed: {error}")
                else:
                    show_status(f"Saved {saved_path}")

    controls, _, _ = build_toolbar(960)

    def handle_mouse(event: int, x: int, y: int, flags: int, parameter: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            target = toolbar_target((x, y), controls)
            if target is not None:
                activate_toolbar(target)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, handle_mouse)
    try:
        hand_options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        with vision.HandLandmarker.create_from_options(hand_options) as hand_tracker:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("The webcam stopped returning frames.")

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                if ink is None or ink.shape[:2] != (height, width):
                    ink = np.zeros((height, width, 3), dtype=np.uint8)
                    alpha = np.zeros((height, width), dtype=np.uint8)
                    previous_point = None
                    smoothed_point = None
                assert alpha is not None and ink is not None

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = hand_tracker.detect_for_video(
                    mp_image, int(time.monotonic() * 1000)
                )
                controls, scale, header_height = build_toolbar(width)
                now = time.monotonic()
                gesture = "idle"
                pointer: tuple[int, int] | None = None

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    gesture = get_gesture(landmarks)
                    if gesture == "erase":
                        finger_tips = [
                            landmarks[tip]
                            for tip, joint in (
                                (8, 6),
                                (12, 10),
                                (16, 14),
                                (20, 18),
                            )
                            if finger_is_up(landmarks, tip, joint)
                        ]
                        raw_x = int(
                            sum(point.x for point in finger_tips)
                            / len(finger_tips)
                            * width
                        )
                        raw_y = int(
                            sum(point.y for point in finger_tips)
                            / len(finger_tips)
                            * height
                        )
                    else:
                        index_tip = landmarks[8]
                        raw_x = int(index_tip.x * width)
                        raw_y = int(index_tip.y * height)
                    if smoothed_point is None:
                        smoothed_point = (float(raw_x), float(raw_y))
                    else:
                        smoothing = 0.42
                        smoothed_point = (
                            smoothed_point[0] * (1.0 - smoothing) + raw_x * smoothing,
                            smoothed_point[1] * (1.0 - smoothing) + raw_y * smoothing,
                        )
                    pointer = (int(smoothed_point[0]), int(smoothed_point[1]))
                    draw_hand_landmarks(frame, landmarks)

                    if gesture == "navigate":
                        target = toolbar_target(pointer, controls)
                        if target is None:
                            candidate_target = None
                            clicked_target = None
                        elif target != candidate_target:
                            candidate_target = target
                            candidate_started = now
                            clicked_target = None
                        elif (
                            now - candidate_started >= 0.65
                            and clicked_target != target
                        ):
                            activate_toolbar(target)
                            clicked_target = target
                    else:
                        candidate_target = None
                        clicked_target = None

                    if gesture in ("draw", "erase") and pointer[1] >= header_height:
                        should_erase = gesture == "erase" or eraser_selected
                        if gesture == "erase":
                            thickness = max(48, BRUSH_SIZES[brush_index] * 3)
                        else:
                            thickness = BRUSH_SIZES[brush_index] * (
                                2 if should_erase else 1
                            )
                        if previous_point is not None:
                            if should_erase:
                                cv2.line(
                                    alpha,
                                    previous_point,
                                    pointer,
                                    0,
                                    thickness,
                                    cv2.LINE_8,
                                )
                            else:
                                cv2.line(
                                    ink,
                                    previous_point,
                                    pointer,
                                    PALETTE[selected_color][1],
                                    thickness,
                                    cv2.LINE_8,
                                )
                                cv2.line(
                                    alpha,
                                    previous_point,
                                    pointer,
                                    255,
                                    thickness,
                                    cv2.LINE_AA,
                                )
                        previous_point = pointer
                    else:
                        previous_point = None
                else:
                    previous_point = None
                    smoothed_point = None
                    candidate_target = None
                    clicked_target = None

                opacity = alpha[:, :, None].astype(np.float32) / 255.0
                frame = (
                    frame.astype(np.float32) * (1.0 - opacity)
                    + ink.astype(np.float32) * opacity
                ).astype(np.uint8)

                if now >= status_expires:
                    status = f"{gesture.title()} | Brush {BRUSH_SIZES[brush_index]}"
                    if eraser_selected:
                        status = f"{gesture.title()} | Eraser"
                draw_toolbar(
                    frame,
                    controls,
                    scale,
                    header_height,
                    selected_color,
                    BRUSH_SIZES[brush_index],
                    eraser_selected,
                    status,
                )

                if pointer is not None:
                    cursor_color = (250, 250, 250) if gesture == "navigate" else ACCENT_COLOR
                    cv2.circle(frame, pointer, max(5, int(7 * scale)), cursor_color, 2)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    clear_canvas(ink, alpha)
                    show_status("Canvas cleared")
                elif key == ord("s"):
                    try:
                        saved_path = save_canvas(ink, alpha)
                    except OSError as error:
                        print(f"Save failed: {error}", file=sys.stderr)
                        show_status(f"Save failed: {error}")
                    else:
                        show_status(f"Saved {saved_path}")
                elif key == ord("e"):
                    eraser_selected = not eraser_selected
                elif key in (ord("+"), ord("=")):
                    brush_index = min(len(BRUSH_SIZES) - 1, brush_index + 1)
                elif key in (ord("-"), ord("_")):
                    brush_index = max(0, brush_index - 1)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_app()