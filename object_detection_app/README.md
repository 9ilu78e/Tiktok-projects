# Object Vision — Real-Time AI Object Detection

A Windows desktop object-detection app built with Python, PySide6, OpenCV, and
Ultralytics YOLO. It starts with the default webcam, draws labeled bounding
boxes, shows the current object count and processing FPS, and can analyze still
images or video files.

## Requirements

- Windows 10 or 11 (64-bit)
- Python 3.10–3.12
- A webcam for live camera detection
- Internet access on first launch to download `yolo11n.pt` automatically

The default YOLO11 Nano weights are lightweight and run on the CPU; a
compatible NVIDIA GPU and CUDA-enabled PyTorch can improve throughput but are
not required.

## Install

Open PowerShell in this folder and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell does not allow environment activation, use the venv interpreter
directly:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

With the virtual environment activated:

```powershell
python main.py
```

Or without activation:

```powershell
.\.venv\Scripts\python.exe main.py
```

The app opens the default webcam automatically. Windows may prompt you to grant
camera access. The first run downloads YOLO weights, so allow a little extra
time for initialization.

## Use

- **Pause / Resume detection**: pause inference or continue it.
- **Use webcam**: return to the default camera.
- **Open image / Open video**: choose a local image or video file.
- **Confidence threshold**: adjust the minimum detection confidence for the
  next source.
- **Select YOLO weights**: load a compatible local Ultralytics `.pt` model;
  choosing weights restarts live camera detection.
- **Save detection**: save the current annotated frame as a JPG and its
  detections (labels, confidence, and box coordinates) as JSON in the
  `detections` folder.
- **Quit / Esc**: close the app.

The default `yolo11n.pt` model is pretrained on COCO. It recognizes the COCO
classes such as people, cars, bottles, chairs, laptops, and common animals; it
does not include classes such as pens or rulers. For those categories, select
a YOLO model trained with the desired classes. Detection availability depends
on the classes in the selected model.

## Project layout

```text
object_detection_app/
├── app.py            # PySide6 interface and application controls
├── detector.py       # Background camera/video/image inference and export
├── main.py           # Application entry point
├── requirements.txt
└── README.md
```
