import sys

from PySide6.QtWidgets import QApplication

from app import DetectionWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("Object Vision")
    window = DetectionWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
