from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from eyetracker.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("OpenGaze Desktop")
    app.setOrganizationName("OpenGaze")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
