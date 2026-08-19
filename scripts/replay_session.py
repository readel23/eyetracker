from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from eyetracker.recording.replay import ReplayTimeline, iter_recording
from eyetracker.ui.replay_dialog import ReplayDialog


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay an OpenGaze CSV recording full-screen")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    timeline = ReplayTimeline(list(iter_recording(args.recording)), speed=args.speed)
    if not timeline.samples:
        parser.error("recording contains no valid gaze samples")
    app = QApplication(sys.argv[:1])
    dialog = ReplayDialog(timeline)
    dialog.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
