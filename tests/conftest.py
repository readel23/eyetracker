"""Keep the suite from reading the developer's own saved settings.

`MainWindow` initialises its geometry controls from `QSettings("OpenGaze",
"OpenGaze Desktop")` -- on Windows, the registry -- so screen size, camera gap,
camera offsets and rotations all start at whatever the last live session left
behind. Fifteen values enter the window that way.

That makes any assertion about those controls a statement about the machine
rather than about the code. `test_saved_validated_measured_geometry_restores_
derived_scale_and_bias` expects a camera anchor of (0, 178, 12.5): the 178 comes
from a 33.6 cm screen height saved on one machine and the 12.5 from a camera
depth offset saved there too. On a machine carrying different values the same
code produces something else and the test fails, having found nothing wrong.
It fails here for exactly that reason.

Redirecting those settings to a throwaway ini file makes every test see the
defaults declared in `eyetracker.config`, so a green suite means the code is
right rather than that the machine happens to agree with it. It also stops the
suite writing into the settings of an application the user may have running.

`QSettings.setDefaultFormat` is not enough on its own -- the two-argument
constructor still resolves to the native backend here -- so the class the
window imports is replaced with one that opens a file instead.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings


def _isolated_settings_class(path: Path) -> type[QSettings]:
    class IsolatedQSettings(QSettings):
        """Ignores the organisation and application and opens one ini file."""

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            super().__init__(str(path), QSettings.Format.IniFormat)

    return IsolatedQSettings


@pytest.fixture(scope="session", autouse=True)
def isolated_qsettings() -> Iterator[Path]:
    """Point every QSettings the UI creates at a temporary file.

    Session-scoped and autouse because the redirection has to be in place
    before the first window is built, and nothing should be able to opt out of
    it by accident.
    """
    patcher = pytest.MonkeyPatch()
    with tempfile.TemporaryDirectory(prefix="opengaze-tests-") as directory:
        path = Path(directory) / "settings.ini"
        isolated = _isolated_settings_class(path)
        for module in ("eyetracker.ui.main_window",):
            patcher.setattr(f"{module}.QSettings", isolated, raising=False)
        try:
            yield path
        finally:
            patcher.undo()
