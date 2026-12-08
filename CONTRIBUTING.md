# Contributing to OpenGaze Desktop

Thanks for helping. Real-camera accuracy reports are as valuable as code: the tracker's quality
depends on cameras, lighting, monitors and faces that one developer cannot cover alone.

## Development setup

Windows with Python 3.11 or 3.12 is the supported development platform.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[cpu,dev]"
python scripts\download_models.py
```

## Before opening a pull request

```powershell
python -m pytest -q
python -m ruff check eyetracker tests benchmarks
python -m ruff format --check eyetracker tests benchmarks
```

- Keep pull requests focused on one change and describe what it fixes and how you verified it.
- Add or update tests for behavior changes. Calibration and geometry changes should come with a
  numeric check (a test or a script under `scripts/`) rather than only a visual impression.
- If a change affects accuracy or latency, include before/after numbers from
  `benchmarks/` or from a calibration run, and say which camera and resolution you used.
- Never commit camera frames, face images, recordings or datasets. `recordings/` and
  `datasets/` are gitignored for that reason.
- Model binaries are downloaded on demand and must not be committed.

## Reporting accuracy

Open an issue with the **Accuracy report** template and include:

- camera model, resolution and FPS, and whether lens intrinsics were calibrated;
- monitor size, resolution, and distance from your eyes;
- lighting conditions and whether you wear glasses;
- the metrics shown after calibration and after the 25-point benchmark.

The numeric calibration run stored under `%LOCALAPPDATA%\OpenGaze\calibration_runs` contains no
camera frames or face images. Attach it only if you are comfortable sharing it.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE), the same license as the project.
