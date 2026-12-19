# AuroraMate

> Where light becomes art.

[中文](README.md)

A lightweight desktop photo editor written in Python, covering Lightroom-style core workflows: global color grading, histogram, and local mask adjustments. Windows support for now.

---

## Features

- **Global adjustments**: brightness, contrast, saturation, temperature, sharpness
- **Histogram**: live RGB histogram with draggable shadow/midtone/highlight zones
- **Local adjustments**: linear gradient, radial gradient, brush and eraser masks
- **Non-destructive editing**: original never modified; all edits are reversible
- **Undo & redo**: Ctrl+Z / Ctrl+Y, with a visual history step list
- **Crop**: preset ratios (1:1, 16:9, 9:16, 4:3, etc.), custom ratio, rotatable crop box, draggable adjustment
- **Large image support**: preview-based editing with full-resolution export, smooth on 6000×4000 photos

## Quick start

### Option 1: Use the release build (no Python needed)

Download `AuroraMate_v0.1_Windows.zip` from [Releases](../../releases), unzip, and run `AuroraMate.exe`.

### Option 2: Run from source

Requires Python 3.11+ ([uv](https://github.com/astral-sh/uv) recommended).

```bash
# Create virtual environment
uv venv

# Install dependencies
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Run
.venv/Scripts/python.exe main.py
```

Windows users can simply double-click `run.bat`.

## Project structure

```
main.py              entry point
app/                 UI layer
  main_window.py       main window
  canvas.py            photo canvas & mask drawing
  histogram_widget.py  histogram widget
engine/              engine layer (pure image processing, no UI)
  image_io.py          image I/O
  adjust.py            brightness/contrast/saturation/temperature/sharpness/tones
  histogram.py         histogram computation
  mask.py              mask generation & blending
  preview.py           large-image preview
  crop.py              crop ratio computation & execution
resources/           icon & splash screen
samples/             helper scripts
```

The UI layer and engine layer are separated: the engine only deals with pixels and knows nothing about UI, making it easy to swap the interface or add GPU acceleration later.

## Tech stack

Python 3.13 · PySide6 (Qt) · Pillow · NumPy · PyInstaller

## Roadmap

- [ ] AI-powered smart masks (auto-detect subject / sky)
- [ ] More local adjustment parameters
- [ ] Mask feather & invert
- [ ] macOS / Linux support

## License

This project is licensed under the [MIT License](LICENSE). You are free to use, modify, and distribute it commercially, provided you retain the copyright notice.
