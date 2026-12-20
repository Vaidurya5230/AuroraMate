# AuroraMate

> Where light becomes art.

[中文](README.md)

A lightweight desktop photo editor written in Python, covering Lightroom-style core workflows: global color grading, histogram, and local mask adjustments. Windows support for now.

---

## Features

- **RAW support**: open camera RAW directly (Canon CR2/CR3, Nikon NEF, Sony ARW, DNG and 800+ formats) with 16-bit linear decoding and ACES filmic tone mapping; white balance, exposure compensation, highlight recovery and film curve live at the top of the Adjust panel (only shown for RAW files) and are undoable/redoable
- **Global adjustments**: brightness, contrast, saturation, temperature, sharpness
- **Film presets**: 5 film simulations (Portra 400, Gold 200, Velvia 100, etc.) with adjustable strength, stackable with other edits; on first run they are copied to Documents/AuroraMate/LUTs — every preset lives there and can be added, deleted or edited as a `.cube` file, with Refresh and Restore Defaults buttons
- **Histogram**: live RGB histogram with draggable shadow/midtone/highlight zones
- **Local adjustments**: linear gradient, radial gradient and brush masks (erase by dragging in Subtract mode); fine-tune brightness, contrast, saturation, temperature and sharpness inside the selected area
- **AI selection (experimental)**: click an object to auto-select it (powered by SAM), with new/add/subtract mask modes; drag to paint into the selection, Shift+drag to erase; in subtract mode dragging erases like an eraser, then apply local adjustments directly. Also includes one-click sky / person selection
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

### Optional: enable AI selection

AI selection needs PyTorch and SAM. It is loaded on first use only, so ordinary editing starts fast. Follow [ai/README.md](ai/README.md) to install dependencies and download the model weights (~358 MB, not shipped with the repo). Without them everything else still works; clicking the AI button shows a hint.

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
  lut.py               3D LUT filter engine (.cube parse + trilinear interpolation)
  raw.py               RAW linear engine (16-bit decode + exposure/WB + ACES tone mapping)
ai/                  AI experiments (loaded on demand, no startup cost)
  sam_engine.py       SAM wrapper: click-to-select segmentation
  smart_mask.py       one-click sky / person selection
  demo_click_segment.py  standalone interactive demo
resources/           icon & splash screen
  luts/               film filter presets (.cube, CC BY-SA 4.0, see CREDITS.md)
samples/             helper scripts
```

The UI layer and engine layer are separated: the engine only deals with pixels and knows nothing about UI, making it easy to swap the interface or add GPU acceleration later.

## Tech stack

Python 3.13 · PySide6 (Qt) · Pillow · NumPy · rawpy (LibRaw) · PyInstaller

## Roadmap

- [x] AI click-to-select subject (SAM, connected to the mask tab)
- [x] One-click sky / person selection
- [x] Local adjustments for brightness / contrast / saturation / temperature / sharpness
- [x] RAW linear workflow (16-bit decode + ACES tone mapping)
- [ ] Mask feather & invert
- [ ] macOS / Linux support

## License

This project is licensed under the [MIT License](LICENSE). You are free to use, modify, and distribute it commercially, provided you retain the copyright notice.
