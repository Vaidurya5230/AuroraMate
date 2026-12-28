# AuroraMate

> Where light becomes art.

[中文](README.md)

A lightweight desktop photo editor written in Python, covering Lightroom-style core workflows: global color grading, histogram, and local mask adjustments. Windows support for now.

---

## Features

- **RAW support**: open camera RAW directly (Canon CR2/CR3, Nikon NEF, Sony ARW, DNG and 800+ formats) with 16-bit linear decoding and ACES filmic tone mapping; white balance, exposure compensation, highlight recovery and film curve live at the top of the Adjust panel (only shown for RAW files) and are undoable/redoable
- **One-click white balance**: estimates RGB gains from pixels that should be neutral and corrects color casts in one click; works on JPEG and RAW, while the underlying RAW white-balance mode stays independently adjustable. Undoable
- **Global adjustments**: the "Basic" group contains brightness, contrast, saturation, temperature, sharpness, clarity and dehaze in that order. Temperature shows a live Kelvin readout (0 = 5500K, -100 = 2500K, +100 = 12000K); clarity boosts mid-frequency local contrast without amplifying color noise, and dehaze uses a dark-channel prior to recover washed-out contrast
- **Curves & levels**: RGB master curve plus red/green/blue channel curves with draggable control points over a live histogram; levels with input black/white, midtone gamma and output black/white. Everything is stored in history and presets, and is undoable
- **Auto tone**: placed right below one-click white balance and above Basic; estimates black/white points, gamma and a mild color-cast correction in one click, saved as undoable parameters
- **Wheel-safe sliders**: sliders ignore the mouse wheel until you click or drag them, so scrolling the panel never changes a value by accident; clicking elsewhere disarms them
- **HSL color mixing**: eight hue ranges (red/orange/yellow/green/aqua/blue/purple/magenta), each with hue, saturation and luminance sliders; neighboring hues blend smoothly and neutrals are untouched
- **Color recipes**: save the full parameter set (global/tones/HSL/curves/levels/clarity/dehaze/auto tone/white balance/local/filter/effects/RAW) as a JSON file in Documents/AuroraMate/Presets; apply any recipe from a dropdown, undoable; pair with batch export for a one-click workflow
- **Before/after slider**: drag the divider on the canvas — original on the left, edited on the right; the hold-to-compare button remains available
- **Film presets**: 13 looks — 5 spektrafilm simulations plus 8 procedurally generated styles (cool cinema, teal-orange, faded film, B&W high contrast, tungsten warm, soft matte, linen retro, blue night). Strength is adjustable and presets stack with other edits. A red/blue-axis sanity check flags broken `.cube` files in the UI. On first run presets are copied to Documents/AuroraMate/LUTs; new versions add missing files without overwriting your edits
- **Vignette & film grain**: the Effects tab offers vignette strength/radius/softness and grain strength/size/colorization. The vignette is normalized by the image diagonal so any aspect ratio stays natural; grain is luminance-weighted, RGB-correlated and seed-locked, so the preview and full-resolution export share the exact same pattern
- **Histogram**: live RGB histogram with draggable shadow/midtone/highlight zones
- **Local adjustments**: linear gradient, radial gradient and brush masks (erase by dragging in Subtract mode); fine-tune brightness, contrast, saturation, temperature and sharpness inside the selected area
- **One-click AI setup (source only)**: double-click `一键启用 AI.bat` in the project root to install GPU/CPU inference dependencies and download + verify the LaMa, Real-ESRGAN and SCUNet models automatically. Failed GPU inference falls back to CPU once and shows actionable Chinese guidance; see `ai/README.md`
- **AI selection (experimental)**: click an object to auto-select it (powered by SAM), with new/add/subtract mask modes; drag to paint into the selection, Shift+drag to erase; in subtract mode dragging erases like an eraser, then apply local adjustments directly. Also includes one-click sky / person selection
- **AI removal (experimental, source only)**: erase whatever the mask covers with LaMa and rebuild the surrounding texture. Inference runs in a background thread, is undoable, and the cleaned image participates in single and batch export. The model and onnxruntime are not shipped in the installer; see `ai/README.md` for setup and limitations
- **AI super-resolution (experimental, source only)**: a new "AI" tab on the right uses Real-ESRGAN x4plus to export the fully adjusted image at 2× / 4×. Tiled inference with feathered seams, GPU preferred, background thread. The model and onnxruntime are not shipped in the installer; see `ai/README.md`
- **AI outpainting (experimental, source only)**: the "AI" tab can extend every side of the canvas by 10% / 20% / 30% and let LaMa fill the new area. The original center and existing mask stay in place; the expanded image becomes the new base and is recorded in history, so Ctrl+Z undoes it. It reuses the AI removal model with no extra download; the model and onnxruntime are not shipped in the installer, see `ai/README.md` for setup and limits
- **AI denoising (experimental, source only)**: the "AI" tab runs SCUNet (MIT) with a strength slider (default 50%, range 0~100%) to remove high-ISO noise and grain. The result becomes the new base and is recorded in history (Ctrl+Z undoes it). Very large photos are denoised via a noise residual computed at reduced scale so original detail is preserved; denoising, super-resolution and outpainting are mutually exclusive to avoid GPU contention
- **Canvas zoom & pan**: Ctrl+mouse wheel zooms around the cursor in any mode. The "Zoom / browse" toggle adds wheel zoom, drag-to-pan and double-click to switch between fit and 2×. It is exclusive with the mask tools, so clicks never trigger AI selection and drags never paint a mask while it is active
- **Non-destructive editing**: original never modified; all edits are reversible
- **Undo & redo**: Ctrl+Z / Ctrl+Y, with a visual history step list showing relative deltas such as "Temperature +650 K", "Exposure +0.7 EV", "Saturation -5%" and "Contrast +10%". History is capped at 40 steps and releases full-resolution image references when old steps are dropped, preventing memory growth during repeated large-image AI operations
- **Resizable right panel**: drag the divider between the canvas and the right-hand tabs to adjust their widths; the right panel is limited to 260~560 px so there is room for curves and other controls
- **Canvas navigator**: a thumbnail with a live viewport box sits in the bottom-right corner while zoomed in; click or drag it to jump around the image, toggle it from the toolbar
- **Crop & transforms**: preset ratios (1:1, 16:9, 9:16, 4:3, etc.), custom ratio, rotatable crop box, draggable adjustment; plus rotate left/right 90°, rotate 180° and flip horizontal, with the mask transformed in sync and fully undoable
- **Export**: adjustable JPEG quality, EXIF preservation, max long-edge scaling; File → Batch Export applies current edits to a whole folder
- **Tests**: 208 unittest regression tests under `tests/` (adjust/curves/levels/clarity/dehaze/auto tone/transforms/crop/mask/histogram/LUT validation/HSL/white balance/vignette/grain/history labels and cap/export/presets/AI removal/AI super-resolution/AI outpainting/AI denoising/canvas zoom and navigator/AI fallback and setup), run `python -m unittest discover -s tests -v`
- **Large image support**: preview-based editing with full-resolution export, smooth on 6000×4000 photos

## Quick start

### Option 1: Use the release build (no Python needed)

Download `AuroraMate_v0.5_Setup.exe` (installer) or `AuroraMate_v0.5_Windows.zip` (portable) from [Releases](../../releases).

### Option 2: Run from source

Requires Python 3.11+ ([uv](https://github.com/astral-sh/uv) recommended).

```bash
# Create virtual environment
uv venv

# Install dependencies
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# Run (with console, useful for errors)
.venv/Scripts/python.exe main.py
```

On Windows, double-click `run.vbs` to start **without a console window**. The old `run.bat` still works but flashes a console briefly.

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
  hsl.py               eight-range HSL color mixing
  white_balance.py     one-click white balance estimation & application
  histogram.py         histogram computation
  mask.py              mask generation & blending
  preview.py           large-image preview
  crop.py              crop ratio computation & execution
  lut.py               3D LUT filter engine (.cube parse + trilinear interpolation + axis validation)
  vignette.py          vignette (diagonal normalization + smoothstep)
  grain.py             film grain (tileable noise + luminance weighting + fixed seed)
  raw.py               RAW linear engine (16-bit decode + exposure/WB + ACES tone mapping)
  presets.py           color recipe serialization & compatibility handling
ai/                  AI experiments (loaded on demand, no startup cost)
  sam_engine.py       SAM wrapper: click-to-select segmentation
  smart_mask.py       one-click sky / person selection
  inpaint_engine.py   LaMa removal engine (local ONNX inference)
  demo_click_segment.py  standalone interactive demo
  demo_inpaint.py     command-line removal demo
resources/           icon & splash screen
  luts/               film filter presets (.cube; first 5 CC BY-SA 4.0, see CREDITS.md; 8 procedurally generated)
tools/                 developer tools
  generate_luts.py     regenerate all procedural LUTs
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
- [x] Eight-range HSL color mixing + one-click white balance
- [x] Vignette & film grain + LUT loading sanity check
- [ ] Mask feather & invert
- [ ] macOS / Linux support

## License

This project is licensed under the [MIT License](LICENSE). You are free to use, modify, and distribute it commercially, provided you retain the copyright notice.
