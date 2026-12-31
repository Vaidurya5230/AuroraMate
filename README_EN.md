# AuroraMate

> Where light becomes art.

[中文](README.md)

A lightweight desktop photo editor written in Python, covering Lightroom-style core workflows: global color grading, histogram, and local mask adjustments. Windows support for now.

---

## Features

- **RAW support**: open camera RAW directly (Canon CR2/CR3, Nikon NEF, Sony ARW, DNG and 800+ formats) with 16-bit linear decoding and ACES filmic tone mapping; white balance, exposure compensation, highlight recovery, film curve and demosaic algorithm (AHD / DCB / AMaZE / VCD / PPG / linear) live at the top of the Adjust panel (only shown for RAW files) and are undoable/redoable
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
- **Histogram**: live RGB histogram split into five draggable zones — Blacks / Shadows / Midtones / Highlights / Whites (Lightroom-style); drag up or down inside a zone to adjust that tonal range. Display curves are Gaussian-smoothed, lightly smoothed in log space, resampled to pixel resolution and antialiased so tonal adjustments never produce comb-like jaggies (the curve editor background is a smooth area chart too). All five values are stored in history and presets, and legacy three-zone presets migrate automatically
- **Local adjustments & multiple masks**: linear gradient, radial gradient, brush and lasso masks (lasso shows a dashed outline while dragging and closes the polygon with a slight feather on release; erase by dragging in Subtract mode); every mask layer keeps its own brightness, contrast, saturation, temperature and sharpness. Multiple masks can coexist and are managed in the Mask list (visibility checkbox, switch active layer, new / rename / delete); undo/redo and export apply every visible mask
- **Mask mode switch**: a selector at the top of the Mask tab switches between Mask / AI selection / Mouse (the default). Leaving the Mask tab falls back to Mouse (drag to pan, wheel to zoom) so a mask brush cursor never lingers on other tabs
- **One-click AI install**: the new "AI runtime" box at the top of the "AI" tab has a "One-click install AI" button. Installed/portable builds download onnxruntime and the three models right inside the app (stored under `%LOCALAPPDATA%\AuroraMate\ai`, never in the install folder) with a progress bar, cancel button and HTTP Range resume; from source it opens a console running `tools/setup_ai.py` (or double-click `一键启用 AI.bat`), installing GPU/CPU inference dependencies and downloading + verifying the LaMa, Real-ESRGAN and SCUNet models. Failed GPU inference falls back to CPU once and shows actionable Chinese guidance; see `ai/README.md`. If you prefer not to install Python/uv, download the standalone `AuroraMate_AI_Models.exe` from Releases, double-click it, pick the `ai/models` folder and it will download and verify all three models
- **AI selection (experimental)**: click an object to auto-select it (powered by SAM), with New selection / Mask overlay / Subtract from mask modes (Mask overlay is the default; New selection creates a new mask layer); drag to paint into the selection, Shift+drag to erase; in subtract mode dragging erases like an eraser, then apply local adjustments directly. Also includes one-click sky / person selection
- **AI removal (experimental)**: erase whatever the mask covers with LaMa and rebuild the surrounding texture. Inference runs in a background thread, is undoable, and the cleaned image participates in single and batch export. The model and onnxruntime are not shipped in the installer; use "One-click install AI" in the AI tab; see `ai/README.md` for setup and limitations
- **AI super-resolution (experimental)**: a new "AI" tab on the right uses Real-ESRGAN x4plus to export the fully adjusted image at 2× / 4×. Tiled inference with feathered seams, GPU preferred, background thread. The model and onnxruntime are not shipped in the installer; use "One-click install AI" in the AI tab; see `ai/README.md`
- **AI outpainting (experimental)**: the "AI" tab can extend every side of the canvas by 10% / 20% / 30% and let LaMa fill the new area. The original center and existing mask stay in place; the expanded image becomes the new base and is recorded in history, so Ctrl+Z undoes it. It reuses the AI removal model with no extra download; the model and onnxruntime are not shipped in the installer; use "One-click install AI" in the AI tab, see `ai/README.md` for limits
- **AI denoising (experimental)**: the "AI" tab runs SCUNet (MIT) disabled by default (strength 0%); clicking "AI denoise" automatically sets the recommended 50%, or you can preset any value in 0~100%. It removes high-ISO noise and grain. The result becomes the new base and is recorded in history (Ctrl+Z undoes it). Very large photos are denoised via a noise residual computed at reduced scale so original detail is preserved; denoising, super-resolution and outpainting are mutually exclusive to avoid GPU contention
- **Canvas free zoom & pan**: the mouse wheel always zooms around the cursor in any mode, no Ctrl needed. Turn on "Free zoom" above the canvas for drag-to-pan and double-click to switch between fit and 2×; `+` / `-` keys also zoom. Free zoom is exclusive with the mask tools, so clicks never trigger AI selection and drags never paint a mask while it is active
- **Non-destructive editing**: original never modified; all edits are reversible
- **Undo & redo**: Ctrl+Z / Ctrl+Y, with a visual history step list showing relative deltas such as "Temperature +650 K", "Exposure +0.7 EV", "Saturation -5%" and "Contrast +10%". History is capped at 40 steps and 512 MB total; dropping old steps releases full-resolution image references and masks, preventing memory growth during repeated large-image AI operations
- **Resizable three-column layout**: both the left panel (navigator + history) and the right panel (feature tabs) have draggable splitters — left 190~360 px, right 280~560 px — and the widths are remembered. The right panel's default width is computed from the cards' natural widths so every card fits at launch without horizontal scrolling (cards and buttons were also slimmed down)
- **Canvas navigator**: always docked at the top of the left panel above History, showing a thumbnail with a live viewport box; click or drag it to jump around the image
- **Crop & transforms**: preset ratios (1:1, 16:9, 9:16, 4:3, etc.), custom ratio, rotatable crop box, draggable adjustment; plus rotate left/right 90°, rotate 180° and flip horizontal, with the mask transformed in sync and fully undoable
- **Export**: adjustable JPEG quality, optional 16-bit PNG / TIFF output, EXIF preservation (orientation normalized to 1), max long-edge scaling, and an embedded sRGB ICC profile in every export; File → Batch Export applies current edits to a whole folder in a background thread with progress and cancel, and asks whether to overwrite existing files or auto-number them (`name_aurora_1.jpg`)
- **EXIF orientation & ICC color management**: photos are auto-rotated from their EXIF orientation on open; images tagged with a non-sRGB ICC profile (Adobe RGB / Display P3) are converted to sRGB via LittleCMS before editing and export, and exports embed an sRGB ICC profile so browsers and viewers never guess the color space; exported files normalize the orientation tag to 1 to prevent double rotation
- **Render pipeline**: a pure-function pipeline shared by preview, single export and background batch export; levels and RGB channel curves are merged into one 3×256 lookup table applied once with an LRU cache (pixel-identical to layer-by-layer application), making slider dragging faster
- **Ergonomics**: restores last window geometry, left/right panel widths and active tab on launch; File → Recent Files remembers the last 8 files; drag & drop images or RAW files onto the window to open them; closing with unsaved edits asks Save / Discard / Cancel (closing is blocked while a batch export runs)
- **Shortcuts & parameter reuse**: hold Space for the original, `+` / `-` / `0` / `1` zoom in, zoom out, fit and 1:1; Edit menu copies/pastes adjustment parameters (Ctrl+Shift+C / Ctrl+Shift+V); recipes can be imported/exported as JSON; Help → Keyboard Shortcuts (F1) lists them all
- **Troubleshooting & updates**: runtime log and uncaught exceptions go to `%LOCALAPPDATA%\AuroraMate\logs\auroramate.log` (Help → Open Log Folder); Help → Check for Updates queries GitHub Releases
- **Tests**: 358 unittest regression tests under `tests/` (adjust/curves/levels/clarity/dehaze/auto tone/5-zone tone histogram/histogram smoothing/transforms/crop/mask/lasso/multi-mask layers/mode switch/histogram/LUT validation/HSL/white balance/vignette/grain/history labels and memory cap/export/16-bit export/background batch export/presets/EXIF orientation and ICC/RAW demosaic/merged tone LUT/AI removal/AI super-resolution/AI outpainting/AI denoising/AI install resume/AI fallback and setup/canvas zoom and navigator/three-column layout and settings/settings and drag & drop/unsaved prompt/shortcuts and recipe JSON round-trip/logging and update check/version sync/release script/build check), run `python -m unittest discover -s tests -v`
- **Large image support**: preview-based editing with full-resolution export, smooth on 6000×4000 photos

## Quick start

### Option 1: Use the release build (no Python needed)

Download `AuroraMate_v0.6_Setup.exe` (installer) or `AuroraMate_v0.6_Windows.zip` (portable) from [Releases](../../releases).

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
  main_window.py       main window (UI assembly & interaction)
  canvas.py            photo canvas & mask drawing
  mask_layers.py       multi-mask layer data model
  histogram_widget.py  histogram widget
  ai_panel.py          AI tab and one-click install UI
  ai_installer.py      packaged AI installer (resume + checksum)
  export_mixin.py      export / batch export mixin
  lut_mixin.py         filter LUT management mixin
  preset_mixin.py      color recipe management mixin
  raw_mixin.py         RAW parameter interaction mixin
  extra_panel.py       curves / levels / transforms panel mixin
  ui_constants.py      shared UI constants
  export_worker.py     background batch export thread
  settings.py          QSettings memory, recent files and folders
  app_log.py           runtime log and crash logging
  update_checker.py    GitHub Releases update check
  version.py           version read from root VERSION file
engine/              engine layer (pure image processing, no UI)
  image_io.py          image I/O (EXIF orientation, ICC to sRGB, 16-bit export, EXIF write-back)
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
  pipeline.py          render pipeline shared by preview, export and batch export
  tone_lut.py          merged levels + curves lookup table (single pass + LRU cache)
ai/                  AI experiments (loaded on demand, no startup cost)
  sam_engine.py       SAM wrapper: click-to-select segmentation
  smart_mask.py       one-click sky / person selection
  inpaint_engine.py   LaMa removal engine (local ONNX inference)
  demo_click_segment.py  standalone interactive demo
  demo_inpaint.py     command-line removal demo
resources/           icon & splash screen
  luts/               film filter presets (.cube; first 5 CC BY-SA 4.0, see CREDITS.md; 8 procedurally generated)
tools/                developer tools
  generate_luts.py     regenerate all procedural LUTs
  setup_ai.py          source-build AI environment setup script
  version_sync.py      version single-source sync: VERSION → brand.json / README / iss
  check_build.py       build artifact checks (version / modules / size / launch smoke)
  release.py           one-command release: tests → build → installer → checksums → (optional) upload
VERSION              single source of truth for the version (plain text, e.g. 0.6)
.github/workflows/   CI: Windows offscreen tests + PyInstaller build check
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
