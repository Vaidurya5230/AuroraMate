# AuroraMate

> Where light becomes art.

[中文](README.md)

A lightweight desktop photo editor written in Python — just for fun, with a small feature set: global color grading, histogram, and local mask adjustments.  
Windows support for now.

---

## What's new in v0.7

- **Built-in lens database**: ships ~1500 lensfun profiles; opening a photo auto-matches the lens / focal length / aperture from EXIF and corrects distortion and vignetting without any profile file. You can also pick a lens manually or import `.lcp` / lensfun `.xml` in the Effects tab
- **Upright perspective correction**: the Crop tab offers Auto / Level / Vertical / Full / Guided modes plus manual sliders, auto-zooms to fill the frame without black borders; undoable and stored in recipes
- **Lens blur (depth-of-field blur)**: depth-layered blur in the Effects tab with bokeh shapes, highlight boost, click-to-focus and a depth-map view; the AI depth model is downloaded via "One-click install AI" and falls back to a simple estimate when not installed
- **Clone stamp**: the Retouch tab on the right — Alt+click to set the source, drag to paint; brush size / hardness / opacity / aligned are adjustable; every stroke is an undoable history step and works with lens correction and Upright
- **Preview performance & zoomed inspection overhaul**: cached geometry correction, background rendering for large photos, viewport-based canvas painting with HiDPI support; when zoomed in, original-resolution detail is rendered in the background for the viewport, 1:1 matches original pixels, and wheel zoom is capped at 20000%
- **Fixes**: RAW highlights no longer turn black; Hold for Original and the left side of the split slider now show the untouched image as opened; the split slider now drags properly in portrait orientation and mouse mode

Full details in the [v0.7 release notes](installer/RELEASE_NOTES_v0.7.md).

## Features

- **RAW support**: open camera RAW directly, 16-bit linear decoding + ACES filmic tone mapping; white balance, exposure compensation, highlight compression, film curve and demosaic algorithm are adjustable at the top of the Adjust tab, undoable/redoable
- **One-click white balance**: click once in the Adjust tab to find areas that should be neutral gray, estimate RGB gains and correct color casts; works for JPEG and RAW, and the RAW white balance underneath can still be fine-tuned separately; undoable
- **Curves & levels**: RGB master curve plus red/green/blue channel curves (drag to add/remove control points, live histogram behind); levels support input black/white points, midtone gamma and output black/white points; everything goes into history and recipes and is undoable
- **Auto tone**: located below One-click White Balance and above Basic; one click estimates black/white points, gamma and a mild color-cast correction; parameters are saved and undoable
- **HSL color mixing**: eight colors — red / orange / yellow / green / aqua / blue / purple / magenta — each with hue, saturation and luminance; neighboring colors blend smoothly and grays are unaffected
- **Color recipes**: save the current full parameter set as JSON in Documents/AuroraMate/Presets; apply from a dropdown in one click, undoable; pair with batch export for a one-click workflow
- **Before/after slider**: drag the vertical line in the middle of the canvas — the most original photo on the left, edited on the right; the Hold for Original button stays and shows the original image as opened
- **Film presets**: 13 looks — 5 spektrafilm emulations + 8 procedurally generated AuroraMate styles; adjustable strength and stacks with other edits. Copied to Documents/AuroraMate/LUTs on first launch; new versions add missing files without overwriting your edits; add or remove `.cube` files freely and click Refresh to apply
- **Vignette & film grain**: the Effects tab adjusts vignette strength / radius / softness and grain strength / size / colorization
- **Lens correction**: built-in lensfun open-source lens database (~1500 lenses, all makers, CC BY-SA 3.0, see `resources/lensfun/README.md`); when a photo is opened, the lens model, focal length and aperture are matched from EXIF to correct radial distortion and lens vignetting, usable without any profile file; the top of the Effects tab also lets you pick a lens from the built-in list or import Adobe `.lcp` / lensfun `.xml` files
- **Lens blur (depth-of-field blur)**: the Effects tab provides four sliders — Blur Amount / Focus Position / Focus Range / Highlight Boost — a bokeh shape, "Click the image to pick focus" and "Show depth map". When the AI depth model is available (Depth Anything V2 Small, downloaded via "One-click install AI", Apache-2.0) it follows the estimated depth; without AI it falls back to a simple estimate based on local detail and composition, so the feature works out of the box.
- **Clone stamp**: the Retouch tab on the right enables the clone tool as soon as you open it: hold **Alt** and click the image to set the source point (sky-blue crosshair), then hold the left button and drag over the area to cover — the sampled region follows the brush with the same offset and the result is shown live; provides brush size, edge hardness, opacity and "Aligned" (reuse the same offset across strokes / restart from the source point each stroke)
- **Histogram**: live RGB histogram split horizontally into five zones — Blacks / Shadows / Midtones / Highlights / Whites (Lightroom-style); hold and drag up or down in a zone to adjust that tonal range
- **Local adjustments & multiple masks**: linear gradient, radial gradient, brush and lasso masks; each mask has its own local brightness / contrast / saturation / temperature / sharpness; multiple masks can coexist — in the Masks list, toggle visibility, switch the active mask, create / rename / delete; undo/redo and export apply all visible masks
- **Mask mode switch**: at the top of the Mask tab you can switch between Mask / AI selection / Mouse, defaulting to Mouse (drag to pan, wheel to zoom); leaving the Mask tab returns to Mouse automatically, so no mask brush cursor lingers
- **One-click AI install**: the "AI runtime" box at the top of the "AI" tab — click "One-click install AI": installed/portable builds download onnxruntime and four models in-app (to `%LOCALAPPDATA%\AuroraMate\ai`, never the install folder), with a progress bar, cancel and resume support; source builds open a console running `tools/setup_ai.py` (or double-click `一键启用 AI.bat`), installing GPU/CPU inference dependencies and downloading + verifying LaMa, Real-ESRGAN, SCUNet and the depth model (Depth Anything V2 Small); GPU inference failures fall back to CPU with Chinese troubleshooting guidance — see `ai/README.md`. Without Python/uv, download the standalone `AuroraMate_AI_Models.exe` from Releases, double-click it, pick the `ai/models` folder and it downloads and verifies all four models
- **AI selection (experimental)**: click the image once to auto-select an object, with "New selection / Mask overlay / Subtract from mask" compose modes; drag to paint more, Shift+drag to erase, and dragging in subtract mode erases (eraser); then apply local adjustments. Also includes one-click sky / person selection
- **AI removal (experimental)**: erase objects covered by the mask with LaMa and fill in from surrounding texture; background inference doesn't block the UI, undoable, and removal participates in single and batch export. The model and onnxruntime are not shipped with the installer; download on demand via "One-click install AI" in the AI tab; see `ai/README.md`
- **AI super-resolution (experimental)**: the "AI" tab on the right uses Real-ESRGAN x4plus to upscale the graded image to 2× / 4× and export a new file; tiled feathered stitching, GPU preferred, background inference doesn't block the UI. The model and onnxruntime are not shipped with the installer; download via "One-click install AI" in the AI tab; see `ai/README.md`
- **AI outpainting (experimental)**: the "AI" tab expands the canvas by 10% / 20% / 30% on each side and fills the new area with LaMa; the original center and existing mask positions stay unchanged; the expanded image becomes the new base and is recorded in history, undoable with Ctrl+Z. Shares the AI removal model, no extra download; the model and onnxruntime are not shipped with the installer; download via "One-click install AI" in the AI tab; limits in `ai/README.md`
- **AI denoising (experimental)**: the "AI" tab uses SCUNet to remove high-ISO noise and grain; disabled by default, and clicking "AI denoise" automatically switches to the default 50%; the result becomes the new base and is recorded in history, undoable with Ctrl+Z. For very large images the noise residual is computed at a reduced size and added back to preserve original detail; mutually exclusive with super-resolution / outpainting to avoid competing for the GPU
- **Crop & rotate/flip**: preset ratios, custom ratio, rotate crop box, drag to adjust; plus rotate left/right 90°, rotate 180° and flip horizontal
- **Upright perspective correction**: the Crop tab provides six modes — Off / Auto / Level / Vertical / Full / Guided. **Auto** uses Sobel edges + Hough transform to find long near-horizontal/vertical lines and fits radial perspective to correct keystone and tilt; **Level** only levels tilt, **Vertical** only fixes converging verticals, **Full** fixes both vertical and horizontal perspective; **Guided** lets you drag guide lines along lines that should be horizontal or vertical (1–4 lines, at least 2 to take effect) and solves precisely from the guides. Four manual sliders: Vertical / Horizontal / Rotate / Zoom
- **Export**: adjustable JPEG quality, PNG / TIFF with optional 16-bit output, preserve original EXIF (orientation tag normalized to 1), max long-edge scaling, sRGB ICC profile embedded in every export; File → Batch Export Folder applies the current grade to a whole folder in a background thread, cancelable with progress, and asks whether to overwrite or auto-number same-name files (`name_aurora_1.jpg`)
- **EXIF orientation & ICC color management**: photos are oriented by EXIF on open; images with a non-sRGB ICC profile are converted to sRGB with LittleCMS before editing and export, and exports embed an sRGB ICC profile so browsers and viewers never guess the color space
- **Shortcuts & parameter reuse**: hold Space to view the original; `+` / `-` / `0` / `1` zoom in, zoom out, fit and 1:1; the Edit menu supports copy/paste adjustment parameters (Ctrl+Shift+C / Ctrl+Shift+V); recipe groups can import/export JSON for sharing or backup; Help → Keyboard Shortcuts (F1) lists all shortcuts

## Quick start

### Option 1: Download the release build (no Python needed)

Download `AuroraMate_v0.7_Setup.exe` (installer) or `AuroraMate_v0.7_Windows.zip` (portable) from [Releases](../../releases).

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

On Windows, double-click `run.vbs` to start.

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
  clone_panel.py       clone stamp panel & stroke interaction mixin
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
  upright.py           Upright perspective correction (homography, auto line detection, guided solver, auto-fit zoom)
  lut.py               3D LUT filter engine (.cube parse + trilinear interpolation + axis validation)
  vignette.py          vignette (diagonal normalization + smoothstep)
  lens.py              lens correction (Adobe .lcp / lensfun .xml parser, distortion + vignette)
  lens_db.py           bundled lensfun library index and EXIF lens/focal matching
  lens_blur.py         lens blur (depth-based bokeh: disk/polygon kernels, layered radius blend, highlight bokeh)
  depth.py             depth estimation (Depth Anything V2 Small ONNX, heuristic fallback)
  roi.py               zoomed-inspection ROI rendering (lens/Upright region processing, mask cropping)
  clone_stamp.py       clone stamp (soft round brush, single-stroke coverage compositing, offset source sampling)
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
VERSION              single source of truth for the version (plain text, e.g. 0.7)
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

The built-in lens database comes from [lensfun](https://github.com/lensfun/lensfun) and is licensed under CC BY-SA 3.0 (see `resources/lensfun/COPYING.CC_BY-SA_3.0` and `resources/lensfun/README.md`); the first 5 film LUTs come from spektrafilm (CC BY-SA 4.0, see `CREDITS.md`). The depth model used by Lens Blur is Depth Anything V2 Small (Apache-2.0), downloaded on demand by the in-app AI installer rather than bundled in the installer.
