# AuroraMate

> 让每一道光，都恰到好处。
> Where light becomes art.

一个用 Python 编写的轻量级桌面修图软件，功能对标 Lightroom 的核心工作流：全局调色、直方图、局部蒙版调整。目前支持 Windows。

A lightweight desktop photo editor written in Python, covering Lightroom-style core workflows: global color grading, histogram, and local mask adjustments. Windows support for now.

---

## 功能 / Features

- **全局调整 / Global adjustments**：亮度、对比度、饱和度、色温、锐化
  (Brightness, contrast, saturation, temperature, sharpness)
- **直方图 / Histogram**：实时 RGB 直方图，可分区拖拽调整阴影/中间调/高光
  (Live RGB histogram with draggable shadow/midtone/highlight zones)
- **局部调整 / Local adjustments**：线性渐变、径向渐变、画笔、橡皮擦蒙版
  (Linear gradient, radial gradient, brush and eraser masks)
- **非破坏性编辑 / Non-destructive editing**：原图永不修改，所有调整可回溯
  (Original never modified; all edits are reversible)
- **撤销/重做 / Undo & redo**：Ctrl+Z / Ctrl+Y，带可视化历史步骤列表
  (Ctrl+Z / Ctrl+Y, with a visual history step list)
- **大图支持 / Large image support**：预览编辑 + 全分辨率导出，流畅处理 6000×4000 照片
  (Preview-based editing with full-resolution export, smooth on 6000×4000 photos)

## 快速开始 / Quick start

### 方式一：下载发布包（无需 Python）/ Use the release build

到 [Releases](../../releases) 下载 `AuroraMate_v0.1_Windows.zip`，解压后双击 `AuroraMate.exe` 即可。

Download `AuroraMate_v0.1_Windows.zip` from Releases, unzip, and run `AuroraMate.exe`. No Python needed.

### 方式二：从源码运行 / Run from source

需要 Python 3.11+（推荐用 [uv](https://github.com/astral-sh/uv) 管理依赖）。

Requires Python 3.11+ ([uv](https://github.com/astral-sh/uv) recommended).

```bash
# 创建虚拟环境 / Create virtual environment
uv venv

# 安装依赖 / Install dependencies
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 运行 / Run
.venv/Scripts/python.exe main.py
```

Windows 用户也可以直接双击 `run.bat`。

Windows users can simply double-click `run.bat`.

## 项目结构 / Project structure

```
main.py              程序入口 / entry point
app/                 界面层 / UI layer
  main_window.py       主窗口 / main window
  canvas.py            照片画布与蒙版绘制 / photo canvas & mask drawing
  histogram_widget.py  直方图控件 / histogram widget
engine/              引擎层 / engine layer (pure image processing, no UI)
  image_io.py          图像读写 / image I/O
  adjust.py            亮度/对比度/饱和度/色温/锐化/色调 / adjustments
  histogram.py         直方图计算 / histogram computation
  mask.py              蒙版生成与混合 / mask generation & blending
  preview.py           大图预览 / large-image preview
resources/           图标与启动画面 / icon & splash screen
samples/             辅助脚本 / helper scripts
```

界面层与引擎层分离：引擎层只处理像素、不认识任何 UI 代码，方便将来替换界面或加入 GPU 加速。

The UI layer and engine layer are separated: the engine only deals with pixels and knows nothing about UI, making it easy to swap the interface or add GPU acceleration later.

## 技术栈 / Tech stack

Python 3.13 · PySide6 (Qt) · Pillow · NumPy · PyInstaller

## roadmap

- [ ] 智能蒙版（AI 自动识别主体/天空）/ AI-powered smart masks
- [ ] 局部调整支持更多参数 / More local adjustment parameters
- [ ] 蒙版羽化与反相 / Mask feather & invert
- [ ] macOS / Linux 支持 / macOS & Linux support

## 许可 / License

本项目仅用于学习与个人使用。/ This project is for learning and personal use.
