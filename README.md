# AuroraMate

> 让每一道光，都恰到好处。

[English](README_EN.md)

一个用 Python 编写的轻量级桌面修图软件，功能对标 Lightroom 的核心工作流：全局调色、直方图、局部蒙版调整。目前支持 Windows。

---

## 功能

- **全局调整**：亮度、对比度、饱和度、色温、锐化
- **直方图**：实时 RGB 直方图，可分区拖拽调整阴影/中间调/高光
- **局部调整**：线性渐变、径向渐变、画笔、橡皮擦蒙版
- **非破坏性编辑**：原图永不修改，所有调整可回溯
- **撤销/重做**：Ctrl+Z / Ctrl+Y，带可视化历史步骤列表
- **裁剪**：预设比例（1:1、16:9、9:16、4:3 等）、自定义比例、旋转裁剪框、拖动调整
- **大图支持**：预览编辑 + 全分辨率导出，流畅处理 6000×4000 照片

## 快速开始

### 方式一：下载发布包（无需 Python）

到 [Releases](../../releases) 下载 `AuroraMate_v0.1_Windows.zip`，解压后双击 `AuroraMate.exe` 即可。

### 方式二：从源码运行

需要 Python 3.11+（推荐用 [uv](https://github.com/astral-sh/uv) 管理依赖）。

```bash
# 创建虚拟环境
uv venv

# 安装依赖
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 运行
.venv/Scripts/python.exe main.py
```

Windows 用户也可以直接双击 `run.bat`。

## 项目结构

```
main.py              程序入口
app/                 界面层
  main_window.py       主窗口
  canvas.py            照片画布与蒙版绘制
  histogram_widget.py  直方图控件
engine/              引擎层（纯图像处理，不含界面代码）
  image_io.py          图像读写
  adjust.py            亮度/对比度/饱和度/色温/锐化/色调
  histogram.py         直方图计算
  mask.py              蒙版生成与混合
  preview.py           大图预览
  crop.py              裁剪比例计算与执行
resources/           图标与启动画面
samples/             辅助脚本
```

界面层与引擎层分离：引擎层只处理像素、不认识任何界面代码，方便将来替换界面或加入 GPU 加速。

## 技术栈

Python 3.13 · PySide6 (Qt) · Pillow · NumPy · PyInstaller

## 计划

- [ ] 智能蒙版（AI 自动识别主体/天空）
- [ ] 局部调整支持更多参数
- [ ] 蒙版羽化与反相
- [ ] macOS / Linux 支持

## 许可

本项目采用 [MIT License](LICENSE) 开源，你可以自由使用、修改和商用，只需保留版权声明。
