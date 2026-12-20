# AuroraMate

> 让每一道光，都恰到好处。

[English](README_EN.md)

一个用 Python 编写的轻量级桌面修图软件，功能对标 Lightroom 的核心工作流：全局调色、直方图、局部蒙版调整。目前支持 Windows。

---

## 功能

- **RAW 支持**：直接打开相机 RAW（佳能 CR2/CR3、尼康 NEF、索尼 ARW、DNG 等 800+ 格式），16-bit 线性解码 + ACES filmic 色调映射；白平衡、曝光补偿、高光压缩、胶片曲线都在「调整」页顶部随时可调（仅打开 RAW 时显示），可撤销/重做
- **全局调整**：亮度、对比度、饱和度、色温、锐化
- **胶片滤镜**：5 款胶片预设（Portra 400、Gold 200、Velvia 100 等），可调强度、可与其他调整叠加；首次启动会把它们复制到「文档/AuroraMate/LUTs」，所有滤镜都在这个文件夹里，可自由增删或修改 `.cube`，点「刷新」生效，「恢复默认」找回被删的预设
- **直方图**：实时 RGB 直方图，可分区拖拽调整阴影/中间调/高光
- **局部调整**：线性渐变、径向渐变、画笔蒙版（擦除在「从蒙版减」模式下拖动即可）；选中区域后可单独调亮度、对比度、饱和度、色温、锐化五项
- **AI 选区（实验性）**：点一下图片自动选中物体（基于 SAM），支持「新选区 / 加到蒙版 / 从蒙版减」三种合成模式；选中后可直接拖动补画、Shift+拖动擦除，「从蒙版减」模式下拖动即擦除（橡皮），再接局部调整。另有**一键选天空 / 一键选人物**，不用手动点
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

### 可选：启用 AI 选区

AI 选区需要 PyTorch 和 SAM，首次使用才加载，不影响普通修图的启动速度。按 [ai/README.md](ai/README.md) 安装依赖并下载模型权重（约 358MB，不随仓库分发）。没装也能正常用其余功能，点 AI 按钮会给出提示。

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
  lut.py               3D LUT 滤镜引擎（解析 .cube + 三线性插值）
  raw.py               RAW 线性引擎（16-bit 解码 + 曝光/白平衡 + ACES tone mapping）
ai/                  AI 实验区（按需动态加载，不拖慢启动）
  sam_engine.py       SAM 封装：点选主体识别
  smart_mask.py       一键选天空/人物
  demo_click_segment.py  独立交互 demo
resources/           图标与启动画面
  luts/               胶片滤镜预设（.cube，CC BY-SA 4.0，见 CREDITS.md）
samples/             辅助脚本
```

界面层与引擎层分离：引擎层只处理像素、不认识任何界面代码，方便将来替换界面或加入 GPU 加速。

## 技术栈

Python 3.13 · PySide6 (Qt) · Pillow · NumPy · rawpy (LibRaw) · PyInstaller

## 计划

- [x] AI 点选主体识别（SAM：点哪选哪，已接入蒙版分页）
- [x] AI 一键选天空/人物
- [x] 局部调整支持亮度/对比度/饱和度/色温/锐化五项
- [x] RAW 线性工作流（16-bit 解码 + ACES tone mapping）
- [ ] 蒙版羽化与反相
- [ ] macOS / Linux 支持

## 许可

本项目采用 [MIT License](LICENSE) 开源，你可以自由使用、修改和商用，只需保留版权声明。
