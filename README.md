# AuroraMate

> 让每一道光，都恰到好处。

[English](README_EN.md)

一个用 Python 编写的轻量级桌面修图软件，功能对标 Lightroom 的核心工作流：全局调色、直方图、局部蒙版调整。目前支持 Windows。

---

## 功能

- **RAW 支持**：直接打开相机 RAW（佳能 CR2/CR3、尼康 NEF、索尼 ARW、DNG 等 800+ 格式），16-bit 线性解码 + ACES filmic 色调映射；白平衡、曝光补偿、高光压缩、胶片曲线都在「调整」页顶部随时可调（仅打开 RAW 时显示），可撤销/重做
- **一键白平衡**：在「调整」页点一下，自动找画面里应该是灰色的区域，估算 RGB 增益并校正偏色；JPEG 和 RAW 都能用，RAW 底层白平衡仍可单独细调，可撤销
- **全局调整**：亮度、对比度、饱和度、色温、锐化；色温滑块旁实时显示换算后的 Kelvin（0=5500K，-100=2500K，+100=12000K）
- **HSL 分区调色**：红/橙/黄/绿/青/蓝/紫/洋红八种颜色，各自调色相、饱和度、明亮度；相邻颜色平滑过渡，灰度不受影响
- **调色配方**：把当前全套参数（全局/色调/HSL/白平衡/局部/滤镜/效果/RAW）存成 JSON，放在「文档/AuroraMate/Presets」，下拉框一键套用、可撤销；套用后配合批量导出就是一键工作流
- **前后对比滑杆**：拖动画面中间的竖线，左侧原图、右侧调整后；也保留「按住看原图」按钮
- **胶片滤镜**：13 款预设——5 款 spektrafilm 胶片 + 8 款 AuroraMate 程序化生成风格（冷青电影、青橙、褪色胶片、黑白高对比、暖黄钨丝、柔焦低对比、亚麻复古、蓝调夜景）；可调强度、可与其他调整叠加。加载时会做红蓝轴自检，异常预设会在界面上标注。首次启动复制到「文档/AuroraMate/LUTs」，新版本会补齐缺失文件但不覆盖你改过的；可自由增删 `.cube`，点「刷新」生效
- **暗角与胶片颗粒**：「效果」分页可调暗角强度/范围/柔和度，以及颗粒强度/大小/色彩程度；暗角按对角线归一化，任何宽高比都不会变形；颗粒按亮度加权、RGB 通道相关、固定随机种子，预览和全分辨率导出用的是同一份颗粒
- **直方图**：实时 RGB 直方图，可分区拖拽调整阴影/中间调/高光
- **局部调整**：线性渐变、径向渐变、画笔蒙版（擦除在「从蒙版减」模式下拖动即可）；选中区域后可单独调亮度、对比度、饱和度、色温、锐化五项
- **AI 选区（实验性）**：点一下图片自动选中物体（基于 SAM），支持「新选区 / 加到蒙版 / 从蒙版减」三种合成模式；选中后可直接拖动补画、Shift+拖动擦除，「从蒙版减」模式下拖动即擦除（橡皮），再接局部调整。另有**一键选天空 / 一键选人物**，不用手动点
- **非破坏性编辑**：原图永不修改，所有调整可回溯
- **撤销/重做**：Ctrl+Z / Ctrl+Y，带可视化历史步骤列表；每步显示相对增量，例如「色温 +650 K」「曝光 +0.7 EV」「饱和度 -5%」「对比度 +10%」
- **裁剪**：预设比例（1:1、16:9、9:16、4:3 等）、自定义比例、旋转裁剪框、拖动调整
- **导出**：JPEG 质量可调、保留原始 EXIF、长边限制缩放；「文件 → 批量导出文件夹」把当前调色套用到整个文件夹
- **测试**：`tests/` 下 105 项 unittest 回归测试（调整/裁剪/蒙版/直方图/LUT 自检/HSL/白平衡/暗角/颗粒/历史描述/导出/配方），`python -m unittest discover -s tests -v`
- **大图支持**：预览编辑 + 全分辨率导出，流畅处理 6000×4000 照片

## 快速开始

### 方式一：下载发布包（无需 Python）

到 [Releases](../../releases) 下载 `AuroraMate_v0.3_Setup.exe`（安装版）或 `AuroraMate_v0.3_Windows.zip`（便携版）。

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
  hsl.py               HSL 八色分区调色
  white_balance.py     一键白平衡增益估算与套用
  histogram.py         直方图计算
  mask.py              蒙版生成与混合
  preview.py           大图预览
  crop.py              裁剪比例计算与执行
  lut.py               3D LUT 滤镜引擎（解析 .cube + 三线性插值 + 轴顺序自检）
  vignette.py          暗角/晕影（对角线归一化 + smoothstep）
  grain.py             胶片颗粒（可平铺噪声 + 亮度加权 + 固定种子）
  raw.py               RAW 线性引擎（16-bit 解码 + 曝光/白平衡 + ACES tone mapping）
  presets.py           调色配方序列化与兼容性处理
ai/                  AI 实验区（按需动态加载，不拖慢启动）
  sam_engine.py       SAM 封装：点选主体识别
  smart_mask.py       一键选天空/人物
  demo_click_segment.py  独立交互 demo
resources/           图标与启动画面
  luts/               胶片滤镜预设（.cube；前 5 款 CC BY-SA 4.0，见 CREDITS.md；后 8 款程序化生成）
tools/                开发工具
  generate_luts.py    重新生成全部程序化 LUT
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
- [x] HSL 八色分区调色 + 一键白平衡
- [x] 暗角/晕影 + 胶片颗粒 + LUT 加载自检
- [ ] 蒙版羽化与反相
- [ ] macOS / Linux 支持

## 许可

本项目采用 [MIT License](LICENSE) 开源，你可以自由使用、修改和商用，只需保留版权声明。
