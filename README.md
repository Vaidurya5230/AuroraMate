# AuroraMate

> 让每一道光，都恰到好处。

[English](README_EN.md)

一个用 Python 编写的轻量级桌面修图软件，纯娱乐，功能较少：全局调色、直方图、局部蒙版调整。  
目前支持 Windows。

---

## v0.7 更新亮点

- **内置镜头库**：内置 lensfun 约 1500 支镜头数据，打开照片按 EXIF 的镜头型号 / 焦距 / 光圈自动匹配并校正畸变与暗角，没有配置文件也能用；「效果」页也可手动选镜头或导入 `.lcp` / lensfun `.xml`
- **Upright 透视校正**：「裁剪」页支持 自动 / 水平 / 垂直 / 完全 / 引导 六种模式与手动滑杆，自动放大铺满避免黑边，可撤销、进配方
- **镜头模糊（景深虚化）**：「效果」页按景深分层虚化，可选光斑形状、增强高光、点选焦点、查看深度图；AI 景深模型随「一键安装 AI 功能」下载，未安装时自动退回简易估算
- **仿制图章**：右侧「修饰」页按住 Alt 点击取源、拖动涂抹，支持笔刷大小 / 硬度 / 不透明度 / 对齐，每笔记入历史可撤销，兼容镜头校正与 Upright
- **预览性能与放大检视重做**：几何校正结果缓存、大图后台渲染、画布按视口绘制并适配高 DPI；放大后后台渲染原图局部细节，「1:1」对齐原图像素，滚轮缩放上限 20000%
- **问题修复**：RAW 高光区域不再变黑；「按住看原图」与「对比滑杆」左侧改为显示打开图片时的最原始图像；对比滑杆在竖屏与鼠标模式下都能正常拖动

完整说明见 [v0.7 发布说明](installer/RELEASE_NOTES_v0.7.md)。

## 功能

- **RAW 支持**：直接打开相机 RAW，16-bit 线性解码 + ACES filmic 色调映射；白平衡、曝光补偿、高光压缩、胶片曲线、去马赛克算法都在「调整」页顶部随时可调，可撤销/重做
- **一键白平衡**：在「调整」页点一下，自动找画面里应该是灰色的区域，估算 RGB 增益并校正偏色；JPEG 和 RAW 都能用，RAW 底层白平衡仍可单独细调，可撤销
- **曲线与色阶**：RGB 主曲线及红/绿/蓝单通道曲线（可拖拽加/删控制点、背景带实时直方图）；色阶支持输入黑/白场、中间调伽马、输出黑/白场；全部进历史和配方，可撤销
- **自动色调**：位于「一键白平衡」下方、「基础」上方；一键估计黑/白场、伽马和轻微偏色补偿，参数可保存可撤销
- **HSL 分区调色**：红/橙/黄/绿/青/蓝/紫/洋红八种颜色，各自调色相、饱和度、明亮度；相邻颜色平滑过渡，灰度不受影响
- **调色配方**：把当前全套参数存成 JSON，放在「文档/AuroraMate/Presets」，下拉框一键套用、可撤销；套用后配合批量导出就是一键工作流
- **前后对比滑杆**：拖动画面中间的竖线，左侧最原始的原图、右侧调整后；也保留「按住看原图」按钮，按住显示打开图片时的最原始图像
- **胶片滤镜**：13 款预设——5 款 spektrafilm 胶片 + 8 款 AuroraMate 程序化生成风格；可调强度、可与其他调整叠加。首次启动复制到「文档/AuroraMate/LUTs」，新版本会补齐缺失文件但不覆盖你改过的；可自由增删 `.cube`，点「刷新」生效
- **暗角与胶片颗粒**：「效果」分页可调暗角强度/范围/柔和度，以及颗粒强度/大小/色彩程度
- **镜头校正**：内置 lensfun 开源镜头库（约 1500 支镜头，全部厂商，CC BY-SA 3.0，见 `resources/lensfun/README.md`），打开照片时按 EXIF 的镜头型号、焦距与光圈自动匹配并校正径向畸变与镜头暗角，没有配置文件也能直接用；「效果」分页顶部也可手动从内置库选镜头，或导入 Adobe `.lcp` / lensfun `.xml` 文件
- **镜头模糊（景深虚化）**：「效果」分页提供 模糊量 / 对焦位置 / 对焦范围 / 高光增强 四个滑杆、光斑形状、「点击画面选择焦点」与「查看深度图」。有 AI 深度模型（Depth Anything V2 Small，随「一键安装 AI 功能」下载，Apache-2.0）时自动按其估算的景深处理；没装 AI 时退回基于局部细节与构图的简易估算，功能开箱可用。
- **仿制图章**：右侧「修饰」分页，进入即启用仿制工具：按住 **Alt** 点击画面设置取样点（天蓝十字），再在要覆盖的位置按住左键拖动，取样区域会按同一偏移跟随画笔，实时显示结果；提供画笔大小、边缘硬度、不透明度与「对齐」（多次涂抹沿用同一偏移 / 每笔从取样点重新开始）
- **直方图**：实时 RGB 直方图，横向分五段——黑色 / 阴影 / 中间调 / 高光 / 白色（类似 Lightroom），在对应段按住上下拖动即可调整影调
- **局部调整与多蒙版**：线性渐变、径向渐变、画笔与套索选区蒙版；每个蒙版有独立的局部亮度/对比度/饱和度/色温/锐化，可同时存在多个蒙版，在「蒙版」列表里勾选显示/隐藏、切换当前编辑、新建/重命名/删除，撤销/重做与导出都会应用全部可见蒙版
- **蒙版操作模式**：蒙版页顶部可在「蒙版 / AI 选区 / 鼠标」之间切换，默认是鼠标（拖动平移、滚轮缩放），切换出蒙版页后自动回到鼠标模式，不会残留蒙版画笔光标
- **一键安装 AI**：右侧「AI 功能」页顶部新增「AI 运行环境」框，点「一键安装 AI 功能」即可——安装版/便携版在软件内直接下载 onnxruntime 与四个模型（装到 `%LOCALAPPDATA%\AuroraMate\ai`，不写安装目录），有进度条、可取消、支持断点续传；源码版则打开命令行窗口运行 `tools/setup_ai.py`（也可直接双击 `一键启用 AI.bat`），自动装 GPU/CPU 版推理依赖、下载并校验 LaMa、Real-ESRGAN、SCUNet 与景深模型（Depth Anything V2 Small）；显卡推理出错时自动降级到 CPU 重试，失败给出中文修复指引，详见 `ai/README.md`。不想装 Python/uv 也可到 Releases 下载独立绿色程序 `AuroraMate_AI_Models.exe`，双击选好 `ai/models` 文件夹即可下载并校验四个模型
- **AI 选区（实验性）**：点一下图片自动选中物体，支持「新选区 / 蒙版叠加 / 从蒙版减」三种合成模式；选中后可直接拖动补画、Shift+拖动擦除，「从蒙版减」模式下拖动即擦除（橡皮），再接局部调整。另有**一键选天空 / 一键选人物**，不用手动点
- **AI 消除（实验性）**：用 LaMa 把蒙版圈出的物体擦掉并按周围纹理补全；后台推理不卡界面、可撤销，消除结果参与单张与批量导出。模型与 onnxruntime 不随安装包分发，点「AI 功能」页「一键安装 AI 功能」按需下载，说明见 `ai/README.md`
- **AI 超分辨率（实验性）**：右侧新开「AI 功能」页，用 Real-ESRGAN x4plus 把调好色的画面放大到 2× / 4× 并导出新文件；分块羽化拼接、GPU 优先、后台推理不卡界面。模型与 onnxruntime 不随安装包分发，点「AI 功能」页「一键安装 AI 功能」按需下载，说明见 `ai/README.md`
- **AI 扩图（实验性）**：右侧「AI 功能」页可把画布四周各扩展 10% / 20% / 30%，用 LaMa 补全新区域；原图中心和现有蒙版位置保持不变，扩图后成为新底图并记入历史，可 Ctrl+Z 撤销。与 AI 消除共用模型，不额外下载；模型与 onnxruntime 不随安装包分发，点「AI 功能」页「一键安装 AI 功能」按需下载，限制见 `ai/README.md`
- **AI 降噪（实验性）**：右侧「AI 功能」页用 SCUNet 去除高 ISO 噪点与颗粒，默认不启用，点击「AI 降噪」时自动切到默认 50%；结果成为新底图并记入历史，可 Ctrl+Z 撤销。超大图在缩小图上求噪声残差再叠回，保留原图细节；与超分/扩图互斥启用，避免同时占用显卡
- **裁剪与旋转翻转**：预设比例、自定义比例、旋转裁剪框、拖动调整；另有向左/向右 90°、旋转 180° 与水平翻转
- **Upright 透视校正**：「裁剪」页提供 关闭 / 自动 / 水平 / 垂直 / 完全 / 引导 六种模式。**自动**用 Sobel 边缘 + Hough 变换找出画面里接近水平/竖直的长直线，拟合径向透视并校正梯形与倾斜；**水平**只校平倾斜、**垂直**只修汇聚竖线、**完全**同时修竖直与水平透视；**引导**模式下在画面上沿本应水平或竖直的线条拖动画参考线（1~4 条，至少 2 条才生效），按参考线精确求解。另有 垂直透视 / 水平透视 / 旋转 / 缩放 四个手动滑杆
- **导出**：JPEG 质量可调、PNG / TIFF 可选 16-bit 输出、保留原始 EXIF（方向标签归一为 1）、长边限制缩放，导出统一嵌入 sRGB ICC 配置；「文件 → 批量导出文件夹」在后台线程把当前调色套用到整个文件夹，可随时取消并显示进度，遇到同名文件可选择覆盖已有文件或自动加序号（`原名_aurora_1.jpg`）
- **EXIF 方向与 ICC 色彩管理**：打开照片时自动按 EXIF 方向摆正；带非 sRGB ICC 配置的照片先用 LittleCMS 转换到 sRGB 再编辑与导出，导出文件嵌入 sRGB ICC 配置，浏览器/看图软件不会猜错色彩空间
- **快捷键与参数复用**：按住空格看原图，`+` / `-` / `0` / `1` 分别放大、缩小、适应窗口、实际大小 1:1；「编辑」菜单支持复制/粘贴调整参数（Ctrl+Shift+C / Ctrl+Shift+V），配方组可导入/导出 JSON（方便分享/备份），「帮助 → 快捷键一览」(F1) 列出全部快捷键

## 快速开始

### 方式一：下载发布包（无需 Python）

到 [Releases](../../releases) 下载 `AuroraMate_v0.7_Setup.exe`（安装版）或 `AuroraMate_v0.7_Windows.zip`（便携版）。

### 方式二：从源码运行

需要 Python 3.11+（推荐用 [uv](https://github.com/astral-sh/uv) 管理依赖）。

```bash
# 创建虚拟环境
uv venv

# 安装依赖
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 运行（带终端，方便看报错）
.venv/Scripts/python.exe main.py
```

Windows 用户双击 `run.vbs` 即可启动

### 可选：启用 AI 选区

AI 选区需要 PyTorch 和 SAM，首次使用才加载，不影响普通修图的启动速度。按 [ai/README.md](ai/README.md) 安装依赖并下载模型权重（约 358MB，不随仓库分发）。没装也能正常用其余功能，点 AI 按钮会给出提示。

## 项目结构

```
main.py              程序入口
app/                 界面层
  main_window.py       主窗口（界面组装与交互）
  canvas.py            照片画布与蒙版绘制
  mask_layers.py       多蒙版层数据模型
  histogram_widget.py  直方图控件
  ai_panel.py          AI 功能页与一键安装界面
  ai_installer.py      打包版 AI 安装器（断点续传 + 校验）
  export_mixin.py      导出 / 批量导出 mixin
  lut_mixin.py         滤镜 LUT 管理 mixin
  preset_mixin.py      调色配方管理 mixin
  raw_mixin.py         RAW 参数交互 mixin
  extra_panel.py       曲线 / 色阶 / 变换等扩展面板 mixin
  clone_panel.py       仿制图章面板与笔画交互 mixin
  ui_constants.py      界面共享常量
  export_worker.py     后台批量导出线程
  settings.py          QSettings 记忆、最近文件与目录
  app_log.py           运行日志与崩溃记录
  update_checker.py    GitHub Releases 更新检查
  version.py           从根目录 VERSION 读取版本号
engine/              引擎层（纯图像处理，不含界面代码）
  image_io.py          图像读写（EXIF 方向校正、ICC 转 sRGB、16-bit 导出、EXIF 写回）
  adjust.py            亮度/对比度/饱和度/色温/锐化/色调
  hsl.py               HSL 八色分区调色
  white_balance.py     一键白平衡增益估算与套用
  histogram.py         直方图计算
  mask.py              蒙版生成与混合
  preview.py           大图预览
  crop.py              裁剪比例计算与执行
  upright.py           Upright 透视校正（单应矩阵、自动直线检测、引导线求解、自动放大铺满）
  lut.py               3D LUT 滤镜引擎（解析 .cube + 三线性插值 + 轴顺序自检）
  vignette.py          暗角/晕影（对角线归一化 + smoothstep）
  lens.py              镜头校正（解析 .lcp / lensfun .xml，畸变与暗角校正）
  lens_db.py           内置 lensfun 镜头库索引与按 EXIF 镜头/焦距匹配
  lens_blur.py         镜头模糊（景深虚化：光斑核卷积、分层半径混合、高光光斑、多边形光圈）
  depth.py             景深估计（Depth Anything V2 Small ONNX，缺模型时简易估算）
  roi.py               放大检视的局部区域渲染（镜头/Upright 区域处理、蒙版裁剪）
  clone_stamp.py       仿制图章（软边笔刷、单笔覆盖合成、按偏移取样源像素）
  grain.py             胶片颗粒（可平铺噪声 + 亮度加权 + 固定种子）
  raw.py               RAW 线性引擎（16-bit 解码 + 曝光/白平衡 + ACES tone mapping）
  presets.py           调色配方序列化与兼容性处理
  pipeline.py          渲染管线（预览/单张导出/批量导出共用）
  tone_lut.py          色阶 + 曲线合并查找表（单次全图映射 + LRU 缓存）
ai/                  AI 实验区（按需动态加载，不拖慢启动）
  sam_engine.py       SAM 封装：点选主体识别
  smart_mask.py       一键选天空/人物
  inpaint_engine.py   LaMa 消除引擎（本地 ONNX 推理）
  demo_click_segment.py  独立交互 demo
  demo_inpaint.py     消除效果命令行 demo
resources/           图标与启动画面
  luts/               胶片滤镜预设（.cube；前 5 款 CC BY-SA 4.0，见 CREDITS.md；后 8 款程序化生成）
tools/                开发工具
  generate_luts.py    重新生成全部程序化 LUT
  setup_ai.py         源码版 AI 环境安装脚本
  version_sync.py     版本号统一：VERSION → brand.json / README / iss 渲染
  check_build.py      构建产物检查（版本 / 模块清单 / 体积 / 启动冒烟）
  release.py          一键发布：测试 → 打包 → 安装器 → 校验 →（可选）上传
VERSION              唯一版本号来源（纯文本，如 0.7）
.github/workflows/   CI：Windows 离屏测试 + PyInstaller 打包校验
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

内置镜头库来自 [lensfun](https://github.com/lensfun/lensfun) 的镜头数据库，采用 CC BY-SA 3.0 许可（全文见 `resources/lensfun/COPYING.CC_BY-SA_3.0` 与 `resources/lensfun/README.md`）；胶片滤镜前 5 款来自 spektrafilm（CC BY-SA 4.0，见 `CREDITS.md`）。镜头模糊的景深模型来自 Depth Anything V2 Small（Apache-2.0，不随安装包分发，由「一键安装 AI 功能」按需下载）。
