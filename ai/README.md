# AI 图像优化实验区

这里是学习和实验 AI 图像处理算法的地方，与主程序（app/ engine/）分开。

## 目录
- `models/`  — 下载的模型权重（.pth / .onnx），体积大，不进仓库
- `data/`    — 训练/测试图片
- `output/`  — 运行结果

## 环境

依赖装在项目根目录的 `.venv` 里，和主程序共用同一个虚拟环境。

### 1. PyTorch（CUDA 版，注意显卡架构）

本机显卡 RTX 5060 是 Blackwell 架构（sm_120），必须用 cu130 或更高版本，cu126 会因缺少 kernel 报错。装法：

```bash
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130 --reinstall
```

验证 GPU 可用：

```bash
.venv/Scripts/python.exe -c "import torch; x=torch.rand(100,100,device='cuda'); print((x@x).shape, torch.cuda.get_device_name(0))"
```

### 2. 其他依赖

```bash
uv pip install --python .venv/Scripts/python.exe -r ai/requirements.txt --index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

> `ultralytics`（一键选人物用）已包含在 requirements.txt 里。它会自动装 `opencv-python`，
> 所以不要同时装 `opencv-python-headless`，两者装到同一个 `cv2` 目录会冲突。

## 主体识别 demo（点击选区）

1. 下载 SAM 权重到 `ai/models/`（vit_b，375MB）：

```bash
curl -L -o ai/models/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

2. 运行 demo：

```bash
.venv/Scripts/python.exe ai/demo_click_segment.py
```

操作：打开图片 → 左键点物体（点树选树）→ Shift+左键排除某块 → "清除选区"重来。

## 已接入主程序

主程序「蒙版」分页里也有「AI 选区」，并且和画笔打通了：

- **单击**物体 → SAM 生成蒙版（Shift+单击=加负点，排除某块）
- **按住拖动** → 直接在选区上补画；**Shift+拖动** = 擦除微调（不用切换工具）
- 三种合成模式：**新选区**（替换）/ **加到蒙版**（并入，可逐个点多个物体）/ **从蒙版减**（挖掉选中的区域）
- **从蒙版减模式下拖动即擦除**，此时 Shift+拖动改为补画——擦除已并入「从蒙版减」模式，界面不再单独放橡皮按钮
- 之后用「局部亮度/对比度/饱和度/色温/锐化」五个滑块只调整选中的部分，整个过程可撤销

### 一键选天空 / 人物

蒙版分页还有两个按钮，不用手动点：

- **一键选天空**：在画面上方按颜色找几个天空种子点，交给 SAM 精确勾出天空边界（纯算法，不需要额外模型）
- **一键选人物**：YOLO 检测出人 → 取框内点当 SAM 正提示 → SAM 分割出贴合轮廓的蒙版

两者都遵循当前的合成模式（新选区 / 加到蒙版 / 从蒙版减），也能继续拖动微调。

人物检测首次使用会下载 `yolov8n.pt`（约 6.5MB）到 `ai/models/`。如果自动下载被网络拦截，
手动下载放到该目录即可（国内可用镜像）：

```bash
# 方式一：hf-mirror 镜像
.venv/Scripts/python.exe -c "import urllib.request; urllib.request.urlretrieve('https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8n.pt', 'ai/models/yolov8n.pt')"
# 方式二：GitHub 加速
.venv/Scripts/python.exe -c "import urllib.request; urllib.request.urlretrieve('https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt', 'ai/models/yolov8n.pt')"
```

SAM 和 YOLO 都是**首次使用时才加载**，普通修图启动不受影响；没装依赖或没有权重时点按钮会给出提示，不影响其他功能。

主程序用 `importlib` 动态导入 `ai` 模块，打包 exe 时不会把 torch/SAM/YOLO 一起塞进去（打包版默认不含 AI 选区）。

## 文件说明
- `sam_engine.py` — 封装 SAM 的引擎：set_image / click / click_multi（不叫 segment_anything，避免和官方包重名冲突）
- `smart_mask.py` — 一键选区：天空颜色启发式 / 人物 YOLO 检测 + SAM 精修
- `demo_click_segment.py` — 交互式窗口 demo
