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

## 文件说明
- `segment_anything.py` — 封装 SAM 的引擎：set_image / click / click_multi
- `demo_click_segment.py` — 交互式窗口 demo
