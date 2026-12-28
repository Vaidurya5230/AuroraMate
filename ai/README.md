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

### AI 消除（LaMa 橡皮擦）

用 [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) 做局部修复：把蒙版圈出的东西"擦掉"，按周围纹理补回去。模型采用 Apache-2.0 许可，推理完全在本地，不上传图片。

模型下载（约 199 MB，SHA-256：`1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6`）：

```bash
curl -L -o ai/models/lama_fp32.onnx "https://hf-mirror.com/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
```

还需要 `onnxruntime`（已加入 `ai/requirements.txt`）。装好后可先跑效果验证：

```bash
.venv/Scripts/python.exe ai/demo_inpaint.py
```

结果保存在 `ai/output/`。主程序用法：「蒙版」页先用 AI 选区或画笔圈出要擦的东西，再点「AI 消除 · 擦掉选中区域」。推理在后台线程执行，界面不会卡住；完成后修复结果成为新底图、蒙版自动清空，可 Ctrl+Z 撤销。单张与批量导出都使用修复后的底图。配方只保存参数，不保存消除结果——套用配方不会重做消除。

几点说明：

- 模型固定 512×512 输入；引擎围绕蒙版外接框裁一块（带上下文）再推理，不会把整张 6000×4000 图塞进模型；蒙版外像素严格不变
- CPU 首次运行约 10 秒（含模型加载），之后会快一些；当前安装包不含模型和 onnxruntime，**只有源码版可用**
- 大面积纯色或规则渐变会填成偏平均色；小物体和重复纹理（砖墙、树叶、草地）效果最好
- 模型权重不进 Git；如需随应用分发，请保留其 Apache-2.0 许可声明

### AI 超分辨率（Real-ESRGAN x4plus）

主程序右侧新增「AI 功能」分页，第一项就是 AI 超分；AI 降噪留待以后再加。模型用
[anakhiu/realesrgan-onnx](https://huggingface.co/anakhiu/realesrgan-onnx) 导出的
Real-ESRGAN x4plus（RRDBNet，4×），代码为 BSD-3-Clause，推理完全在本机进行。

模型下载（约 64 MB，SHA-256：`1c0fc21d1d6d7df7f39c1fa23c73138a87a01ea0b3ac56ebd0ea943e62e12800`）：

```bash
curl -L -o ai/models/realesrgan_x4plus.onnx "https://hf-mirror.com/anakhiu/realesrgan-onnx/resolve/main/realesrgan_x4plus.onnx"
```

用法：打开图片、调好色 → 「AI 功能」页选 2× 或 4× → 点「AI 超分导出...」选保存路径。
导出的是当前调整后的全分辨率画面，不会改动正在编辑的图；推理在后台线程执行，界面不会卡住。

几点说明：

- 2× 是先用 x4plus 放大到 4×，再高质量降采样到 2×，不需要第二个模型
- 大图按 192px 有效块推理、32px 重叠羽化拼接，避免显存爆炸和接缝；已验证多块拼接与整图推理平均只差 0.13 灰度级
- CUDA 版 `onnxruntime-gpu` 可用时会走显卡；驱动不匹配会自动退回 CPU，不会报错退出
- 超分是"智能补细节"，不能还原真实丢失的信息；对低清 JPEG、缩小过的图效果较明显
- 安装包仍不含模型和 onnxruntime，**只有源码版可用**；若将来随应用分发，请保留 BSD-3-Clause 声明，并注意预训练权重的商用性官方尚未明确答复

### AI 扩图（LaMa）

主程序「AI 功能」分页新增「AI 扩图 · LaMa」，直接复用 AI 消除的 `lama_fp32.onnx`，不需要额外下载模型。用法：打开图片 → 选择「四周各扩展 10% / 20% / 30%」→ 点「AI 扩图」。

- 推理在后台线程执行，完成后画布四周按比例扩大，原图放在新画布中心
- 中心原图像素严格保留；已有蒙版会跟着平移到中心、四周补空，局部调整继续生效
- 扩图结果成为新底图并记入历史（如「AI 扩图 +20% · 10.6 秒」），可 Ctrl+Z 撤销；后续调色、滤镜、导出都使用扩大后的画布
- 实现上先用反射填充铺出扩展区域，再让 LaMa 补全外圈，并在靠近原图边界处从反射结果平滑过渡到模型结果，减少暗边和硬接缝
- LaMa 固定 512×512 输入，适合小幅 / 中幅扩展（10%~20% 较自然）；30% 或很大的原图可能出现边缘偏软、重复纹理或镜像感，属于模型推测，不能保证与真实场景一致
- 与 AI 消除一样，模型权重不进 Git，安装包也不含模型和 onnxruntime，**只有源码版可用**

## 文件说明
- `sam_engine.py` — 封装 SAM 的引擎：set_image / click / click_multi（不叫 segment_anything，避免和官方包重名冲突）
- `smart_mask.py` — 一键选区：天空颜色启发式 / 人物 YOLO 检测 + SAM 精修
- `inpaint_engine.py` — LaMa 消除引擎：蒙版裁剪/缩放推理/融合回原图，懒加载
- `outpaint_engine.py` — LaMa 扩图引擎：反射预填充 + 外圈修复 + 边界平滑，中心像素保持
- `upscale_engine.py` — Real-ESRGAN x4plus 超分引擎：2×/4×、分块羽化拼接、GPU 优先
- `demo_click_segment.py` — 交互式选区 demo
- `demo_inpaint.py` — 命令行消除效果 demo，输出前后对比图
