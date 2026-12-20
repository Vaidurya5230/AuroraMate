# 滤镜预设来源与署名

本目录下的 `.cube` 胶片滤镜预设由 [spektrafilm](https://github.com/andreavolpato/spektrafilm)
项目生成，作者 Andrea Volpato。

## 许可与署名

这些 LUT 是 spektrafilm 胶片 profile 的直接编码产物，采用
**CC BY-SA 4.0** 许可，完整条款见同目录的 `SPEKTRAFILM_LICENSE.txt`。

按许可要求在此署名：

- 来源项目：https://github.com/andreavolpato/spektrafilm
- 作者：Andrea Volpato
- 许可：CC BY-SA 4.0
- 本目录的 LUT 由该项目的 `spektrafilm-lut` 工具烘焙，未修改 profile 数据本身，
  仅改为 sRGB → sRGB 的 1-LUT 拓扑、33³ 分辨率，并按中文名重命名文件。

AuroraMate 自身的 Python 代码（含 `engine/lut.py` 的 LUT 引擎）是独立实现的，
不含 spektrafilm 的任何源代码，仍保持 MIT 许可。本目录仅 LUT 数据文件为 CC BY-SA 4.0。

## 预设清单

| 文件 | 胶片 / 打印纸 | 特点 |
|---|---|---|
| 01_Portra400_人像.cube | Kodak Portra 400 / Portra Endura | 柔和自然，人像肤色好 |
| 02_Gold200_暖调日常.cube | Kodak Gold 200 / Endura Premier | 暖调，日常胶片感 |
| 03_Velvia100_风光.cube | Fujifilm Velvia 100 / Crystal Archive | 高饱和，风景鲜艳 |
| 04_Ektachrome100_反转片.cube | Kodak Ektachrome 100 / Ektacolor Edge | 反转片，对比鲜明 |
| 05_Kodachrome64_复古.cube | Kodak Kodachrome 64 / Kodak 2383 | 经典复古色调 |

如需生成更多预设，可用该项目的 CLI：

```bash
cd D:/Githubprograms/spektrafilm
.venv/Scripts/python.exe -m spektrafilm_lut_creator.cli build \
  --film <胶片> --print <打印纸> --input srgb --output srgb \
  --topology 1lut --resolution 33 --out <输出目录>
```
