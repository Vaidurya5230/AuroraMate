# 内置镜头库（lensfun database）

本目录是 [lensfun](https://github.com/lensfun/lensfun) 开源项目的镜头数据库
（`data/db/*.xml`），随 AuroraMate 一起分发，用于「效果 → 镜头校正」的
畸变 / 暗角校正（打开照片时按 EXIF 的镜头型号与焦距自动匹配）。

- 来源：https://github.com/lensfun/lensfun
- 固定提交：`87f8212fb2378b23f40b02cb9c826894970ebb3a`（master，2026-12 抓取）
- 许可：数据库采用 **Creative Commons Attribution-Share Alike 3.0**（CC BY-SA 3.0），
  全文见同目录 `COPYING.CC_BY-SA_3.0`；lensfun 库本身为 LGPL-3.0。
- AuroraMate 仅原样使用其中的畸变（poly3 / poly5 / ptlens）与暗角（pa）标定数据，
  并把畸变系数拟合为本程序的 3 系数模型；未修改原始 XML 文件。
