"""把打包好的 AuroraMate 做成可分发的 zip。

one-folder 模式的 exe 依赖旁边的 _internal 目录，
必须整个 dist 一起打包，用户解压后双击 exe 即可运行。
"""

import os
import zipfile

DIST = "D:/Programs/AuroraMate/dist_new/AuroraMate"
OUT = "D:/Programs/AuroraMate/AuroraMate_v0.3_Windows.zip"


def main():
    exe = os.path.join(DIST, "AuroraMate.exe")
    resources = os.path.join(DIST, "_internal", "resources")
    assert os.path.exists(exe), "找不到 exe，请先运行 PyInstaller 打包"
    assert os.path.exists(os.path.join(resources, "splash.png")), "启动画面没打进去"
    assert os.path.exists(os.path.join(resources, "app_icon.png")), "图标没打进去"
    print("[OK] 打包产物完整：exe + 资源文件齐全")

    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _dirs, files in os.walk(DIST):
            for f in files:
                path = os.path.join(root, f)
                arcname = os.path.join("AuroraMate", os.path.relpath(path, DIST))
                zf.write(path, arcname)
                count += 1
    size_mb = os.path.getsize(OUT) / (1024 * 1024)
    print(f"[OK] 发布包已生成: {OUT}")
    print(f"     共 {count} 个文件，压缩后 {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
