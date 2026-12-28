"""把 app_payload.zip 附加到安装器 exe 末尾，生成最终的单文件安装包。

格式：<原 exe 字节> + <zip 字节> + b"AMST" + <4 字节 zip 长度小端>
"""

import os
import struct
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(os.path.dirname(BASE), "dist_v05_setup", "AuroraMate_v0.5_Setup.exe")
ZIP = os.path.join(BASE, "app_payload.zip")
OUT = os.path.join(BASE, "AuroraMate_v0.5_Setup.exe")

MAGIC = b"AMST"


def main():
    if not os.path.exists(EXE):
        raise SystemExit(f"找不到安装器 exe：{EXE}")
    if not os.path.exists(ZIP):
        raise SystemExit(f"找不到负载压缩包：{ZIP}")

    with open(EXE, "rb") as f:
        exe_data = f.read()
    with open(ZIP, "rb") as f:
        zip_data = f.read()

    if len(zip_data) > 0xFFFFFFFF:
        raise SystemExit("负载超过 4GB，超出格式限制")

    with open(OUT, "wb") as f:
        f.write(exe_data)
        f.write(zip_data)
        f.write(MAGIC)
        f.write(struct.pack("<I", len(zip_data)))

    size_mb = os.path.getsize(OUT) / 1048576
    print(f"[OK] 安装包已生成：{OUT}")
    print(f"     安装器 {len(exe_data)/1048576:.1f} MB + 负载 {len(zip_data)/1048576:.1f} MB = {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
