"""发布脚本（兼容旧入口）：逻辑已迁移到 tools/release.py。

保留本文件是为了兼容以前 `python samples/make_release.py` 的用法：
读取根目录 VERSION，把对应 dist_vXX/AuroraMate 打成便携版 zip。
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.release import make_portable_zip, version_tag  # noqa: E402
from tools.version_sync import read_version  # noqa: E402


def main():
    version = read_version()
    tag = version_tag(version)
    dist = ROOT / f"dist_v{tag}" / "AuroraMate"
    if not dist.is_dir():
        dist = ROOT / "dist" / "AuroraMate"
    out = ROOT / f"AuroraMate_v{version}_Windows.zip"
    make_portable_zip(dist, out)
    size_mb = os.path.getsize(out) / (1024 * 1024)
    print(f"[OK] 发布包已生成: {out}")
    print(f"     压缩后 {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
