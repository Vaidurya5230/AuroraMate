"""环境自检：确认第 1 步需要的库都能正常导入。

运行方式：在 AuroraMate 文件夹里打开终端，执行
    python check_env.py
全部显示 [OK] 就说明环境搭好了。
"""

import sys

print("Python 版本:", sys.version.split()[0])

ok = True
try:
    import PySide6
    print("[OK] PySide6", PySide6.__version__)
except Exception as e:
    ok = False
    print("[失败] PySide6:", e)

try:
    import PIL
    print("[OK] Pillow", PIL.__version__)
except Exception as e:
    ok = False
    print("[失败] Pillow:", e)

try:
    import numpy as np
    print("[OK] NumPy", np.__version__)
    # 顺手验证 NumPy 能真的做运算（不只是导入）
    demo = np.array([1, 2, 3]) + 10
    assert demo.tolist() == [11, 12, 13]
    print("[OK] NumPy 像素运算演示:", demo.tolist())
except Exception as e:
    ok = False
    print("[失败] NumPy:", e)

print("\n" + ("环境就绪，可以进入第 2 步。" if ok else "有库没装好，请把上面的报错发给我。"))
