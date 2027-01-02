# -*- mode: python ; coding: utf-8 -*-
"""AuroraMate 打包配置。

用 PyInstaller 打包，排除用不到的 PySide6 大模块（WebEngine/PDF/Network 等），
把品牌资源一并打进去。
"""

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('resources/app_icon.png', 'resources'),
        ('resources/splash.png', 'resources'),
        ('resources/splash_bg.png', 'resources'),
        ('resources/brand.json', 'resources'),
        ('resources/luts', 'resources/luts'),
        ('resources/lensfun', 'resources/lensfun'),
        ('VERSION', '.'),
    ],
    hiddenimports=[
        'rawpy',  # RAW 解码引擎，确保 DLL 一起打包
        # 打包版内置 AI 引擎源码（不含 onnxruntime 与模型，由软件内「一键安装 AI 功能」运行时下载）
        'ai',
        'ai.env_paths',
        'ai.inpaint_engine',
        'ai.upscale_engine',
        'ai.outpaint_engine',
        'ai.denoise_engine',
        'ai.fallback',
        'engine.lens_db',  # 内置 lensfun 镜头库（按 EXIF 自动匹配）
        'engine.depth',  # 镜头模糊的景深估计（可选 AI 模型 / 简易估算）
        'engine.roi',  # 放大检视的局部区域全分辨率渲染（后台线程动态导入）
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # 排除用不到的大模块，显著减小体积
        'PySide6.QtWebEngineCore',
        'PySide6.QtWebEngineWidgets',
        'PySide6.QtWebChannel',
        'PySide6.QtPdf',
        'PySide6.QtPdfWidgets',
        'PySide6.QtNetwork',
        'PySide6.QtNetworkAuth',
        'PySide6.QtBluetooth',
        'PySide6.QtNfc',
        'PySide6.QtPositioning',
        'PySide6.QtMultimedia',
        'PySide6.QtMultimediaWidgets',
        'PySide6.QtCharts',
        'PySide6.QtDataVisualization',
        'PySide6.Qt3DCore',
        'PySide6.QtQml',
        'PySide6.QtQuick',
        # 推理依赖不随包分发，由「一键安装 AI 功能」在运行时下载到用户目录；
        # torch / cv2 只是源码版 GPU 探测与可选加速用的，打包版走 CPU 且已有降级分支
        'onnxruntime',
        'onnxruntime.capi',
        'torch',
        'torchvision',
        'torchaudio',
        'cv2',
        'matplotlib',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AuroraMate',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # 不显示控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='resources/app_icon.ico',  # exe 文件图标
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='AuroraMate',
)
