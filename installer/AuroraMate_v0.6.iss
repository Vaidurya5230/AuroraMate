; AuroraMate Windows 安装包脚本模板（Inno Setup 6）
; 不要直接改这个文件里的版本号：由 tools/version_sync.py / tools/release.py
; 读取根目录 VERSION 后替换 0.6 与 ..\dist_v06\AuroraMate，渲染为
; installer/AuroraMate_v<版本>.iss 再交给 ISCC 编译。
;
; 用法：ISCC.exe installer/AuroraMate_v<版本>.iss
; 输出：installer/output/AuroraMate_v<版本>_Setup.exe

#define MyAppName "AuroraMate"
#define MyAppVersion "0.6"
#define MyAppPublisher "Vaidurya"
#define MyAppURL "https://github.com/Vaidurya5230/AuroraMate"
#define MyAppExeName "AuroraMate.exe"
#define SourceDir "..\dist_v06\AuroraMate"

[Setup]
AppId={{8E7B2A1C-5F4D-4E3A-9B6C-2D1E0F8A7C33}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir=output
OutputBaseFilename=AuroraMate_v0.6_Setup
SetupIconFile=..\resources\app_icon.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64
; 允许普通用户选择“仅为我安装”（免管理员权限，装到 %LOCALAPPDATA%\Programs）
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog
; 单文件安装包，用户下载一个 exe 即可安装
DiskSpanning=no
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}

[Languages]
Name: "chinesesimplified"; MessagesFile: "ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; one-folder 模式：exe + _internal 整个目录一起装
Source: "{#SourceDir}\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SourceDir}\_internal\*"; DestDir: "{app}\_internal"; Flags: ignoreversion recursesubdirs createallsubdirs
; 注意：用户自己的 LUT 放在「文档\AuroraMate\LUTs」，不随卸载删除

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
// 卸载时保留用户滤镜文件夹，只删安装目录
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  // 用户文档下的 LUT 目录由用户自行管理，安装程序从不删除
end;
