Option Explicit

' Launch AuroraMate with pythonw.exe so Windows shows no console window.
' Keep this file ASCII-only for maximum Windows compatibility.

Dim fso, sh, root, pyExe, mainPy, cmd

Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")

root = fso.GetParentFolderName(WScript.ScriptFullName)
pyExe = fso.BuildPath(root, ".venv\Scripts\pythonw.exe")
mainPy = fso.BuildPath(root, "main.py")

If Not fso.FileExists(pyExe) Then
    MsgBox "pythonw.exe not found. Create the .venv first.", 16, "AuroraMate"
    WScript.Quit 1
End If

If Not fso.FileExists(mainPy) Then
    MsgBox "main.py not found.", 16, "AuroraMate"
    WScript.Quit 1
End If

sh.CurrentDirectory = root
cmd = """" & pyExe & """ """ & mainPy & """"
sh.Run cmd, 0, False
