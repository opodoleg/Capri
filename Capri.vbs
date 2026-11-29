Option Explicit

Dim fso, shell, appDir, pythonw, scriptPath, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = fso.BuildPath(appDir, ".venv\Scripts\pythonw.exe")
scriptPath = fso.BuildPath(appDir, "capri.py")

If Not fso.FileExists(pythonw) Then
    MsgBox "Virtual environment not found. Please run install.bat first.", vbExclamation, "Capri"
    WScript.Quit 1
End If

shell.CurrentDirectory = appDir
cmd = """" & pythonw & """ """ & scriptPath & """"
shell.Run cmd, 0, False
