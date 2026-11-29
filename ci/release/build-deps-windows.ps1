# Native dependencies of a Windows wheel (FFmpeg, dav1d, libjpeg-turbo): ci/release/build-deps.sh, run in an MSYS2
# bash with the MSVC x64 environment (Visual Studio Build Tools) and this shell's PATH (Python with pip, CMake, Ninja,
# NASM). MSYS2 needs make, diffutils, pkgconf (pacman -S make diffutils pkgconf).
#   powershell -ExecutionPolicy Bypass -File ci\release\build-deps-windows.ps1 [PREFIX]   (default C:\forebay-deps)
param([string]$Prefix = "C:\forebay-deps", [string]$Msys = "C:\msys64")
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}
$env:MSYS2_PATH_TYPE = "inherit"
$env:CHERE_INVOKING = "1"
$env:PYTHON = (Get-Command python).Source -replace '\\', '/'
$script = (Join-Path $PSScriptRoot "build-deps.sh") -replace '\\', '/'
& "$Msys\usr\bin\bash.exe" -lc "bash '$script' '$($Prefix -replace '\\', '/')'"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
