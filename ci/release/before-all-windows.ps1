# cibuildwheel before-all (Windows x64; GitHub's windows runners ship MSYS2, LLVM, CMake, Ninja, Visual Studio):
#   1. protoc (Lance's build scripts compile protobuf schemas) into C:\protoc, NASM (FFmpeg's and libjpeg-turbo's
#      assembly) and MSYS2's make / diffutils / pkgconf;
#   2. forebay's native dependencies from source (build-deps.sh through build-deps-windows.ps1: LGPL FFmpeg with
#      only forebay's decoders, dav1d, libjpeg-turbo) into C:\forebay-deps, plus their licence texts into the
#      package (forebay/_bundled_licenses: the wheel ships them).
# The Triton kernels' baseline PTX comes from release.yml's triton-baseline job (PTX does not depend on the host).
# Environment for the build itself: [tool.cibuildwheel.windows.environment] in python/pyproject.toml.
param([string]$Project = (Resolve-Path "$PSScriptRoot\..\.."))
$ErrorActionPreference = "Stop"
$protoc = if ($env:PROTOC_VERSION) { $env:PROTOC_VERSION } else { "29.3" }
Invoke-WebRequest -OutFile "$env:TEMP\protoc.zip" `
    "https://github.com/protocolbuffers/protobuf/releases/download/v$protoc/protoc-$protoc-win64.zip"
# (Windows' own bsdtar reads zip files. Not Expand-Archive: launched from PowerShell 7, as cibuildwheel does, Windows
# PowerShell inherits PowerShell 7's module path and its Archive module, which fails there.)
New-Item -ItemType Directory -Force C:\protoc | Out-Null
& "$env:SystemRoot\System32\tar.exe" -xf "$env:TEMP\protoc.zip" -C C:\protoc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
choco install -y --no-progress nasm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& C:\msys64\usr\bin\bash.exe -lc "pacman -S --needed --noconfirm make diffutils pkgconf"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:Path = "C:\Program Files\NASM;$env:Path"
& "$PSScriptRoot\build-deps-windows.ps1" C:\forebay-deps
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$lic = Join-Path $Project "python\forebay\_bundled_licenses"
if (Test-Path $lic) { Remove-Item -Recurse -Force $lic }
Copy-Item -Recurse C:\forebay-deps\licenses $lic
