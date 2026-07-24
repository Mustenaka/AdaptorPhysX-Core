[CmdletBinding()]
param(
    [ValidateSet("vs2026", "vs2022-14.44", "vs2022-14.38")]
    [string]$Toolchain
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$source = Join-Path $repoRoot "src\compute\cuda\cuda_backend.cu"
$probeDir = Join-Path $repoRoot "out\toolchain-probe\$Toolchain"
New-Item -ItemType Directory -Force -Path $probeDir | Out-Null

switch ($Toolchain) {
    "vs2026" {
        $vsRoot = "C:\Program Files\Microsoft Visual Studio\18\Community"
        $vcvarsArgs = "x64"
    }
    "vs2022-14.44" {
        $vsRoot = "C:\Program Files\Microsoft Visual Studio\2022\Community"
        $vcvarsArgs = "x64 -vcvars_ver=14.44"
    }
    "vs2022-14.38" {
        $vsRoot = "C:\Program Files\Microsoft Visual Studio\2022\Community"
        $vcvarsArgs = "x64 -vcvars_ver=14.38"
    }
}

$vcvars = Join-Path $vsRoot "VC\Auxiliary\Build\vcvarsall.bat"
$object = Join-Path $probeDir "cuda_backend.obj"
$command = "`"$vcvars`" $vcvarsArgs && nvcc -std=c++17 -arch=sm_89 -c `"$source`" -o `"$object`""

& cmd.exe /d /s /c $command
exit $LASTEXITCODE
