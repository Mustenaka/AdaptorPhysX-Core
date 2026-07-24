[CmdletBinding()]
param(
    [ValidateSet("cpu", "cuda")]
    [string]$Backend = "cuda",
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Debug",
    [ValidateSet("14.44", "14.38")]
    [string]$MsvcToolset = "14.44"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$vsRoot = "C:\Program Files\Microsoft Visual Studio\2022\Community"
$vcvars = Join-Path $vsRoot "VC\Auxiliary\Build\vcvarsall.bat"
$ninja = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
$clangFormat = Join-Path $vsRoot "VC\Tools\Llvm\x64\bin\clang-format.exe"

if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "VS2022 vcvarsall.bat was not found at $vcvars"
}
if (-not (Test-Path -LiteralPath $ninja)) {
    throw "VS2022 bundled Ninja was not found at $ninja"
}
if (-not (Test-Path -LiteralPath $clangFormat)) {
    throw "VS2022 clang-format was not found at $clangFormat"
}

$environment = & cmd.exe /d /s /c "`"$vcvars`" x64 -vcvars_ver=$MsvcToolset >nul && set"
if ($LASTEXITCODE -ne 0) {
    throw "vcvarsall failed for MSVC $MsvcToolset"
}
foreach ($line in $environment) {
    $separator = $line.IndexOf("=")
    if ($separator -gt 0) {
        $name = $line.Substring(0, $separator)
        $value = $line.Substring($separator + 1)
        Set-Item -Path "Env:$name" -Value $value
    }
}

# Ninja parses MSVC's English /showIncludes prefix when constructing its
# dependency database. Pin the compiler message locale so header changes always
# invalidate dependent objects, regardless of the interactive Windows locale.
$env:VSLANG = "1033"
& chcp.com 65001 | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Failed to select UTF-8 console code page" }

$cudaMode = if ($Backend -eq "cuda") { "ON" } else { "OFF" }
$preset = "local-$Backend-$($Configuration.ToLowerInvariant())"
$buildDir = Join-Path $repoRoot "out\build\$preset"

& cmake.exe -S $repoRoot -B $buildDir -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$ninja" `
    "-DCMAKE_BUILD_TYPE=$Configuration" `
    "-DAPX_ENABLE_CUDA=$cudaMode" `
    "-DCMAKE_CUDA_ARCHITECTURES=89"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

& cmake.exe --build $buildDir --parallel
if ($LASTEXITCODE -ne 0) { throw "Build failed" }

$dependencyDatabase = (& $ninja -C $buildDir -t deps | Out-String)
if ($LASTEXITCODE -ne 0) { throw "Unable to inspect Ninja dependency database" }
if ($dependencyDatabase -notmatch [regex]::Escape("src/core/world.h") -or
    $dependencyDatabase -notmatch [regex]::Escape("src/compute/backend.h")) {
    throw "Ninja dependency database is missing project headers; use a fresh build directory"
}

$formatRoots = @("src", "tests", "hosts", "include") |
    ForEach-Object { Join-Path $repoRoot $_ } |
    Where-Object { Test-Path -LiteralPath $_ }
$formatFiles = Get-ChildItem -LiteralPath $formatRoots -Recurse -File |
    Where-Object { $_.Extension -in @(".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh") } |
    Sort-Object FullName |
    ForEach-Object { $_.FullName }
& $clangFormat --dry-run --Werror --style=file $formatFiles
if ($LASTEXITCODE -ne 0) { throw "clang-format verification failed" }

& powershell.exe -NoProfile -ExecutionPolicy Bypass `
    -File (Join-Path $PSScriptRoot "verify_architecture.ps1")
if ($LASTEXITCODE -ne 0) { throw "Architecture checks failed" }

& ctest.exe --test-dir $buildDir --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
