[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$violations = [System.Collections.Generic.List[string]]::new()

$coreFiles = Get-ChildItem -LiteralPath (Join-Path $repoRoot "src/core") -Recurse -File
foreach ($file in $coreFiles) {
    $matches = Select-String -LiteralPath $file.FullName `
        -Pattern "cuda_runtime|cuda\.h|UnityEngine|Unreal|Godot" -CaseSensitive:$false
    foreach ($match in $matches) {
        $violations.Add("$($file.FullName):$($match.LineNumber): $($match.Line.Trim())")
    }
}

$misplacedCuda = Get-ChildItem -LiteralPath (Join-Path $repoRoot "src") -Recurse -Filter "*.cu" |
    Where-Object { $_.FullName -notlike "*\src\compute\cuda\*.cu" }
foreach ($file in $misplacedCuda) {
    $violations.Add("CUDA source outside src/compute/cuda: $($file.FullName)")
}

$sourceFiles = Get-ChildItem -LiteralPath (Join-Path $repoRoot "src") -Recurse -File
foreach ($file in $sourceFiles) {
    $matches = Select-String -LiteralPath $file.FullName `
        -Pattern "atomicAdd\s*\(|--use_fast_math|-allow-unsupported-compiler"
    foreach ($match in $matches) {
        $violations.Add("$($file.FullName):$($match.LineNumber): $($match.Line.Trim())")
    }
}

if ($violations.Count -ne 0) {
    $violations | ForEach-Object { Write-Error $_ }
    exit 1
}

Write-Host "Architecture boundary checks passed."
