[CmdletBinding()]
param(
    [ValidateSet("cpu", "cuda")]
    [string]$Backend = "cuda",
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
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

function Get-CtestLabels {
    param(
        [Parameter(Mandatory = $true)]
        [object]$Test
    )

    $propertiesMember = $Test.PSObject.Properties["properties"]
    if ($null -eq $propertiesMember) {
        return
    }

    foreach ($property in @($propertiesMember.Value)) {
        if ($null -eq $property) {
            continue
        }

        $nameMember = $property.PSObject.Properties["name"]
        if ($null -eq $nameMember -or $nameMember.Value -cne "LABELS") {
            continue
        }

        $valueMember = $property.PSObject.Properties["value"]
        if ($null -eq $valueMember) {
            continue
        }

        # CTest json-v1 normally represents LABELS as an array. Also accept a
        # scalar or semicolon-delimited value so this remains robust across
        # CTest versions and single-label/multi-label tests.
        foreach ($value in @($valueMember.Value)) {
            if ($null -eq $value) {
                continue
            }
            foreach ($label in ([string]$value -split ";")) {
                $trimmedLabel = $label.Trim()
                if ($trimmedLabel.Length -gt 0) {
                    $trimmedLabel
                }
            }
        }
    }
}

$testManifestText = (& ctest.exe --test-dir $buildDir --show-only=json-v1 | Out-String)
$testManifestExitCode = $LASTEXITCODE
if ($testManifestExitCode -ne 0) {
    throw "Unable to read the CTest test manifest (exit code $testManifestExitCode)"
}

try {
    $testManifest = $testManifestText | ConvertFrom-Json
} catch {
    throw "Unable to parse the CTest json-v1 test manifest: $($_.Exception.Message)"
}

if ($null -eq $testManifest) {
    throw "CTest returned an empty json-v1 test manifest"
}
$testsMember = $testManifest.PSObject.Properties["tests"]
if ($null -eq $testsMember) {
    throw "CTest json-v1 test manifest does not contain a tests array"
}
$discoveredTests = @($testsMember.Value)

$orderedLabels = @("unit", "determinism")
if ($Backend -eq "cuda") {
    # Perf tests enforce only the absolute DL-5 budget. Hardware baselines are informational.
    $orderedLabels += @("crosscheck", "perf")
}
$requiredManifestLabels = @($orderedLabels) + @("host")

$labelCounts = @{}
foreach ($label in $requiredManifestLabels) {
    $labelCounts[$label] = 0
}
$uncoveredTests = [System.Collections.Generic.List[string]]::new()
$testIndex = 0
foreach ($test in $discoveredTests) {
    $testIndex++
    if ($null -eq $test) {
        $uncoveredTests.Add("<null test entry $testIndex>")
        continue
    }

    $testLabels = @(Get-CtestLabels -Test $test | Sort-Object -Unique)
    foreach ($label in $testLabels) {
        if ($labelCounts.ContainsKey($label)) {
            $labelCounts[$label]++
        }
    }

    $hasOrderedLabel = $false
    foreach ($label in $orderedLabels) {
        if ($testLabels -ccontains $label) {
            $hasOrderedLabel = $true
            break
        }
    }
    if (-not $hasOrderedLabel) {
        $nameMember = $test.PSObject.Properties["name"]
        $testName = if ($null -ne $nameMember -and
            -not [string]::IsNullOrWhiteSpace([string]$nameMember.Value)) {
            [string]$nameMember.Value
        } else {
            "<unnamed test entry $testIndex>"
        }
        $labelSummary = if ($testLabels.Count -gt 0) {
            $testLabels -join ","
        } else {
            "<none>"
        }
        $uncoveredTests.Add("$testName [labels: $labelSummary]")
    }
}
foreach ($label in $requiredManifestLabels) {
    if ($labelCounts[$label] -eq 0) {
        throw "CTest label gate failed: backend '$Backend' has no '$label' tests"
    }
    Write-Host "CTest label gate: $label ($($labelCounts[$label]) tests)"
}
if ($uncoveredTests.Count -gt 0) {
    throw "CTest label gate failed: tests not covered by an ordered label: $($uncoveredTests -join '; ')"
}

foreach ($label in $orderedLabels) {
    $labelRegex = "^$([regex]::Escape($label))$"
    Write-Host "Running CTest label: $label"
    & ctest.exe --test-dir $buildDir --label-regex $labelRegex --output-on-failure
    $labelExitCode = $LASTEXITCODE
    if ($labelExitCode -ne 0) {
        throw "CTest label '$label' failed (exit code $labelExitCode)"
    }
}
