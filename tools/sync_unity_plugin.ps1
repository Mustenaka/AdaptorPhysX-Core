[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$FailureMessage
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit code $LASTEXITCODE)"
    }
}

function Get-Sha256 {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash
}

function Assert-Exports {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Dumpbin,
        [Parameter(Mandatory = $true)]
        [string]$Library
    )

    $output = @(& $Dumpbin /nologo /exports $Library 2>&1)
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin export inspection failed for $Library"
    }

    $actual = @(
        $output |
            ForEach-Object {
                if ($_ -match "^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)\s*$") {
                    $Matches[1]
                }
            } |
            Sort-Object
    )
    $expected = @(
        "apxAddBendConstraints",
        "apxAddClothDistanceConstraints",
        "apxAddDistanceConstraints",
        "apxAddParticles",
        "apxBindRenderVertices",
        "apxCreateWorld",
        "apxCreateWorldWithParticleCapacity",
        "apxCut",
        "apxDestroyWorld",
        "apxGetAbiVersion",
        "apxGetBrokenClothDistanceConstraintIds",
        "apxGetLastCutDetails",
        "apxGetRenderVertexBindings",
        "apxGetRenderVertexNormals",
        "apxGetRenderVertexPositions",
        "apxMapParticleBuffer",
        "apxSetColliderProxies",
        "apxSetKinematicTargets",
        "apxSetRenderVertexBindings",
        "apxSetRenderTriangles",
        "apxStep",
        "apxUnmapParticleBuffer"
    ) | Sort-Object

    $difference = @(Compare-Object -ReferenceObject $expected -DifferenceObject $actual -CaseSensitive)
    if ($actual.Count -ne $expected.Count -or $difference.Count -ne 0) {
        throw "Unexpected C ABI exports in ${Library}: $($difference | Out-String)"
    }
}

function Assert-Dependencies {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Dumpbin,
        [Parameter(Mandatory = $true)]
        [string]$Library
    )

    $output = @(& $Dumpbin /nologo /dependents $Library 2>&1)
    if ($LASTEXITCODE -ne 0) {
        throw "dumpbin dependency inspection failed for $Library"
    }

    $dependencies = @(
        $output |
            ForEach-Object {
                if ($_ -match "^\s+([A-Za-z0-9_.-]+\.dll)\s*$") {
                    $Matches[1]
                }
            }
    )
    $nvidiaDependencies = @(
        $dependencies |
            Where-Object { $_ -match "^(cuda|nv).*\.dll$" }
    )

    if ($nvidiaDependencies.Count -ne 1 -or
        $nvidiaDependencies[0] -cne "cudart64_12.dll") {
        throw "Expected cudart64_12.dll to be the only direct NVIDIA dependency; found: $($nvidiaDependencies -join ', ')"
    }
}

function Copy-DllIfChanged {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Source,
        [Parameter(Mandatory = $true)]
        [string]$Destination
    )

    $sourceHash = Get-Sha256 -Path $Source
    $destinationHash = if (Test-Path -LiteralPath $Destination -PathType Leaf) {
        Get-Sha256 -Path $Destination
    } else {
        $null
    }

    if ($sourceHash -cne $destinationHash) {
        Copy-Item -LiteralPath $Source -Destination $Destination -Force
        Write-Host "Updated $Destination"
    } else {
        Write-Host "Unchanged $Destination"
    }

    $copiedHash = Get-Sha256 -Path $Destination
    if ($copiedHash -cne $sourceHash) {
        throw "Copy verification failed for $Destination"
    }

    return $sourceHash
}

function Assert-MetaHashes {
    param(
        [Parameter(Mandatory = $true)]
        [hashtable]$ExpectedHashes
    )

    foreach ($path in $ExpectedHashes.Keys) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Unity metadata disappeared during sync: $path"
        }
        $actualHash = Get-Sha256 -Path $path
        if ($actualHash -cne $ExpectedHashes[$path]) {
            throw "Unity metadata changed during sync: $path"
        }
    }
}

try {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $superprojectRoot = Split-Path -Parent $repoRoot
    $unityRoot = Join-Path $superprojectRoot "AdaptorPhysX"
    $pluginDirectory = Join-Path $unityRoot "Assets\Plugins\AdaptorPhysX\x86_64"

    $nativeCommit = (& git.exe -C $repoRoot rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($nativeCommit)) {
        throw "Unable to resolve native source commit"
    }
    $nativeDirty = @(& git.exe -C $repoRoot status --porcelain=v1 --untracked-files=all)
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to inspect native worktree"
    }
    Write-Host "native source baseline: $nativeCommit"
    Write-Host "native dirty entries: $($nativeDirty.Count)"
    if ($nativeDirty.Count -ne 0) {
        Write-Warning "Native worktree is dirty; refusing to package uncommitted source."
        throw "Native worktree must be clean before Unity plugin sync"
    }

    $unityDirty = @(& git.exe -C $unityRoot status --porcelain=v1 --untracked-files=all)
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to inspect Unity worktree"
    }
    if ($unityDirty.Count -ne 0) {
        throw "Unity worktree must be clean before Unity plugin sync"
    }

    if (-not (Test-Path -LiteralPath $pluginDirectory -PathType Container)) {
        throw "Unity plugin directory was not found at $pluginDirectory"
    }

    $targetLibrary = Join-Path $pluginDirectory "adaptorphysx.dll"
    $targetCudaRuntime = Join-Path $pluginDirectory "cudart64_12.dll"
    $metaPaths = @("$targetLibrary.meta", "$targetCudaRuntime.meta")
    $metaHashes = @{}
    foreach ($metaPath in $metaPaths) {
        if (-not (Test-Path -LiteralPath $metaPath -PathType Leaf)) {
            throw "Required Unity metadata was not found at $metaPath"
        }
        $metaHashes[$metaPath] = Get-Sha256 -Path $metaPath
    }

    try {
        $vsRoot = "C:\Program Files\Microsoft Visual Studio\2022\Community"
        $vcvars = Join-Path $vsRoot "VC\Auxiliary\Build\vcvarsall.bat"
        $ninja = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
        $cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
        $nvcc = Join-Path $cudaRoot "bin\nvcc.exe"
        $cudaRuntime = Join-Path $cudaRoot "bin\cudart64_12.dll"

        foreach ($requiredPath in @($vcvars, $ninja, $nvcc, $cudaRuntime)) {
            if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
                throw "Required tool or runtime was not found at $requiredPath"
            }
        }

        $environment = & cmd.exe /d /s /c "`"$vcvars`" x64 -vcvars_ver=14.44 >nul && set"
        if ($LASTEXITCODE -ne 0) {
            throw "vcvarsall failed for MSVC 14.44"
        }
        foreach ($line in $environment) {
            $separator = $line.IndexOf("=")
            if ($separator -gt 0) {
                $name = $line.Substring(0, $separator)
                $value = $line.Substring($separator + 1)
                Set-Item -Path "Env:$name" -Value $value
            }
        }
        if ([string]::IsNullOrEmpty($env:VCToolsVersion) -or
            -not $env:VCToolsVersion.StartsWith("14.44", [System.StringComparison]::Ordinal)) {
            throw "vcvarsall selected unexpected MSVC tools version '$env:VCToolsVersion'"
        }

        $env:VSLANG = "1033"
        $env:CUDA_PATH = $cudaRoot
        $cmake = (Get-Command cmake.exe -ErrorAction Stop).Source
        $dumpbin = (Get-Command dumpbin.exe -ErrorAction Stop).Source
        # A commit-keyed directory prevents an old dependency database from
        # mixing object files compiled against different private C++ layouts.
        # This matters even though the public C ABI is additive: World is
        # intentionally not an ABI type.
        $buildTag = $nativeCommit.Substring(0, 12)
        $buildDirectory = Join-Path $repoRoot "out\build\unity-plugin-cuda-release-$buildTag"

        Invoke-Checked -FilePath $cmake -Arguments @(
            "-S", $repoRoot,
            "-B", $buildDirectory,
            "-G", "Ninja",
            "-U", "CMAKE_CUDA_HOST_COMPILER",
            "-DCMAKE_MAKE_PROGRAM=$ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_COMPILER=$nvcc",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
            "-DAPX_ENABLE_CUDA=ON",
            "-DAPX_BUILD_HOSTS=OFF",
            "-DAPX_BUILD_TESTS=OFF"
        ) -FailureMessage "CMake configure failed"

        Invoke-Checked -FilePath $cmake -Arguments @(
            "--build", $buildDirectory,
            "--target", "apx_c_api",
            "--parallel"
        ) -FailureMessage "apx_c_api build failed"

        $dependencyDatabase = (& $ninja -C $buildDirectory -t deps | Out-String)
        if ($LASTEXITCODE -ne 0 -or
            $dependencyDatabase -notmatch [regex]::Escape("src/core/world.h") -or
            $dependencyDatabase -notmatch [regex]::Escape("src/compute/backend.h")) {
            throw "Ninja dependency database is missing project headers"
        }

        $builtLibraries = @(
            Get-ChildItem -LiteralPath $buildDirectory -Filter "adaptorphysx.dll" -Recurse -File
        )
        if ($builtLibraries.Count -ne 1) {
            throw "Expected exactly one adaptorphysx.dll below $buildDirectory; found $($builtLibraries.Count)"
        }
        $builtLibrary = $builtLibraries[0].FullName

        # MSVC PE output is not promised to be bit-reproducible across rebuilds.
        # Do not compare against a previously committed DLL. Equivalence is
        # established by the current source/target copy hash, the fixed export
        # and dependency contracts below, and the Unity EditMode gate.
        Assert-Exports -Dumpbin $dumpbin -Library $builtLibrary
        Assert-Dependencies -Dumpbin $dumpbin -Library $builtLibrary

        $libraryHash = Copy-DllIfChanged -Source $builtLibrary -Destination $targetLibrary
        $cudaRuntimeHash = Copy-DllIfChanged -Source $cudaRuntime -Destination $targetCudaRuntime

        Assert-Exports -Dumpbin $dumpbin -Library $targetLibrary
        Assert-Dependencies -Dumpbin $dumpbin -Library $targetLibrary

        Write-Host "adaptorphysx.dll SHA-256: $libraryHash"
        Write-Host "cudart64_12.dll SHA-256: $cudaRuntimeHash"
        Write-Host "- native source baseline: ``$nativeCommit``"
        Write-Host "- current packaged SHA-256: ``$libraryHash`` (``adaptorphysx.dll``)"
        Write-Host "- current packaged SHA-256: ``$cudaRuntimeHash`` (``cudart64_12.dll``)"
        Write-Host "Unity plugin sync completed successfully."
    } finally {
        Assert-MetaHashes -ExpectedHashes $metaHashes
    }
} catch {
    Write-Error "Unity plugin sync failed: $($_.Exception.Message)"
    exit 1
}

exit 0
