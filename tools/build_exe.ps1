<#
.SYNOPSIS
    Builds the Windows standalone distribution dist\SpeechClarity\SpeechClarity.exe.
#>
[CmdletBinding()]
param(
    [switch]$RunSmoke
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PyInstaller = Join-Path $ProjectRoot ".venv\Scripts\pyinstaller.exe"
$SpecPath = Join-Path $ProjectRoot "SpeechClarity.spec"
$ManifestPath = Join-Path $ProjectRoot "dataset\manifest.json"
$DistDir = Join-Path $ProjectRoot "dist\SpeechClarity"
$ExePath = Join-Path $DistDir "SpeechClarity.exe"

if (-not (Test-Path $PyInstaller)) {
    throw "PyInstaller not found at $PyInstaller. Install via: .venv\Scripts\python.exe -m pip install -e '.[build]'"
}
if (-not (Test-Path $ManifestPath)) {
    throw "Dataset manifest not found at $ManifestPath. Generate dataset first via tools\generate_dataset.py"
}

$ResultsDir = Join-Path $DistDir "results"
$BackupDir = Join-Path $env:TEMP "speechclarity_results_backup_$PID"
$PreservedItems = @("active_enhancer.json", "call_auto_level.json", "call_logs")
$HasBackup = $false
if (Test-Path $ResultsDir) {
    foreach ($item in $PreservedItems) {
        $srcItem = Join-Path $ResultsDir $item
        if (Test-Path $srcItem) {
            if (-not $HasBackup) {
                New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
                $HasBackup = $true
            }
            Copy-Item -Path $srcItem -Destination (Join-Path $BackupDir $item) -Recurse -Force
        }
    }
}

Push-Location $ProjectRoot
try {
    & $PyInstaller --noconfirm --clean $SpecPath
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    if (-not (Test-Path $ExePath)) {
        throw "Expected executable not found at $ExePath"
    }

    $BundledManifestInternal = Join-Path $DistDir "_internal\dataset\manifest.json"
    $BundledManifestDirect = Join-Path $DistDir "dataset\manifest.json"
    if (-not ((Test-Path $BundledManifestInternal) -or (Test-Path $BundledManifestDirect))) {
        throw "Bundled dataset/manifest.json not found inside $DistDir"
    }

    Write-Host "Build succeeded: $ExePath"

    if ($RunSmoke) {
        $SmokeDir = Join-Path $env:TEMP "speechclarity_smoke_$PID"
        if (Test-Path $SmokeDir) {
            Remove-Item $SmokeDir -Recurse -Force
        }
        New-Item -ItemType Directory -Force -Path $SmokeDir | Out-Null
        try {
            $env:QT_QPA_PLATFORM = "offscreen"
            $proc = Start-Process -FilePath $ExePath -ArgumentList @("--smoke", "--results-dir", $SmokeDir) -WorkingDirectory $DistDir -Wait -PassThru
            if ($proc.ExitCode -ne 0) {
                throw "Smoke run failed with exit code $($proc.ExitCode)"
            }
            $EnhancerJson = Join-Path $SmokeDir "active_enhancer.json"
            $CallJson = Join-Path $SmokeDir "call_auto_level.json"
            if (-not ((Test-Path $EnhancerJson) -and (Test-Path $CallJson))) {
                throw "Smoke run did not produce active_enhancer.json and call_auto_level.json in $SmokeDir"
            }
            Write-Host "Smoke verification passed."
        }
        finally {
            if (Test-Path $SmokeDir) {
                Remove-Item $SmokeDir -Recurse -Force
            }
        }
    }
}
finally {
    if ($HasBackup -and (Test-Path $BackupDir)) {
        $RestoreDir = Join-Path $DistDir "results"
        New-Item -ItemType Directory -Force -Path $RestoreDir | Out-Null
        foreach ($item in $PreservedItems) {
            $bakItem = Join-Path $BackupDir $item
            if (Test-Path $bakItem) {
                $dstItem = Join-Path $RestoreDir $item
                if (Test-Path $dstItem) {
                    Remove-Item -Path $dstItem -Recurse -Force
                }
                Copy-Item -Path $bakItem -Destination $dstItem -Recurse -Force
                Write-Host "Restored saved $item"
            }
        }
        Remove-Item -Path $BackupDir -Recurse -Force
    }
    Pop-Location
}
