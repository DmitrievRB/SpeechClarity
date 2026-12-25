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

$ActiveEnhancerPath = Join-Path $DistDir "results\active_enhancer.json"
$BackupEnhancerPath = Join-Path $env:TEMP "speechclarity_active_enhancer_backup.json"
$HadActiveEnhancer = $false
if (Test-Path $ActiveEnhancerPath) {
    Copy-Item -Path $ActiveEnhancerPath -Destination $BackupEnhancerPath -Force
    $HadActiveEnhancer = $true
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
        $ResultsDir = Join-Path $DistDir "results"
        if (Test-Path $ResultsDir) {
            Remove-Item $ResultsDir -Recurse -Force
        }
        $env:QT_QPA_PLATFORM = "offscreen"
        $proc = Start-Process -FilePath $ExePath -ArgumentList "--smoke" -WorkingDirectory $DistDir -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            throw "Smoke run failed with exit code $($proc.ExitCode)"
        }
        $JsonExports = Get-ChildItem -Path $ResultsDir -Filter "hearing_profile_*.json" -ErrorAction SilentlyContinue
        if (-not $JsonExports) {
            throw "Smoke run did not produce hearing_profile_*.json in $ResultsDir"
        }
        Write-Host "Smoke verification passed. Results saved to $ResultsDir"
    }
}
finally {
    if ($HadActiveEnhancer -and (Test-Path $BackupEnhancerPath)) {
        $RestoreDir = Join-Path $DistDir "results"
        New-Item -ItemType Directory -Force -Path $RestoreDir | Out-Null
        Copy-Item -Path $BackupEnhancerPath -Destination (Join-Path $RestoreDir "active_enhancer.json") -Force
        Remove-Item -Path $BackupEnhancerPath -Force
        Write-Host "Restored saved active_enhancer.json"
    }
    Pop-Location
}
