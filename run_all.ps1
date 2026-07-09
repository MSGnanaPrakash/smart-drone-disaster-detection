param(
    [string]$VideoPath = "videos\flood_rescue.mp4",
    [string]$OutputVideoPath = "output_videos\flood_out.mp4",
    [switch]$SkipImageDetection,
    [switch]$SkipVideoDetection,
    [switch]$SkipConfusionMatrix
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "Virtual environment Python not found: $PythonExe" -ForegroundColor Red
    Write-Host "Create or fix the .venv folder first." -ForegroundColor Yellow
    exit 1
}

Set-Location $ProjectRoot

New-Item -ItemType Directory -Force -Path "output_videos" | Out-Null

Write-Host ""
Write-Host "=== Disaster Management Project Runner ===" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"
Write-Host "Python : $PythonExe"

if (-not $SkipImageDetection) {
    Write-Host ""
    Write-Host "Step 1: Running image detection..." -ForegroundColor Green
    & $PythonExe "main.py" "--no-dashboard"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Image detection failed." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

if (-not $SkipVideoDetection) {
    Write-Host ""
    Write-Host "Step 2: Running video detection..." -ForegroundColor Green
    & $PythonExe "video_detection.py" "--video" $VideoPath "--save-video" $OutputVideoPath
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Video detection failed." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

if (-not $SkipConfusionMatrix) {
    Write-Host ""
    Write-Host "Step 3: Generating confusion matrix..." -ForegroundColor Green
    & $PythonExe "confusion_matrix.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Confusion matrix generation failed." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host ""
Write-Host "=== Completed Successfully ===" -ForegroundColor Cyan
Write-Host "Annotated images : output_images"
Write-Host "Detected images  : detected_only"
Write-Host "Annotated video  : $OutputVideoPath"
Write-Host "Confusion matrix : confusion_matrix.png"
Write-Host "Matrix CSV       : confusion_matrix.csv"
Write-Host "Predictions CSV  : confusion_predictions.csv"
