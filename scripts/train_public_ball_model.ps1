$ErrorActionPreference = "Stop"
Write-Host "RallyIQ public-footage TrackNetV3 fine-tuning" -ForegroundColor Green
Write-Host "This uses the MIT-licensed RacketVision reference implementation and dataset."
Write-Host "Training requires about 2 GB of tennis data, substantial disk space, and an NVIDIA GPU with a working driver."

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required. Install Git for Windows first."
}
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "Install Miniconda/Anaconda first. The upstream training stack uses a separate Python 3.10 environment."
}
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "An NVIDIA GPU with a working driver is required by the upstream training code. Install/update the NVIDIA driver and retry."
}
nvidia-smi


$root = Split-Path -Parent $PSScriptRoot
$thirdParty = Join-Path $root "third_party\RacketVision"
$dataDir = Join-Path $thirdParty "source\data"

if (-not (Test-Path $thirdParty)) {
    git clone --depth 1 https://github.com/OrcustD/RacketVision.git $thirdParty
}
if (-not (conda env list | Select-String "rallyiq-racketvision")) {
    conda create -n rallyiq-racketvision python=3.10 -y
}
conda run -n rallyiq-racketvision pip install --upgrade pip
conda run -n rallyiq-racketvision pip install torch==2.1.2 torchvision==0.16.2
conda run -n rallyiq-racketvision pip install "mmengine>=0.10.7" pandas tqdm scikit-learn parse huggingface_hub

Write-Host "Downloading the RacketVision tennis subset (about 2 GB)..." -ForegroundColor Yellow
conda run -n rallyiq-racketvision hf download linfeng302/RacketVision --repo-type dataset --include "tennis/**" --local-dir $dataDir

Write-Host "Downloading the official pretrained TrackNetV3 checkpoint..." -ForegroundColor Yellow
conda run -n rallyiq-racketvision python (Join-Path $thirdParty "source\download_checkpoints.py") --module BallTrack --root (Join-Path $thirdParty "source")

$preprocess = Join-Path $thirdParty "source\DataPreprocess"
conda run -n rallyiq-racketvision python (Join-Path $preprocess "extract_frames.py") --data_root $dataDir --sports tennis
conda run -n rallyiq-racketvision python (Join-Path $preprocess "create_median.py") --data_root $dataDir --sports tennis

$ballTrack = Join-Path $thirdParty "source\BallTrack"
$config = Join-Path $ballTrack "configs\tracknetv3_rallyiq_tennis.py"
$base = Get-Content (Join-Path $ballTrack "configs\tracknetv3_base.py") -Raw
$base = $base.Replace("for sport in ['badminton', 'tabletennis', 'tennis']:", "for sport in ['tennis']:")
$base = $base.Replace("max_epochs=2", "max_epochs=12")
$base = $base.Replace("load_from = None", "load_from = 'checkpoints/balltrack_best.pth'")
[System.IO.File]::WriteAllText($config, $base, (New-Object System.Text.UTF8Encoding($false)))

Push-Location $ballTrack
try {
    conda run -n rallyiq-racketvision python train.py --cfg configs/tracknetv3_rallyiq_tennis.py
}
finally {
    Pop-Location
}

Write-Host "Training finished. Copy the best checkpoint from the generated work_dir to:" -ForegroundColor Green
Write-Host "  $root\models\racketvision\balltrack_best.pth"
Write-Host "Then re-run RallyIQ and it can use the TrackNetV3 model."
