# ============================================================
# download_wheels.ps1
# Run on a Windows PC WITH internet access.
# Downloads all wheels for Jetson Orin JetPack 5.1.2
#   Ubuntu 20.04 | Python 3.8 | CUDA 11.4 | aarch64
#
# Usage:  .\download_wheels.ps1
# Output: .\jetson_wheels\   <-- copy entire folder to USB drive
# ============================================================

$ErrorActionPreference = "Stop"

$OUT_PIP   = ".\jetson_wheels\pip_packages"
$OUT_TORCH = ".\jetson_wheels\torch"

New-Item -ItemType Directory -Force -Path $OUT_PIP   | Out-Null
New-Item -ItemType Directory -Force -Path $OUT_TORCH | Out-Null

# ── 1. Standard packages ─────────────────────────────────────────────────────
Write-Host "`n=== Downloading pip packages (aarch64 / Python 3.8) ===" -ForegroundColor Cyan

pip download `
    --platform    manylinux2014_aarch64 `
    --python-version 38 `
    --implementation cp `
    --abi         cp38 `
    --only-binary :all: `
    --dest        $OUT_PIP `
    -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Warning "Binary download incomplete — retrying without --only-binary for pure-Python packages..."
    pip download `
        --platform    manylinux2014_aarch64 `
        --python-version 38 `
        --implementation cp `
        --abi         cp38 `
        --dest        $OUT_PIP `
        -r requirements.txt
}

# ── 2. PyTorch 2.1.0 — NVIDIA Jetson wheel (JetPack 5.1.2) ─────────────────
Write-Host "`n=== Downloading PyTorch 2.1.0 for JetPack 5.1.2 ===" -ForegroundColor Cyan

$TORCH_URL = "https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl"
$TORCH_FILE = Join-Path $OUT_TORCH "torch-2.1.0-cp38-linux_aarch64.whl"

Write-Host "Downloading: $TORCH_URL"
Invoke-WebRequest -Uri $TORCH_URL -OutFile $TORCH_FILE
Write-Host "Saved to: $TORCH_FILE"

# ── 3. Summary ───────────────────────────────────────────────────────────────
Write-Host "`n=== Download complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "Folder structure to copy to USB:"
Write-Host "  jetson_wheels\"
Write-Host "    pip_packages\   <- all standard packages"
Write-Host "    torch\          <- PyTorch 2.1.0 Jetson wheel"
Write-Host ""
Write-Host "Also download separately (Allied Vision website):"
Write-Host "  Vimba X SDK for Linux aarch64 -> VimbaX_Setup-2024-x-Linux_ARM64.tar.gz"
Write-Host "  https://www.alliedvision.com/en/products/vimba-sdk/"
Write-Host ""
Write-Host "Then run install_offline.sh on the Orin."
