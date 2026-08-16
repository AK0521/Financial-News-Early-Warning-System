$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

$env:HF_HOME = Join-Path $ProjectRoot "cache\huggingface"
$env:HF_HUB_CACHE = Join-Path $ProjectRoot "cache\huggingface\hub"
$env:HF_XET_CACHE = Join-Path $ProjectRoot "cache\huggingface\xet"
$env:TRANSFORMERS_CACHE = Join-Path $ProjectRoot "cache\huggingface\transformers"
$env:TORCH_HOME = Join-Path $ProjectRoot "cache\torch"
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot "cache\pip"

Write-Host "HF_HOME=$env:HF_HOME"
Write-Host "HF_HUB_CACHE=$env:HF_HUB_CACHE"
Write-Host "HF_XET_CACHE=$env:HF_XET_CACHE"
Write-Host "TORCH_HOME=$env:TORCH_HOME"
Write-Host "PIP_CACHE_DIR=$env:PIP_CACHE_DIR"

