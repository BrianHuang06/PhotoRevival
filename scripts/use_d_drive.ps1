# Dot-source before downloads: . ./scripts/use_d_drive.ps1
# Process-scoped settings; existing project assets are not moved.
$env:PHOTOREVIVAL_DATA_ROOT = 'D:\PhotoRevivalData'
$env:HF_HOME = 'D:\PhotoRevivalData\cache\huggingface'
$env:HF_HUB_CACHE = "$env:HF_HOME\hub"
$env:HF_DATASETS_CACHE = "$env:HF_HOME\datasets"
$env:HF_XET_CACHE = "$env:HF_HOME\xet"
$env:TORCH_HOME = 'D:\PhotoRevivalData\cache\torch'
$env:TEMP = 'D:\PhotoRevivalData\tmp'
$env:TMP = $env:TEMP
@($env:PHOTOREVIVAL_DATA_ROOT, "$env:PHOTOREVIVAL_DATA_ROOT\datasets", "$env:PHOTOREVIVAL_DATA_ROOT\models", "$env:PHOTOREVIVAL_DATA_ROOT\downloads", $env:HF_HUB_CACHE, $env:HF_DATASETS_CACHE, $env:HF_XET_CACHE, $env:TORCH_HOME, $env:TEMP) | ForEach-Object { New-Item -ItemType Directory -Path $_ -Force | Out-Null }
