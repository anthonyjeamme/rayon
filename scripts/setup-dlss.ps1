# Récupère le SDK DLSS (NGX) de NVIDIA dans third_party/dlss.
# Le SDK est public sur GitHub ; il n'est pas versionné dans notre dépôt
# (trop lourd), ce script le (ré)installe à l'identique.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$dest = Join-Path $root "third_party\dlss"

if (Test-Path (Join-Path $dest "include\nvsdk_ngx_vk.h")) {
    Write-Host "SDK DLSS déjà présent : $dest"
    exit 0
}

# La version que vise dlss_wgpu 6 (voir son tableau de versions).
git clone --depth 1 --branch v310.9.1 https://github.com/NVIDIA/DLSS.git $dest
Write-Host "SDK DLSS installé dans $dest"
