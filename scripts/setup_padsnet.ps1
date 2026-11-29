$ErrorActionPreference = "Stop"
$Repository = "https://github.com/yyy925/PADSNet.git"
$Commit = "37d55d17cdc66577d7a5112d0d64a95da5f7ef29"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$Target = Join-Path $Root "third_party\PADSNet"

if (-not (Test-Path -LiteralPath (Join-Path $Target ".git"))) {
    if (Test-Path -LiteralPath $Target) {
        throw "Target exists but is not a Git checkout: $Target"
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $Target) | Out-Null
    git clone $Repository $Target
}

git -C $Target fetch origin $Commit
git -C $Target checkout --detach $Commit
Write-Host "PADSNet ready at $Target"

