[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')]
    [string]$Name = 'SLBots-Mirage'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$cache = Join-Path $root '.wsl'
$names = @(wsl.exe --list --quiet | ForEach-Object { $_.Replace([string][char]0, '').Trim() })
if ($LASTEXITCODE -ne 0) { throw 'Cannot list WSL distributions' }

if ($names -notcontains $Name) {
    $archive = Join-Path $cache 'SLBots-Mirage.tar.gz'
    $checksum = Join-Path $cache 'SLBots-Mirage.sha256'
    $target = Join-Path $cache $Name
    if (Test-Path -LiteralPath $target) { throw "Existing directory $target" }
    $expected = (Get-Content -LiteralPath $checksum -Raw).Trim()
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
        throw 'WSL snapshot checksum mismatch'
    }
    wsl.exe --import $Name $target $archive --version 2
    if ($LASTEXITCODE -ne 0) { throw "Cannot import $archive" }
}

Push-Location -LiteralPath $root
try {
    $check = @'
set -e
source /opt/slbots/venv/bin/activate
export PYTHONPATH="$PWD/src"
export LD_LIBRARY_PATH=/opt/rocm/lib:/usr/lib/wsl/lib
go version
python -V
python -c "import sl_bots.mirage, torch; print(torch.__version__, torch.cuda.get_device_name()); print(torch.ones(1,device='cuda').item())"
'@
    wsl.exe -d $Name -u root --exec bash -lc ($check.Replace("`r", ""))
    if ($LASTEXITCODE -ne 0) { throw "WSL validation failed for $Name" }
} finally {
    Pop-Location
}
