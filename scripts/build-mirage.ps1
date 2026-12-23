[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Probe','Plugin','TrainPlugin','SquadTrain','Package','VerifyOverlay')][string]$Target,
    [Parameter(Mandatory)][string]$RunRoot
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$run = (Resolve-Path -LiteralPath $RunRoot).Path
$baseline = Get-Content -LiteralPath "$run/inputs/baseline.json" -Raw | ConvertFrom-Json
if ((Split-Path $run -Leaf) -ne $baseline.run_id -or $baseline.purpose -ne 'test_only') {
    throw 'Invalid test run'
}
$plugin = 'addons/sourcemod/plugins/bot_stuff.smx'
$baseKey = 'E:/EXCHANGE/Git/BetterBots/' + $plugin
$allowed = @($plugin)
foreach ($name in 'model','map','utility') {
    $allowed += "addons/sourcemod/data/sl_bots/de_mirage/$name.bin"
}

function Get-MirageTree([string]$Directory) {
    $directoryPath = (Resolve-Path -LiteralPath $Directory).Path
    if ((Get-Item -LiteralPath $directoryPath).Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw 'Linked root'
    }
    $result = [ordered]@{}
    foreach ($item in Get-ChildItem -LiteralPath $directoryPath -Recurse -Force | Sort-Object FullName) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked path' }
        if ($item.PSIsContainer) { continue }
        $key = $item.FullName.Substring($directoryPath.Length+1).Replace('\','/')
        $result[$key] = (Get-FileHash -LiteralPath $item.FullName).Hash.ToLowerInvariant()
    }
    return $result
}

$package = "$run/package"
$manifest = "$run/overlay-manifest.json"
if ($Target -eq 'VerifyOverlay') {
    $base = "$run/inputs/overlay-base"
    $before = Get-MirageTree $base
    if (!$before[$plugin] -or $before[$plugin] -ne $baseline.source_hashes.$baseKey) { throw 'base drift' }
    $info = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
    $files = Get-MirageTree $package
    if ($info.purpose -ne 'test_only' -or (Compare-Object $allowed @($files.Keys) -CaseSensitive)) {
        throw 'Unexpected package'
    }
    foreach ($key in $allowed) {
        if ($files[$key] -ne $info.targets.$key) { throw 'Package drift' }
    }
    $copy = Join-Path "$run/checks" ('overlay-' + [guid]::NewGuid().ToString('N'))
    Copy-Item -LiteralPath $base -Destination $copy -Recurse
    $copy = (Resolve-Path -LiteralPath $copy).Path
    foreach ($pass in 1,2) {
        foreach ($key in $allowed) {
            $file = Join-Path $copy $key
            $parent = Split-Path $file -Parent
            if (!(Test-Path -LiteralPath $parent)) { $null = New-Item -ItemType Directory -Path $parent }
            Copy-Item -LiteralPath "$package/$key" -Destination $file
        }
        $repeated = Get-MirageTree $copy
        if ($pass -eq 1) { $applied = $repeated }
    }
    if (($applied | ConvertTo-Json) -ne ($repeated | ConvertTo-Json)) { throw 'Repeat mismatch' }
    $redispatched = $null
    $lockPath = 'addons/sourcemod/plugins/compet_match_lock.smx'
    if ($before.Contains($lockPath)) {
        Copy-Item -LiteralPath "$base/$lockPath" -Destination "$copy/$lockPath"
        $redispatched = Get-MirageTree $copy
        if (($applied | ConvertTo-Json) -ne ($redispatched | ConvertTo-Json)) { throw 'Dispatch drift' }
    }
    foreach ($key in $allowed) {
        $file = (Resolve-Path -LiteralPath (Join-Path $copy $key)).Path
        if (!$file.StartsWith($copy + [IO.Path]::DirectorySeparatorChar) -or
            (Get-FileHash -LiteralPath $file).Hash -ne $files[$key]) { throw 'Post-install drift' }
        if ($before.Contains($key)) {
            Copy-Item -LiteralPath "$base/$key" -Destination $file
        } else {
            Remove-Item -LiteralPath $file
        }
    }
    $restored = Get-MirageTree $copy
    if (($before | ConvertTo-Json) -ne ($restored | ConvertTo-Json)) { throw 'Restore mismatch' }
    @{ before=$before; applied=$applied; repeated=$repeated; redispatched=$redispatched; restored=$restored } |
        ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$run/checks/restore.json" -Encoding utf8
    return
}

if ($Target -eq 'Package') {
    if ((Test-Path -LiteralPath $package) -or (Test-Path -LiteralPath $manifest)) { throw 'Existing package' }
    $verified = Get-Content -LiteralPath "$run/checks/numerics.json" -Raw | ConvertFrom-Json
    $lock = Get-Content -LiteralPath "$run/checks/Plugin-lock.json" -Raw | ConvertFrom-Json
    if ($verified.groups -lt 1000 -or $verified.max_error -gt 0.0001) { throw 'Numerics failed' }
    foreach ($entry in $lock.inputs.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath $entry.Name).Hash -ne $entry.Value) { throw 'Build drift' }
    }
    $sources = @{}
    foreach ($key in $allowed) {
        $leaf = Split-Path $key -Leaf
        if ($key -eq $plugin) {
            $from = "$run/checks/$leaf"
            $expected = $lock.output
        } else {
            $from = "$run/models/bundle/$leaf"
            $expected = $verified.assets.$leaf
        }
        if ((Get-FileHash -LiteralPath $from).Hash -ne $expected) { throw 'Asset drift' }
        $sources[$key] = $from
    }
    foreach ($key in $allowed) {
        $dest = Join-Path $package $key
        $parent = Split-Path $dest -Parent
        if (!(Test-Path -LiteralPath $parent)) { $null = New-Item -ItemType Directory -Path $parent }
        Copy-Item -LiteralPath $sources[$key] -Destination $dest
    }
    @{ targets=(Get-MirageTree $package); purpose='test_only'; build=$lock; heads=$baseline.source_heads
       original=$baseline.source_hashes.$baseKey; license=$baseline.license; rollback=$allowed } |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifest -Encoding utf8
    return
}

$tools = 'E:/EXCHANGE/compiler/sourcemod-1.12.0-git7253-windows/addons/sourcemod/scripting'
$compiler = "$tools/spcomp.exe"
if ((Get-FileHash -LiteralPath $compiler).Hash -ne $baseline.source_hashes.$compiler) {
    throw 'Compiler drift'
}
$includes = @("$root/sourcemod/scripting/include")
if ($Target -eq 'Probe') {
    $source = "$root/tools/sourcemod/sl_mirage_probe.sp"
} else {
    $source = "$root/sourcemod/scripting/bot_stuff.sp"
    $includes += 'E:/EXCHANGE/Git/BetterBots/addons/sourcemod/scripting/include'
    $includes += 'E:/EXCHANGE/Git/get5/addons/sourcemod/scripting/include'
}
$includes += "$tools/include"
$flags = $includes | ForEach-Object { '-i' + (Resolve-Path -LiteralPath $_).Path }
$output = "$run/checks/" + [IO.Path]::GetFileNameWithoutExtension($source) + '.smx'
if ($Target -eq 'TrainPlugin') {
    $flags += 'MD_TRAIN=1'
    $output = "$run/checks/bot_stuff_train.smx"
}
if ($Target -eq 'SquadTrain') {
    $flags += 'MD_TRAIN=1','MD_SQUAD=1'
    $output = "$run/checks/bot_stuff_v2_train.smx"
}
$report = & $compiler -E -h @flags "-o$output" $source
$report | Set-Content -LiteralPath "$run/checks/$Target-build.txt" -Encoding utf8
if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $output)) {
    $report | Select-Object -Last 40
    throw 'SourcePawn compilation failed'
}
Get-FileHash -LiteralPath $output | Format-List
$inputs = @{}
foreach ($path in @($source,$compiler) + @($report | Where-Object { $_ -match '^Note: including file:' } |
    ForEach-Object { $_.Substring(21).Trim() })) {
    $absolute = (Resolve-Path -LiteralPath $path).Path
    $inputs[$absolute] = (Get-FileHash -LiteralPath $absolute).Hash
}
@{inputs=$inputs; output=(Get-FileHash -LiteralPath $output).Hash; flags=$flags; strict=$true} |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$run/checks/$Target-lock.json" -Encoding utf8
