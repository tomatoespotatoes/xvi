# rafer-rdna4 for Windows. All HTTP traffic stays on loopback.
[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [ValidateSet('chat','muse','qwen','status','stop','bench','fetch','help')]
    [string]$Action = 'chat',
    [ValidateRange(1,65535)][int]$Port = 8090,
    [ValidateRange(32,1048576)][int]$Ctx,
    [ValidateRange(1,4096)][int]$Chunk,
    [ValidateSet('auto','on','off')][string]$DFlash = 'auto',
    [ValidateSet('auto','8700')][string]$Weights = 'auto',
    [ValidateRange(1,8192)][int]$Tokens = 256,
    [ValidateScript({ $_ -ge 0 })][double]$Temperature = 0,
    [string]$Results,
    [switch]$Long,
    [switch]$Open,
    [switch]$Restart,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$engine = Join-Path $root 'engine'
$exe = Join-Path $engine 'build\ie-serve.exe'
$logs = Join-Path $root 'logs'
$base = "http://127.0.0.1:$Port"
$python = Join-Path $root '.rocm-venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = 'python.exe' }

function Get-RaferInstance {
    # Match this checkout's binary, port and supported GGUF. Never stop a
    # different user's server just because it is listening on the same port.
    $candidates = Get-CimInstance Win32_Process -Filter "Name='ie-serve.exe'"
    foreach ($server in $candidates) {
        if ($server.ExecutablePath -ne $exe -or $server.CommandLine -notmatch ('(?:^|\s)"?--port"?\s+"?' + $Port + '"?(?:\s|$)')) { continue }
        if ($server.CommandLine -match 'Muse-Glimmer-1\.5-30B-Uncensored-.*\.gguf') { $profile = 'muse' }
        elseif ($server.CommandLine -match 'Qwen4-35B-A3B.*\.gguf') { $profile = 'qwen' }
        else { continue }
        $process = Get-Process -Id $server.ProcessId -ErrorAction SilentlyContinue
        if ($process -and $process.Path -eq $exe) {
            return [pscustomobject]@{ Process=$process; Profile=$profile; Command=$server.CommandLine }
        }
    }
}

function Stop-RaferInstance($Instance) {
    if ($Instance -and !$Instance.Process.HasExited) {
        Stop-Process -InputObject $Instance.Process
        if (!$Instance.Process.WaitForExit(15000)) { throw "Timed out waiting for the server to release the GPU." }
        Write-Host "Unloaded $($Instance.Profile) on port $Port."
    }
}

function Get-RaferModel {
    try {
        $list = Invoke-RestMethod -Uri "$base/v1/models" -TimeoutSec 3 -UseBasicParsing
        return $list.data[0]
    } catch { return $null }
}

function Show-RaferStatus($Model, $Server) {
    if (!$Model) { Write-Host "rafer-rdna4  $($Server.Profile) is loading on port $Port."; return }
    $draft = if ($Model.draft_tokens) { "DFlash2 ($($Model.draft_tokens))" } else { 'direct decode' }
    $weight = if ($Server.Command -match 'RCO-(\d+)M-') { " RCO-$($Matches[1])M" } else { '' }
    Write-Host "rafer-rdna4  $($Model.id)$weight  |  $($Model.context_length) context  |  $draft"
    $mem = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue |
        Where-Object Name -Like "pid_$($Server.Process.Id)_*" | Sort-Object DedicatedUsage -Descending | Select-Object -First 1
    if ($mem -and $mem.DedicatedUsage) {
        Write-Host ("Server GPU memory  {0:N0} MiB dedicated, {1:N0} MiB shared" -f ($mem.DedicatedUsage/1MB), ($mem.SharedUsage/1MB))
        $adapterName = $mem.Name -replace '^pid_\d+_', ''
        $card = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction SilentlyContinue |
            Where-Object Name -EQ $adapterName | Select-Object -First 1
        if ($card) {
            # DXGI's dedicated capacity excludes hardware reservations. Subtract
            # the adapter-wide usage so the desktop and other apps count too.
            $caps = & $python (Join-Path $engine 'tools\vram_budget.py') --capacities 2>$null
            foreach ($line in $caps) {
                if ($line -match ('^' + [regex]::Escape($adapterName) + ' (\d+)$') -and [long]$Matches[1] -gt 0) {
                    $capacity = [long]$Matches[1]
                    $free = [math]::Max([long]0, $capacity - [long]$card.DedicatedUsage)
                    Write-Host ("Adapter VRAM  {0:N0} MiB free of {1:N0} MiB usable" -f ($free/1MB), ($capacity/1MB))
                }
            }
        }
    }
    Write-Host "Chat  $base/    API  $base/v1    PID $($Server.Process.Id)"
}

function New-MusePlan {
    $modelName = 'muse-glimmer-1.5-30b-uncensored'
    $weightsBySize = @{
        '8700' = 'Muse-Glimmer-1.5-30B-Uncensored-RCO-8700M-IQ2_XXS_RM.gguf'
    }
    $dir = Join-Path $root 'models'
    $drafter = Join-Path $dir 'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf'
    $hasDraft = Test-Path -LiteralPath $drafter -PathType Leaf
    $context = if ($Ctx) { $Ctx } else { 270336 }
    $size = '8700'
    $weightsPath = Join-Path $dir $weightsBySize[$size]
    $useDraft = $DFlash -eq 'on' -or ($DFlash -eq 'auto' -and $hasDraft -and (!$Chunk -or $Chunk -ge 16))
    $batch = if ($Chunk) { $Chunk } else { 1024 }
    $batch = [Math]::Min($context, $batch)
    if ($useDraft -and $batch -lt 16) { throw 'DFlash needs a chunk of at least 16 tokens.' }
    $module = Join-Path $engine 'build\ie_kernels_q8.hsaco'
    $mmproj = Join-Path $dir 'mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf'
    if (!(Test-Path -LiteralPath $mmproj -PathType Leaf)) { $mmproj = $null }
    foreach ($file in @($weightsPath, $module, $exe)) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file. Run rafer-rdna4 fetch for weights or build the Windows engine." }
    }
    if ($useDraft -and !(Test-Path -LiteralPath $drafter)) { throw "Missing $drafter. Run rafer-rdna4 fetch -DFlash on." }
    . (Join-Path $PSScriptRoot 'env-rocm.ps1') 6>$null
    Remove-Item Env:IE_KV_Q4, Env:IE_KV_ROT -ErrorAction SilentlyContinue
    $env:IE_KV_Q8 = '1'
    $env:IE_WEBUI = Join-Path $engine 'web\index.html'
    $saluki = Join-Path $engine 'build\ie_saluki_kernels.hsaco'
    if (Test-Path -LiteralPath $saluki) { $env:IE_SALUKI_KERNELS = $saluki }
    $defaults = @{ IE_SLAB_MB=32; IE_CACHE_CKPT=8; IE_CACHE_EVERY=16384; IE_CACHE_TAIL=96
                   IE_PREFILL_PROGRESS=8192; IE_TOK_SEG_CACHE=1; IE_STREAM_PACE=0
                   IE_KV_GROW=1; IE_KV_CHUNK_MB=2; IE_KV_PREMAP=1024; IE_KV_SHRINK=1;
                   IE_IMAGE_MAX_TOKENS=4096 }
    $arguments = @($weightsPath,'--backend','gpu','--hsaco',$module,'--port',"$Port",'--ctx',"$context",
                   '--chunk',"$batch",'--name',$modelName,'--temp','1.0','--top-k','64','--top-p','0.95',
                   '--effort','low','--no-think')
    if ($mmproj) { $arguments += @('--mmproj',$mmproj) }
    if ($useDraft) {
        $defaults += @{ IE_DFLASH_N=7; IE_DRAFT_VOCAB=32768; IE_DFLASH_HEAD='raw'
                        IE_DFLASH_TREE=0; IE_DFLASH_AUTO=0; IE_DFLASH_PMIN='0.3'; IE_DF_KV_F16=1 }
        $arguments += @('--draft','7','--dflash',$drafter)
    } else { $arguments += @('--draft','0') }
    foreach ($item in $defaults.GetEnumerator()) {
        if (![Environment]::GetEnvironmentVariable($item.Key)) {
            [Environment]::SetEnvironmentVariable($item.Key, [string]$item.Value, 'Process')
        }
    }
    return [pscustomobject]@{ Arguments=$arguments; Model=$modelName; Context=$context; Chunk=$batch; DFlash=$useDraft; Vision=[bool]$mmproj }
}

if ($Action -eq 'help') {
    Write-Host @'
rafer-rdna4    Local chat for AMD RDNA4

  rafer-rdna4                  Open chat, loading Muse when idle
  rafer-rdna4 muse [-Open]     Load Muse Glimmer, replacing Qwen if active
  rafer-rdna4 qwen [-Open]     Load Qwen4, replacing Muse if active
  rafer-rdna4 status           Show active model, context, port and PID
  rafer-rdna4 stop             Release this server's VRAM
  rafer-rdna4 bench [-Long]    Benchmark the loaded model. -Long checks 256K recall
  rafer-rdna4 fetch            Verify or download Muse Glimmer 1.5 and its DFlash2 draft
  rafer-rdna4 help             Print this guide

Options   -Port 8090   -Ctx 270336   -Chunk N   -DFlash auto|on|off   -Restart   -DryRun
Benchmark -Tokens 256   -Temperature 0   -Results logs\benchmark.jsonl
'@
    return
}
if ($Action -eq 'fetch') {
    $files = @((Join-Path $PSScriptRoot 'fetch_muse.py'), '--weights', '8700')
    if ($DFlash -ne 'off') { $files += '--draft' }
    # Prefer the system interpreter if it has the optional accelerated downloader.
    $sys = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($sys -and $sys.Source -notlike '*\WindowsApps\*' -and $sys.Source -ne $python) {
        & $sys.Source -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('huggingface_hub') is None)"
        if ($LASTEXITCODE -eq 0) { $python = $sys.Source }
    }
    if ($DryRun) { Write-Output "$python $($files -join ' ')"; return }
    & $python @files
    exit $LASTEXITCODE
}
$current = Get-RaferInstance
if ($Action -eq 'stop') {
    if (!$current) { Write-Host "No rafer-rdna4 server on port $Port." }
    elseif (!$DryRun) { Stop-RaferInstance $current }
    return
}
if ($Action -eq 'status') {
    if ($current) { Show-RaferStatus (Get-RaferModel) $current }
    else { Write-Host "rafer-rdna4 is stopped on port $Port." }
    return
}
if ($Action -eq 'bench') {
    if (!$current -or !($info = Get-RaferModel)) { throw 'Start Muse or Qwen before benchmarking.' }
    $temp = $Temperature.ToString([Globalization.CultureInfo]::InvariantCulture)
    $benchArgs = @((Join-Path $PSScriptRoot 'bench_qwen4.py'), '--base', $base, '--tokens', "$Tokens",
                   '--temperature', $temp, '--table')
    if ($Results) { $benchArgs += @('--out',$Results) }
    if ($Long) {
        if ($info.context_length -lt 262512 + $Tokens) { throw 'Use the default 270336-token profile for the long benchmark.' }
        $records = if ($current.Profile -eq 'qwen') { 12485 } else { 18710 }
        $benchArgs += @('--records', "$records", '--multi', '--followup', '--progress', '--min-context', '262144')
    }
    if ($DryRun) { Write-Output "$python $($benchArgs -join ' ')"; return }
    & $python @benchArgs
    exit $LASTEXITCODE
}
if ($Action -eq 'chat') {
    $Open = $true
    $Action = if ($current) { $current.Profile } else { 'muse' }
}
$custom = $Ctx -or $Chunk -or $Weights -ne 'auto' -or $DFlash -ne 'auto'
if (!$DryRun -and $current -and $current.Profile -eq $Action -and !$Restart -and !$custom) {
    Show-RaferStatus (Get-RaferModel) $current
    if ($Open) { Start-Process -FilePath "$base/" }
    return
}
# Resolve the next profile before unloading a working one.
if ($Action -eq 'muse') {
    $plan = New-MusePlan
} else {
    if ($Weights -ne 'auto') { throw 'The -Weights option selects Muse weights only.' }
    $opts = @{ Port=$Port; DFlash=$DFlash; Plan=$true }
    if ($current) { $opts.ReplacingProcess = $current.Process.Id }
    if ($Ctx) { $opts.Ctx = $Ctx }
    if ($Chunk) { $opts.Chunk = $Chunk }
    $plan = & (Join-Path $engine 'serve-qwen4-35b.ps1') @opts 6>$null
}
if ($DryRun) {
    Write-Output "$exe $($plan.Arguments -join ' ')"
    return
}
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Where-Object { $_.LocalAddress -in '0.0.0.0','::','127.0.0.1' } | Select-Object -First 1
if ($listener -and (!$current -or $listener.OwningProcess -ne $current.Process.Id)) {
    throw "Port $Port belongs to a different service. Choose another with -Port."
}
if ($current) { Stop-RaferInstance $current }
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$stderr = Join-Path $logs "rafer-$Port.log"
$stdout = Join-Path $logs "rafer-$Port.out"
$launchArgs = @((Join-Path $PSScriptRoot 'start_rafer.py'), $stderr, $stdout, $exe) + $plan.Arguments
Write-Host "Loading $($plan.Model)  |  Q8 KV  |  chunk $($plan.Chunk)  |  DFlash2 $($plan.DFlash)"
$serverId = & $python @launchArgs
if ($LASTEXITCODE -ne 0 -or !$serverId) { throw "Could not start the server. Check $stderr." }
$child = Get-Process -Id ([int]$serverId) -ErrorAction SilentlyContinue
$deadline = (Get-Date).AddMinutes(4)
while ($child -and !$child.HasExited -and (Get-Date) -lt $deadline) {
    if (Select-String -LiteralPath $stderr -Pattern "$base/v1" -SimpleMatch -Quiet -ErrorAction SilentlyContinue) {
        $active = Get-RaferModel
        if ($active -and $active.id -eq $plan.Model) {
            Show-RaferStatus $active ([pscustomobject]@{ Process=$child; Command=($plan.Arguments -join ' ') })
            if ($Open) { Start-Process -FilePath "$base/" }
            return
        }
    }
    Start-Sleep -Milliseconds 300
}
if (!$child -or $child.HasExited) { Get-Content -LiteralPath $stderr -Tail 7 | Write-Host }
throw "Could not confirm startup. Check $stderr."
