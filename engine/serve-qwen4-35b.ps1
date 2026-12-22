# Local OpenAI-compatible Qwen4 server for an RX 9070 XT.
# powershell -ExecutionPolicy Bypass -File engine\serve-qwen4-35b.ps1 [-Port 8090] [-DFlash off] [-DryRun]
param(
  [ValidateRange(1,65535)][int]$Port = 8090,
  [ValidateRange(16,1048576)][int]$Ctx,
  [ValidateSet('q8','f16')][string]$Kv = 'q8',
  [ValidateRange(1,4096)][int]$Chunk,
  [ValidateSet('auto','on','off')][string]$DFlash = 'auto',
  [string]$Drafter,
  [string]$Mmproj,
  [ValidateSet('none','minimal','low','medium','high','xhigh','max')][string]$Effort = 'medium',
  [double]$DryMultiplier = 0,
  [string]$Name = 'qwen4-35b-a3b',
  [string]$Model,
  [switch]$Stop,
  [switch]$Plan,
  [int]$ReplacingProcess,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$root = Split-Path -Parent $here
$exe = Join-Path $here 'build\ie-serve.exe'
if (-not $DryRun -and -not $Plan) {
  $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -LocalAddress '127.0.0.1' -ErrorAction SilentlyContinue |
    Select-Object -First 1
  if ($listener) {
    $server = Get-Process -Id $listener.OwningProcess
    $details = Get-CimInstance Win32_Process -Filter "ProcessId=$($server.Id)"
    if ($server.Path -ne $exe -or $details.CommandLine -notmatch '(?i)Qwen4-35B-A3B.*\.gguf') {
      throw "Port $Port is occupied by another process. Use -Port to choose a different port."
    }
    if ($Stop) {
      Stop-Process -InputObject $server
      Write-Host "Stopped the Qwen4 server on port $Port."
    } else {
      Write-Host "Qwen4 is already running at http://127.0.0.1:$Port/v1 (PID $($server.Id))."
    }
    return
  }
  if ($Stop) { Write-Host "No Qwen4 server is listening on port $Port."; return }
}
$iq2 = Join-Path $root 'models\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf'
if (-not $Model) { $Model = $iq2 }
if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) { throw "Missing $Model. Supply the Qwen4-35B-A3B GGUF first shard with -Model." }
$modelPath = (Resolve-Path -LiteralPath $Model).Path
if ($modelPath -match '-00001-of-00002\.gguf$') {
  $second = $modelPath -replace '-00001-of-00002\.gguf$', '-00002-of-00002.gguf'
  if (-not (Test-Path -LiteralPath $second -PathType Leaf)) { throw "Missing matching Engram shard $second" }
}
$fast = $Kv -eq 'q8' -and $modelPath -like '*IQ2_S-00001-of-00002.gguf'
if (-not $Ctx) { $Ctx = if ($fast) { 270336 } else { 8192 } }
if (-not $Chunk) {
  $Chunk = 128
  if ($fast) {
    # The desktop grew by almost 0.5 GiB between load and long-context
    # decode in testing. Leave space for that and the growing QSA index.
    $Chunk = 1024
    $memory = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction SilentlyContinue |
      Measure-Object -Property DedicatedUsage -Maximum
    if ($null -ne $memory.Maximum) {
      $used = [long]$memory.Maximum
      if ($Plan -and $ReplacingProcess) {
        # The unified runner resolves this plan before unloading the other model.
        $resident = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue |
          Where-Object Name -Like "pid_${ReplacingProcess}_*" | Measure-Object -Property DedicatedUsage -Maximum
        if ($null -ne $resident.Maximum) { $used = [math]::Max([long]0, $used - [long]$resident.Maximum) }
      }
      if ($used -le 768MB) { $Chunk = 4096 }
      elseif ($used -le 1024MB) { $Chunk = 3072 }
      elseif ($used -le 1280MB) { $Chunk = 2048 }
      elseif ($used -le 1664MB) { $Chunk = 1536 }
      elseif ($used -gt 2GB) { $Chunk = 512 }
    }
  }
}
$Chunk = [math]::Min($Ctx, $Chunk)
if (-not $Drafter) { $Drafter = Join-Path $root 'models\dflash2\qwen4-dflash2-q8_0.gguf' }
$hasDraft = Test-Path -LiteralPath $Drafter -PathType Leaf
$useDraft = $DFlash -eq 'on' -or ($DFlash -eq 'auto' -and $fast -and $hasDraft -and $Chunk -ge 16)
if ($useDraft -and -not $hasDraft) { throw "Missing $Drafter. Run scripts\qwen4_dflash_convert.py or use -DFlash off." }
if ($useDraft -and $Chunk -lt 16) { throw 'Use -Chunk 16 or larger for DFlash.' }
if (-not $Mmproj) {
  $candidate = Join-Path $root 'models\mmproj-Qwen4-35B-A3B-F16.gguf'
  if (Test-Path -LiteralPath $candidate -PathType Leaf) { $Mmproj = $candidate }
}
$mmprojPath = $null
if ($Mmproj) {
  if (!(Test-Path -LiteralPath $Mmproj -PathType Leaf)) { throw "Missing $Mmproj. Omit -Mmproj to run without vision." }
  $mmprojPath = (Resolve-Path -LiteralPath $Mmproj).Path
}
if ($mmprojPath -and [string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable('IE_IMAGE_MAX_TOKENS'))) {
  [Environment]::SetEnvironmentVariable('IE_IMAGE_MAX_TOKENS', '4096', 'Process')
}

function Set-QwenDefault([string]$Variable, [string]$Value) {
  if ([string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable($Variable))) {
    [Environment]::SetEnvironmentVariable($Variable, $Value, 'Process')
  }
}

. (Join-Path $root 'scripts\env-rocm.ps1') | Out-Null
Remove-Item Env:IE_KV_Q8, Env:IE_KV_Q4, Env:IE_KV_ROT -ErrorAction SilentlyContinue
if ($Kv -eq 'q8') { $env:IE_KV_Q8 = '1' }
Set-QwenDefault IE_KV_GROW 1
Set-QwenDefault IE_KV_CHUNK_MB 2
Set-QwenDefault IE_KV_PREMAP 1024
if ($fast) {
  Set-QwenDefault IE_SLAB_MB 32
  Set-QwenDefault IE_DSA 1
  Set-QwenDefault IE_DSA_SCORE_WG 128
  Set-QwenDefault IE_DSA_WG 192
  Set-QwenDefault IE_QWEN4_EMBED_BF16 1
  if ($Ctx -gt 65536) {
    Set-QwenDefault IE_QWEN4_KV_HOST 10
    Set-QwenDefault IE_QWEN4_KV_SPARSE_FROM 2048
  }
  Set-QwenDefault IE_CACHE_CKPT 10
  Set-QwenDefault IE_CACHE_EVERY 8192
  Set-QwenDefault IE_CACHE_TAIL 128
  Set-QwenDefault IE_PREFILL_PROGRESS 16384
  Set-QwenDefault IE_TOK_SEG_CACHE 1
  Set-QwenDefault IE_STREAM_PACE 0
} else {
  Set-QwenDefault IE_SLAB_MB 256
}
if ($useDraft) {
  Set-QwenDefault IE_DRAFT_VOCAB 65536
  Set-QwenDefault IE_DFLASH_HEAD q8
  Set-QwenDefault IE_TREE_B 7
  if ($fast) {
    # DFlash2 predicts seven tokens. These are measured RX 9070 XT verify
    # costs (ms for 1..16 distinct tokens) and the cost of a draft step.
    Set-QwenDefault IE_DFLASH_N 7
    Set-QwenDefault IE_TREE_VC '7.05,10.8,13.25,15.85,18.0,19.8,21.5,23.6,26.9,29.0,32.8,34.7,36.5,38.3,40.4,41.7'
    Set-QwenDefault IE_TREE_TD '1.95'
    Set-QwenDefault IE_TREE_KV_MS '0.000015'
  }
}

$hsaco = Join-Path $here $(if ($Kv -eq 'q8') { 'build\ie_kernels_q8.hsaco' } else { 'build\ie_kernels.hsaco' })
foreach ($file in @($exe, $hsaco)) {
  if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file. Build the Windows engine first." }
}
$env:IE_WEBUI = Join-Path $here 'web\index.html'
$serveArgs = @(
  $modelPath, '--backend', 'gpu', '--hsaco', $hsaco,
  '--port', "$Port", '--ctx', "$Ctx", '--chunk', "$Chunk", '--name', $Name,
  '--think-temp', '0.6', '--temp', '0.7', '--top-k', '20', '--top-p', '0.95', '--effort', $Effort
)
if ($useDraft) {
  $serveArgs += @('--draft', '7', '--dflash', (Resolve-Path -LiteralPath $Drafter).Path)
} else {
  $serveArgs += @('--draft', '0')
}
if ($mmprojPath) {
  $serveArgs += @('--mmproj', $mmprojPath)
}
if ($DryMultiplier -gt 0) {
  $dryStr = $DryMultiplier.ToString([Globalization.CultureInfo]::InvariantCulture)
  $serveArgs += @('--dry-multiplier', $dryStr, '--dry-base', '1.75', '--dry-allowed-length', '24')
}
$serveArgs += @(foreach ($x in $args) { if ($x -is [array]) { $x -join ',' } else { "$x" } })
if ($Plan) {
  return [pscustomobject]@{ Arguments = $serveArgs; Model = $Name; Context = $Ctx; Chunk = $Chunk; DFlash = $useDraft }
}
if ($DryRun) {
  Write-Output ("KV=$Kv hostLayers=$env:IE_QWEN4_KV_HOST QSA=$env:IE_DSA DFlash=$useDraft Vision=$([bool]$mmprojPath) | $exe " + ($serveArgs -join ' '))
  return
}
Write-Host "Starting $Name with $Ctx context tokens, chunk $Chunk, $Kv KV, DFlash $useDraft, vision $([bool]$mmprojPath)."
& $exe @serveArgs
exit $LASTEXITCODE
