param(
    [ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+$')][string]$Version = '1.3.1'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$name = "xvi-v$Version-win-x64"
$dist = Join-Path $root 'dist'
$stage = Join-Path $dist $name
$zip = Join-Path $dist "$name.zip"

$files = @(
    'xvi.exe',
    'xvi.cmd',
    'Launch-Qwen4.bat',
    'Launch-Qwen4-showcmd.bat',
    'Launch-Qwen4-nocmd.bat',
    'Launch-Glimmer-1.5.bat',
    'Launch-Glimmer-1.5-showcmd.bat',
    'Launch-Glimmer-1.5-nocmd.bat',
    'README.md',
    'dist\RELEASE_NOTES.md',
    'engine\build\ie-serve.exe',
    'engine\build\ie-run.exe',
    'engine\build\ie_kernels_q8.hsaco',
    'engine\build\ie_kernels_q4.hsaco',
    'engine\build\ie_saluki_kernels.hsaco',
    'engine\build\ie_vision_kernels.hsaco',
    'engine\web\index.html',
    'docs\qwen4-rdna4.md',
    'docs\muse-rdna4.md',
    'docs\kernel-controls.md',
    'docs\webui.png',
    'docs\logo.png',
    'docs\favicon.ico',
    'docs\assets\banner.svg',
    'docs\assets\banner.png',
    'docs\assets\benchmarks.svg',
    'docs\assets\benchmarks.png',
    'docs\assets\engine-speed-comparison.svg',
    'docs\assets\engine-speed-comparison.png',
    'docs\assets\context-reuse.svg',
    'docs\assets\context-reuse.png',
    'docs\assets\stats-ui.png',
    'docs\assets\loading-progress.png',
    'docs\rx9070xt-targets-2026-12-25.md',
    'docs\practical-workloads-2026-12-25.md',
    'docs\practical-workloads-2026-12-25.json',
    'docs\glimmer-vram-policy.md',
    'docs\resident-inference.md',
    'docs\resident-256k-results.json',
    'docs\benchmarks-2026-12-25.md',
    'docs\benchmarks-2026-12-25.json',
    'docs\assets\pipeline.svg',
    'docs\assets\pipeline.png',
    'docs\assets\logo-mark.svg',
    'docs\assets\logo-wordmark.svg',
    'docs\assets\badge-gpu.svg',
    'docs\assets\badge-context.svg',
    'docs\assets\badge-modes.svg',
    'docs\assets\badge-runtime.svg',
    'engine\SERVE.md',
    'scripts\bench_qwen4.py',
    'scripts\bench_residency.py',
    'scripts\bench_256k.py',
    'scripts\check_xvi.py'
)
foreach ($f in $files) {
    $src = Join-Path $root $f
    if (!(Test-Path -LiteralPath $src -PathType Leaf)) { throw "Missing release file: $src" }
}
$core = Join-Path $root '.rocm-venv\Lib\site-packages\_rocm_sdk_core\bin'
$runtime = @('amdhip64_7.dll', 'rocm_kpack.dll', 'hipInfo.exe')
foreach ($r in $runtime) {
    if (!(Test-Path -LiteralPath (Join-Path $core $r) -PathType Leaf)) { throw "Missing ROCm runtime file: $core\$r" }
}

if ((Test-Path -LiteralPath $stage) -or (Test-Path -LiteralPath $zip)) { throw 'Release output already exists. Use a clean staging folder.' }
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'runtime') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'models\dflash2') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'engine\build') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'engine\web') | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'docs') | Out-Null

foreach ($f in $files) {
    $src = Join-Path $root $f
    $dst = if ($f -eq 'dist\RELEASE_NOTES.md') { Join-Path $stage 'RELEASE_NOTES.md' } else { Join-Path $stage $f }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
}
foreach ($r in $runtime) {
    Copy-Item -LiteralPath (Join-Path $core $r) -Destination (Join-Path $stage "runtime\$r") -Force
}

@"
xvi v$Version release layout

Default model files under models/

Qwen4 35B A3B (Swift IQ2_XXS)
  models\Swift-Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf
  models\Swift-Qwen4-35B-A3B-IQ2_XXS-00002-of-00002.gguf
  models\mmproj-Qwen4-35B-A3B-F16.gguf
  models\dflash2\qwen4-dflash2-q8_0.gguf

Muse Glimmer 1.5 30B (Magnitude Dev IQ3_XXS + Meta INT4-Q4_K drafter):
  models\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
  models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
  models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf

Run xvi.exe --fetch (or --qwen --fetch / --muse --fetch) to download and SHA-256 verify the selected files with curl.
Qwen4 files come from ukisai (Swift IQ2_XXS and Engram IQ4_NL), AtomicChat (F16 vision mmproj) and
RadixArk/Qwen4-35B-A3B-Dflash2 (drafter, converted to Q8_0 GGUF by xvi.exe and verified).
Muse Glimmer 1.5 files come from magnitudedev (IQ3_XXS weights), meta-models (INT4-Q4_K drafter) and ISTA-DASLab (Q8 mmproj).
Only Radeon RX 9070 / RX 9070 XT (16 GiB, gfx1201) are supported. Both models default to Q4 KV
and 270,336 total tokens (262,144 input plus 8,192 for formatting, output and verification).
If DFlash cannot fit, automatic mode tries direct decoding at the same context length.
If neither fits, startup stops. Use --dry-run to preview the profile or --ctx N to select a smaller window.
Guarded Qwen4 launches above 65,536 tokens use Swift with native QSA. For 65,536 tokens or fewer,
fetch the ISTA-DASLab GSQ-RCO IQ2_S profile with xvi.exe --qwen --ctx 32768 --fetch and launch
with xvi.exe --qwen --ctx 32768 for Q8 KV. Both profiles share the same Engram data via a hard link when possible.
Vision loads when the matching projector is present. The Engram table and checkpoints use host memory.
Windows may evict GPU allocations between checks. --allow-vram-paging disables the guard and
selects Qwen4 RCO with Q8 KV and optional host staging even for long contexts.
Qwen4 launcher defaults cap thinking at up to
16,384 tokens and enable a 1.05 dry-loop penalty (--reasoning-budget 16384 --dry-multiplier 1.05).
The launch .bat files hide the console by default; use the -showcmd variants (or --show-console) to keep a
live console window with the loading/prefill progress bars, and the -nocmd variants (or --no-console) to force
the hidden console. Use --no-draft to disable drafting, --nowebui to skip opening the browser, or --help for all options.
"@ | Set-Content -LiteralPath (Join-Path $stage 'models\README.txt') -Encoding ASCII

Compress-Archive -LiteralPath $stage -DestinationPath $zip -CompressionLevel Optimal
$hash = Get-FileHash -LiteralPath $zip -Algorithm SHA256
"$($hash.Hash.ToLower())  $name.zip" | Set-Content -LiteralPath "$zip.sha256" -Encoding ASCII
$size = [math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 2)
Write-Host "Built $zip ($size MiB)"
Write-Host "SHA-256 $($hash.Hash.ToLower())"
