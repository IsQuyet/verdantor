<#
.SYNOPSIS
    Verdantor 固定路线基准外层运行器：注入 Git/产物身份、强制墙钟超时检测并校验产物落盘。
#>
param(
    [ValidateSet("quick", "formal")]
    [string]$Profile = "quick",

    [string]$Binary = "",

    [string]$OutDir = "saves/benchmarks",

    [double]$TimeoutSecs = 0,

    [string]$Resolution = "",

    [string]$ExpectedRes = "",

    [int]$LodMax = -1,

    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($TimeoutSecs -le 0) {
    $TimeoutSecs = if ($Profile -eq "formal") { 150.0 } else { 75.0 }
}

if ([string]::IsNullOrWhiteSpace($Binary)) {
    $targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "target" }
    $Binary = Join-Path $targetDir "release/verdantor.exe"
}

if (-not (Test-Path $Binary)) {
    Write-Error "Benchmark binary not found: $Binary (build release first or pass -Binary)"
    exit 2
}

$resolvedBin = (Resolve-Path $Binary).Path
$artifactHash = (Get-FileHash -Path $resolvedBin -Algorithm SHA256).Hash.ToLowerInvariant()
$binInfo = Get-Item $resolvedBin
$artifactId = "sha256:${artifactHash}:bytes=$($binInfo.Length)"

$gitCommit = (& git rev-parse HEAD 2>$null)
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($gitCommit)) {
    $gitCommit = "unknown"
} else {
    $gitCommit = $gitCommit.Trim()
}

$gitStatus = (& git status --porcelain 2>$null)
$gitDirty = if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($gitStatus -join ""))) {
    "true"
} else {
    "false"
}

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$stamp = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$reportPath = Join-Path $OutDir "bench-$Profile-$stamp.toml"
$csvPath = Join-Path $OutDir "bench-$Profile-$stamp.frames.csv"

$argList = @(
    "--bench-scene",
    "--bench-profile", $Profile,
    "--bench-out", $reportPath,
    "--bench-git-commit", $gitCommit,
    "--bench-git-dirty", $gitDirty,
    "--bench-artifact-id", $artifactId,
    "--bench-runner-id", "$env:COMPUTERNAME"
)

if (-not [string]::IsNullOrWhiteSpace($Resolution)) {
    $argList += @("--resolution", $Resolution)
}
if (-not [string]::IsNullOrWhiteSpace($ExpectedRes)) {
    $argList += @("--bench-expected-res", $ExpectedRes)
}
if ($LodMax -ge 0) {
    $argList += @("--lod-max", "$LodMax")
}
if ($ExtraArgs.Count -gt 0) {
    $argList += $ExtraArgs
}

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $resolvedBin
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $false
$psi.RedirectStandardError = $false
foreach ($a in $argList) {
    $escaped = if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
    if ($psi.Arguments) {
        $psi.Arguments += " $escaped"
    } else {
        $psi.Arguments = $escaped
    }
}

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
if (-not $proc.Start()) {
    Write-Error "Failed to start benchmark process: $resolvedBin"
    exit 3
}

$timeoutMs = [int][Math]::Ceiling($TimeoutSecs * 1000.0)
$finished = $proc.WaitForExit($timeoutMs)
if (-not $finished) {
    Write-Error "Benchmark process hung past outer wall-clock timeout (${TimeoutSecs}s); killing PID $($proc.Id)"
    try {
        & taskkill /PID $proc.Id /T /F 2>$null | Out-Null
    } catch {}
    exit 124
}

$childExit = $proc.ExitCode

if (-not (Test-Path $reportPath) -or (Get-Item $reportPath).Length -eq 0) {
    Write-Error "Missing or empty benchmark report artifact: $reportPath (child_exit=$childExit)"
    exit $(if ($childExit -ne 0) { $childExit } else { 4 })
}
if (-not (Test-Path $csvPath) -or (Get-Item $csvPath).Length -eq 0) {
    Write-Error "Missing or empty raw samples artifact: $csvPath (child_exit=$childExit)"
    exit $(if ($childExit -ne 0) { $childExit } else { 5 })
}

Write-Host "[bench_runner] exit=$childExit report=$reportPath raw_csv=$csvPath"
exit $childExit
