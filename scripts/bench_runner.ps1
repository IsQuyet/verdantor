<#
.SYNOPSIS
    Verdantor 固定路线基准外层运行器：注入 Git/产物身份、强制墙钟超时检测并回读校验产物。
#>
param(
    [ValidateSet("quick", "formal")]
    [string]$Profile = "quick",

    [ValidateSet("straight", "turnaround", "root_jitter")]
    [string]$Route = "straight",

    [string]$Binary = "",

    [string]$OutDir = "",

    [double]$TimeoutSecs = 0,

    [string]$Resolution = "",

    [string]$ExpectedRes = "",

    [int]$LodMax = -1,

    [string]$ProfileFeatures = "",

    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-ErrLine([string]$Msg) {
    [Console]::Error.WriteLine("[bench_runner] ERROR: $Msg")
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$callerLocation = (Get-Location).ProviderPath

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = [System.IO.Path]::GetFullPath((Join-Path $repoRoot '.local\benchmarks'))
} else {
    $OutDir = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir))
}

$forbiddenExtra = @(
    "--bench-scene",
    "--bench-edit",
    "--bench-persist",
    "--bench-profile",
    "--bench-route",
    "--bench-out",
    "--bench-output",
    "--bench-expected-res",
    "--bench-git-commit",
    "--bench-git-dirty",
    "--bench-artifact-id",
    "--bench-runner-id",
    "--resolution",
    "--lod-max"
)
foreach ($arg in $ExtraArgs) {
    $trimmed = "$arg".Trim()
    foreach ($forbid in $forbiddenExtra) {
        if ($trimmed -eq $forbid -or $trimmed.StartsWith("$forbid=")) {
            Write-ErrLine "Conflicting flag '$trimmed' is not allowed in -ExtraArgs; use runner parameters instead."
            exit 2
        }
    }
}

if ($TimeoutSecs -le 0) {
    $TimeoutSecs = if ($Profile -eq "formal") { 150.0 } else { 75.0 }
}

$usedDefaultBinary = [string]::IsNullOrWhiteSpace($Binary)
if ($usedDefaultBinary) {
    $targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repoRoot "target" }
    $Binary = Join-Path $targetDir "release/verdantor.exe"
}

if (-not (Test-Path $Binary)) {
    Write-ErrLine "Benchmark binary not found: $Binary (build release first or pass -Binary)"
    exit 2
}

$resolvedBin = (Resolve-Path $Binary).Path
$sha = [System.Security.Cryptography.SHA256]::Create()
$fs = [System.IO.File]::OpenRead($resolvedBin)
try {
    $hashBytes = $sha.ComputeHash($fs)
} finally {
    $fs.Dispose()
    $sha.Dispose()
}
$artifactHash = ([System.BitConverter]::ToString($hashBytes) -replace "-", "").ToLowerInvariant()
$binInfo = Get-Item $resolvedBin
$artifactId = "sha256:${artifactHash}:bytes=$($binInfo.Length)"

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$stamp = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$reportPath = Join-Path $OutDir "bench-$Profile-$stamp.toml"
$csvPath = Join-Path $OutDir "bench-$Profile-$stamp.frames.csv"

$argList = @(
    "--bench-scene",
    "--bench-profile", $Profile,
    "--bench-out", $reportPath,
    "--bench-artifact-id", $artifactId,
    "--bench-runner-id", "$env:COMPUTERNAME"
)
if ($Route -ne "straight") {
    $argList += @("--bench-route", $Route)
}

$gitCommitRaw = (& git -C $repoRoot rev-parse HEAD 2>$null)
$gitCommitCode = $LASTEXITCODE
if ($gitCommitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($gitCommitRaw)) {
    $argList += @("--bench-git-commit", $gitCommitRaw.Trim())
}

$gitStatusRaw = (& git -C $repoRoot status --porcelain 2>$null)
$gitStatusCode = $LASTEXITCODE
if ($gitStatusCode -eq 0) {
    $isDirty = if ([string]::IsNullOrWhiteSpace(($gitStatusRaw -join ""))) { "false" } else { "true" }
    $argList += @("--bench-git-dirty", $isDirty)
}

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
$psi.WorkingDirectory = if ($usedDefaultBinary) { $repoRoot } else { $callerLocation }
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $false
$psi.RedirectStandardError = $false
$escapedArgs = foreach ($a in $argList) {
    if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
}
$psi.Arguments = ($escapedArgs -join " ")

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
try {
    if (-not $proc.Start()) {
        Write-ErrLine "Failed to start benchmark process: $resolvedBin"
        exit 3
    }

    $timeoutMs = [int][Math]::Ceiling($TimeoutSecs * 1000.0)
    $finished = $proc.WaitForExit($timeoutMs)
    if (-not $finished) {
        Write-ErrLine "Benchmark process hung past outer wall-clock timeout (${TimeoutSecs}s); killing PID $($proc.Id)"
        try {
            & taskkill /PID $proc.Id /T /F 2>$null | Out-Null
        } catch {}
        exit 124
    }

    $childExit = $proc.ExitCode
} finally {
    $proc.Dispose()
}

if (-not (Test-Path $reportPath) -or (Get-Item $reportPath).Length -eq 0) {
    Write-ErrLine "Missing or empty benchmark report artifact: $reportPath (child_exit=$childExit)"
    exit $(if ($childExit -ne 0) { $childExit } else { 4 })
}
if (-not (Test-Path $csvPath) -or (Get-Item $csvPath).Length -eq 0) {
    Write-ErrLine "Missing or empty raw samples artifact: $csvPath (child_exit=$childExit)"
    exit $(if ($childExit -ne 0) { $childExit } else { 5 })
}

$tomlContent = Get-Content -Path $reportPath -Raw
if ($tomlContent -notmatch "(?m)^profile\s*=\s*""$Profile""\s*$") {
    Write-ErrLine "Artifact profile mismatch in $reportPath (expected profile=""$Profile"")"
    exit $(if ($childExit -ne 0) { $childExit } else { 6 })
}
$expectedFeatures = @()
if (-not [string]::IsNullOrWhiteSpace($ProfileFeatures)) {
    foreach ($part in ($ProfileFeatures -split ",")) {
        $f = $part.Trim()
        if ($f -and $f -ne "default" -and $f -ne "none") {
            $expectedFeatures += $f
        }
    }
}
if ($expectedFeatures.Count -gt 0 -and $childExit -eq 0) {
    foreach ($feat in $expectedFeatures) {
        $escapedFeat = [regex]::Escape($feat)
        if ($tomlContent -notmatch "(?m)^build_features\s*=\s*\[[^\]]*""$escapedFeat""") {
            Write-ErrLine "Expected profile feature '$feat' missing in $reportPath build_features"
            exit 8
        }
    }
}
if ($Profile -eq "formal" -and $childExit -eq 0) {
    if ($tomlContent -notmatch "(?m)^is_valid\s*=\s*true\s*$" -or
        $tomlContent -notmatch "(?m)^formal_acceptance_eligible\s*=\s*true\s*$") {
        Write-ErrLine "Formal artifact $reportPath failed validity/acceptance check despite child_exit=0"
        exit 7
    }
}

$featTag = if ($expectedFeatures.Count -gt 0) { " features=" + ($expectedFeatures -join ",") } else { "" }
Write-Host "[bench_runner] exit=$childExit report=$reportPath raw_csv=$csvPath$featTag"
exit $childExit
