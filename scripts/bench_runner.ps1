<#
.SYNOPSIS
    Verdantor 单进程多阶段基准外层运行器：按套件或显式阶段列表单次拉起进程、注入运行机身份、强制墙钟超时并按单一高质量门槛回读校验产物。
#>
param(
    [ValidateSet("render", "streaming", "edit", "persist", "full")]
    [string]$Suite = "render",

    [string]$Stages = "",

    [string]$Binary = "",

    [string]$OutDir = "",

    [double]$TimeoutSecs = 0,

    [double]$WarmupSecs = 0,

    [double]$SteadySecs = 0,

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

function Get-StageBudgetSecs([string]$StageName) {
    switch ($StageName) {
        "warmup" { return 45.0 }
        "steady" { return 45.0 }
        "edit" { return 45.0 }
        "straight" { return 60.0 }
        "ground_steady_straight_flight" { return 60.0 }
        "root_jitter" { return 60.0 }
        "root-jitter" { return 60.0 }
        "root_cell_jitter" { return 60.0 }
        "persist" { return 60.0 }
        "turnaround" { return 90.0 }
        "turnaround_384m" { return 90.0 }
        default { return -1.0 }
    }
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
    "--bench-suite",
    "--bench-stages",
    "--bench-edit",
    "--bench-persist",
    "--bench-profile",
    "--bench-route",
    "--bench-out",
    "--bench-output",
    "--bench-warmup-secs",
    "--bench-steady-secs",
    "--bench-expected-res",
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

$useCustomStages = -not [string]::IsNullOrWhiteSpace($Stages)
$suiteLabel = if ($useCustomStages) { "custom" } else { $Suite }

$resolvedStages = @()
if ($useCustomStages) {
    foreach ($rawPart in ($Stages -split ",")) {
        $tok = $rawPart.Trim()
        if ([string]::IsNullOrWhiteSpace($tok)) {
            Write-ErrLine "-Stages contains an empty stage token: '$Stages'"
            exit 2
        }
        $budget = Get-StageBudgetSecs $tok
        if ($budget -lt 0) {
            Write-ErrLine "Unknown stage '$tok' in -Stages (valid: warmup, steady, straight, turnaround, root_jitter, edit, persist)"
            exit 2
        }
        $resolvedStages += $tok
    }
    if ($resolvedStages.Count -eq 0) {
        Write-ErrLine "-Stages cannot be empty"
        exit 2
    }
} else {
    switch ($Suite) {
        "render" { $resolvedStages = @("warmup", "steady") }
        "streaming" { $resolvedStages = @("warmup", "straight", "turnaround", "root_jitter") }
        "edit" { $resolvedStages = @("warmup", "edit") }
        "persist" { $resolvedStages = @("warmup", "persist") }
        "full" { $resolvedStages = @("warmup", "steady", "straight", "turnaround", "root_jitter", "edit", "persist") }
    }
}

if ($TimeoutSecs -le 0) {
    $innerBudget = 0.0
    foreach ($st in $resolvedStages) {
        $innerBudget += (Get-StageBudgetSecs $st)
    }
    if ($innerBudget -lt 60.0) {
        $innerBudget = 60.0
    }
    $TimeoutSecs = $innerBudget + 30.0
}

if ([string]::IsNullOrWhiteSpace($Binary)) {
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
$reportPath = Join-Path $OutDir "bench-$suiteLabel-$stamp.toml"
$csvPath = Join-Path $OutDir "bench-$suiteLabel-$stamp.frames.csv"

$argList = @("--bench-scene")
if ($useCustomStages) {
    $argList += @("--bench-stages", ($resolvedStages -join ","))
} else {
    $argList += @("--bench-suite", $Suite)
}
$argList += @(
    "--bench-out", $reportPath,
    "--bench-artifact-id", $artifactId,
    "--bench-runner-id", "$env:COMPUTERNAME"
)

if ($WarmupSecs -gt 0) {
    $argList += @("--bench-warmup-secs", "$WarmupSecs")
}
if ($SteadySecs -gt 0) {
    $argList += @("--bench-steady-secs", "$SteadySecs")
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
$psi.WorkingDirectory = $callerLocation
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
if ($tomlContent -notmatch '(?m)^schema_version\s*=\s*3\s*$') {
    Write-ErrLine "Artifact schema_version mismatch in $reportPath (expected schema_version = 3)"
    exit $(if ($childExit -ne 0) { $childExit } else { 6 })
}
$escapedSuiteLabel = [regex]::Escape($suiteLabel)
if ($tomlContent -notmatch "(?m)^suite\s*=\s*""$escapedSuiteLabel""\s*$") {
    Write-ErrLine "Artifact suite mismatch in $reportPath (expected suite=""$suiteLabel"")"
    exit $(if ($childExit -ne 0) { $childExit } else { 6 })
}
if ($tomlContent -notmatch '(?m)^quality_standard\s*=\s*"single_strict"\s*$') {
    Write-ErrLine "Artifact quality_standard mismatch in $reportPath (expected quality_standard=""single_strict"")"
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
if ($childExit -eq 0) {
    if ($tomlContent -notmatch '(?m)^is_valid\s*=\s*true\s*$' -or
        $tomlContent -notmatch '(?m)^all_stages_completed\s*=\s*true\s*$') {
        Write-ErrLine "Artifact $reportPath failed single strict validity/completion check despite child_exit=0"
        exit 7
    }
}

$featTag = if ($expectedFeatures.Count -gt 0) { " features=" + ($expectedFeatures -join ",") } else { "" }
Write-Output "[bench_runner] suite=$suiteLabel stages=$($resolvedStages -join ',') exit=$childExit report=$reportPath raw_csv=$csvPath$featTag"
exit $childExit
