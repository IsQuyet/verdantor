<#
.SYNOPSIS
    Verdantor 单进程多阶段基准外层运行器：按套件或显式阶段列表单次拉起进程、注入运行机身份、强制墙钟超时并按单一高质量门槛回读校验产物。
#>
param(
    [AllowEmptyString()]
    [string]$Suite = "render",

    [AllowEmptyString()]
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

    [switch]$AllowNonAcceptance,

    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$WARMUP_MIN_SECS = 3.0
$STEADY_MIN_SECS = 10.0
$INV = [System.Globalization.CultureInfo]::InvariantCulture

function Write-ErrLine([string]$Msg) {
    [Console]::Error.WriteLine("[bench_runner] ERROR: $Msg")
}

function Get-CanonicalStageName([string]$StageName) {
    switch -CaseSensitive ($StageName) {
        "warmup" { return "warmup" }
        "steady" { return "steady" }
        "straight" { return "straight" }
        "ground_steady_straight_flight" { return "straight" }
        "turnaround" { return "turnaround" }
        "turnaround_384m" { return "turnaround" }
        "root_jitter" { return "root_jitter" }
        "root-jitter" { return "root_jitter" }
        "root_cell_jitter" { return "root_jitter" }
        "edit" { return "edit" }
        "persist" { return "persist" }
        default { return $null }
    }
}

function Get-StageBudgetSecs([string]$CanonicalStage, [double]$EffectiveWarmup, [double]$EffectiveSteady) {
    switch -CaseSensitive ($CanonicalStage) {
        "warmup" {
            $extra = [Math]::Max(0.0, ($EffectiveWarmup - $WARMUP_MIN_SECS))
            return (45.0 + $extra)
        }
        "steady" {
            $extra = [Math]::Max(0.0, ($EffectiveSteady - $STEADY_MIN_SECS))
            return (45.0 + $extra)
        }
        "edit" { return 45.0 }
        "straight" { return 60.0 }
        "root_jitter" { return 60.0 }
        "persist" { return 60.0 }
        "turnaround" { return 90.0 }
        default { return -1.0 }
    }
}

function Get-TomlStringArray([string]$Content, [string]$KeyName) {
    $escapedKey = [regex]::Escape($KeyName)
    $m = [regex]::Match($Content, "(?ms)^\s*$escapedKey\s*=\s*\[(.*?)\]")
    if (-not $m.Success) {
        return $null
    }
    $inner = $m.Groups[1].Value
    $items = New-Object System.Collections.Generic.List[string]
    foreach ($im in [regex]::Matches($inner, '"([^"]*)"')) {
        $items.Add($im.Groups[1].Value)
    }
    return ,($items.ToArray())
}

function Test-StringArrayEqual([string[]]$Actual, [string[]]$Expected) {
    if ($null -eq $Actual -or $null -eq $Expected) {
        return $false
    }
    if ($Actual.Length -ne $Expected.Length) {
        return $false
    }
    for ($i = 0; $i -lt $Actual.Length; $i++) {
        if (-not [string]::Equals($Actual[$i], $Expected[$i], [System.StringComparison]::Ordinal)) {
            return $false
        }
    }
    return $true
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$callerLocation = (Get-Location).ProviderPath

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = [System.IO.Path]::GetFullPath((Join-Path $repoRoot '.local\benchmarks'))
} else {
    $OutDir = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir))
}

$hasSuiteParam = $PSBoundParameters.ContainsKey("Suite")
$hasStagesParam = $PSBoundParameters.ContainsKey("Stages")
$hasTimeoutParam = $PSBoundParameters.ContainsKey("TimeoutSecs")
$hasWarmupParam = $PSBoundParameters.ContainsKey("WarmupSecs")
$hasSteadyParam = $PSBoundParameters.ContainsKey("SteadySecs")

if ($hasSuiteParam -and $hasStagesParam) {
    Write-ErrLine "-Suite and -Stages are mutually exclusive; specify only one."
    exit 2
}
if ($hasStagesParam -and [string]::IsNullOrWhiteSpace($Stages)) {
    Write-ErrLine "-Stages cannot be empty or whitespace."
    exit 2
}
if ($hasTimeoutParam -and ([double]::IsNaN($TimeoutSecs) -or [double]::IsInfinity($TimeoutSecs) -or $TimeoutSecs -le 0.0)) {
    Write-ErrLine "-TimeoutSecs must be a positive finite number."
    exit 2
}
if ($hasWarmupParam -and ([double]::IsNaN($WarmupSecs) -or [double]::IsInfinity($WarmupSecs) -or $WarmupSecs -lt $WARMUP_MIN_SECS)) {
    Write-ErrLine "-WarmupSecs must be >= $WARMUP_MIN_SECS under single_strict quality standard (got $WarmupSecs)."
    exit 2
}
if ($hasSteadyParam -and ([double]::IsNaN($SteadySecs) -or [double]::IsInfinity($SteadySecs) -or $SteadySecs -lt $STEADY_MIN_SECS)) {
    Write-ErrLine "-SteadySecs must be >= $STEADY_MIN_SECS under single_strict quality standard (got $SteadySecs)."
    exit 2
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
$explicitInnerTimeoutSecs = 0.0
for ($i = 0; $i -lt $ExtraArgs.Count; $i++) {
    $trimmed = "$($ExtraArgs[$i])".Trim()
    foreach ($forbid in $forbiddenExtra) {
        if ($trimmed -eq $forbid -or $trimmed.StartsWith("$forbid=")) {
            Write-ErrLine "Conflicting flag '$trimmed' is not allowed in -ExtraArgs; use runner parameters instead."
            exit 2
        }
    }
    if ($trimmed -eq "--bench-timeout-secs" -or $trimmed.StartsWith("--bench-timeout-secs=")) {
        $rawVal = ""
        if ($trimmed.StartsWith("--bench-timeout-secs=")) {
            $rawVal = $trimmed.Substring("--bench-timeout-secs=".Length)
        } else {
            if ($i + 1 -ge $ExtraArgs.Count) {
                Write-ErrLine "--bench-timeout-secs in -ExtraArgs requires a numeric value."
                exit 2
            }
            $i++
            $rawVal = "$($ExtraArgs[$i])".Trim()
        }
        $parsedVal = 0.0
        if (-not [double]::TryParse($rawVal, [System.Globalization.NumberStyles]::Float, $INV, [ref]$parsedVal) -or
            [double]::IsNaN($parsedVal) -or [double]::IsInfinity($parsedVal) -or $parsedVal -le 0.0) {
            Write-ErrLine "Invalid --bench-timeout-secs value '$rawVal' in -ExtraArgs."
            exit 2
        }
        if ($parsedVal -gt $explicitInnerTimeoutSecs) {
            $explicitInnerTimeoutSecs = $parsedVal
        }
    }
}

$useCustomStages = $hasStagesParam
$suiteLabel = ""
$canonicalStages = @()

if ($useCustomStages) {
    $suiteLabel = "custom"
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::Ordinal)
    $stageList = New-Object System.Collections.Generic.List[string]
    foreach ($rawPart in ($Stages -split ",")) {
        $tok = $rawPart.Trim()
        if ([string]::IsNullOrWhiteSpace($tok)) {
            Write-ErrLine "-Stages contains an empty stage token: '$Stages'"
            exit 2
        }
        $canon = Get-CanonicalStageName $tok
        if ($null -eq $canon) {
            Write-ErrLine "Unknown stage '$tok' in -Stages (case-sensitive; valid: warmup, steady, straight, turnaround, root_jitter, edit, persist)"
            exit 2
        }
        if ($canon -eq "warmup" -and $stageList.Count -gt 0) {
            Write-ErrLine "Stage 'warmup' may only appear first in -Stages: '$Stages'"
            exit 2
        }
        if (-not $seen.Add($canon)) {
            Write-ErrLine "Duplicate stage '$canon' in -Stages: '$Stages'"
            exit 2
        }
        $stageList.Add($canon)
    }
    $hasMeasured = $false
    foreach ($st in $stageList) {
        if ($st -ne "warmup") {
            $hasMeasured = $true
            break
        }
    }
    if (-not $hasMeasured) {
        Write-ErrLine "-Stages must include at least one measured stage (warmup-only runs are rejected): '$Stages'"
        exit 2
    }
    $canonicalStages = $stageList.ToArray()
} else {
    switch -CaseSensitive ($Suite) {
        "render"    { $suiteLabel = "render";    $canonicalStages = @("warmup", "steady") }
        "streaming" { $suiteLabel = "streaming"; $canonicalStages = @("warmup", "straight", "turnaround", "root_jitter") }
        "edit"      { $suiteLabel = "edit";      $canonicalStages = @("warmup", "edit") }
        "persist"   { $suiteLabel = "persist";   $canonicalStages = @("warmup", "persist") }
        "full"      { $suiteLabel = "full";      $canonicalStages = @("warmup", "steady", "straight", "turnaround", "root_jitter", "edit", "persist") }
        default {
            Write-ErrLine "Unknown -Suite '$Suite' (case-sensitive; valid: render, streaming, edit, persist, full)"
            exit 2
        }
    }
}

$effectiveWarmupSecs = if ($hasWarmupParam) { $WarmupSecs } else { $WARMUP_MIN_SECS }
$effectiveSteadySecs = if ($hasSteadyParam) { $SteadySecs } else { $STEADY_MIN_SECS }

if (-not $hasTimeoutParam) {
    $innerBudget = 0.0
    foreach ($st in $canonicalStages) {
        $innerBudget += (Get-StageBudgetSecs $st $effectiveWarmupSecs $effectiveSteadySecs)
    }
    if ($innerBudget -lt 60.0) {
        $innerBudget = 60.0
    }
    if ($explicitInnerTimeoutSecs -gt $innerBudget) {
        $innerBudget = $explicitInnerTimeoutSecs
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
    $argList += @("--bench-stages", ($canonicalStages -join ","))
} else {
    $argList += @("--bench-suite", $suiteLabel)
}
$argList += @(
    "--bench-out", $reportPath,
    "--bench-artifact-id", $artifactId,
    "--bench-runner-id", "$env:COMPUTERNAME"
)

if ($hasWarmupParam) {
    $argList += @("--bench-warmup-secs", $WarmupSecs.ToString($INV))
}
if ($hasSteadyParam) {
    $argList += @("--bench-steady-secs", $SteadySecs.ToString($INV))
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
    if ($a.Length -eq 0 -or $a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
}
$psi.Arguments = ($escapedArgs -join " ")

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
try {
    if (-not $proc.Start()) {
        Write-ErrLine "Failed to start benchmark process: $resolvedBin"
        exit 3
    }

    $timeoutMs = [int][Math]::Min([double][int]::MaxValue, [Math]::Ceiling($TimeoutSecs * 1000.0))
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

$tomlRequested = Get-TomlStringArray $tomlContent "stages_requested"
if (-not (Test-StringArrayEqual $tomlRequested $canonicalStages)) {
    $gotReq = if ($null -eq $tomlRequested) { "<missing>" } else { ($tomlRequested -join ",") }
    Write-ErrLine "Artifact stages_requested mismatch in $reportPath (expected '$($canonicalStages -join ',')', got '$gotReq')"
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

$acceptanceEligible = ($tomlContent -match '(?m)^acceptance_eligible\s*=\s*true\s*$')
if ($childExit -eq 0) {
    if ($tomlContent -notmatch '(?m)^is_valid\s*=\s*true\s*$' -or
        $tomlContent -notmatch '(?m)^all_stages_completed\s*=\s*true\s*$') {
        Write-ErrLine "Artifact $reportPath failed single strict validity/completion check despite child_exit=0"
        exit 7
    }
    $tomlCompleted = Get-TomlStringArray $tomlContent "stages_completed"
    if (-not (Test-StringArrayEqual $tomlCompleted $canonicalStages)) {
        $gotComp = if ($null -eq $tomlCompleted) { "<missing>" } else { ($tomlCompleted -join ",") }
        Write-ErrLine "Artifact stages_completed mismatch in $reportPath (expected '$($canonicalStages -join ',')', got '$gotComp')"
        exit 7
    }
    foreach ($st in $canonicalStages) {
        $escapedSt = [regex]::Escape($st)
        if ($tomlContent -notmatch "(?m)^\[stages\.$escapedSt\]\s*$") {
            Write-ErrLine "Artifact $reportPath missing required [stages.$st] table"
            exit 7
        }
    }
    if (-not $acceptanceEligible) {
        if (-not $AllowNonAcceptance) {
            Write-ErrLine "Artifact $reportPath has acceptance_eligible=false (e.g., --bench-max-throughput); refusing standard acceptance exit 0 (pass -AllowNonAcceptance for diagnostic runs)"
            exit 9
        }
    }
}

$featTag = if ($expectedFeatures.Count -gt 0) { " features=" + ($expectedFeatures -join ",") } else { "" }
$acceptTag = if ($acceptanceEligible) { " acceptance=true" } else { " acceptance=false(diagnostic-allowed)" }
Write-Output "[bench_runner] suite=$suiteLabel stages=$($canonicalStages -join ',') timeout_s=$($TimeoutSecs.ToString($INV)) exit=$childExit$acceptTag report=$reportPath raw_csv=$csvPath$featTag"
exit $childExit
