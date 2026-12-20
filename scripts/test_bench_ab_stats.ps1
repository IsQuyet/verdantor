<#
.SYNOPSIS
    Self-contained Windows PowerShell 5.1 verification tests for scripts/bench_ab.ps1
    CI-vs-ROPE four-state verdict model, A/A calibration, and TOML v3 multi-stage alignment (ISQ-71).
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Inv = [System.Globalization.CultureInfo]::InvariantCulture
$benchAbPath = Join-Path $PSScriptRoot "bench_ab.ps1"

if (-not (Test-Path $benchAbPath)) {
    throw "bench_ab.ps1 not found at $benchAbPath"
}

# Dot-source helper functions from bench_ab.ps1 without triggering CLI execution
. $benchAbPath

$script:Passed = 0
$script:Failed = 0

function Assert-True([bool]$Cond, [string]$Msg) {
    if ($Cond) {
        $script:Passed += 1
        Write-Host "  [PASS] $Msg"
    } else {
        $script:Failed += 1
        Write-Host "  [FAIL] $Msg"
    }
}

function Assert-Equal($Actual, $Expected, [string]$Msg) {
    $eq = if ($Actual -is [string] -and $Expected -is [string]) {
        [string]::Equals($Actual, $Expected, [System.StringComparison]::Ordinal)
    } else {
        ($Actual -eq $Expected)
    }
    if ($eq) {
        $script:Passed += 1
        Write-Host "  [PASS] $Msg (got '$Actual')"
    } else {
        $script:Failed += 1
        Write-Host "  [FAIL] $Msg (expected '$Expected', got '$Actual')"
    }
}

function Assert-Approx($Actual, [double]$Expected, [double]$Tol, [string]$Msg) {
    if (-not (Test-FiniteDouble $Actual)) {
        $script:Failed += 1
        Write-Host "  [FAIL] $Msg (non-finite or null actual: '$Actual')"
        return
    }
    $actD = [double]$Actual
    $diff = [Math]::Abs($actD - $Expected)
    if ($diff -le $Tol) {
        $script:Passed += 1
        Write-Host ("  [PASS] {0} (got {1}, expected {2} +/- {3})" -f $Msg, $actD.ToString("F6", $Inv), $Expected.ToString("F6", $Inv), $Tol.ToString("F6", $Inv))
    } else {
        $script:Failed += 1
        Write-Host ("  [FAIL] {0} (got {1}, expected {2} +/- {3})" -f $Msg, $actD.ToString("F6", $Inv), $Expected.ToString("F6", $Inv), $Tol.ToString("F6", $Inv))
    }
}

function Assert-TomlKeyNumeric($Doc, [string]$Section, [string]$Key, [double]$Expected, [double]$Tol, [string]$Msg) {
    $entry = Get-TomlEntry $Doc $Section $Key
    Assert-True ($null -ne $entry) "$Msg [key exists: $Section.$Key]"
    if ($null -eq $entry) { return }
    Assert-True ($entry.kind -ceq "int" -or $entry.kind -ceq "float") "$Msg [numeric kind: $($entry.kind)]"
    if ($entry.kind -ceq "int" -or $entry.kind -ceq "float") {
        Assert-Approx $entry.value $Expected $Tol $Msg
    }
}

function Assert-TomlNoNonFiniteTokens([string]$TomlPath, [string]$Label) {
    $raw = Get-Content -Path $TomlPath -Raw -Encoding UTF8
    Assert-True ($raw -notmatch '(?m)=\s*MISSING\b') "$Label TOML contains no bare MISSING token"
    Assert-True ($raw -notmatch '(?m)=\s*NaN\b') "$Label TOML contains no bare NaN token"
    Assert-True ($raw -notmatch '(?m)=\s*[+-]?Infinity\b') "$Label TOML contains no bare Infinity token"
}

function Invoke-BenchAbSubprocess([string[]]$ScriptArgs) {
    $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $benchAbPath) + $ScriptArgs
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = @(& powershell.exe @argList 2>&1)
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    return [pscustomobject]@{
        exit_code = $code
        output    = ($out | ForEach-Object { "$_" }) -join "`n"
    }
}

function Write-MultiStageFixture(
    [string]$Dir,
    [string]$Stem,
    [string]$ArtifactId,
    [string]$GitCommit,
    [string[]]$Stages,
    [hashtable]$Metrics,
    [bool]$IncludeCsv = $true,
    [bool]$IncludeGpu = $true,
    [string]$QualityStandard = "single_strict",
    [int]$SchemaVersion = 3,
    [bool]$IsValid = $true,
    [bool]$AcceptanceEligible = $true,
    [bool]$AllStagesCompleted = $true,
    [string]$SuiteName = "full",
    [string]$ExtraTomlTail = ""
) {
    $tomlPath = Join-Path $Dir "$Stem.toml"
    $csvPath = Join-Path $Dir "$Stem.frames.csv"

    $m = $Metrics
    $getM = {
        param([string]$k, [double]$def)
        if ($null -ne $m -and $m.ContainsKey($k)) { return [double]$m[$k] }
        return $def
    }

    if ($IncludeCsv) {
        $csvLines = New-Object System.Collections.Generic.List[string]
        $csvLines.Add("frame,stage,phase,dt_ms")
        $f = 0
        foreach ($st in $Stages) {
            switch -CaseSensitive ($st) {
                "warmup" {
                    for ($i = 1; $i -le 5; $i++) { $f++; $csvLines.Add("$f,warmup,warmup,6.0000") }
                }
                "steady" {
                    $v50 = (& $getM "steady.frame_p50_ms" 5.0).ToString("F4", $Inv)
                    $v99 = (& $getM "steady.frame_p99_ms" 7.2).ToString("F4", $Inv)
                    for ($i = 1; $i -le 98; $i++) { $f++; $csvLines.Add("$f,steady,steady,$v50") }
                    for ($i = 99; $i -le 100; $i++) { $f++; $csvLines.Add("$f,steady,steady,$v99") }
                }
                "straight" {
                    $v50 = (& $getM "straight.frame_p50_ms" 6.0).ToString("F4", $Inv)
                    $v99 = (& $getM "straight.frame_p99_ms" 9.5).ToString("F4", $Inv)
                    for ($i = 1; $i -le 98; $i++) { $f++; $csvLines.Add("$f,straight,moving,$v50") }
                    for ($i = 99; $i -le 100; $i++) { $f++; $csvLines.Add("$f,straight,moving,$v99") }
                }
                "turnaround" {
                    $v50 = (& $getM "turnaround.frame_p50_ms" 7.0).ToString("F4", $Inv)
                    $v99 = (& $getM "turnaround.frame_p99_ms" 11.0).ToString("F4", $Inv)
                    $vCu = (& $getM "turnaround.catch_up_p99_ms" 8.5).ToString("F4", $Inv)
                    for ($i = 1; $i -le 50; $i++) { $f++; $csvLines.Add("$f,turnaround,outbound,$v50") }
                    for ($i = 1; $i -le 48; $i++) { $f++; $csvLines.Add("$f,turnaround,return,$v50") }
                    for ($i = 49; $i -le 50; $i++) { $f++; $csvLines.Add("$f,turnaround,return,$v99") }
                    for ($i = 1; $i -le 10; $i++) { $f++; $csvLines.Add("$f,turnaround,catch_up,$vCu") }
                }
                "root_jitter" {
                    $v50 = (& $getM "root_jitter.frame_p50_ms" 6.5).ToString("F4", $Inv)
                    $v99 = (& $getM "root_jitter.frame_p99_ms" 10.2).ToString("F4", $Inv)
                    $vCu = (& $getM "root_jitter.catch_up_p99_ms" 7.8).ToString("F4", $Inv)
                    for ($i = 1; $i -le 98; $i++) { $f++; $csvLines.Add("$f,root_jitter,moving,$v50") }
                    for ($i = 99; $i -le 100; $i++) { $f++; $csvLines.Add("$f,root_jitter,moving,$v99") }
                    for ($i = 1; $i -le 10; $i++) { $f++; $csvLines.Add("$f,root_jitter,catch_up,$vCu") }
                }
                "explore" {
                    $v50 = (& $getM "explore.frame_p50_ms" 7.5).ToString("F4", $Inv)
                    $v99 = (& $getM "explore.frame_p99_ms" 12.0).ToString("F4", $Inv)
                    for ($i = 1; $i -le 98; $i++) { $f++; $csvLines.Add("$f,explore,moving,$v50") }
                    for ($i = 99; $i -le 100; $i++) { $f++; $csvLines.Add("$f,explore,moving,$v99") }
                }
            }
        }
        [System.IO.File]::WriteAllLines($csvPath, $csvLines, [System.Text.Encoding]::UTF8)
    }

    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("schema_version = $SchemaVersion")
    $lines.Add("suite = $(Fmt-TomlStr $SuiteName)")
    $lines.Add("stages_requested = $(Fmt-TomlStringArray $Stages)")
    $lines.Add("stages_completed = $(Fmt-TomlStringArray $Stages)")
    $lines.Add("quality_standard = $(Fmt-TomlStr $QualityStandard)")
    if ($IncludeCsv) {
        $lines.Add("raw_samples_path = $(Fmt-TomlStr $csvPath)")
    }
    $lines.Add("")
    $lines.Add("[validity]")
    $lines.Add("is_valid = $($IsValid.ToString().ToLowerInvariant())")
    $lines.Add("acceptance_eligible = $($AcceptanceEligible.ToString().ToLowerInvariant())")
    $lines.Add("all_stages_completed = $($AllStagesCompleted.ToString().ToLowerInvariant())")
    $lines.Add('termination = "completed"')
    $lines.Add("")
    $lines.Add("[meta.runner]")
    $lines.Add("artifact_id = $(Fmt-TomlStr $ArtifactId)")
    $lines.Add("git_commit = $(Fmt-TomlStr $GitCommit)")

    foreach ($st in $Stages) {
        $lines.Add("")
        $lines.Add("[stages.$st]")
        switch -CaseSensitive ($st) {
            "warmup" {
                $lines.Add("frames = 5")
                $lines.Add("wall_ms = 3100.0")
            }
            "steady" {
                $lines.Add("wall_ms = 10050.0")
                $lines.Add("")
                $lines.Add("[stages.steady.metrics]")
                $lines.Add("frames = 100")
                $lines.Add("")
                $lines.Add("[stages.steady.metrics.frame_time_ms]")
                $lines.Add("p50_ms = $((& $getM 'steady.frame_p50_ms' 5.0).ToString('F4', $Inv))")
                $lines.Add("p99_ms = $((& $getM 'steady.frame_p99_ms' 7.2).ToString('F4', $Inv))")
                if ($IncludeGpu) {
                    $lines.Add("")
                    $lines.Add("[stages.steady.metrics.gpu_pass_ms]")
                    $lines.Add("available = true")
                    $lines.Add('missing_reason = ""')
                    $lines.Add("")
                    $lines.Add("[stages.steady.metrics.gpu_pass_ms.main_opaque_pass]")
                    $lines.Add("samples = 10")
                    $lines.Add("p50_ms = $((& $getM 'steady.main_opaque_pass_ms' 2.1).ToString('F4', $Inv))")
                }
            }
            "straight" {
                $lines.Add("wall_ms = 3200.0")
                $lines.Add("")
                $lines.Add("[stages.straight.moving]")
                $lines.Add("frames = 100")
                $lines.Add("")
                $lines.Add("[stages.straight.moving.frame_time_ms]")
                $lines.Add("p50_ms = $((& $getM 'straight.frame_p50_ms' 6.0).ToString('F4', $Inv))")
                $lines.Add("p99_ms = $((& $getM 'straight.frame_p99_ms' 9.5).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.straight.moving.route]")
                $lines.Add("gpu_geom_peak_mib = $((& $getM 'straight.gpu_geom_peak_mib' 128.0).ToString('F4', $Inv))")
            }
            "turnaround" {
                $lines.Add("wall_ms = 8500.0")
                $lines.Add("")
                $lines.Add("[stages.turnaround.moving]")
                $lines.Add("frames = 100")
                $lines.Add("")
                $lines.Add("[stages.turnaround.moving.frame_time_ms]")
                $lines.Add("p50_ms = $((& $getM 'turnaround.frame_p50_ms' 7.0).ToString('F4', $Inv))")
                $lines.Add("p99_ms = $((& $getM 'turnaround.frame_p99_ms' 11.0).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.turnaround.catch_up]")
                $lines.Add("frames = 10")
                $lines.Add("")
                $lines.Add("[stages.turnaround.catch_up.frame_time_ms]")
                $lines.Add("p99_ms = $((& $getM 'turnaround.catch_up_p99_ms' 8.5).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.turnaround.delivery_probe]")
                $lines.Add("coverage_recovery_ms = $((& $getM 'turnaround.coverage_recovery_ms' 45.0).ToString('F4', $Inv))")
                $lines.Add("global_settle_ms = $((& $getM 'turnaround.global_settle_ms' 120.0).ToString('F4', $Inv))")
            }
            "root_jitter" {
                $lines.Add("wall_ms = 5100.0")
                $lines.Add("")
                $lines.Add("[stages.root_jitter.moving]")
                $lines.Add("frames = 100")
                $lines.Add("")
                $lines.Add("[stages.root_jitter.moving.frame_time_ms]")
                $lines.Add("p50_ms = $((& $getM 'root_jitter.frame_p50_ms' 6.5).ToString('F4', $Inv))")
                $lines.Add("p99_ms = $((& $getM 'root_jitter.frame_p99_ms' 10.2).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.root_jitter.catch_up]")
                $lines.Add("frames = 10")
                $lines.Add("")
                $lines.Add("[stages.root_jitter.catch_up.frame_time_ms]")
                $lines.Add("p99_ms = $((& $getM 'root_jitter.catch_up_p99_ms' 7.8).ToString('F4', $Inv))")
            }
            "edit" {
                $lines.Add("wall_ms = $((& $getM 'edit.wall_ms' 420.0).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.edit.block_edits.cpu_edit_ms]")
                $lines.Add("p50_ms = $((& $getM 'edit.block_cpu_edit_p50_ms' 1.1).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.edit.block_edits.render_schedule_ack_ms]")
                $lines.Add("p50_ms = $((& $getM 'edit.block_render_ack_p50_ms' 4.5).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.edit.sculpt_edits.cpu_edit_ms]")
                $lines.Add("p50_ms = $((& $getM 'edit.sculpt_cpu_edit_p50_ms' 1.4).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.edit.sculpt_edits.render_schedule_ack_ms]")
                $lines.Add("p50_ms = $((& $getM 'edit.sculpt_render_ack_p50_ms' 5.2).ToString('F4', $Inv))")
            }
            "persist" {
                $lines.Add("flush_close_ms = $((& $getM 'persist.flush_close_ms' 18.0).ToString('F4', $Inv))")
                $lines.Add("reopen_ms = $((& $getM 'persist.reopen_ms' 9.5).ToString('F4', $Inv))")
                $lines.Add("reboot_reload_ms = $((& $getM 'persist.reboot_reload_ms' 65.0).ToString('F4', $Inv))")
                $lines.Add("evict_384m_reload_ms = $((& $getM 'persist.evict_384m_reload_ms' 52.0).ToString('F4', $Inv))")
                $lines.Add("wall_ms = $((& $getM 'persist.wall_ms' 220.0).ToString('F4', $Inv))")
            }
            "explore" {
                $lines.Add("wall_ms = 24000.0")
                $lines.Add("")
                $lines.Add("[stages.explore.moving]")
                $lines.Add("frames = 100")
                $lines.Add("")
                $lines.Add("[stages.explore.moving.frame_time_ms]")
                $lines.Add("p50_ms = $((& $getM 'explore.frame_p50_ms' 7.5).ToString('F4', $Inv))")
                $lines.Add("p99_ms = $((& $getM 'explore.frame_p99_ms' 12.0).ToString('F4', $Inv))")
                $lines.Add("")
                $lines.Add("[stages.explore.delivery_probe]")
                $lines.Add("coverage_recovery_ms = $((& $getM 'explore.coverage_recovery_ms' 60.0).ToString('F4', $Inv))")
                $lines.Add("global_settle_ms = $((& $getM 'explore.global_settle_ms' 150.0).ToString('F4', $Inv))")
            }
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($ExtraTomlTail)) {
        $lines.Add("")
        $lines.Add($ExtraTomlTail)
    }

    [System.IO.File]::WriteAllLines($tomlPath, $lines, [System.Text.Encoding]::UTF8)
    return $tomlPath
}

Write-Host "=== 1. Test-FiniteDouble & Formatting Guards ==="
Assert-True (-not (Test-FiniteDouble $null)) "null is not a finite double"
Assert-True (-not (Test-FiniteDouble $false)) "bool false is not silently coerced to 0"
Assert-True (-not (Test-FiniteDouble $true)) "bool true is not silently coerced to 1"
Assert-True (-not (Test-FiniteDouble "")) "empty string is not coerced to 0"
Assert-True (-not (Test-FiniteDouble "0")) "string '0' is not coerced"
Assert-True (-not (Test-FiniteDouble ([double]::NaN))) "NaN rejected"
Assert-True (-not (Test-FiniteDouble ([double]::PositiveInfinity))) "+Infinity rejected"
Assert-True (-not (Test-FiniteDouble ([double]::NegativeInfinity))) "-Infinity rejected"
Assert-True (Test-FiniteDouble 0.0) "double 0.0 accepted"
Assert-True (Test-FiniteDouble ([long]42)) "long 42 accepted"
Assert-Equal (Fmt-Num $null 4) "N/A" "Fmt-Num null renders N/A"
Assert-Equal (Fmt-Num ([double]::NaN) 4) "N/A" "Fmt-Num NaN renders N/A"

Write-Host "=== 2. Student-t 95% Critical Values & 1/df Interpolation ==="
Assert-Approx (Get-TCrit95 1) 12.706 0.001 "df=1 t_crit95"
Assert-Approx (Get-TCrit95 2) 4.303 0.001 "df=2 t_crit95"
Assert-Approx (Get-TCrit95 10) 2.228 0.001 "df=10 t_crit95"
Assert-Approx (Get-TCrit95 30) 2.042 0.001 "df=30 t_crit95"
Assert-Approx (Get-TCrit95 40) 2.021 0.001 "df=40 t_crit95"
Assert-Approx (Get-TCrit95 60) 2.000 0.001 "df=60 t_crit95"
Assert-Approx (Get-TCrit95 120) 1.980 0.001 "df=120 t_crit95"
$t35 = Get-TCrit95 35
$t90 = Get-TCrit95 90
$t240 = Get-TCrit95 240
Assert-True ($t35 -lt 2.042 -and $t35 -gt 2.021) "df=35 interpolated strictly between t30 and t40"
Assert-True ($t90 -lt 2.000 -and $t90 -gt 1.980) "df=90 interpolated strictly between t60 and t120"
Assert-True ($t240 -lt 1.980 -and $t240 -gt 1.960) "df=240 interpolated strictly between t120 and tInf"
Assert-True ([double]::IsPositiveInfinity((Get-TCrit95 0))) "df=0 returns +Infinity"

Write-Host "=== 3. A/A ROPE Calibration Formula (zero hardcoded floors) ==="
Assert-True ($null -eq (Compute-AaCalibration @([double]5.0) 2.0)) "n=1 A/A returns null"
$aaCal = Compute-AaCalibration @([double]5.0, 5.1, 5.2) 2.0
Assert-True ($null -ne $aaCal) "n=3 A/A calibration succeeds"
Assert-Approx $aaCal.sd 0.1 0.0001 "A/A sample SD = 0.1"
Assert-Approx $aaCal.aa_sd ([Math]::Sqrt(2.0) * 0.1) 0.0001 "aa_sd = sqrt(2) * sd"
Assert-Approx $aaCal.rope_delta (2.0 * [Math]::Sqrt(2.0) * 0.1) 0.0001 "rope_delta = 2.0 * aa_sd"
Assert-Equal $aaCal.rope_source "aa_calibrated" "rope_source is aa_calibrated"
$aaZero = Compute-AaCalibration @([double]5.0, 5.0, 5.0) 2.0
Assert-Approx $aaZero.aa_sd 0.0 1e-9 "zero-variance A/A produces aa_sd = 0"
Assert-Approx $aaZero.rope_delta 0.0 1e-9 "zero-variance A/A produces rope_delta = 0 (no hardcoded floor)"

Write-Host "=== 4. CI-vs-ROPE Four-State Verdicts ==="
# 4a. Regressed: CI strictly above +ROPE
$evReg = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 4 `
    -PairDeltas @([double]0.80, 0.85, 0.90, 0.82) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evReg.verdict "regressed" "CI strictly above +ROPE -> regressed"
Assert-True (-not $evReg.direction_mixed) "all-positive regressed has direction_mixed=false"

# 4b. Improved: CI strictly below -ROPE
$evImp = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 4 `
    -PairDeltas @([double]-0.80, -0.85, -0.90, -0.82) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evImp.verdict "improved" "CI strictly below -ROPE -> improved"

# 4c. Bimodal mixed-sign (n=11) whose 95% CI still clears +/-ROPE
$bimodalPos = @([double]-0.1, 0.7, 0.7, 0.7, 0.7, 0.7, 4.0, 4.0, 4.0, 4.0, 4.0)
$evBiPos = Evaluate-AbMetric -MetricName "frame_p99_ms" -IsGpuMetric $false -ExpectedPairs 11 `
    -PairDeltas $bimodalPos -RopeDelta 0.80 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "manual_override" -StageName "straight"
Assert-Equal $evBiPos.verdict "regressed" "bimodal mixed-sign n=11 CI above +ROPE -> regressed"
Assert-True $evBiPos.direction_mixed "bimodal mixed-sign records direction_mixed=true"

$bimodalNeg = @($bimodalPos | ForEach-Object { -$_ })
$evBiNeg = Evaluate-AbMetric -MetricName "frame_p99_ms" -IsGpuMetric $false -ExpectedPairs 11 `
    -PairDeltas $bimodalNeg -RopeDelta 0.80 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "manual_override" -StageName "straight"
Assert-Equal $evBiNeg.verdict "improved" "negated bimodal mixed-sign n=11 CI below -ROPE -> improved"
Assert-True $evBiNeg.direction_mixed "negated bimodal mixed-sign records direction_mixed=true"

# 4d. Statistically significant non-zero YET practically equivalent (inside ROPE!)
$evStatNonZeroPos = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 5 `
    -PairDeltas @([double]0.09, 0.10, 0.11, 0.10, 0.10) -RopeDelta 0.25 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-True ($evStatNonZeroPos.ci_low -gt 0.0 -and $evStatNonZeroPos.ci_high -lt 0.25) "statistically positive CI strictly inside ROPE"
Assert-Equal $evStatNonZeroPos.verdict "equivalent" "statistically non-zero (+0.10ms) inside +/-0.25ms ROPE -> equivalent"
Assert-True ($evStatNonZeroPos.reason -match "statistically non-zero yet fully inside ROPE") "reason explicitly distinguishes stat-nonzero practical equivalence"

$evStatNonZeroNeg = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 5 `
    -PairDeltas @([double]-0.09, -0.10, -0.11, -0.10, -0.10) -RopeDelta 0.25 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evStatNonZeroNeg.verdict "equivalent" "statistically non-zero (-0.10ms) inside +/-0.25ms ROPE -> equivalent"

# 4e. Exact zero diff with positive ROPE vs zero ROPE
$evZeroPosRope = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 3 `
    -PairDeltas @([double]0.0, 0.0, 0.0) -RopeDelta 0.20 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evZeroPosRope.verdict "equivalent" "exact zero diff with positive ROPE -> equivalent"

$evZeroNoRope = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 3 `
    -PairDeltas @([double]0.0, 0.0, 0.0) -RopeDelta 0.0 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "none" -StageName "steady"
Assert-Equal $evZeroNoRope.verdict "inconclusive" "exact zero diff with delta=0 cannot prove equivalence -> inconclusive"

# 4f. Delta=0 with CI strictly non-zero -> regressed / improved
$evNoRopeReg = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 4 `
    -PairDeltas @([double]0.40, 0.45, 0.42, 0.43) -RopeDelta 0.0 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "none" -StageName "steady"
Assert-Equal $evNoRopeReg.verdict "regressed" "delta=0 with CI strictly > 0 -> regressed"

# 4g. Inconclusive cases: n=1, straddling +ROPE, straddling -ROPE, excessive variance spanning whole ROPE
$evN1 = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 1 `
    -PairDeltas @([double]2.5) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evN1.verdict "inconclusive" "n=1 -> inconclusive"
Assert-True ($null -eq $evN1.sd -and $null -eq $evN1.ci_low -and $null -eq $evN1.ci_high) "n=1 leaves sd and CI null"

$evStraddleHi = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 4 `
    -PairDeltas @([double]0.20, 0.35, 0.25, 0.40) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-True ($evStraddleHi.ci_low -lt 0.30 -and $evStraddleHi.ci_high -gt 0.30) "CI straddles +0.30 boundary"
Assert-Equal $evStraddleHi.verdict "inconclusive" "CI straddling +ROPE -> inconclusive"

$evStraddleLo = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 4 `
    -PairDeltas @([double]-0.20, -0.35, -0.25, -0.40) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evStraddleLo.verdict "inconclusive" "CI straddling -ROPE -> inconclusive"

$evNoisy = Evaluate-AbMetric -MetricName "frame_p99_ms" -IsGpuMetric $false -ExpectedPairs 4 `
    -PairDeltas @([double]-1.5, 1.8, -1.2, 1.4) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "aa_calibrated" -StageName "steady"
Assert-Equal $evNoisy.verdict "inconclusive" "excessive variance spanning entire ROPE -> inconclusive"

# 4h. IEEE-754 1e-6 boundary tolerance
$evEpsInside = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 3 `
    -PairDeltas @([double]0.3000004, 0.3000004, 0.3000004) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "manual_override" -StageName "steady"
Assert-Equal $evEpsInside.verdict "equivalent" "ci_high = delta + 4e-7 stays inside ROPE via 1e-6 tolerance"

$evEpsOutside = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 3 `
    -PairDeltas @([double]0.300005, 0.300005, 0.300005) -RopeDelta 0.30 -AnyRoundInvalid $false -AnyGpuMissing $false `
    -RopeSource "manual_override" -StageName "steady"
Assert-Equal $evEpsOutside.verdict "regressed" "ci_low = delta + 5e-6 clears +ROPE + 1e-6 -> regressed"

# 4i. GPU missing & invalid & non-finite delta
$evGpuMiss = Evaluate-AbMetric -MetricName "main_opaque_pass_ms" -IsGpuMetric $true -ExpectedPairs 3 `
    -PairDeltas @([double]0.1, 0.1, 0.1) -RopeDelta 0.2 -AnyRoundInvalid $false -AnyGpuMissing $true
Assert-Equal $evGpuMiss.verdict "inconclusive" "missing GPU samples across rounds -> inconclusive"

$evNan = Evaluate-AbMetric -MetricName "frame_p50_ms" -IsGpuMetric $false -ExpectedPairs 3 `
    -PairDeltas @([double]0.1, [double]::NaN, 0.1) -RopeDelta 0.2 -AnyRoundInvalid $false -AnyGpuMissing $false
Assert-Equal $evNan.verdict "invalid" "NaN pair delta -> invalid"

Write-Host "=== 5. Overall Deterministic Aggregation ==="
Assert-Equal (Resolve-OverallAbVerdict @() $false).verdict "invalid" "0 metrics -> invalid"
Assert-Equal (Resolve-OverallAbVerdict @($evImp, $evReg, $evStatNonZeroPos) $false).verdict "regressed" "any regressed -> regressed"
Assert-Equal (Resolve-OverallAbVerdict @($evStatNonZeroPos, $evZeroPosRope) $false).verdict "equivalent" "all equivalent -> equivalent"
Assert-Equal (Resolve-OverallAbVerdict @($evImp, $evStatNonZeroPos) $false).verdict "improved" "improved + equivalent (zero inconclusive) -> improved"
Assert-Equal (Resolve-OverallAbVerdict @($evImp, $evStraddleHi) $false).verdict "inconclusive" "improved + inconclusive -> inconclusive"
Assert-Equal (Resolve-OverallAbVerdict @($evStatNonZeroPos, $evStraddleHi) $false).verdict "inconclusive" "equivalent + inconclusive -> inconclusive"
Assert-Equal (Resolve-OverallAbVerdict @($evImp) $true).verdict "invalid" "AnyInvalid flag forces invalid"

Write-Host "=== 6. Strict TOML v3 Parser Isolation & Validation ==="
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("verdantor-ab-test-" + [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds())
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
    # 6a. Array-of-tables smuggling [[validity.details]] must NOT leak into [validity]
    $smuggledPath = Join-Path $tmpDir "smuggled.toml"
    $smuggledContent = @'
schema_version = 3
suite = "render"
stages_requested = ["steady"]
stages_completed = ["steady"]
quality_standard = "single_strict"

[validity]
is_valid = false
acceptance_eligible = false
all_stages_completed = true

[[validity.details]]
is_valid = true
acceptance_eligible = true

[meta.runner]
artifact_id = "art-a"
git_commit = "abc1234"

[stages.steady]
wall_ms = 10000.0

[stages.steady.metrics]
frames = 10

[stages.steady.metrics.frame_time_ms]
p50_ms = 5.0
p99_ms = 7.0
'@
    [System.IO.File]::WriteAllText($smuggledPath, $smuggledContent, [System.Text.Encoding]::UTF8)
    $recSmuggled = Load-RoundReport 1 1 "A" $smuggledPath 0 $false
    Assert-True (-not $recSmuggled.is_valid) "[[validity.details]] cannot smuggle is_valid=true into [validity]"
    Assert-True ($recSmuggled.invalid_reason -match "validity_is_valid_not_true") "smuggled validity reports validity_is_valid_not_true"

    # 6b. Multi-line triple-quoted strings rejected
    $mlRes1 = Parse-StrictTomlContent ('note = """' + "`n[validity]`nis_valid = true`n" + '"""')
    Assert-True (-not $mlRes1.ok -and $mlRes1.error -ceq "unsupported_multiline_string") "triple double-quoted string rejected"
    $mlRes2 = Parse-StrictTomlContent ("note = '''`n[validity]`n'''")
    Assert-True (-not $mlRes2.ok -and $mlRes2.error -ceq "unsupported_multiline_string") "triple single-quoted string rejected"

    # 6c. Wrong-case [stages.Steady] rejected
    $wrongCasePath = Join-Path $tmpDir "wrongcase.toml"
    $wrongCaseContent = $smuggledContent.Replace("is_valid = false", "is_valid = true").Replace("acceptance_eligible = false", "acceptance_eligible = true").Replace("[stages.steady]", "[stages.Steady]")
    [System.IO.File]::WriteAllText($wrongCasePath, $wrongCaseContent, [System.Text.Encoding]::UTF8)
    $recWrongCase = Load-RoundReport 1 1 "A" $wrongCasePath 0 $false
    Assert-True (-not $recWrongCase.is_valid) "wrong-case [stages.Steady] rejected"
    Assert-True ($recWrongCase.invalid_reason -match "missing_stage_table:stages\.steady") "wrong-case reports missing_stage_table:stages.steady"

    # 6d. Non-single_strict, acceptance_eligible=false, warmup-only, non-finite metric
    $nonStrictPath = Write-MultiStageFixture -Dir $tmpDir -Stem "nonstrict" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{} -QualityStandard "quick"
    Assert-True (-not (Load-RoundReport 1 1 "A" $nonStrictPath 0 $false).is_valid) "quality_standard=quick rejected"

    $nonAcceptPath = Write-MultiStageFixture -Dir $tmpDir -Stem "nonaccept" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{} -AcceptanceEligible $false
    Assert-True (-not (Load-RoundReport 1 1 "A" $nonAcceptPath 0 $false).is_valid) "acceptance_eligible=false rejected"

    $warmOnlyPath = Write-MultiStageFixture -Dir $tmpDir -Stem "warmonly" -ArtifactId "a1" -GitCommit "111" -Stages @("warmup") -Metrics @{}
    $recWarmOnly = Load-RoundReport 1 1 "A" $warmOnlyPath 0 $false
    Assert-True (-not $recWarmOnly.is_valid -and $recWarmOnly.invalid_reason -match "no_measured_stages") "warmup-only round rejected"

    $nanMetricPath = Write-MultiStageFixture -Dir $tmpDir -Stem "nanmetric" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $nanText = (Get-Content -Path $nanMetricPath -Raw -Encoding UTF8) -replace 'p50_ms = 5\.0000', 'p50_ms = nan'
    [System.IO.File]::WriteAllText($nanMetricPath, $nanText, [System.Text.Encoding]::UTF8)
    $recNanMetric = Load-RoundReport 1 1 "A" $nanMetricPath 0 $false
    Assert-True (-not $recNanMetric.is_valid -and $recNanMetric.invalid_reason -match "nonfinite_toml_value") "non-finite metric value rejected at strict TOML parse"

    # 6e. Strict TOML rejects invalid escape, duplicate table, duplicate key, non-finite frames, unknown stage, missing CSV, and tampered P99
    $badEscRes = Parse-StrictTomlContent 'a = "bad\qescape"'
    Assert-True (-not $badEscRes.ok -and $badEscRes.error -match "invalid_toml_value") "invalid escape sequence rejected"
    $dupTblRes = Parse-StrictTomlContent "[validity]`nis_valid = true`n[validity]`nis_valid = false"
    Assert-True (-not $dupTblRes.ok -and $dupTblRes.error -match "duplicate_toml_table") "duplicate TOML [table] header rejected"
    $dupKeyRes = Parse-StrictTomlContent "[validity]`nis_valid = true`nis_valid = false"
    Assert-True (-not $dupKeyRes.ok -and $dupKeyRes.error -match "duplicate_toml_key") "duplicate TOML key rejected"
    $nanArrRes = Parse-StrictTomlContent "vals = [1.0, nan]"
    Assert-True (-not $nanArrRes.ok) "nonfinite value inside TOML array rejected"
    $badArrTblRes = Parse-StrictTomlContent "[[validity.details]]`nbad = nan"
    Assert-True (-not $badArrTblRes.ok) "nonfinite value inside [[...]] array-of-tables rejected"

    $nanFramesPath = Write-MultiStageFixture -Dir $tmpDir -Stem "nanframes" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $nanFramesTxt = (Get-Content -Path $nanFramesPath -Raw -Encoding UTF8) -replace 'frames = 100', 'frames = nan'
    [System.IO.File]::WriteAllText($nanFramesPath, $nanFramesTxt, [System.Text.Encoding]::UTF8)
    $recNanFrames = Load-RoundReport 1 1 "A" $nanFramesPath 0 $false
    Assert-True (-not $recNanFrames.is_valid -and $recNanFrames.invalid_reason -match "nonfinite_toml_value") "frames = nan rejected"

    $missingReqPath = Write-MultiStageFixture -Dir $tmpDir -Stem "missingreq" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $missingReqTxt = (Get-Content -Path $missingReqPath -Raw -Encoding UTF8) -replace 'stages_requested = \["steady"\]', ''
    [System.IO.File]::WriteAllText($missingReqPath, $missingReqTxt, [System.Text.Encoding]::UTF8)
    $recMissReq = Load-RoundReport 1 1 "A" $missingReqPath 0 $false
    Assert-True (-not $recMissReq.is_valid -and $recMissReq.invalid_reason -match "missing_or_invalid_stages_requested") "missing stages_requested rejected"

    $orphanCatchUpPath = Write-MultiStageFixture -Dir $tmpDir -Stem "orphancu" -ArtifactId "a1" -GitCommit "111" -Stages @("explore") -Metrics @{} -ExtraTomlTail "[stages.explore.catch_up.frame_time_ms]`np99_ms = 1.0"
    $recOrphanCu = Load-RoundReport 1 1 "A" $orphanCatchUpPath 0 $false
    Assert-True (-not $recOrphanCu.is_valid -and $recOrphanCu.invalid_reason -match "missing_or_invalid_frames_count:explore\.catch_up") "orphan [stages.explore.catch_up.frame_time_ms] without parent/CSV rejected"

    $unkStagePath = Write-MultiStageFixture -Dir $tmpDir -Stem "unkstage" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $unkText = (Get-Content -Path $unkStagePath -Raw -Encoding UTF8).Replace('"steady"', '"Steady"').Replace('[stages.steady', '[stages.Steady')
    [System.IO.File]::WriteAllText($unkStagePath, $unkText, [System.Text.Encoding]::UTF8)
    $recUnkStage = Load-RoundReport 1 1 "A" $unkStagePath 0 $false
    Assert-True (-not $recUnkStage.is_valid -and $recUnkStage.invalid_reason -match "unknown_stage:Steady") "unknown/misspelled stage 'Steady' rejected instead of wall_ms fallback"

    $noCsvPath = Write-MultiStageFixture -Dir $tmpDir -Stem "nocsv" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{} -IncludeCsv $false
    $recNoCsv = Load-RoundReport 1 1 "A" $noCsvPath 0 $false
    Assert-True (-not $recNoCsv.is_valid -and $recNoCsv.invalid_reason -match "missing_raw_csv") "replay steady round without raw CSV rejected"

    $tamperedP99Path = Write-MultiStageFixture -Dir $tmpDir -Stem "tamperp99" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{ "steady.frame_p50_ms" = 5.0; "steady.frame_p99_ms" = 7.2 }
    $tamperedText = (Get-Content -Path $tamperedP99Path -Raw -Encoding UTF8) -replace 'p99_ms = 7\.2000', 'p99_ms = 5.1000'
    [System.IO.File]::WriteAllText($tamperedP99Path, $tamperedText, [System.Text.Encoding]::UTF8)
    $recTampered = Load-RoundReport 1 1 "A" $tamperedP99Path 0 $false
    Assert-True (-not $recTampered.is_valid -and $recTampered.invalid_reason -match "csv_toml_p99_mismatch") "tampered TOML p99 inconsistent with raw CSV rejected"

    Write-Host "=== 7. End-to-End Multi-Stage A/A Calibration -> A/B Four-State Alignment ==="
    $allStages = @("warmup", "steady", "straight", "turnaround", "root_jitter", "edit", "persist", "explore")
    $aaDir = Join-Path $tmpDir "aa-run"
    $aaOut = Join-Path $tmpDir "aa-out"
    New-Item -ItemType Directory -Path $aaDir -Force | Out-Null

    $aa1 = Write-MultiStageFixture -Dir $aaDir -Stem "aa1" -ArtifactId "art-base" -GitCommit "aaa1111" -Stages $allStages -Metrics @{
        "steady.frame_p50_ms" = 5.00; "steady.frame_p99_ms" = 7.00; "steady.main_opaque_pass_ms" = 2.00
        "straight.frame_p50_ms" = 6.00; "straight.frame_p99_ms" = 9.00
        "explore.frame_p50_ms" = 7.50; "explore.frame_p99_ms" = 12.00
        "edit.block_cpu_edit_p50_ms" = 1.00; "persist.flush_close_ms" = 18.00
    }
    $aa2 = Write-MultiStageFixture -Dir $aaDir -Stem "aa2" -ArtifactId "art-base" -GitCommit "aaa1111" -Stages $allStages -Metrics @{
        "steady.frame_p50_ms" = 5.10; "steady.frame_p99_ms" = 7.20; "steady.main_opaque_pass_ms" = 2.05
        "straight.frame_p50_ms" = 6.10; "straight.frame_p99_ms" = 9.20
        "explore.frame_p50_ms" = 7.60; "explore.frame_p99_ms" = 12.20
        "edit.block_cpu_edit_p50_ms" = 1.05; "persist.flush_close_ms" = 18.50
    }
    $aa3 = Write-MultiStageFixture -Dir $aaDir -Stem "aa3" -ArtifactId "art-base" -GitCommit "aaa1111" -Stages $allStages -Metrics @{
        "steady.frame_p50_ms" = 5.20; "steady.frame_p99_ms" = 7.40; "steady.main_opaque_pass_ms" = 2.10
        "straight.frame_p50_ms" = 6.20; "straight.frame_p99_ms" = 9.40
        "explore.frame_p50_ms" = 7.70; "explore.frame_p99_ms" = 12.40
        "edit.block_cpu_edit_p50_ms" = 1.10; "persist.flush_close_ms" = 19.00
    }

    $aaRun = Invoke-BenchAbSubprocess @("-Mode", "aa", "-ThermalMode", "cold", "-OutDir", $aaOut, "-ReplayTomls", "$aa1,$aa2,$aa3")
    Assert-Equal $aaRun.exit_code 0 "multi-stage A/A calibration exits 0"
    $aaSummaryPath = (Get-ChildItem -Path $aaOut -Filter "ab-summary-aa-*.toml" | Select-Object -First 1).FullName
    Assert-True (-not [string]::IsNullOrWhiteSpace($aaSummaryPath)) "A/A summary TOML generated"
    Assert-TomlNoNonFiniteTokens $aaSummaryPath "A/A summary"

    $aaDoc = Parse-StrictToml $aaSummaryPath
    Assert-True $aaDoc.ok "A/A summary parses cleanly under strict TOML v3"
    Assert-Equal (Get-TomlInt $aaDoc "" "ab_schema_version") 3 "A/A ab_schema_version = 3"
    Assert-Equal (Get-TomlBool $aaDoc "" "all_rounds_valid") $true "A/A all_rounds_valid = true"
    $aaAligned = Get-TomlStringArray $aaDoc "" "aligned_stages"
    Assert-True (Test-StringArrayEqualOrdinal $aaAligned @("steady", "straight", "turnaround", "root_jitter", "edit", "persist", "explore")) "warmup skipped and all 7 measured stages aligned"
    Assert-TomlKeyNumeric $aaDoc "aa.steady.frame_p50_ms" "aa_sd" ([Math]::Sqrt(2.0) * 0.1) 0.0005 "A/A steady.frame_p50_ms aa_sd matches sqrt(2)*sd"
    Assert-TomlKeyNumeric $aaDoc "aa.steady.frame_p50_ms" "rope_delta" (2.0 * [Math]::Sqrt(2.0) * 0.1) 0.0005 "A/A steady.frame_p50_ms rope_delta = 2*aa_sd"
    Assert-Equal (Get-TomlString $aaDoc "aa.steady.frame_p50_ms" "rope_source") "aa_calibrated" "A/A rope_source = aa_calibrated"

    # Now run AB replay using that A/A baseline (3 pairs = 6 rounds, AB/BA/AB) where:
    # - steady.frame_p50_ms shifts +0.08 ms (statistically non-zero yet inside ROPE +/-0.2828 ms -> equivalent!)
    # - straight.frame_p50_ms improves -1.20 ms (strictly below -0.2828 ms -> improved!)
    # - explore.frame_p99_ms regresses +2.00 ms (strictly above +0.5657 ms -> regressed!)
    $abDir = Join-Path $tmpDir "ab-run"
    $abOut = Join-Path $tmpDir "ab-out"
    New-Item -ItemType Directory -Path $abDir -Force | Out-Null

    $abFiles = New-Object System.Collections.Generic.List[string]
    $abLabels = @("A", "B", "B", "A", "A", "B")
    $pairOffsets = @(0.00, 0.01, -0.01)
    for ($idx = 0; $idx -lt 6; $idx++) {
        $lbl = $abLabels[$idx]
        $pIdx = [int][Math]::Floor($idx / 2)
        $jit = $pairOffsets[$pIdx]
        $isB = ($lbl -ceq "B")
        $metrics = @{
            "steady.frame_p50_ms"        = $(if ($isB) { 5.08 + $jit } else { 5.00 + $jit })
            "steady.frame_p99_ms"        = $(if ($isB) { 7.05 + $jit } else { 7.00 + $jit })
            "steady.main_opaque_pass_ms" = $(if ($isB) { 2.01 + $jit } else { 2.00 + $jit })
            "straight.frame_p50_ms"      = $(if ($isB) { 4.80 + $jit } else { 6.00 + $jit })
            "straight.frame_p99_ms"      = $(if ($isB) { 8.00 + $jit } else { 9.00 + $jit })
            "explore.frame_p50_ms"       = $(if ($isB) { 7.52 + $jit } else { 7.50 + $jit })
            "explore.frame_p99_ms"       = $(if ($isB) { 14.00 + $jit } else { 12.00 + $jit })
            "edit.block_cpu_edit_p50_ms" = $(if ($isB) { 1.01 } else { 1.00 })
            "persist.flush_close_ms"     = $(if ($isB) { 18.10 } else { 18.00 })
        }
        $art = if ($isB) { "art-cand" } else { "art-base" }
        $sha = if ($isB) { "bbb2222" } else { "aaa1111" }
        $p = Write-MultiStageFixture -Dir $abDir -Stem "r$idx-$lbl" -ArtifactId $art -GitCommit $sha -Stages $allStages -Metrics $metrics
        $abFiles.Add($p)
    }

    $abRun = Invoke-BenchAbSubprocess @(
        "-Mode", "ab", "-ThermalMode", "cold", "-OutDir", $abOut,
        "-AaBaselineToml", $aaSummaryPath,
        "-ReplayTomls", ($abFiles -join ","),
        "-ReplayLabels", ($abLabels -join ",")
    )
    Assert-Equal $abRun.exit_code 0 "multi-stage A/B with A/A baseline exits 0"
    $abSummaryPath = (Get-ChildItem -Path $abOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-True (-not [string]::IsNullOrWhiteSpace($abSummaryPath)) "A/B summary TOML generated"
    Assert-TomlNoNonFiniteTokens $abSummaryPath "A/B summary"

    $abDoc = Parse-StrictToml $abSummaryPath
    Assert-True $abDoc.ok "A/B summary parses cleanly under strict TOML v3"
    Assert-Equal (Get-TomlInt $abDoc "" "ab_schema_version") 3 "A/B ab_schema_version = 3"
    Assert-Equal (Get-TomlBool $abDoc "" "all_rounds_valid") $true "A/B all_rounds_valid = true"
    Assert-Equal (Get-TomlString $abDoc "verdict.steady.frame_p50_ms" "verdict") "equivalent" "steady.frame_p50_ms (+0.08ms inside +/-0.28ms AA ROPE) -> equivalent"
    Assert-Equal (Get-TomlString $abDoc "verdict.steady.frame_p50_ms" "rope_source") "aa_calibrated" "steady.frame_p50_ms uses aa_calibrated ROPE"
    Assert-TomlKeyNumeric $abDoc "verdict.steady.frame_p50_ms" "mean" 0.08 0.001 "steady.frame_p50_ms mean = 0.08"
    Assert-Equal (Get-TomlString $abDoc "verdict.straight.frame_p50_ms" "verdict") "improved" "straight.frame_p50_ms (-1.20ms) -> improved"
    Assert-Equal (Get-TomlString $abDoc "verdict.explore.frame_p99_ms" "verdict") "regressed" "explore.frame_p99_ms (+2.00ms) -> regressed"
    Assert-Equal (Get-TomlString $abDoc "stages.steady" "verdict") "equivalent" "stage steady summary verdict = equivalent"
    Assert-Equal (Get-TomlString $abDoc "stages.explore" "verdict") "regressed" "stage explore summary verdict = regressed"
    Assert-Equal (Get-TomlString $abDoc "overall" "verdict") "regressed" "overall verdict = regressed when explore regressed"

    Write-Host "=== 8. Negative Integration Guards (Stage Mismatch, Incomplete Pair, Inconsistent GPU, CLI Errors) ==="
    # 8a. Stage set mismatch rejected
    $misDir = Join-Path $tmpDir "mis"
    $misOut = Join-Path $tmpDir "mis-out"
    New-Item -ItemType Directory -Path $misDir -Force | Out-Null
    $mA = Write-MultiStageFixture -Dir $misDir -Stem "mA" -ArtifactId "a1" -GitCommit "111" -Stages @("warmup", "steady", "straight") -Metrics @{}
    $mB = Write-MultiStageFixture -Dir $misDir -Stem "mB" -ArtifactId "b1" -GitCommit "222" -Stages @("warmup", "steady", "explore") -Metrics @{}
    $misRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", $misOut, "-ReplayTomls", "$mA,$mB", "-ReplayLabels", "A,B")
    Assert-Equal $misRun.exit_code 1 "stage set mismatch fails with exit 1"
    $misDoc = Parse-StrictToml (Get-ChildItem -Path $misOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-Equal (Get-TomlBool $misDoc "" "all_rounds_valid") $false "stage mismatch marks all_rounds_valid=false"
    Assert-Equal (Get-TomlString $misDoc "overall" "verdict") "invalid" "stage mismatch marks overall verdict=invalid"

    # 8b. Incomplete AB pair (A, A) sets all_rounds_valid=false consistently BEFORE summary header
    $incOut = Join-Path $tmpDir "inc-out"
    $pA1 = Write-MultiStageFixture -Dir $misDir -Stem "pA1" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $pA2 = Write-MultiStageFixture -Dir $misDir -Stem "pA2" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $incRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", $incOut, "-ReplayTomls", "$pA1,$pA2", "-ReplayLabels", "A,A")
    Assert-Equal $incRun.exit_code 1 "incomplete AB pair (A,A) fails with exit 1"
    $incDoc = Parse-StrictToml (Get-ChildItem -Path $incOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-Equal (Get-TomlBool $incDoc "" "all_rounds_valid") $false "incomplete AB pair marks all_rounds_valid=false"
    Assert-Equal (Get-TomlString $incDoc "overall" "verdict") "invalid" "incomplete AB pair marks overall=invalid"

    # 8c. GPU timing missing on Round 1 (present on Round 2..4) must be flagged any_gpu_missing -> inconclusive
    $gpuDir = Join-Path $tmpDir "gpu"
    $gpuOut = Join-Path $tmpDir "gpu-out"
    New-Item -ItemType Directory -Path $gpuDir -Force | Out-Null
    $g1 = Write-MultiStageFixture -Dir $gpuDir -Stem "g1" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{} -IncludeGpu $false
    $g2 = Write-MultiStageFixture -Dir $gpuDir -Stem "g2" -ArtifactId "b1" -GitCommit "222" -Stages @("steady") -Metrics @{} -IncludeGpu $true
    $g3 = Write-MultiStageFixture -Dir $gpuDir -Stem "g3" -ArtifactId "b1" -GitCommit "222" -Stages @("steady") -Metrics @{} -IncludeGpu $true
    $g4 = Write-MultiStageFixture -Dir $gpuDir -Stem "g4" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{} -IncludeGpu $true
    $gpuRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-RopeDelta", "0.25", "-OutDir", $gpuOut, "-ReplayTomls", "$g1,$g2,$g3,$g4", "-ReplayLabels", "A,B,B,A")
    Assert-Equal $gpuRun.exit_code 0 "inconsistent GPU timing still completes cleanly"
    $gpuDoc = Parse-StrictToml (Get-ChildItem -Path $gpuOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-Equal (Get-TomlString $gpuDoc "verdict.steady.main_opaque_pass_ms" "verdict") "inconclusive" "GPU missing on Round 1 is caught and marked inconclusive"

    # 8d. CLI flag guards
    $cli1 = Invoke-BenchAbSubprocess @("-Suite", "render", "-Stages", "steady")
    Assert-Equal $cli1.exit_code 2 "-Suite and -Stages mutually exclusive (exit 2)"
    $cli2 = Invoke-BenchAbSubprocess @("-RopeDelta", "0.2", "-NoiseFloor", "0.3")
    Assert-Equal $cli2.exit_code 2 "-RopeDelta and -NoiseFloor mutually exclusive (exit 2)"
    $cli3 = Invoke-BenchAbSubprocess @("-WarmupSecs", "1.0")
    Assert-Equal $cli3.exit_code 2 "sub-floor -WarmupSecs rejected (exit 2)"
    $cli4 = Invoke-BenchAbSubprocess @("-SteadySecs", "5.0")
    Assert-Equal $cli4.exit_code 2 "sub-floor -SteadySecs rejected (exit 2)"
    $cli5 = Invoke-BenchAbSubprocess @("-Suite", "Render")
    Assert-Equal $cli5.exit_code 2 "wrong-case -Suite Render rejected (exit 2)"

    # 8e. Warmup presence mismatch (render [warmup,steady] vs custom [steady]) rejected
    $warmMisOut = Join-Path $tmpDir "warm-mis-out"
    $wmA = Write-MultiStageFixture -Dir $misDir -Stem "wmA" -ArtifactId "a1" -GitCommit "111" -Stages @("warmup", "steady") -Metrics @{}
    $wmB = Write-MultiStageFixture -Dir $misDir -Stem "wmB" -ArtifactId "b1" -GitCommit "222" -Stages @("steady") -Metrics @{}
    $wmRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", $warmMisOut, "-ReplayTomls", "$wmA,$wmB", "-ReplayLabels", "A,B")
    Assert-Equal $wmRun.exit_code 1 "render [warmup,steady] vs custom [steady] sequence mismatch rejected (exit 1)"

    # 8f. One-sided missing optional non-GPU metric (straight.gpu_geom_peak_mib) invalidates all_rounds_valid + overall + exit 1 consistently
    $optDir = Join-Path $tmpDir "opt"
    $optOut = Join-Path $tmpDir "opt-out"
    New-Item -ItemType Directory -Path $optDir -Force | Out-Null
    $o1 = Write-MultiStageFixture -Dir $optDir -Stem "o1" -ArtifactId "a1" -GitCommit "111" -Stages @("straight") -Metrics @{}
    $o2 = Write-MultiStageFixture -Dir $optDir -Stem "o2" -ArtifactId "b1" -GitCommit "222" -Stages @("straight") -Metrics @{}
    $o2Txt = (Get-Content -Path $o2 -Raw -Encoding UTF8) -replace 'gpu_geom_peak_mib = 128\.0000', ''
    [System.IO.File]::WriteAllText($o2, $o2Txt, [System.Text.Encoding]::UTF8)
    $optRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", $optOut, "-ReplayTomls", "$o1,$o2", "-ReplayLabels", "A,B")
    Assert-Equal $optRun.exit_code 1 "one-sided missing optional non-GPU metric exits 1"
    $optDoc = Parse-StrictToml (Get-ChildItem -Path $optOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-Equal (Get-TomlBool $optDoc "" "all_rounds_valid") $false "one-sided missing optional non-GPU metric marks all_rounds_valid=false"
    Assert-Equal (Get-TomlString $optDoc "overall" "verdict") "invalid" "one-sided missing optional non-GPU metric marks overall=invalid"
    $optPairsCsv = Get-Content -Path (Get-ChildItem -Path $optOut -Filter "ab-pairs-ab-*.csv" | Select-Object -First 1).FullName -Raw
    Assert-True ($optPairsCsv -match ",false,straight,") "ab-pairs CSV records pair_valid=false after optional metric invalidation"

    # 8g. Duplicate raw CSV path & build identity mismatch rejected
    $dupCsvOut = Join-Path $tmpDir "dupcsv-out"
    $dc1 = Write-MultiStageFixture -Dir $optDir -Stem "dc1" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $dc2 = Write-MultiStageFixture -Dir $optDir -Stem "dc2" -ArtifactId "b1" -GitCommit "222" -Stages @("steady") -Metrics @{}
    $dc2Txt = (Get-Content -Path $dc2 -Raw -Encoding UTF8).Replace("dc2.frames.csv", "dc1.frames.csv")
    [System.IO.File]::WriteAllText($dc2, $dc2Txt, [System.Text.Encoding]::UTF8)
    $dcRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", $dupCsvOut, "-ReplayTomls", "$dc1,$dc2", "-ReplayLabels", "A,B")
    Assert-Equal $dcRun.exit_code 1 "duplicate raw CSV path across rounds exits 1"

    $idOut = Join-Path $tmpDir "id-out"
    $id1 = Write-MultiStageFixture -Dir $optDir -Stem "id1" -ArtifactId "a1" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $id2 = Write-MultiStageFixture -Dir $optDir -Stem "id2" -ArtifactId "b1" -GitCommit "222" -Stages @("steady") -Metrics @{}
    $id3 = Write-MultiStageFixture -Dir $optDir -Stem "id3" -ArtifactId "b1" -GitCommit "222" -Stages @("steady") -Metrics @{}
    $id4 = Write-MultiStageFixture -Dir $optDir -Stem "id4" -ArtifactId "a-DIFFERENT" -GitCommit "111" -Stages @("steady") -Metrics @{}
    $idRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", $idOut, "-ReplayTomls", "$id1,$id2,$id3,$id4", "-ReplayLabels", "A,B,B,A")
    Assert-Equal $idRun.exit_code 1 "build_identity_mismatch within group A exits 1"

    # 8h. Bad/missing aa_sd in -AaBaselineToml fails closed (exit 2)
    $badAaPath = Join-Path $tmpDir "bad-aa.toml"
    $badAaTxt = (Get-Content -Path $aaSummaryPath -Raw -Encoding UTF8) -replace 'aa_sd = [0-9.]+', 'status = "missing_or_invalid_samples"'
    [System.IO.File]::WriteAllText($badAaPath, $badAaTxt, [System.Text.Encoding]::UTF8)
    $badAaRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-OutDir", (Join-Path $tmpDir "badaa-out"), "-AaBaselineToml", $badAaPath, "-ReplayTomls", ($abFiles -join ","), "-ReplayLabels", ($abLabels -join ","))
    Assert-Equal $badAaRun.exit_code 2 "AaBaselineToml with missing/invalid aa_sd fails closed (exit 2)"

    $emptyAaPath = Join-Path $tmpDir "empty-aa.toml"
    $emptyAaContent = @'
schema_version = 3
ab_schema_version = 3
mode = "aa"
suite = "render"
quality_standard = "single_strict"
thermal_mode = "cold"
total_rounds = 3
invalid_rounds = 0
all_rounds_valid = true
'@
    [System.IO.File]::WriteAllText($emptyAaPath, $emptyAaContent, [System.Text.Encoding]::UTF8)
    $emptyAaRun = Invoke-BenchAbSubprocess @("-Mode", "ab", "-ThermalMode", "cold", "-OutDir", (Join-Path $tmpDir "emptyaa-out"), "-AaBaselineToml", $emptyAaPath, "-ReplayTomls", ($abFiles -join ","), "-ReplayLabels", ($abLabels -join ","))
    Assert-Equal $emptyAaRun.exit_code 2 "AaBaselineToml with zero [aa.*] tables fails closed (exit 2)"

    # 8i. Uppercase -Mode AB / -ThermalMode Cold normalization + unit safety (-NoiseFloorMs applies ONLY to ms, NOT mib!)
    $unitDir = Join-Path $tmpDir "unit"
    $unitOut = Join-Path $tmpDir "unit-out"
    New-Item -ItemType Directory -Path $unitDir -Force | Out-Null
    $u1 = Write-MultiStageFixture -Dir $unitDir -Stem "u1" -ArtifactId "a1" -GitCommit "111" -Stages @("straight", "persist") -Metrics @{ "straight.frame_p50_ms" = 6.0; "straight.frame_p99_ms" = 9.0; "straight.gpu_geom_peak_mib" = 128.0 } -ExtraTomlTail ""
    $u2 = Write-MultiStageFixture -Dir $unitDir -Stem "u2" -ArtifactId "b1" -GitCommit "222" -Stages @("straight", "persist") -Metrics @{ "straight.frame_p50_ms" = 6.05; "straight.frame_p99_ms" = 9.05; "straight.gpu_geom_peak_mib" = 128.1 } -ExtraTomlTail ""
    $u3 = Write-MultiStageFixture -Dir $unitDir -Stem "u3" -ArtifactId "b1" -GitCommit "222" -Stages @("straight", "persist") -Metrics @{ "straight.frame_p50_ms" = 6.06; "straight.frame_p99_ms" = 9.04; "straight.gpu_geom_peak_mib" = 128.1 } -ExtraTomlTail ""
    $u4 = Write-MultiStageFixture -Dir $unitDir -Stem "u4" -ArtifactId "a1" -GitCommit "111" -Stages @("straight", "persist") -Metrics @{ "straight.frame_p50_ms" = 6.01; "straight.frame_p99_ms" = 9.01; "straight.gpu_geom_peak_mib" = 128.0 } -ExtraTomlTail ""
    foreach ($up in @($u1, $u4)) { [System.IO.File]::AppendAllText($up, "`ndb_bytes = 1048576`n", [System.Text.Encoding]::UTF8) }
    foreach ($up in @($u2, $u3)) { [System.IO.File]::AppendAllText($up, "`ndb_bytes = 1048700`n", [System.Text.Encoding]::UTF8) }
    $unitRun = Invoke-BenchAbSubprocess @("-Mode", "AB", "-ThermalMode", "Cold", "-NoiseFloorMs", "0.30", "-OutDir", $unitOut, "-ReplayTomls", "$u1,$u2,$u3,$u4", "-ReplayLabels", "A,B,B,A")
    Assert-Equal $unitRun.exit_code 0 "uppercase -Mode AB -ThermalMode Cold normalizes and runs cleanly"
    $unitDoc = Parse-StrictToml (Get-ChildItem -Path $unitOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-Equal (Get-TomlString $unitDoc "" "mode") "ab" "normalized mode written as lowercase 'ab'"
    Assert-Equal (Get-TomlString $unitDoc "" "thermal_mode") "cold" "normalized thermal_mode written as lowercase 'cold'"
    Assert-Equal (Get-TomlString $unitDoc "verdict.straight.frame_p50_ms" "rope_source") "manual_override" "-NoiseFloorMs applies to ms metric"
    Assert-Equal (Get-TomlString $unitDoc "verdict.straight.frame_p50_ms" "verdict") "equivalent" "ms metric within +/-0.30ms -> equivalent"
    Assert-Equal (Get-TomlString $unitDoc "verdict.straight.gpu_geom_peak_mib" "rope_source") "none" "-NoiseFloorMs does NOT apply to mib metric (unit safety)"
    Assert-Equal (Get-TomlString $unitDoc "verdict.persist.db_bytes" "rope_source") "none" "-NoiseFloorMs does NOT apply to bytes metric (unit safety)"

    # 8j. Explicit per-metric -MetricRopeDeltas works for non-ms units (mib/bytes) and updates top-level rope_formula
    $metricOvOut = Join-Path $tmpDir "metricov-out"
    $prevPrefOv = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $null = & $benchAbPath -Mode ab -ThermalMode cold -MetricRopeDeltas @{ "straight.gpu_geom_peak_mib" = 1.0; "persist.db_bytes" = 1024.0 } -OutDir $metricOvOut -ReplayTomls @($u1, $u2, $u3, $u4) -ReplayLabels @("A", "B", "B", "A") 2>&1
        $ovExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPrefOv
    }
    Assert-Equal $ovExit 0 "-MetricRopeDeltas explicit per-metric override exits 0"
    $ovDoc = Parse-StrictToml (Get-ChildItem -Path $metricOvOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-Equal (Get-TomlString $ovDoc "verdict.straight.gpu_geom_peak_mib" "verdict") "equivalent" "-MetricRopeDeltas +/-1.0 mib marks +0.1 mib equivalent"
    Assert-Equal (Get-TomlString $ovDoc "verdict.persist.db_bytes" "verdict") "equivalent" "-MetricRopeDeltas +/-1024 bytes marks +124 bytes equivalent"
    Assert-True ((Get-TomlString $ovDoc "" "rope_formula") -match "per_metric_overrides=2") "top-level rope_formula reflects per-metric overrides"

    Write-Host "=== 9. Live AB/BA Alternation via Real scripts/bench_runner.ps1 ==="
    $liveDir = Join-Path $tmpDir "live"
    $liveOut = Join-Path $tmpDir "live-out"
    New-Item -ItemType Directory -Path $liveDir -Force | Out-Null
    $orderLog = Join-Path $liveDir "exec-order.log"

    $buildStub = {
        param([string]$ExePath, [string]$Tag, [string]$Commit, [string]$P50, [string]$P99)
        $src = @"
using System;
using System.IO;
using System.Text;

public static class StubBin$Tag {
    public static int Main(string[] args) {
        string outPath = null;
        string artifactId = "stub-$Tag";
        for (int i = 0; i < args.Length; i++) {
            if (args[i] == "--bench-out" && i + 1 < args.Length) { outPath = args[++i]; }
            else if (args[i] == "--bench-artifact-id" && i + 1 < args.Length) { artifactId = args[++i]; }
        }
        if (string.IsNullOrEmpty(outPath)) return 11;
        string logPath = @"$orderLog";
        File.AppendAllText(logPath, "$Tag" + Environment.NewLine, Encoding.UTF8);
        string dir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string stem = Path.GetFileNameWithoutExtension(outPath);
        string csvPath = Path.Combine(dir, stem + ".frames.csv");
        var csv = new StringBuilder();
        csv.AppendLine("frame,stage,phase,dt_ms");
        for (int k = 1; k <= 5; k++) csv.AppendLine(k + ",warmup,warmup,6.0000");
        for (int k = 6; k <= 103; k++) csv.AppendLine(k + ",steady,steady,$P50");
        for (int k = 104; k <= 105; k++) csv.AppendLine(k + ",steady,steady,$P99");
        File.WriteAllText(csvPath, csv.ToString(), Encoding.UTF8);
        string escCsv = csvPath.Replace("\\", "\\\\");
        string toml =
            "schema_version = 3\n" +
            "suite = \"render\"\n" +
            "stages_requested = [\"warmup\", \"steady\"]\n" +
            "stages_completed = [\"warmup\", \"steady\"]\n" +
            "quality_standard = \"single_strict\"\n" +
            "raw_samples_path = \"" + escCsv + "\"\n\n" +
            "[validity]\n" +
            "is_valid = true\n" +
            "acceptance_eligible = true\n" +
            "all_stages_completed = true\n" +
            "termination = \"completed\"\n\n" +
            "[meta.runner]\n" +
            "artifact_id = \"" + artifactId + "\"\n" +
            "git_commit = \"$Commit\"\n\n" +
            "[stages.warmup]\nframes = 5\nwall_ms = 3100.0\n\n" +
            "[stages.steady]\nwall_ms = 10050.0\n\n" +
            "[stages.steady.metrics]\nframes = 100\n\n" +
            "[stages.steady.metrics.frame_time_ms]\n" +
            "p50_ms = $P50\n" +
            "p99_ms = $P99\n";
        File.WriteAllText(outPath, toml, Encoding.UTF8);
        return 0;
    }
}
"@
        Add-Type -TypeDefinition $src -OutputAssembly $ExePath -OutputType ConsoleApplication -Language CSharp
    }

    $binA = Join-Path $liveDir "stubA.exe"
    $binB = Join-Path $liveDir "stubB.exe"
    & $buildStub $binA "A" "aaaa111" "5.0000" "7.0000"
    & $buildStub $binB "B" "bbbb222" "4.2000" "6.9500"

    $liveRun = Invoke-BenchAbSubprocess @(
        "-Mode", "ab", "-Suite", "render", "-Pairs", "2",
        "-ThermalMode", "hot", "-CooldownSecs", "0", "-RopeDelta", "0.25",
        "-BinaryA", $binA, "-BinaryB", $binB, "-OutDir", $liveOut
    )
    Assert-Equal $liveRun.exit_code 0 "live AB/BA via bench_runner.ps1 exits 0"
    $execSeq = @(Get-Content -Path $orderLog) -join ","
    Assert-Equal $execSeq "A,B,B,A" "live orchestrator executed alternating A,B,B,A schedule"
    $liveSummaryPath = (Get-ChildItem -Path $liveOut -Filter "ab-summary-ab-*.toml" | Select-Object -First 1).FullName
    Assert-True (-not [string]::IsNullOrWhiteSpace($liveSummaryPath)) "live A/B summary TOML created"
    Assert-TomlNoNonFiniteTokens $liveSummaryPath "live A/B summary"
    $liveDoc = Parse-StrictToml $liveSummaryPath
    Assert-True $liveDoc.ok "live A/B summary parses cleanly"
    Assert-Equal (Get-TomlBool $liveDoc "" "all_rounds_valid") $true "live A/B all_rounds_valid = true"
    Assert-Equal (Get-TomlString $liveDoc "verdict.steady.frame_p50_ms" "verdict") "improved" "live steady.frame_p50_ms (-0.80ms) -> improved"
    Assert-Equal (Get-TomlString $liveDoc "verdict.steady.frame_p99_ms" "verdict") "equivalent" "live steady.frame_p99_ms (-0.05ms inside +/-0.25ms) -> equivalent"
    Assert-Equal (Get-TomlString $liveDoc "overall" "verdict") "improved" "live overall verdict = improved (improved + equivalent, zero inconclusive)"
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "Summary: $($script:Passed) passed, $($script:Failed) failed"
if ($script:Failed -gt 0) {
    exit 1
}
exit 0
