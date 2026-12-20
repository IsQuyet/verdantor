<#
.SYNOPSIS
    Self-contained PowerShell 5.1 verification tests for scripts/bench_ab.ps1 per-metric noise scale and verdict logic (ISQ-40).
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
    if ($Actual -eq $Expected) {
        $script:Passed += 1
        Write-Host "  [PASS] $Msg (got '$Actual')"
    } else {
        $script:Failed += 1
        Write-Host "  [FAIL] $Msg (expected '$Expected', got '$Actual')"
    }
}

function Assert-Approx([double]$Actual, [double]$Expected, [double]$Tol, [string]$Msg) {
    $diff = [Math]::Abs($Actual - $Expected)
    if ($diff -le $Tol) {
        $script:Passed += 1
        Write-Host ("  [PASS] {0} (got {1}, expected {2} +/- {3})" -f $Msg, $Actual.ToString("F4", $Inv), $Expected.ToString("F4", $Inv), $Tol.ToString("F4", $Inv))
    } else {
        $script:Failed += 1
        Write-Host ("  [FAIL] {0} (got {1}, expected {2} +/- {3})" -f $Msg, $Actual.ToString("F4", $Inv), $Expected.ToString("F4", $Inv), $Tol.ToString("F4", $Inv))
    }
}

function Assert-TomlNoNonFiniteTokens([string]$TomlPath, [string]$Label) {
    $raw = Get-Content -Path $TomlPath -Raw -Encoding UTF8
    $hasBareMissing = ($raw -match '(?m)=\s*MISSING\b')
    $hasBareNaN = ($raw -match '(?m)=\s*NaN\b')
    $hasBareInf = ($raw -match '(?m)=\s*[+-]?Infinity\b')
    Assert-True (-not $hasBareMissing) "$Label TOML contains no bare MISSING token"
    Assert-True (-not $hasBareNaN) "$Label TOML contains no bare NaN token"
    Assert-True (-not $hasBareInf) "$Label TOML contains no bare Infinity token"
}

function Make-DummyRounds([int]$PairCount) {
    $list = @()
    for ($i = 0; $i -lt ($PairCount * 2); $i++) {
        $list += [pscustomobject]@{ round = ($i + 1) }
    }
    return ,$list
}

function Write-BenchFixture(
    [string]$Dir,
    [string]$Stem,
    [string]$ArtifactId,
    [string]$GitCommit,
    [double]$SteadyP50,
    [double]$SteadyP99,
    [double]$MovingP50,
    [double]$MovingP99,
    [double]$SteadyOpaque,
    [double]$MovingOpaque
) {
    $tomlPath = Join-Path $Dir "$Stem.toml"
    $csvPath = Join-Path $Dir "$Stem.frames.csv"

    $csvLines = New-Object System.Collections.Generic.List[string]
    $csvLines.Add("frame,phase,dt_ms")
    for ($i = 1; $i -le 100; $i++) {
        $val = if ($i -le 98) { $SteadyP50 } else { $SteadyP99 }
        $csvLines.Add("$i,steady,$($val.ToString('F4', $Inv))")
    }
    for ($i = 1; $i -le 100; $i++) {
        $val = if ($i -le 98) { $MovingP50 } else { $MovingP99 }
        $csvLines.Add("$(100 + $i),moving,$($val.ToString('F4', $Inv))")
    }
    [System.IO.File]::WriteAllLines($csvPath, $csvLines, [System.Text.Encoding]::UTF8)

    $tomlLines = @(
        'profile = "formal"'
        ("raw_samples_path = " + (Fmt-TomlStr $csvPath))
        ''
        '[validity]'
        'is_valid = true'
        'formal_acceptance_eligible = true'
        'termination = "completed"'
        'failure_codes = "[]"'
        ''
        '[meta.runner]'
        ("artifact_id = " + (Fmt-TomlStr $ArtifactId))
        ("git_commit = " + (Fmt-TomlStr $GitCommit))
        ''
        '[steady]'
        'frames = 100'
        ''
        '[steady.frame_time_ms]'
        ("p50_ms = " + $SteadyP50.ToString('F4', $Inv))
        ("p99_ms = " + $SteadyP99.ToString('F4', $Inv))
        ''
        '[steady.gpu_pass_ms]'
        'available = true'
        'missing_reason = ""'
        ''
        '[steady.gpu_pass_ms.main_opaque_pass]'
        'samples = 100'
        ("p50_ms = " + $SteadyOpaque.ToString('F4', $Inv))
        ("p95_ms = " + ($SteadyOpaque + 0.05).ToString('F4', $Inv))
        ("mean_ms = " + $SteadyOpaque.ToString('F4', $Inv))
        ''
        '[steady.gpu_pass_ms.depth_prepass]'
        'p50_ms = 0.2500'
        ''
        '[steady.gpu_pass_ms.shadow_pass]'
        'p50_ms = 0.3500'
        ''
        '[steady.gpu_pass_ms.gpu_total]'
        ("p50_ms = " + ($SteadyOpaque + 0.60).ToString('F4', $Inv))
        ''
        '[moving]'
        'frames = 100'
        ''
        '[moving.frame_time_ms]'
        ("p50_ms = " + $MovingP50.ToString('F4', $Inv))
        ("p99_ms = " + $MovingP99.ToString('F4', $Inv))
        ''
        '[moving.gpu_pass_ms]'
        'available = true'
        'missing_reason = ""'
        ''
        '[moving.gpu_pass_ms.main_opaque_pass]'
        'samples = 100'
        ("p50_ms = " + $MovingOpaque.ToString('F4', $Inv))
        ''
        '[moving.gpu_pass_ms.gpu_total]'
        ("p50_ms = " + ($MovingOpaque + 0.50).ToString('F4', $Inv))
    )
    [System.IO.File]::WriteAllLines($tomlPath, $tomlLines, [System.Text.Encoding]::UTF8)
    return $tomlPath
}

function Invoke-BenchAbCli([string[]]$CliArgs) {
    $allArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $benchAbPath) + $CliArgs
    $prevErrPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = @()
    $code = 0
    try {
        $output = @(& powershell.exe @allArgs 2>&1 | ForEach-Object { "$_" })
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevErrPref
    }
    $summaryPath = ""
    foreach ($line in $output) {
        if ($line -match 'artifacts\s*:\s*summary=(.+?)\s+rounds_csv=') {
            $summaryPath = $Matches[1].Trim()
        }
    }
    return [pscustomobject]@{
        exit_code    = $code
        output       = $output
        summary_path = $summaryPath
    }
}

Write-Host "=== 1. Unit Tests: Dispersion, n=1 Undefined Scale, Large-df t-Tables, Non-Finite Guards ==="
$stOdd = Compute-SpreadStats ([double[]]@(3.0, 1.0, 2.0))
Assert-Approx $stOdd.mean_ms 2.0 0.0001 "odd sample mean"
Assert-Approx $stOdd.median_ms 2.0 0.0001 "odd sample median"
Assert-Approx $stOdd.mad_ms 1.0 0.0001 "odd sample MAD"
Assert-Approx $stOdd.spread_ms 2.0 0.0001 "odd sample spread"

$stEven = Compute-SpreadStats ([double[]]@(10.0, 1.0, 2.0, 3.0))
Assert-Approx $stEven.mean_ms 4.0 0.0001 "even sample mean"
Assert-Approx $stEven.median_ms 2.5 0.0001 "even sample median"
Assert-Approx $stEven.mad_ms 1.0 0.0001 "even sample MAD"

# (d) n = 1 undefined dispersion (never 0)
$stOne = Compute-SpreadStats ([double[]]@(2.5))
Assert-Equal $stOne.count 1 "n=1 count"
Assert-True ($null -eq $stOne.stddev_ms) "n=1 stddev_ms is null"
Assert-True ($null -eq $stOne.spread_ms) "n=1 spread_ms is null"
Assert-True ($null -eq $stOne.mad_ms) "n=1 mad_ms is null"
Assert-True ($null -eq $stOne.robust_sigma_ms) "n=1 robust_sigma_ms is null"

$r1 = Make-DummyRounds 1
$eval1P = Evaluate-AbMetric "steady_p50_ms" $false $r1 ([double[]]@(2.0)) 0.0 $false $false ([double[]]@(6.0)) ([double[]]@(8.0)) "none"
Assert-Equal $eval1P.verdict "undecided_within_noise" "n=1 yields undecided_within_noise"
Assert-True ($null -eq $eval1P.sample_noise_scale_ms) "n=1 sample_noise_scale_ms is null (never 0)"
Assert-True ($null -eq $eval1P.ci95_low_ms) "n=1 ci95_low_ms is null"
Assert-True ($null -eq $eval1P.t_stat) "n=1 t_stat is null"
Assert-Equal (Fmt-Num $eval1P.sample_noise_scale_ms 3) "N/A" "n=1 sample_noise_scale_ms renders N/A"

# (e) Large-df t-critical checks for 95% and 90%
Assert-Approx (Get-TCrit95 25) 2.060 0.0005 "t95(df=25) == 2.060"
Assert-Approx (Get-TCrit95 30) 2.042 0.0005 "t95(df=30) == 2.042"
Assert-Approx (Get-TCrit95 40) 2.021 0.0005 "t95(df=40) == 2.021"
Assert-Approx (Get-TCrit95 60) 2.000 0.0005 "t95(df=60) == 2.000"
Assert-Approx (Get-TCrit95 120) 1.980 0.0005 "t95(df=120) == 1.980"
Assert-True ((Get-TCrit95 50) -gt 2.000 -and (Get-TCrit95 50) -lt 2.021) "t95(df=50) interpolates between df=40 and df=60"
Assert-True ((Get-TCrit95 25) -gt (Get-TCrit95 30) -and (Get-TCrit95 30) -gt (Get-TCrit95 40) -and (Get-TCrit95 40) -gt (Get-TCrit95 60) -and (Get-TCrit95 60) -gt (Get-TCrit95 120) -and (Get-TCrit95 120) -gt 1.960) "t95 strictly monotonic across df=25..inf"

Assert-Approx (Get-TCrit90 25) 1.708 0.0005 "t90(df=25) == 1.708"
Assert-Approx (Get-TCrit90 30) 1.697 0.0005 "t90(df=30) == 1.697"
Assert-Approx (Get-TCrit90 40) 1.684 0.0005 "t90(df=40) == 1.684"
Assert-Approx (Get-TCrit90 60) 1.671 0.0005 "t90(df=60) == 1.671"
Assert-Approx (Get-TCrit90 120) 1.658 0.0005 "t90(df=120) == 1.658"
Assert-True ((Get-TCrit90 50) -gt 1.671 -and (Get-TCrit90 50) -lt 1.684) "t90(df=50) interpolates between df=40 and df=60"
Assert-True ((Get-TCrit90 25) -gt (Get-TCrit90 30) -and (Get-TCrit90 30) -gt (Get-TCrit90 40) -and (Get-TCrit90 40) -gt (Get-TCrit90 60) -and (Get-TCrit90 60) -gt (Get-TCrit90 120) -and (Get-TCrit90 120) -gt 1.645) "t90 strictly monotonic across df=25..inf"

# (g) Non-finite guards in Fmt-Num and Add-TomlNumIfFinite
Assert-Equal (Fmt-Num $null 4) "N/A" "Fmt-Num null returns N/A"
Assert-Equal (Fmt-Num ([double]::NaN) 4) "N/A" "Fmt-Num NaN returns N/A"
Assert-Equal (Fmt-Num ([double]::PositiveInfinity) 4) "N/A" "Fmt-Num +Inf returns N/A"
Assert-Equal (Fmt-Num ([double]::NegativeInfinity) 4) "N/A" "Fmt-Num -Inf returns N/A"
$probeLines = New-Object System.Collections.Generic.List[string]
Add-TomlNumIfFinite $probeLines "nan_k" ([double]::NaN) 4
Add-TomlNumIfFinite $probeLines "inf_k" ([double]::PositiveInfinity) 4
Add-TomlNumIfFinite $probeLines "null_k" $null 4
Add-TomlNumIfFinite $probeLines "ok_k" 1.25 4
Assert-Equal $probeLines.Count 1 "Add-TomlNumIfFinite omits null/NaN/Inf entries"
Assert-Equal $probeLines[0] "ok_k = 1.2500" "Add-TomlNumIfFinite emits finite number cleanly"

# Verify dead -TargetDeltaMs parameter was removed from bench_ab.ps1
$cmdInfo = Get-Command $benchAbPath
Assert-True (-not $cmdInfo.Parameters.ContainsKey("TargetDeltaMs")) "dead -TargetDeltaMs parameter removed from bench_ab.ps1"

Write-Host ""
Write-Host "=== 2. Unit Tests: Low-Noise Metric Small Shift & Noise Floor Source Isolation ==="
$r3 = Make-DummyRounds 3
# (a) Low-noise GPU pass A/A = 0.006 ms with [+0.039, +0.040, +0.041] MUST report regressed (no hardcoded 0.05 ms practical floor!)
$evalGpuSmallReg = Evaluate-AbMetric "moving_main_opaque_pass_ms" $true $r3 ([double[]]@(0.039, 0.040, 0.041)) 0.006 $false $false ([double[]]@(1.330, 1.330, 1.330)) ([double[]]@(1.369, 1.370, 1.371)) "aa_calibrated"
Assert-Equal $evalGpuSmallReg.verdict "regressed" "low-noise GPU pass +0.040 ms vs 0.006 ms A/A floor is regressed (not swallowed)"
Assert-Equal $evalGpuSmallReg.noise_floor_source "aa_calibrated" "GPU pass records noise_floor_source=aa_calibrated"
Assert-Approx $evalGpuSmallReg.effective_noise_floor_ms 0.006 0.0001 "GPU pass effective_noise_floor_ms == 0.006"
Assert-Approx $evalGpuSmallReg.mean_delta_ms 0.040 0.0001 "GPU pass mean_delta_ms == 0.040"
Assert-Approx $evalGpuSmallReg.median_delta_ms 0.040 0.0001 "GPU pass median_delta_ms == 0.040"

# Symmetric low-noise GPU pass improvement [-0.039, -0.040, -0.041] vs 0.006 ms A/A floor
$evalGpuSmallImp = Evaluate-AbMetric "moving_main_opaque_pass_ms" $true $r3 ([double[]]@(-0.039, -0.040, -0.041)) 0.006 $false $false ([double[]]@(1.330, 1.330, 1.330)) ([double[]]@(1.291, 1.290, 1.289)) "aa_calibrated"
Assert-Equal $evalGpuSmallImp.verdict "improved" "low-noise GPU pass -0.040 ms vs 0.006 ms A/A floor is improved"

# Uncalibrated low-noise steady_p50_ms (+0.15 ms real shift)
$evalP50Shift = Evaluate-AbMetric "steady_p50_ms" $false $r3 ([double[]]@(0.145, 0.150, 0.155)) 0.0 $false $false ([double[]]@(6.0, 6.0, 6.0)) ([double[]]@(6.145, 6.150, 6.155)) "none"
Assert-Equal $evalP50Shift.verdict "regressed" "uncalibrated low-noise steady_p50_ms +0.15 ms shift is regressed"
Assert-Equal $evalP50Shift.noise_floor_source "none" "uncalibrated metric reports noise_floor_source=none"

# Manual override without explicit source never impersonates aa_calibrated
$evalManualDefault = Evaluate-AbMetric "steady_p50_ms" $false $r3 ([double[]]@(0.145, 0.150, 0.155)) 0.05 $false $false
Assert-Equal $evalManualDefault.noise_floor_source "manual_override" "unspecified positive floor defaults to manual_override (never aa_calibrated)"

Write-Host ""
Write-Host "=== 3. Unit Tests: High-Noise Metric, Mixed-Sign Strong Regression & IEEE-754 Boundary ==="
# Flagship moving_p99_ms with A/A = 0.80 ms and +2.4 ms regression
$evalHighNoiseReg = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(2.1, 2.4, 2.7)) 0.80 $false $false ([double[]]@(11.8, 12.0, 12.2)) ([double[]]@(13.9, 14.4, 14.9)) "aa_calibrated"
Assert-Equal $evalHighNoiseReg.verdict "regressed" "moving_p99_ms with A/A noise 0.80 ms and +2.4 ms shift is regressed"
Assert-Equal $evalHighNoiseReg.direction_mixed $false "unanimous regression reports direction_mixed=false"

# (b) n = 5 mixed-sign strong regression [-0.1, 4, 4, 4, 4] with floor 0.8 -> regressed with direction_mixed = true
$r5 = Make-DummyRounds 5
$evalMixedStrongReg = Evaluate-AbMetric "moving_p99_ms" $false $r5 ([double[]]@(-0.1, 4.0, 4.0, 4.0, 4.0)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0, 12.0, 12.0)) ([double[]]@(11.9, 16.0, 16.0, 16.0, 16.0)) "aa_calibrated"
Assert-Equal $evalMixedStrongReg.verdict "regressed" "n=5 mixed-sign [-0.1,4,4,4,4] with floor 0.8 reports regressed"
Assert-Equal $evalMixedStrongReg.direction_mixed $true "n=5 mixed-sign regression sets direction_mixed=true"
Assert-Approx $evalMixedStrongReg.mean_delta_ms 3.18 0.0001 "n=5 mixed-sign mean_delta_ms == 3.18"
Assert-Approx $evalMixedStrongReg.median_delta_ms 4.00 0.0001 "n=5 mixed-sign median_delta_ms == 4.00"
Assert-True ($evalMixedStrongReg.ci95_low_ms -gt 0.80) "n=5 mixed-sign 95% CI low > 0.80"

# Symmetric n = 5 mixed-sign strong improvement [+0.1, -4, -4, -4, -4] with floor 0.8 -> improved
$evalMixedStrongImp = Evaluate-AbMetric "moving_p99_ms" $false $r5 ([double[]]@(0.1, -4.0, -4.0, -4.0, -4.0)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0, 12.0, 12.0)) ([double[]]@(12.1, 8.0, 8.0, 8.0, 8.0)) "aa_calibrated"
Assert-Equal $evalMixedStrongImp.verdict "improved" "n=5 mixed-sign [+0.1,-4,-4,-4,-4] with floor 0.8 reports improved"
Assert-Equal $evalMixedStrongImp.direction_mixed $true "n=5 mixed-sign improvement sets direction_mixed=true"

# Weak mixed-sign where CI does not clear floor [-0.1, 1.5, 1.5, 1.5, 1.5] vs floor 0.8 -> undecided_within_noise
$evalMixedWeak = Evaluate-AbMetric "moving_p99_ms" $false $r5 ([double[]]@(-0.1, 1.5, 1.5, 1.5, 1.5)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0, 12.0, 12.0)) ([double[]]@(11.9, 13.5, 13.5, 13.5, 13.5)) "aa_calibrated"
Assert-Equal $evalMixedWeak.verdict "undecided_within_noise" "n=5 mixed-sign whose 95% CI does not clear floor 0.8 stays undecided_within_noise"
Assert-Equal $evalMixedWeak.direction_mixed $true "weak mixed-sign still records direction_mixed=true"

# Bimodal n = 11 where entire 95% CI clears floor 0.8 despite |median| = 0.7 <= 0.8 (positive & negated mirror)
$r11 = Make-DummyRounds 11
$base11 = [double[]]@(12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0)
$deltasBimodalPos = [double[]]@(-0.1, 0.7, 0.7, 0.7, 0.7, 0.7, 4.0, 4.0, 4.0, 4.0, 4.0)
$candBimodalPos = [double[]]@($deltasBimodalPos | ForEach-Object { 12.0 + $_ })
$evalBimodalPos = Evaluate-AbMetric "moving_p99_ms" $false $r11 $deltasBimodalPos 0.80 $false $false $base11 $candBimodalPos "aa_calibrated"
Assert-Equal $evalBimodalPos.verdict "regressed" "n=11 bimodal [-0.1,0.7*5,4*5] with 95% CI > 0.8 reports regressed despite median=0.7"
Assert-Equal $evalBimodalPos.direction_mixed $true "n=11 bimodal regression sets direction_mixed=true"
Assert-Approx $evalBimodalPos.median_delta_ms 0.70 0.0001 "n=11 bimodal regression median_delta_ms == 0.70"
Assert-True ($null -ne $evalBimodalPos.ci95_low_ms -and $evalBimodalPos.ci95_low_ms -gt 0.80) "n=11 bimodal regression 95% CI low > 0.80"

$deltasBimodalNeg = [double[]]@(0.1, -0.7, -0.7, -0.7, -0.7, -0.7, -4.0, -4.0, -4.0, -4.0, -4.0)
$candBimodalNeg = [double[]]@($deltasBimodalNeg | ForEach-Object { 12.0 + $_ })
$evalBimodalNeg = Evaluate-AbMetric "moving_p99_ms" $false $r11 $deltasBimodalNeg 0.80 $false $false $base11 $candBimodalNeg "aa_calibrated"
Assert-Equal $evalBimodalNeg.verdict "improved" "n=11 bimodal [0.1,-0.7*5,-4*5] with 95% CI < -0.8 reports improved despite median=-0.7"
Assert-Equal $evalBimodalNeg.direction_mixed $true "n=11 bimodal improvement sets direction_mixed=true"
Assert-Approx $evalBimodalNeg.median_delta_ms -0.70 0.0001 "n=11 bimodal improvement median_delta_ms == -0.70"
Assert-True ($null -ne $evalBimodalNeg.ci95_high_ms -and $evalBimodalNeg.ci95_high_ms -lt -0.80) "n=11 bimodal improvement 95% CI high < -0.80"

# (c) IEEE-754 floating-point boundary: 12.8 - 12.0 = 0.8000000000000007 against floor 0.8000 -> undecided_within_noise
$ieeeDelta = [double](12.8 - 12.0)
Assert-True ($ieeeDelta -gt 0.8) "sanity: IEEE-754 12.8 - 12.0 exceeds 0.8 in raw double"
$evalIeeeBoundary = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@($ieeeDelta, $ieeeDelta, $ieeeDelta)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0)) ([double[]]@(12.8, 12.8, 12.8)) "aa_calibrated"
Assert-Equal $evalIeeeBoundary.verdict "undecided_within_noise" "IEEE-754 boundary 12.0->12.8 against floor 0.80 stays undecided_within_noise"

# Small-sample warning_regressed tier (n=2, unanimous min > floor + eps AND tStat > tCrit90), independent of floor source
$r2 = Make-DummyRounds 2
$evalWarnAa = Evaluate-AbMetric "moving_p99_ms" $false $r2 ([double[]]@(2.2, 2.8)) 0.80 $false $false ([double[]]@(11.8, 12.2)) ([double[]]@(14.0, 15.0)) "aa_calibrated"
Assert-Equal $evalWarnAa.verdict "warning_regressed" "n=2 unanimous large regression with aa_calibrated floor raises warning_regressed"
$evalWarnManual = Evaluate-AbMetric "moving_p99_ms" $false $r2 ([double[]]@(2.2, 2.8)) 0.80 $false $false ([double[]]@(11.8, 12.2)) ([double[]]@(14.0, 15.0)) "manual_override"
Assert-Equal $evalWarnManual.verdict "warning_regressed" "n=2 unanimous large regression with manual_override floor raises identical warning_regressed"
Assert-Equal $evalWarnManual.noise_floor_source "manual_override" "manual_override source preserved on warning_regressed"

# Change within A/A noise band (+0.50 ms vs 0.80 ms) stays undecided_within_noise
$evalWithin = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(0.40, 0.50, 0.60)) 0.80 $false $false ([double[]]@(11.8, 12.0, 12.2)) ([double[]]@(12.2, 12.5, 12.8)) "aa_calibrated"
Assert-Equal $evalWithin.verdict "undecided_within_noise" "moving_p99_ms +0.50 ms change within 0.80 ms A/A floor stays undecided_within_noise"

# Single-pair outlier spike [0.2, 0.3, 4.0] with 0.80 ms floor -> undecided_within_noise
$evalSpike = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(0.2, 0.3, 4.0)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0)) ([double[]]@(12.2, 12.3, 16.0)) "aa_calibrated"
Assert-Equal $evalSpike.verdict "undecided_within_noise" "single-pair outlier spike protected by median and CI"

# Uncalibrated 2-pair noisy jitter [0.5, 1.5] (t=2.0 < t90=6.314) -> undecided_within_noise
$evalNoisy2P = Evaluate-AbMetric "moving_p99_ms" $false $r2 ([double[]]@(0.5, 1.5)) 0.0 $false $false ([double[]]@(12.0, 12.0)) ([double[]]@(12.5, 13.5)) "none"
Assert-Equal $evalNoisy2P.verdict "undecided_within_noise" "uncalibrated noisy 2-pair jitter stays undecided_within_noise"

Write-Host ""
Write-Host "=== 4. Unit Tests: Zero-Diff & Fail-Closed Invariants ==="
$evalZero3 = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(0.0, 0.0, 0.0)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0)) ([double[]]@(12.0, 12.0, 12.0)) "aa_calibrated"
Assert-Equal $evalZero3.verdict "undecided_within_noise" "zero-diff 3-pair moving_p99_ms reports undecided_within_noise"
Assert-True ($null -ne $evalZero3.mean_delta_ms) "zero-diff mean_delta_ms is non-null"
Assert-True ($null -ne $evalZero3.median_delta_ms) "zero-diff median_delta_ms is non-null"
Assert-True ($null -ne $evalZero3.sample_noise_scale_ms) "zero-diff sample_noise_scale_ms is non-null"
Assert-Approx $evalZero3.mean_delta_ms 0.0 0.0001 "zero-diff mean_delta_ms == 0"
Assert-Approx $evalZero3.median_delta_ms 0.0 0.0001 "zero-diff median_delta_ms == 0"
Assert-Approx $evalZero3.sample_noise_scale_ms 0.0 0.0001 "zero-diff sample_noise_scale_ms == 0"

$evalInvalid = Evaluate-AbMetric "steady_p50_ms" $false $r3 ([double[]]@(2.0, 2.0, 2.0)) 0.0 $true $false
Assert-Equal $evalInvalid.verdict "invalid" "invalid round still yields invalid verdict"

$evalMissingGpu = Evaluate-AbMetric "main_opaque_pass_ms" $true $r3 ([double[]]@(2.0, 2.0, 2.0)) 0.0 $false $true
Assert-Equal $evalMissingGpu.verdict "undecided_missing_gpu_pass" "missing GPU pass still yields undecided_missing_gpu_pass"

Write-Host ""
Write-Host "=== 5. End-to-End CLI Replay Tests ==="
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("verdantor-bench-ab-test-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
try {
    # 5a. A/A calibration (moving_p99_ms spread = 0.80 ms, moving_main_opaque_pass_ms spread = 0.006 ms)
    $aaDir = Join-Path $tmpRoot "aa"
    $aaOut = Join-Path $tmpRoot "out-aa"
    New-Item -ItemType Directory -Path $aaDir -Force | Out-Null
    $aa1 = Write-BenchFixture $aaDir "aa-1" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 11.60 1.680 1.327
    $aa2 = Write-BenchFixture $aaDir "aa-2" "sha256:aaa:bytes=100" "1111111" 6.04 8.20 7.05 12.00 1.700 1.330
    $aa3 = Write-BenchFixture $aaDir "aa-3" "sha256:aaa:bytes=100" "1111111" 6.08 8.40 7.10 12.40 1.720 1.333

    $aaRes = Invoke-BenchAbCli @("-Mode", "aa", "-Profile", "formal", "-ThermalMode", "cold", "-OutDir", $aaOut, "-ReplayTomls", "$aa1,$aa2,$aa3")
    Assert-Equal $aaRes.exit_code 0 "E2E AA replay exits 0"
    Assert-True (-not [string]::IsNullOrWhiteSpace($aaRes.summary_path) -and (Test-Path $aaRes.summary_path)) "E2E AA summary TOML created"
    Assert-TomlNoNonFiniteTokens $aaRes.summary_path "E2E AA"
    $aaMap = Parse-FlatToml $aaRes.summary_path
    Assert-Equal ([int]$aaMap["schema_version"]) 2 "E2E AA schema_version == 2"
    Assert-Equal ([int]$aaMap["ab_schema_version"]) 2 "E2E AA ab_schema_version == 2"
    Assert-True (-not $aaMap.ContainsKey("target_delta_ms")) "E2E AA omits removed target_delta_ms"
    Assert-Equal $aaMap["all_rounds_valid"] $true "E2E AA all_rounds_valid = true"
    Assert-Approx ([double]$aaMap["aa.moving_p99_ms.spread_ms"]) 0.80 0.001 "E2E AA moving_p99_ms spread_ms == 0.80"
    Assert-Approx ([double]$aaMap["aa.moving_main_opaque_pass_ms.spread_ms"]) 0.006 0.0005 "E2E AA moving_main_opaque_pass_ms spread_ms == 0.006"

    # 5b. E2E AB (3 pairs, AB/BA/AB) with A/A calibration:
    #   - moving_p99_ms: +2.4 ms regression vs 0.80 ms A/A floor -> regressed
    #   - moving_main_opaque_pass_ms: +0.040 ms ([0.039, 0.040, 0.041]) vs 0.006 ms A/A floor -> regressed
    #   - steady_p99_ms: +0.20 ms within 0.40 ms A/A floor -> undecided_within_noise
    #   - steady_p50_ms: 0.00 ms identical -> undecided_within_noise
    $abDir = Join-Path $tmpRoot "ab-mixed"
    $abOut = Join-Path $tmpRoot "out-ab-mixed"
    New-Item -ItemType Directory -Path $abDir -Force | Out-Null
    $p1a = Write-BenchFixture $abDir "p1-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.10 7.00 11.80 1.70 1.330
    $p1b = Write-BenchFixture $abDir "p1-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.30 7.05 13.90 1.84 1.369
    $p2b = Write-BenchFixture $abDir "p2-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.35 7.02 14.40 1.85 1.370
    $p2a = Write-BenchFixture $abDir "p2-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.15 7.00 12.00 1.70 1.330
    $p3a = Write-BenchFixture $abDir "p3-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.20 7.00 12.20 1.70 1.330
    $p3b = Write-BenchFixture $abDir "p3-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.40 7.04 14.90 1.86 1.371

    $abRes = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-AaBaselineToml", $aaRes.summary_path,
        "-OutDir", $abOut,
        "-ReplayTomls", "$p1a,$p1b,$p2b,$p2a,$p3a,$p3b",
        "-ReplayLabels", "A,B,B,A,A,B"
    )
    Assert-Equal $abRes.exit_code 0 "E2E AB calibrated replay exits 0"
    Assert-TomlNoNonFiniteTokens $abRes.summary_path "E2E AB calibrated"
    $abMap = Parse-FlatToml $abRes.summary_path
    Assert-Equal ([int]$abMap["ab_schema_version"]) 2 "E2E AB ab_schema_version == 2"
    Assert-True (-not $abMap.ContainsKey("target_delta_ms")) "E2E AB omits removed target_delta_ms"
    Assert-True (-not $abMap.ContainsKey("verdict.moving_p99_ms.practical_floor_ms")) "E2E AB omits removed practical_floor_ms"
    Assert-Equal $abMap["verdict.moving_p99_ms.verdict"] "regressed" "E2E AB moving_p99_ms (+2.4 ms vs 0.80 ms A/A) is regressed"
    Assert-Equal $abMap["verdict.moving_p99_ms.noise_floor_source"] "aa_calibrated" "E2E AB moving_p99_ms noise_floor_source == aa_calibrated"
    Assert-Equal $abMap["verdict.moving_main_opaque_pass_ms.verdict"] "regressed" "E2E AB moving_main_opaque_pass_ms (+0.040 ms vs 0.006 ms A/A) is regressed"
    Assert-Equal $abMap["verdict.moving_main_opaque_pass_ms.noise_floor_source"] "aa_calibrated" "E2E AB moving_main_opaque_pass_ms noise_floor_source == aa_calibrated"
    Assert-Equal $abMap["verdict.steady_p99_ms.verdict"] "undecided_within_noise" "E2E AB steady_p99_ms (+0.20 ms within 0.40 ms A/A) is undecided_within_noise"
    Assert-Equal $abMap["verdict.steady_p50_ms.verdict"] "undecided_within_noise" "E2E AB steady_p50_ms (0.00 ms) is undecided_within_noise"

    # 5c. (f) E2E AB zero-diff using IDENTICAL artifact identity across A and B and real parsed non-zero metrics
    $zeroDir = Join-Path $tmpRoot "ab-zero-same-artifact"
    $zeroOut = Join-Path $tmpRoot "out-ab-zero-same-artifact"
    New-Item -ItemType Directory -Path $zeroDir -Force | Out-Null
    $z1a = Write-BenchFixture $zeroDir "z1-a" "sha256:samebin:bytes=2048" "97b8a6b" 6.12 8.45 7.23 12.34 1.71 1.34
    $z1b = Write-BenchFixture $zeroDir "z1-b" "sha256:samebin:bytes=2048" "97b8a6b" 6.12 8.45 7.23 12.34 1.71 1.34
    $z2b = Write-BenchFixture $zeroDir "z2-b" "sha256:samebin:bytes=2048" "97b8a6b" 6.12 8.45 7.23 12.34 1.71 1.34
    $z2a = Write-BenchFixture $zeroDir "z2-a" "sha256:samebin:bytes=2048" "97b8a6b" 6.12 8.45 7.23 12.34 1.71 1.34
    $z3a = Write-BenchFixture $zeroDir "z3-a" "sha256:samebin:bytes=2048" "97b8a6b" 6.12 8.45 7.23 12.34 1.71 1.34
    $z3b = Write-BenchFixture $zeroDir "z3-b" "sha256:samebin:bytes=2048" "97b8a6b" 6.12 8.45 7.23 12.34 1.71 1.34

    $zeroRes = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-OutDir", $zeroOut,
        "-ReplayTomls", "$z1a,$z1b,$z2b,$z2a,$z3a,$z3b",
        "-ReplayLabels", "A,B,B,A,A,B"
    )
    Assert-Equal $zeroRes.exit_code 0 "E2E zero-diff identical-artifact replay exits 0"
    Assert-TomlNoNonFiniteTokens $zeroRes.summary_path "E2E zero-diff"
    $zeroMap = Parse-FlatToml $zeroRes.summary_path
    $expectedBaselines = @{
        "steady_p50_ms"              = 6.12
        "steady_p99_ms"              = 8.45
        "moving_p50_ms"              = 7.23
        "moving_p99_ms"              = 12.34
        "main_opaque_pass_ms"        = 1.71
        "moving_main_opaque_pass_ms" = 1.34
    }
    foreach ($m in @("steady_p50_ms", "steady_p99_ms", "moving_p50_ms", "moving_p99_ms", "main_opaque_pass_ms", "moving_main_opaque_pass_ms")) {
        Assert-Equal $zeroMap["verdict.$m.verdict"] "undecided_within_noise" "E2E zero-diff $m reports undecided_within_noise"
        Assert-True ($zeroMap.ContainsKey("verdict.$m.baseline_median_ms") -and $null -ne $zeroMap["verdict.$m.baseline_median_ms"]) "E2E zero-diff $m baseline_median_ms key present and non-null"
        Assert-True ($zeroMap.ContainsKey("verdict.$m.candidate_median_ms") -and $null -ne $zeroMap["verdict.$m.candidate_median_ms"]) "E2E zero-diff $m candidate_median_ms key present and non-null"
        Assert-True ($zeroMap.ContainsKey("verdict.$m.mean_delta_ms") -and $null -ne $zeroMap["verdict.$m.mean_delta_ms"]) "E2E zero-diff $m mean_delta_ms key present and non-null"
        Assert-True ($zeroMap.ContainsKey("verdict.$m.sample_noise_scale_ms") -and $null -ne $zeroMap["verdict.$m.sample_noise_scale_ms"]) "E2E zero-diff $m sample_noise_scale_ms key present and non-null"
        Assert-Approx ([double]$zeroMap["verdict.$m.baseline_median_ms"]) $expectedBaselines[$m] 0.001 "E2E zero-diff $m parsed real non-zero baseline_median_ms"
        Assert-Approx ([double]$zeroMap["verdict.$m.candidate_median_ms"]) $expectedBaselines[$m] 0.001 "E2E zero-diff $m parsed real non-zero candidate_median_ms"
        Assert-Approx ([double]$zeroMap["verdict.$m.mean_delta_ms"]) 0.0 0.0001 "E2E zero-diff $m mean_delta_ms == 0"
        Assert-Approx ([double]$zeroMap["verdict.$m.sample_noise_scale_ms"]) 0.0 0.0001 "E2E zero-diff $m sample_noise_scale_ms == 0"
    }

    # 5d. (c)+(g) E2E IEEE-754 boundary (12.0 -> 12.8 vs manual -NoiseFloorMs 0.8) + zero-variance non-zero shift (t_stat=+Inf omitted from TOML)
    $edgeDir = Join-Path $tmpRoot "ab-ieee-inf"
    $edgeOut = Join-Path $tmpRoot "out-ab-ieee-inf"
    New-Item -ItemType Directory -Path $edgeDir -Force | Out-Null
    $e1a = Write-BenchFixture $edgeDir "e1-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 12.00 1.70 1.33
    $e1b = Write-BenchFixture $edgeDir "e1-b" "sha256:bbb:bytes=100" "2222222" 7.50 8.00 7.00 12.80 1.70 1.33
    $e2b = Write-BenchFixture $edgeDir "e2-b" "sha256:bbb:bytes=100" "2222222" 7.50 8.00 7.00 12.80 1.70 1.33
    $e2a = Write-BenchFixture $edgeDir "e2-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 12.00 1.70 1.33
    $e3a = Write-BenchFixture $edgeDir "e3-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 12.00 1.70 1.33
    $e3b = Write-BenchFixture $edgeDir "e3-b" "sha256:bbb:bytes=100" "2222222" 7.50 8.00 7.00 12.80 1.70 1.33

    $edgeRes = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-NoiseFloorMs", "0.8",
        "-OutDir", $edgeOut,
        "-ReplayTomls", "$e1a,$e1b,$e2b,$e2a,$e3a,$e3b",
        "-ReplayLabels", "A,B,B,A,A,B"
    )
    Assert-Equal $edgeRes.exit_code 0 "E2E IEEE-754 + zero-variance replay exits 0"
    Assert-TomlNoNonFiniteTokens $edgeRes.summary_path "E2E IEEE-754 + zero-variance"
    $edgeMap = Parse-FlatToml $edgeRes.summary_path
    Assert-Equal $edgeMap["verdict.moving_p99_ms.verdict"] "undecided_within_noise" "E2E IEEE-754 12.0->12.8 vs 0.8 floor stays undecided_within_noise"
    Assert-Equal $edgeMap["verdict.moving_p99_ms.noise_floor_source"] "manual_override" "E2E manual -NoiseFloorMs sets noise_floor_source=manual_override"
    Assert-Equal $edgeMap["verdict.steady_p50_ms.verdict"] "regressed" "E2E zero-variance +1.5 ms shift vs 0.8 floor reports regressed"
    Assert-True (-not $edgeMap.ContainsKey("verdict.steady_p50_ms.t_stat")) "E2E zero-variance infinite t_stat omitted cleanly from TOML"

    # 5e. (d)+(g) E2E n=1 pair: sample_noise_scale_ms omitted in TOML (never 0 or MISSING) and rendered N/A in stdout
    $oneDir = Join-Path $tmpRoot "ab-1pair"
    $oneOut = Join-Path $tmpRoot "out-ab-1pair"
    New-Item -ItemType Directory -Path $oneDir -Force | Out-Null
    $o1a = Write-BenchFixture $oneDir "o1-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 12.00 1.70 1.33
    $o1b = Write-BenchFixture $oneDir "o1-b" "sha256:bbb:bytes=100" "2222222" 7.00 9.00 8.00 14.00 1.90 1.50

    $oneRes = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-OutDir", $oneOut,
        "-ReplayTomls", "$o1a,$o1b",
        "-ReplayLabels", "A,B"
    )
    Assert-Equal $oneRes.exit_code 0 "E2E n=1 replay exits 0"
    Assert-TomlNoNonFiniteTokens $oneRes.summary_path "E2E n=1"
    $oneMap = Parse-FlatToml $oneRes.summary_path
    Assert-Equal $oneMap["verdict.moving_p99_ms.verdict"] "undecided_within_noise" "E2E n=1 moving_p99_ms is undecided_within_noise"
    Assert-True (-not $oneMap.ContainsKey("verdict.moving_p99_ms.sample_noise_scale_ms")) "E2E n=1 omits undefined sample_noise_scale_ms from TOML"
    Assert-True (($oneRes.output -join "`n") -match 'noise=N/A') "E2E n=1 renders noise=N/A on stdout"

    # 5f. (b) E2E n=5 mixed-sign strong regression [-0.1, 4, 4, 4, 4] with A/A floor 0.80 ms
    $m5Dir = Join-Path $tmpRoot "ab-5pair-mixed"
    $m5Out = Join-Path $tmpRoot "out-ab-5pair-mixed"
    New-Item -ItemType Directory -Path $m5Dir -Force | Out-Null
    $m5Deltas = @(-0.1, 4.0, 4.0, 4.0, 4.0)
    $m5Tomls = @()
    $m5Labels = @()
    for ($p = 0; $p -lt 5; $p++) {
        $fa = Write-BenchFixture $m5Dir "m$p-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 12.00 1.70 1.33
        $fb = Write-BenchFixture $m5Dir "m$p-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.00 7.00 (12.00 + $m5Deltas[$p]) 1.70 1.33
        if (($p % 2) -eq 0) {
            $m5Tomls += $fa; $m5Tomls += $fb
            $m5Labels += "A"; $m5Labels += "B"
        } else {
            $m5Tomls += $fb; $m5Tomls += $fa
            $m5Labels += "B"; $m5Labels += "A"
        }
    }
    $m5Res = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-AaBaselineToml", $aaRes.summary_path,
        "-OutDir", $m5Out,
        "-ReplayTomls", ($m5Tomls -join ","),
        "-ReplayLabels", ($m5Labels -join ",")
    )
    Assert-Equal $m5Res.exit_code 0 "E2E n=5 mixed-sign replay exits 0"
    Assert-TomlNoNonFiniteTokens $m5Res.summary_path "E2E n=5 mixed-sign"
    $m5Map = Parse-FlatToml $m5Res.summary_path
    Assert-Equal $m5Map["verdict.moving_p99_ms.verdict"] "regressed" "E2E n=5 mixed-sign [-0.1,4,4,4,4] reports regressed"
    Assert-Equal $m5Map["verdict.moving_p99_ms.direction_mixed"] $true "E2E n=5 mixed-sign sets direction_mixed=true in TOML"
} finally {
    if (Test-Path $tmpRoot) {
        Remove-Item -Path $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "=== Summary: passed=$($script:Passed) failed=$($script:Failed) ==="
if ($script:Failed -gt 0) {
    exit 1
}
exit 0
