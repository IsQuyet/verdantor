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

Write-Host "=== 1. Unit Tests: Dispersion & Metric Noise Profiles ==="
$stOdd = Compute-SpreadStats ([double[]]@(3.0, 1.0, 2.0))
Assert-Approx $stOdd.mean_ms 2.0 0.0001 "odd sample mean"
Assert-Approx $stOdd.median_ms 2.0 0.0001 "odd sample median"
Assert-Approx $stOdd.mad_ms 1.0 0.0001 "odd sample MAD"
Assert-Approx $stOdd.spread_ms 2.0 0.0001 "odd sample spread"

$stEven = Compute-SpreadStats ([double[]]@(10.0, 1.0, 2.0, 3.0))
Assert-Approx $stEven.mean_ms 4.0 0.0001 "even sample mean"
Assert-Approx $stEven.median_ms 2.5 0.0001 "even sample median"
Assert-Approx $stEven.mad_ms 1.0 0.0001 "even sample MAD"

$profGpu = Get-MetricNoiseProfile "moving_main_opaque_pass_ms" 1.33
$profP50 = Get-MetricNoiseProfile "steady_p50_ms" 6.0
$profP99 = Get-MetricNoiseProfile "moving_p99_ms" 12.0
Assert-True ($profGpu.practical_floor_ms -lt $profP50.practical_floor_ms) "GPU pass practical floor < frame P50 practical floor"
Assert-True ($profP50.practical_floor_ms -lt $profP99.practical_floor_ms) "frame P50 practical floor < moving P99 practical floor"
Assert-Approx $profGpu.practical_floor_ms 0.05 0.0001 "GPU pass practical floor at 1.33 ms"
Assert-Approx $profP50.practical_floor_ms 0.10 0.0001 "steady_p50 practical floor at 6.0 ms"
Assert-Approx $profP99.practical_floor_ms 0.36 0.0001 "moving_p99 practical floor at 12.0 ms"

Write-Host ""
Write-Host "=== 2. Unit Tests: Small-Noise Metric with Small Real Shift ==="
$r3 = Make-DummyRounds 3
# Small-noise GPU pass metric (+0.12 ms regression, below old hardcoded 0.30 ms target)
$evalGpuReg = Evaluate-AbMetric "moving_main_opaque_pass_ms" $true $r3 ([double[]]@(0.115, 0.120, 0.125)) 0.0 $false $false ([double[]]@(1.33, 1.33, 1.33)) ([double[]]@(1.445, 1.450, 1.455))
Assert-Equal $evalGpuReg.verdict "regressed" "low-noise GPU metric +0.12 ms regression is detected (not swallowed by 0.3 ms)"
Assert-Approx $evalGpuReg.mean_delta_ms 0.12 0.0001 "low-noise GPU metric mean_delta_ms"
Assert-Approx $evalGpuReg.median_delta_ms 0.12 0.0001 "low-noise GPU metric median_delta_ms"
Assert-True ($evalGpuReg.sample_noise_scale_ms -lt 0.02) "low-noise GPU metric reports small sample_noise_scale_ms"

# Small-noise GPU pass metric (-0.12 ms improvement)
$evalGpuImp = Evaluate-AbMetric "moving_main_opaque_pass_ms" $true $r3 ([double[]]@(-0.115, -0.120, -0.125)) 0.01 $false $false ([double[]]@(1.33, 1.33, 1.33)) ([double[]]@(1.215, 1.210, 1.205))
Assert-Equal $evalGpuImp.verdict "improved" "low-noise GPU metric -0.12 ms improvement is detected"

# Small-noise steady_p50_ms (+0.15 ms real shift, uncalibrated)
$evalP50Shift = Evaluate-AbMetric "steady_p50_ms" $false $r3 ([double[]]@(0.145, 0.150, 0.155)) 0.0 $false $false ([double[]]@(6.0, 6.0, 6.0)) ([double[]]@(6.145, 6.150, 6.155))
Assert-Equal $evalP50Shift.verdict "regressed" "low-noise steady_p50_ms +0.15 ms shift is detected"

# Tiny sub-practical jitter (+0.02 ms on 6.0 ms steady_p50_ms with zero variance) must NOT false-positive
$evalTinyJitter = Evaluate-AbMetric "steady_p50_ms" $false $r3 ([double[]]@(0.02, 0.02, 0.02)) 0.0 $false $false ([double[]]@(6.0, 6.0, 6.0)) ([double[]]@(6.02, 6.02, 6.02))
Assert-Equal $evalTinyJitter.verdict "undecided_within_noise" "tiny +0.02 ms jitter within practical floor does not false-positive"

Write-Host ""
Write-Host "=== 3. Unit Tests: High-Noise Metric (moving_p99_ms) ==="
# Flagship ISQ-40 regression: moving_p99_ms has A/A baseline noise = 0.80 ms (>= 0.30 ms) and regresses +2.4 ms
$evalHighNoiseReg = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(2.1, 2.4, 2.7)) 0.80 $false $false ([double[]]@(11.8, 12.0, 12.2)) ([double[]]@(13.9, 14.4, 14.9))
Assert-Equal $evalHighNoiseReg.verdict "regressed" "moving_p99_ms with A/A noise 0.80 ms and +2.4 ms shift is regressed (not swallowed)"
Assert-Approx $evalHighNoiseReg.effective_noise_floor_ms 0.80 0.0001 "moving_p99_ms uses its own 0.80 ms A/A floor"
Assert-True ($evalHighNoiseReg.signal_to_noise -gt 2.5) "moving_p99_ms signal_to_noise reflects strong regression"

# High-noise moving_p99_ms with 2 pairs (default Pairs=2) and unanimous large regression [2.2, 2.8]
$r2 = Make-DummyRounds 2
$evalHighNoise2P = Evaluate-AbMetric "moving_p99_ms" $false $r2 ([double[]]@(2.2, 2.8)) 0.80 $false $false ([double[]]@(11.8, 12.2)) ([double[]]@(14.0, 15.0))
Assert-Equal $evalHighNoise2P.verdict "warning_regressed" "moving_p99_ms 2-pair large unanimous regression raises warning_regressed (not swallowed)"

# High-noise moving_p99_ms change within its 0.80 ms A/A noise band (+0.50 ms) must stay undecided_within_noise
$evalHighNoiseWithin = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(0.40, 0.50, 0.60)) 0.80 $false $false ([double[]]@(11.8, 12.0, 12.2)) ([double[]]@(12.2, 12.5, 12.8))
Assert-Equal $evalHighNoiseWithin.verdict "undecided_within_noise" "moving_p99_ms +0.50 ms change within 0.80 ms A/A noise band stays undecided_within_noise"

# High-noise moving_p99_ms uncalibrated mixed-sign noise must stay undecided_within_noise
$evalMixed = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(-0.4, 0.8, 0.5)) 0.0 $false $false ([double[]]@(12.0, 12.0, 12.0)) ([double[]]@(11.6, 12.8, 12.5))
Assert-Equal $evalMixed.verdict "undecided_within_noise" "moving_p99_ms mixed-sign noise stays undecided_within_noise"

# Single-pair outlier spike [0.2, 0.3, 4.0] with 0.80 ms A/A noise must stay undecided_within_noise
$evalSpike = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(0.2, 0.3, 4.0)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0)) ([double[]]@(12.2, 12.3, 16.0))
Assert-Equal $evalSpike.verdict "undecided_within_noise" "single-pair outlier spike protected by median and CI"

# Uncalibrated 2-pair noisy jitter [0.5, 1.5] must stay undecided_within_noise
$evalNoisy2P = Evaluate-AbMetric "moving_p99_ms" $false $r2 ([double[]]@(0.5, 1.5)) 0.0 $false $false ([double[]]@(12.0, 12.0)) ([double[]]@(12.5, 13.5))
Assert-Equal $evalNoisy2P.verdict "undecided_within_noise" "uncalibrated noisy 2-pair jitter stays undecided_within_noise"

Write-Host ""
Write-Host "=== 4. Unit Tests: Identical / Zero-Diff & Fail-Closed Invariants ==="
$evalZero3 = Evaluate-AbMetric "moving_p99_ms" $false $r3 ([double[]]@(0.0, 0.0, 0.0)) 0.80 $false $false ([double[]]@(12.0, 12.0, 12.0)) ([double[]]@(12.0, 12.0, 12.0))
Assert-Equal $evalZero3.verdict "undecided_within_noise" "zero-diff 3-pair moving_p99_ms reports undecided_within_noise"
Assert-Approx $evalZero3.mean_delta_ms 0.0 0.0001 "zero-diff mean_delta_ms == 0"
Assert-Approx $evalZero3.median_delta_ms 0.0 0.0001 "zero-diff median_delta_ms == 0"
Assert-Approx $evalZero3.sample_noise_scale_ms 0.0 0.0001 "zero-diff sample_noise_scale_ms == 0"

$evalZero2 = Evaluate-AbMetric "main_opaque_pass_ms" $true $r2 ([double[]]@(0.0, 0.0)) 0.0 $false $false ([double[]]@(1.70, 1.70)) ([double[]]@(1.70, 1.70))
Assert-Equal $evalZero2.verdict "undecided_within_noise" "zero-diff 2-pair GPU pass reports undecided_within_noise"

$evalInvalid = Evaluate-AbMetric "steady_p50_ms" $false $r3 ([double[]]@(2.0, 2.0, 2.0)) 0.0 $true $false
Assert-Equal $evalInvalid.verdict "invalid" "invalid round still yields invalid verdict"

$evalMissingGpu = Evaluate-AbMetric "main_opaque_pass_ms" $true $r3 ([double[]]@(2.0, 2.0, 2.0)) 0.0 $false $true
Assert-Equal $evalMissingGpu.verdict "undecided_missing_gpu_pass" "missing GPU pass still yields undecided_missing_gpu_pass"

$r1 = Make-DummyRounds 1
$eval1P = Evaluate-AbMetric "steady_p50_ms" $false $r1 ([double[]]@(2.0)) 0.0 $false $false
Assert-Equal $eval1P.verdict "undecided_within_noise" "single pair still yields undecided_within_noise"

Write-Host ""
Write-Host "=== 5. End-to-End CLI Replay Tests ==="
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("verdantor-bench-ab-test-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
try {
    # 5a. Generate 3 A/A calibration rounds (moving_p99_ms spread = 0.80 ms, main_opaque_pass_ms spread = 0.04 ms)
    $aaDir = Join-Path $tmpRoot "aa"
    $aaOut = Join-Path $tmpRoot "out-aa"
    New-Item -ItemType Directory -Path $aaDir -Force | Out-Null
    $aa1 = Write-BenchFixture $aaDir "aa-1" "sha256:aaa:bytes=100" "1111111" 6.00 8.00 7.00 11.60 1.68 1.32
    $aa2 = Write-BenchFixture $aaDir "aa-2" "sha256:aaa:bytes=100" "1111111" 6.04 8.20 7.05 12.00 1.70 1.33
    $aa3 = Write-BenchFixture $aaDir "aa-3" "sha256:aaa:bytes=100" "1111111" 6.08 8.40 7.10 12.40 1.72 1.34

    $aaRes = Invoke-BenchAbCli @("-Mode", "aa", "-Profile", "formal", "-ThermalMode", "cold", "-OutDir", $aaOut, "-ReplayTomls", "$aa1,$aa2,$aa3")
    Assert-Equal $aaRes.exit_code 0 "E2E AA replay exits 0"
    Assert-True (-not [string]::IsNullOrWhiteSpace($aaRes.summary_path) -and (Test-Path $aaRes.summary_path)) "E2E AA summary TOML created"
    $aaMap = Parse-FlatToml $aaRes.summary_path
    Assert-Equal $aaMap["all_rounds_valid"] $true "E2E AA all_rounds_valid = true"
    Assert-Approx ([double]$aaMap["aa.moving_p99_ms.spread_ms"]) 0.80 0.001 "E2E AA moving_p99_ms spread_ms == 0.80"
    Assert-Approx ([double]$aaMap["aa.moving_p99_ms.median_ms"]) 12.00 0.001 "E2E AA moving_p99_ms median_ms == 12.00"
    Assert-Approx ([double]$aaMap["aa.main_opaque_pass_ms.spread_ms"]) 0.04 0.001 "E2E AA main_opaque_pass_ms spread_ms == 0.04"

    # 5b. E2E AB (3 pairs, AB/BA/AB) with A/A calibration AND explicit -TargetDeltaMs 0.3:
    #   - moving_p99_ms: +2.4 ms regression (deltas +2.1, +2.4, +2.7) -> regressed (NOT swallowed despite aa_spread=0.80 >= 0.30!)
    #   - main_opaque_pass_ms: +0.15 ms regression (deltas +0.14, +0.15, +0.16) -> regressed (NOT swallowed by 0.30!)
    #   - moving_main_opaque_pass_ms: -0.10 ms improvement (deltas -0.095, -0.100, -0.105) -> improved
    #   - steady_p99_ms: +0.20 ms change within its 0.40 ms A/A floor -> undecided_within_noise
    #   - steady_p50_ms: 0.00 ms identical -> undecided_within_noise
    $abDir = Join-Path $tmpRoot "ab-mixed"
    $abOut = Join-Path $tmpRoot "out-ab-mixed"
    New-Item -ItemType Directory -Path $abDir -Force | Out-Null
    $p1a = Write-BenchFixture $abDir "p1-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.10 7.00 11.80 1.70 1.330
    $p1b = Write-BenchFixture $abDir "p1-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.30 7.05 13.90 1.84 1.235
    $p2b = Write-BenchFixture $abDir "p2-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.35 7.02 14.40 1.85 1.230
    $p2a = Write-BenchFixture $abDir "p2-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.15 7.00 12.00 1.70 1.330
    $p3a = Write-BenchFixture $abDir "p3-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.20 7.00 12.20 1.70 1.330
    $p3b = Write-BenchFixture $abDir "p3-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.40 7.04 14.90 1.86 1.225

    $abRes = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-AaBaselineToml", $aaRes.summary_path, "-TargetDeltaMs", "0.3",
        "-OutDir", $abOut,
        "-ReplayTomls", "$p1a,$p1b,$p2b,$p2a,$p3a,$p3b",
        "-ReplayLabels", "A,B,B,A,A,B"
    )
    Assert-Equal $abRes.exit_code 0 "E2E AB mixed-metrics replay exits 0"
    $abMap = Parse-FlatToml $abRes.summary_path
    Assert-Equal $abMap["verdict.moving_p99_ms.verdict"] "regressed" "E2E AB moving_p99_ms (+2.4 ms vs 0.80 ms A/A floor) is regressed"
    Assert-Approx ([double]$abMap["verdict.moving_p99_ms.mean_delta_ms"]) 2.40 0.001 "E2E AB moving_p99_ms mean_delta_ms"
    Assert-Approx ([double]$abMap["verdict.moving_p99_ms.median_delta_ms"]) 2.40 0.001 "E2E AB moving_p99_ms median_delta_ms"
    Assert-True ($abMap.ContainsKey("verdict.moving_p99_ms.sample_noise_scale_ms")) "E2E AB moving_p99_ms reports sample_noise_scale_ms"
    Assert-Approx ([double]$abMap["verdict.moving_p99_ms.effective_noise_floor_ms"]) 0.80 0.001 "E2E AB moving_p99_ms effective_noise_floor_ms"
    Assert-Equal $abMap["verdict.main_opaque_pass_ms.verdict"] "regressed" "E2E AB main_opaque_pass_ms (+0.15 ms low-noise) is regressed"
    Assert-Equal $abMap["verdict.moving_main_opaque_pass_ms.verdict"] "improved" "E2E AB moving_main_opaque_pass_ms (-0.10 ms low-noise) is improved"
    Assert-Equal $abMap["verdict.steady_p99_ms.verdict"] "undecided_within_noise" "E2E AB steady_p99_ms (+0.20 ms within 0.40 ms A/A floor) is undecided_within_noise"
    Assert-Equal $abMap["verdict.steady_p50_ms.verdict"] "undecided_within_noise" "E2E AB steady_p50_ms (0.00 ms) is undecided_within_noise"
    Assert-Equal $abMap["verdict.moving_p50_ms.verdict"] "undecided_within_noise" "E2E AB moving_p50_ms (+0.037 ms within floor) is undecided_within_noise"

    # 5c. E2E AB (3 pairs) identical / zero-diff baseline vs candidate
    $zeroDir = Join-Path $tmpRoot "ab-zero"
    $zeroOut = Join-Path $tmpRoot "out-ab-zero"
    New-Item -ItemType Directory -Path $zeroDir -Force | Out-Null
    $z1a = Write-BenchFixture $zeroDir "z1-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.20 7.00 12.00 1.70 1.33
    $z1b = Write-BenchFixture $zeroDir "z1-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.20 7.00 12.00 1.70 1.33
    $z2b = Write-BenchFixture $zeroDir "z2-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.20 7.00 12.00 1.70 1.33
    $z2a = Write-BenchFixture $zeroDir "z2-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.20 7.00 12.00 1.70 1.33
    $z3a = Write-BenchFixture $zeroDir "z3-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.20 7.00 12.00 1.70 1.33
    $z3b = Write-BenchFixture $zeroDir "z3-b" "sha256:bbb:bytes=100" "2222222" 6.00 8.20 7.00 12.00 1.70 1.33

    $zeroRes = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-OutDir", $zeroOut,
        "-ReplayTomls", "$z1a,$z1b,$z2b,$z2a,$z3a,$z3b",
        "-ReplayLabels", "A,B,B,A,A,B"
    )
    Assert-Equal $zeroRes.exit_code 0 "E2E AB zero-diff replay exits 0"
    $zeroMap = Parse-FlatToml $zeroRes.summary_path
    foreach ($m in @("steady_p50_ms", "steady_p99_ms", "moving_p50_ms", "moving_p99_ms", "main_opaque_pass_ms", "moving_main_opaque_pass_ms")) {
        Assert-Equal $zeroMap["verdict.$m.verdict"] "undecided_within_noise" "E2E zero-diff $m reports undecided_within_noise"
        Assert-Approx ([double]$zeroMap["verdict.$m.mean_delta_ms"]) 0.0 0.0001 "E2E zero-diff $m mean_delta_ms == 0"
        Assert-Approx ([double]$zeroMap["verdict.$m.median_delta_ms"]) 0.0 0.0001 "E2E zero-diff $m median_delta_ms == 0"
        Assert-Approx ([double]$zeroMap["verdict.$m.sample_noise_scale_ms"]) 0.0 0.0001 "E2E zero-diff $m sample_noise_scale_ms == 0"
    }

    # 5d. E2E AB (2 pairs, AB/BA) high-noise moving_p99_ms large regression [2.2, 2.8] with A/A calibration
    $ab2Dir = Join-Path $tmpRoot "ab-2pair"
    $ab2Out = Join-Path $tmpRoot "out-ab-2pair"
    New-Item -ItemType Directory -Path $ab2Dir -Force | Out-Null
    $q1a = Write-BenchFixture $ab2Dir "q1-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.10 7.00 11.80 1.70 1.33
    $q1b = Write-BenchFixture $ab2Dir "q1-b" "sha256:bbb:bytes=100" "2222222" 6.02 8.20 7.05 14.00 1.71 1.33
    $q2b = Write-BenchFixture $ab2Dir "q2-b" "sha256:bbb:bytes=100" "2222222" 6.01 8.15 7.04 15.00 1.70 1.33
    $q2a = Write-BenchFixture $ab2Dir "q2-a" "sha256:aaa:bytes=100" "1111111" 6.00 8.10 7.00 12.20 1.70 1.33

    $ab2Res = Invoke-BenchAbCli @(
        "-Mode", "ab", "-Profile", "formal", "-ThermalMode", "cold",
        "-AaBaselineToml", $aaRes.summary_path,
        "-OutDir", $ab2Out,
        "-ReplayTomls", "$q1a,$q1b,$q2b,$q2a",
        "-ReplayLabels", "A,B,B,A"
    )
    Assert-Equal $ab2Res.exit_code 0 "E2E AB 2-pair replay exits 0"
    $ab2Map = Parse-FlatToml $ab2Res.summary_path
    Assert-Equal $ab2Map["verdict.moving_p99_ms.verdict"] "warning_regressed" "E2E AB 2-pair moving_p99_ms large regression flags warning_regressed"
    Assert-Equal $ab2Map["verdict.moving_p50_ms.verdict"] "undecided_within_noise" "E2E AB 2-pair moving_p50_ms minor noise stays undecided_within_noise"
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
