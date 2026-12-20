<#
.SYNOPSIS
    Verdantor outer A/A noise calibration & interleaved AB/BA cold/hot pairing orchestrator (Windows PowerShell 5.1).
#>
param(
    [ValidateSet("aa", "ab")]
    [string]$Mode = "ab",

    [ValidateSet("quick", "formal")]
    [string]$Profile = "formal",

    [string]$BinaryA = "",

    [string]$BinaryB = "",

    [int]$Rounds = 3,

    [int]$Pairs = 2,

    [ValidateSet("cold", "hot")]
    [string]$ThermalMode = "cold",

    [double]$CooldownSecs = 30.0,

    [switch]$WarmupRound,

    [double]$NoiseFloorMs = 0.0,

    [string]$AaBaselineToml = "",

    [double]$TargetDeltaMs = 0.3,

    [string]$OutDir = "",

    [double]$TimeoutSecs = 0,

    [string]$Resolution = "",

    [string]$ExpectedRes = "",

    [int]$LodMax = -1,

    [string]$ProfileFeatures = "",

    [string[]]$ExtraArgs = @(),

    [string[]]$ReplayTomls = @(),

    [string[]]$ReplayLabels = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Inv = [System.Globalization.CultureInfo]::InvariantCulture

function Write-ErrLine([string]$Msg) {
    [Console]::Error.WriteLine("[bench_ab] ERROR: $Msg")
}

$repoRoot = Split-Path -Parent $PSScriptRoot

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = [System.IO.Path]::GetFullPath((Join-Path $repoRoot '.local\benchmarks\ab'))
} else {
    $OutDir = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir))
}

function Parse-InvDouble([string]$Text) {
    $v = 0.0
    if ([double]::TryParse($Text.Trim(), [System.Globalization.NumberStyles]::Float, $Inv, [ref]$v)) {
        if (-not [double]::IsNaN($v) -and -not [double]::IsInfinity($v)) {
            return $v
        }
    }
    return $null
}

function Fmt-Num($Val, [int]$Digits = 4) {
    if ($null -eq $Val) { return "MISSING" }
    $d = [double]$Val
    if ([double]::IsNaN($d) -or [double]::IsInfinity($d)) { return "MISSING" }
    return $d.ToString("F$Digits", $Inv)
}

function Fmt-CsvNum($Val, [int]$Digits = 4) {
    if ($null -eq $Val) { return "" }
    $d = [double]$Val
    if ([double]::IsNaN($d) -or [double]::IsInfinity($d)) { return "" }
    return $d.ToString("F$Digits", $Inv)
}

function Fmt-TomlStr([string]$Text) {
    if ($null -eq $Text) { return '""' }
    $esc = $Text.Replace('\', '\\').Replace('"', '\"')
    return '"' + $esc + '"'
}

function Parse-FlatToml([string]$Path) {
    $map = @{}
    $section = ""
    $lines = Get-Content -Path $Path -Encoding UTF8
    foreach ($rawLine in $lines) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith("#")) {
            continue
        }
        if ($line.StartsWith("[[") -and $line.EndsWith("]]")) {
            $section = $line.Substring(2, $line.Length - 4).Trim()
            continue
        }
        if ($line.StartsWith("[") -and $line.EndsWith("]")) {
            $section = $line.Substring(1, $line.Length - 2).Trim()
            continue
        }
        $eqIdx = $line.IndexOf("=")
        if ($eqIdx -lt 1) {
            continue
        }
        $key = $line.Substring(0, $eqIdx).Trim()
        $valRaw = $line.Substring($eqIdx + 1).Trim()
        $fullKey = if ($section) { "$section.$key" } else { $key }

        if ($valRaw.StartsWith('"') -and $valRaw.EndsWith('"') -and $valRaw.Length -ge 2) {
            $unq = $valRaw.Substring(1, $valRaw.Length - 2).Replace('\"', '"').Replace('\\', '\')
            $map[$fullKey] = $unq
        } elseif ($valRaw -eq "true") {
            $map[$fullKey] = $true
        } elseif ($valRaw -eq "false") {
            $map[$fullKey] = $false
        } else {
            $num = Parse-InvDouble $valRaw
            if ($null -ne $num) {
                $map[$fullKey] = $num
            } else {
                $map[$fullKey] = $valRaw
            }
        }
    }
    return $map
}

function Get-TomlVal($Map, [string]$Key, $Default = $null) {
    if ($Map.ContainsKey($Key)) { return $Map[$Key] }
    return $Default
}

function Compute-SummaryFromSamples([double[]]$Samples) {
    if ($null -eq $Samples -or $Samples.Count -eq 0) {
        return $null
    }
    $sorted = @($Samples | Sort-Object)
    $n = $sorted.Count
    $p50Idx = [Math]::Max(0, [int][Math]::Ceiling($n * 50 / 100.0) - 1)
    $p95Idx = [Math]::Max(0, [int][Math]::Ceiling($n * 95 / 100.0) - 1)
    $p99Idx = [Math]::Max(0, [int][Math]::Ceiling($n * 99 / 100.0) - 1)
    $sum = 0.0
    foreach ($x in $sorted) { $sum += $x }
    return [pscustomobject]@{
        samples = $n
        mean_ms = ($sum / $n)
        p50_ms  = $sorted[$p50Idx]
        p95_ms  = $sorted[$p95Idx]
        p99_ms  = $sorted[$p99Idx]
        max_ms  = $sorted[$n - 1]
    }
}

function Resolve-CsvPathForToml([string]$TomlPath, $TomlMap) {
    $rawSpec = Get-TomlVal $TomlMap "raw_samples_path" ""
    if (-not [string]::IsNullOrWhiteSpace("$rawSpec")) {
        if (Test-Path "$rawSpec") {
            return (Resolve-Path "$rawSpec").Path
        }
        $relCandidate = Join-Path (Split-Path -Parent $TomlPath) (Split-Path -Leaf "$rawSpec")
        if (Test-Path $relCandidate) {
            return (Resolve-Path $relCandidate).Path
        }
    }
    $stem = [System.IO.Path]::GetFileNameWithoutExtension($TomlPath)
    $sibling = Join-Path (Split-Path -Parent $TomlPath) "$stem.frames.csv"
    if (Test-Path $sibling) {
        return (Resolve-Path $sibling).Path
    }
    return $null
}

function Recompute-RoundMetrics([int]$RoundIdx, [int]$PairIdx, [string]$Label, [string]$TomlPath, [int]$RunnerExit) {
    $record = [ordered]@{
        round                       = $RoundIdx
        pair                        = $PairIdx
        label                       = $Label
        thermal_mode                = $ThermalMode
        runner_exit                 = $RunnerExit
        report_path                 = $TomlPath
        csv_path                    = ""
        is_valid                    = $false
        formal_acceptance_eligible  = $false
        profile                     = ""
        termination                 = "missing_artifact"
        failure_codes               = ""
        invalid_reason              = ""
        artifact_id                 = ""
        git_commit                  = ""
        steady_samples              = 0
        steady_p50_ms               = $null
        steady_p99_ms               = $null
        moving_samples              = 0
        moving_p50_ms               = $null
        moving_p99_ms               = $null
        steady_gpu_available        = $false
        steady_gpu_missing_reason   = "missing_artifact"
        steady_main_opaque_samples  = 0
        steady_main_opaque_ms       = $null
        steady_main_opaque_p95_ms   = $null
        steady_main_opaque_mean_ms  = $null
        steady_depth_prepass_ms     = $null
        steady_shadow_pass_ms       = $null
        steady_gpu_total_ms         = $null
        moving_gpu_available        = $false
        moving_gpu_missing_reason   = "missing_artifact"
        moving_main_opaque_samples  = 0
        moving_main_opaque_ms       = $null
        moving_gpu_total_ms         = $null
    }

    if ([string]::IsNullOrWhiteSpace($TomlPath) -or -not (Test-Path $TomlPath)) {
        $record.invalid_reason = "missing_artifact"
        return [pscustomobject]$record
    }

    $reasons = New-Object System.Collections.Generic.List[string]
    $map = Parse-FlatToml $TomlPath
    $record.is_valid = [bool](Get-TomlVal $map "validity.is_valid" $false)
    $record.formal_acceptance_eligible = [bool](Get-TomlVal $map "validity.formal_acceptance_eligible" $false)
    $record.profile = [string](Get-TomlVal $map "profile" "")
    $record.termination = [string](Get-TomlVal $map "validity.termination" "unknown")
    $record.failure_codes = [string](Get-TomlVal $map "validity.failure_codes" "[]")
    $record.artifact_id = [string](Get-TomlVal $map "meta.runner.artifact_id" "")
    $record.git_commit = [string](Get-TomlVal $map "meta.runner.git_commit" "")
    if ($RunnerExit -ne 0) {
        $record.is_valid = $false
        $reasons.Add("runner_exit_$RunnerExit")
    }
    if (-not $record.is_valid) {
        $reasons.Add("toml_invalid")
    }
    if ($record.profile -ne $Profile) {
        $record.is_valid = $false
        $reasons.Add("profile_mismatch")
    }
    if ($Profile -eq "formal" -and -not $record.formal_acceptance_eligible) {
        $record.is_valid = $false
        $reasons.Add("not_formal_eligible")
    }

    $csvPath = Resolve-CsvPathForToml $TomlPath $map
    if ($null -ne $csvPath -and (Test-Path $csvPath)) {
        $record.csv_path = $csvPath
        $steadyList = New-Object System.Collections.Generic.List[double]
        $movingList = New-Object System.Collections.Generic.List[double]
        $rawLines = [System.IO.File]::ReadAllLines($csvPath, [System.Text.Encoding]::UTF8)
        $corruptCsv = $false
        if ($rawLines.Count -lt 2) {
            $corruptCsv = $true
        } else {
            $hdrCols = $rawLines[0].Split(",")
            $phaseIdx = [Array]::IndexOf($hdrCols, "phase")
            $dtIdx = [Array]::IndexOf($hdrCols, "dt_ms")
            if ($phaseIdx -lt 0 -or $dtIdx -lt 0) {
                $corruptCsv = $true
            } else {
                for ($li = 1; $li -lt $rawLines.Count; $li++) {
                    $line = $rawLines[$li]
                    if ([string]::IsNullOrWhiteSpace($line)) {
                        $corruptCsv = $true
                        break
                    }
                    $cols = $line.Split(",")
                    if ($cols.Count -ne $hdrCols.Count) {
                        $corruptCsv = $true
                        break
                    }
                    $ph = $cols[$phaseIdx].Trim()
                    $dt = Parse-InvDouble $cols[$dtIdx]
                    if ($null -eq $dt -or $dt -lt 0.0) {
                        $corruptCsv = $true
                        break
                    }
                    if ($ph -eq "steady") {
                        $steadyList.Add($dt)
                    } elseif ($ph -eq "moving") {
                        $movingList.Add($dt)
                    } else {
                        $corruptCsv = $true
                        break
                    }
                }
            }
        }

        if ($corruptCsv) {
            $record.is_valid = $false
            $reasons.Add("corrupt_raw_csv")
        }

        $steadySum = Compute-SummaryFromSamples $steadyList.ToArray()
        if ($null -ne $steadySum) {
            $record.steady_samples = $steadySum.samples
            $record.steady_p50_ms = $steadySum.p50_ms
            $record.steady_p99_ms = $steadySum.p99_ms
        } else {
            $record.is_valid = $false
            $reasons.Add("empty_steady_csv")
        }
        $movingSum = Compute-SummaryFromSamples $movingList.ToArray()
        if ($null -ne $movingSum) {
            $record.moving_samples = $movingSum.samples
            $record.moving_p50_ms = $movingSum.p50_ms
            $record.moving_p99_ms = $movingSum.p99_ms
        } else {
            $record.is_valid = $false
            $reasons.Add("empty_moving_csv")
        }

        $tomlSteadyFrames = Get-TomlVal $map "steady.frames" $null
        $tomlMovingFrames = Get-TomlVal $map "moving.frames" $null
        if ($null -eq $tomlSteadyFrames -or $null -eq $tomlMovingFrames -or
            [int]$tomlSteadyFrames -ne $steadyList.Count -or [int]$tomlMovingFrames -ne $movingList.Count) {
            $record.is_valid = $false
            $reasons.Add("csv_frame_count_mismatch")
        }
    } else {
        # Fallback only if raw CSV is absent; still marks invalid so raw CSV tampering/loss is never masked.
        $record.is_valid = $false
        $reasons.Add("missing_raw_csv")
        $record.steady_p50_ms = Get-TomlVal $map "steady.frame_time_ms.p50_ms" $null
        $record.steady_p99_ms = Get-TomlVal $map "steady.frame_time_ms.p99_ms" $null
        $record.moving_p50_ms = Get-TomlVal $map "moving.frame_time_ms.p50_ms" $null
        $record.moving_p99_ms = Get-TomlVal $map "moving.frame_time_ms.p99_ms" $null
    }

    $record.invalid_reason = ($reasons -join ";")

    $record.steady_gpu_available = [bool](Get-TomlVal $map "steady.gpu_pass_ms.available" $false)
    $record.steady_gpu_missing_reason = [string](Get-TomlVal $map "steady.gpu_pass_ms.missing_reason" "")
    $record.steady_main_opaque_samples = [int](Get-TomlVal $map "steady.gpu_pass_ms.main_opaque_pass.samples" 0)
    $record.steady_main_opaque_ms = Get-TomlVal $map "steady.gpu_pass_ms.main_opaque_pass.p50_ms" $null
    $record.steady_main_opaque_p95_ms = Get-TomlVal $map "steady.gpu_pass_ms.main_opaque_pass.p95_ms" $null
    $record.steady_main_opaque_mean_ms = Get-TomlVal $map "steady.gpu_pass_ms.main_opaque_pass.mean_ms" $null
    $record.steady_depth_prepass_ms = Get-TomlVal $map "steady.gpu_pass_ms.depth_prepass.p50_ms" $null
    $record.steady_shadow_pass_ms = Get-TomlVal $map "steady.gpu_pass_ms.shadow_pass.p50_ms" $null
    $record.steady_gpu_total_ms = Get-TomlVal $map "steady.gpu_pass_ms.gpu_total.p50_ms" $null

    $record.moving_gpu_available = [bool](Get-TomlVal $map "moving.gpu_pass_ms.available" $false)
    $record.moving_gpu_missing_reason = [string](Get-TomlVal $map "moving.gpu_pass_ms.missing_reason" "")
    $record.moving_main_opaque_samples = [int](Get-TomlVal $map "moving.gpu_pass_ms.main_opaque_pass.samples" 0)
    $record.moving_main_opaque_ms = Get-TomlVal $map "moving.gpu_pass_ms.main_opaque_pass.p50_ms" $null
    $record.moving_gpu_total_ms = Get-TomlVal $map "moving.gpu_pass_ms.gpu_total.p50_ms" $null

    return [pscustomobject]$record
}

function Invoke-SingleRunner([string]$BinaryPath, [string]$RoundOutDir) {
    $runnerScript = Join-Path $PSScriptRoot "bench_runner.ps1"
    New-Item -ItemType Directory -Path $RoundOutDir -Force | Out-Null
    $invokeParams = @{
        Profile = $Profile
        Binary  = $BinaryPath
        OutDir  = $RoundOutDir
    }
    if ($TimeoutSecs -gt 0) { $invokeParams["TimeoutSecs"] = $TimeoutSecs }
    if (-not [string]::IsNullOrWhiteSpace($Resolution)) { $invokeParams["Resolution"] = $Resolution }
    if (-not [string]::IsNullOrWhiteSpace($ExpectedRes)) { $invokeParams["ExpectedRes"] = $ExpectedRes }
    if ($LodMax -ge 0) { $invokeParams["LodMax"] = $LodMax }
    if (-not [string]::IsNullOrWhiteSpace($ProfileFeatures)) { $invokeParams["ProfileFeatures"] = $ProfileFeatures }
    if ($ExtraArgs.Count -gt 0) { $invokeParams["ExtraArgs"] = $ExtraArgs }

    $prevErrPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $exitCode = 0
    try {
        $outputLines = @(& $runnerScript @invokeParams 2>&1)
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevErrPref
    }

    $reportPath = ""
    foreach ($line in $outputLines) {
        $txt = "$line"
        Write-Host "  $txt"
        if ($txt -match 'report=(.+?)(?:\s+raw_csv=|$)') {
            $reportPath = $Matches[1].Trim()
        }
    }
    if ([string]::IsNullOrWhiteSpace($reportPath)) {
        $found = @(Get-ChildItem -Path $RoundOutDir -Filter "bench-*.toml" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
        if ($found.Count -gt 0) {
            $reportPath = $found[0].FullName
        }
    }
    return [pscustomobject]@{
        exit_code   = $exitCode
        report_path = $reportPath
    }
}

function Compute-MedianSorted([double[]]$SortedValues) {
    if ($null -eq $SortedValues -or $SortedValues.Count -eq 0) {
        return $null
    }
    $n = $SortedValues.Count
    if (($n % 2) -eq 1) {
        return $SortedValues[[int][Math]::Floor($n / 2)]
    }
    $hi = [int]($n / 2)
    return 0.5 * ($SortedValues[$hi - 1] + $SortedValues[$hi])
}

function Compute-SpreadStats([double[]]$Values) {
    if ($null -eq $Values -or $Values.Count -eq 0) {
        return $null
    }
    $n = $Values.Count
    $sorted = New-Object double[] $n
    [Array]::Copy($Values, $sorted, $n)
    [Array]::Sort($sorted)

    $minV = $sorted[0]
    $maxV = $sorted[$n - 1]
    $sum = 0.0
    foreach ($v in $sorted) {
        $sum += $v
    }
    $mean = $sum / $n
    $median = Compute-MedianSorted $sorted

    $sq = 0.0
    $absDevs = New-Object double[] $n
    for ($i = 0; $i -lt $n; $i++) {
        $d = $sorted[$i] - $mean
        $sq += $d * $d
        $absDevs[$i] = [Math]::Abs($sorted[$i] - $median)
    }
    [Array]::Sort($absDevs)
    $stddev = if ($n -gt 1) { [Math]::Sqrt($sq / ($n - 1)) } else { 0.0 }
    $mad = Compute-MedianSorted $absDevs
    $robustSigma = 1.4826 * $mad

    return [pscustomobject]@{
        count           = $n
        min_ms          = $minV
        max_ms          = $maxV
        mean_ms         = $mean
        median_ms       = $median
        stddev_ms       = $stddev
        mad_ms          = $mad
        robust_sigma_ms = $robustSigma
        spread_ms       = ($maxV - $minV)
    }
}

function Get-TCrit95([int]$Df) {
    $table = @{
        1 = 12.706; 2 = 4.303; 3 = 3.182; 4 = 2.776; 5 = 2.571
        6 = 2.447; 7 = 2.365; 8 = 2.306; 9 = 2.262; 10 = 2.228
        11 = 2.201; 12 = 2.179; 13 = 2.160; 14 = 2.145; 15 = 2.131
        16 = 2.120; 17 = 2.110; 18 = 2.101; 19 = 2.093; 20 = 2.086
    }
    if ($Df -lt 1) { return [double]::PositiveInfinity }
    if ($table.ContainsKey($Df)) { return $table[$Df] }
    if ($Df -le 30) { return 2.042 }
    return 1.960
}

function Get-TCrit90([int]$Df) {
    $table = @{
        1 = 6.314; 2 = 2.920; 3 = 2.353; 4 = 2.132; 5 = 2.015
        6 = 1.943; 7 = 1.895; 8 = 1.860; 9 = 1.833; 10 = 1.812
        11 = 1.796; 12 = 1.782; 13 = 1.771; 14 = 1.761; 15 = 1.753
        16 = 1.746; 17 = 1.740; 18 = 1.734; 19 = 1.729; 20 = 1.725
    }
    if ($Df -lt 1) { return [double]::PositiveInfinity }
    if ($table.ContainsKey($Df)) { return $table[$Df] }
    if ($Df -le 30) { return 1.697 }
    return 1.645
}

function Get-MetricNoiseProfile([string]$MetricName, $BaselineMedianMs) {
    # Per-metric practical significance floors tailored to each metric family
    # instead of sharing a single fixed 0.3 ms threshold across heterogeneous metrics.
    $profiles = @{
        "main_opaque_pass_ms"        = @{ category = "gpu_pass";  min_abs_ms = 0.05; rel_pct = 0.020 }
        "moving_main_opaque_pass_ms" = @{ category = "gpu_pass";  min_abs_ms = 0.05; rel_pct = 0.020 }
        "steady_p50_ms"              = @{ category = "frame_p50"; min_abs_ms = 0.10; rel_pct = 0.015 }
        "moving_p50_ms"              = @{ category = "frame_p50"; min_abs_ms = 0.10; rel_pct = 0.015 }
        "steady_p99_ms"              = @{ category = "frame_p99"; min_abs_ms = 0.20; rel_pct = 0.025 }
        "moving_p99_ms"              = @{ category = "frame_p99"; min_abs_ms = 0.30; rel_pct = 0.030 }
    }
    $spec = if ($profiles.ContainsKey($MetricName)) {
        $profiles[$MetricName]
    } else {
        @{ category = "generic"; min_abs_ms = 0.10; rel_pct = 0.020 }
    }
    $practicalFloor = [double]$spec.min_abs_ms
    if ($null -ne $BaselineMedianMs) {
        $baseMed = [double]$BaselineMedianMs
        if (-not [double]::IsNaN($baseMed) -and -not [double]::IsInfinity($baseMed) -and $baseMed -gt 0.0) {
            $relFloor = $baseMed * [double]$spec.rel_pct
            if ($relFloor -gt $practicalFloor) {
                $practicalFloor = $relFloor
            }
        }
    }
    return [pscustomobject]@{
        metric             = $MetricName
        category           = $spec.category
        min_abs_ms         = [double]$spec.min_abs_ms
        rel_pct            = [double]$spec.rel_pct
        practical_floor_ms = $practicalFloor
    }
}

function Evaluate-AbMetric(
    [string]$MetricName,
    [bool]$IsGpuMetric,
    $RoundRecords,
    [double[]]$PairDeltas,
    [double]$MetricNoiseFloorMs,
    [bool]$AnyRoundInvalid,
    [bool]$AnyGpuMissing,
    [double[]]$BaselineValues = @(),
    [double[]]$CandidateValues = @()
) {
    $stats = Compute-SpreadStats $PairDeltas
    $baseStats = Compute-SpreadStats $BaselineValues
    $candStats = Compute-SpreadStats $CandidateValues
    $baselineMedian = if ($null -ne $baseStats) { $baseStats.median_ms } else { $null }
    $candidateMedian = if ($null -ne $candStats) { $candStats.median_ms } else { $null }

    $profile = Get-MetricNoiseProfile $MetricName $baselineMedian
    $calibratedFloorMs = [Math]::Max(0.0, [double]$MetricNoiseFloorMs)
    $practicalFloorMs = $profile.practical_floor_ms
    $effectiveNoiseFloorMs = [Math]::Max($practicalFloorMs, $calibratedFloorMs)

    $sampleNoiseScaleMs = $null
    $ciLow = $null
    $ciHigh = $null
    $ciHalf = $null
    $tStat = $null
    $relDeltaPct = $null
    $signalToNoise = $null

    if ($null -ne $stats) {
        $sampleNoiseScaleMs = [Math]::Max($stats.stddev_ms, $stats.robust_sigma_ms)
        if ($null -ne $baselineMedian -and $baselineMedian -gt 0.0) {
            $relDeltaPct = 100.0 * ($stats.mean_ms / $baselineMedian)
        }
        $snrDenom = [Math]::Max($sampleNoiseScaleMs, $effectiveNoiseFloorMs)
        if ($snrDenom -gt 0.0) {
            $signalToNoise = [Math]::Abs($stats.mean_ms) / $snrDenom
        }
        if ($stats.count -ge 2) {
            $df = $stats.count - 1
            $se = $stats.stddev_ms / [Math]::Sqrt($stats.count)
            $tCrit95 = Get-TCrit95 $df
            $ciHalf = $tCrit95 * $se
            $ciLow = $stats.mean_ms - $ciHalf
            $ciHigh = $stats.mean_ms + $ciHalf
            if ($se -gt 0.0) {
                $tStat = $stats.mean_ms / $se
            } elseif ($stats.mean_ms -gt 0.0) {
                $tStat = [double]::PositiveInfinity
            } elseif ($stats.mean_ms -lt 0.0) {
                $tStat = [double]::NegativeInfinity
            } else {
                $tStat = 0.0
            }
        }
    }

    $verdict = "undecided_within_noise"
    $reason = ""
    if ($AnyRoundInvalid) {
        $verdict = "invalid"
        $reason = "one or more rounds failed validity checks"
    } elseif ($IsGpuMetric -and $AnyGpuMissing) {
        $verdict = "undecided_missing_gpu_pass"
        $reason = "gpu pass samples missing or unavailable in one or more rounds"
    } elseif ($null -eq $stats -or $PairDeltas.Count -ne ($RoundRecords.Count / 2)) {
        $verdict = "invalid"
        $reason = "incomplete pair metric values"
    } elseif ($stats.count -lt 2) {
        $verdict = "undecided_within_noise"
        $reason = "fewer than 2 pairs; dispersion and CI undefined"
    } else {
        $absMean = [Math]::Abs($stats.mean_ms)
        $absMedian = [Math]::Abs($stats.median_ms)
        $ciCrossesZero = ($ciLow -le 0.0 -and $ciHigh -ge 0.0)
        $hasPos = $false
        $hasNeg = $false
        foreach ($d in $PairDeltas) {
            if ($d -gt 0.0) { $hasPos = $true }
            if ($d -lt 0.0) { $hasNeg = $true }
        }
        $mixedSigns = ($hasPos -and $hasNeg)
        $tCrit90 = Get-TCrit90 ($stats.count - 1)

        if ($absMean -eq 0.0 -and $stats.spread_ms -eq 0.0) {
            $verdict = "undecided_within_noise"
            $reason = "zero delta across all pairs (identical baseline and candidate)"
        } elseif ($mixedSigns) {
            $verdict = "undecided_within_noise"
            $reason = "pair deltas disagree in sign"
        } elseif ($absMean -le $effectiveNoiseFloorMs -or $absMedian -le $effectiveNoiseFloorMs) {
            $verdict = "undecided_within_noise"
            if ($calibratedFloorMs -gt $practicalFloorMs) {
                $reason = "delta (mean=$(Fmt-Num $stats.mean_ms 3), med=$(Fmt-Num $stats.median_ms 3) ms) within A/A noise floor ($(Fmt-Num $calibratedFloorMs 3) ms)"
            } else {
                $reason = "delta (mean=$(Fmt-Num $stats.mean_ms 3), med=$(Fmt-Num $stats.median_ms 3) ms) within metric practical floor ($(Fmt-Num $practicalFloorMs 3) ms)"
            }
        } elseif (-not $ciCrossesZero) {
            if ($stats.mean_ms -lt 0.0) {
                $verdict = "improved"
                $reason = "B faster than A beyond metric noise floor ($(Fmt-Num $effectiveNoiseFloorMs 3) ms) and 95% CI"
            } elseif ($stats.mean_ms -gt 0.0) {
                $verdict = "regressed"
                $reason = "B slower than A beyond metric noise floor ($(Fmt-Num $effectiveNoiseFloorMs 3) ms) and 95% CI"
            }
        } elseif ($stats.mean_ms -gt 0.0 -and $stats.min_ms -gt $effectiveNoiseFloorMs -and (
            ($tStat -gt $tCrit90) -or
            ($calibratedFloorMs -gt 0.0 -and $stats.min_ms -gt (2.0 * $effectiveNoiseFloorMs) -and $stats.mean_ms -gt (2.0 * $sampleNoiseScaleMs))
        )) {
            $verdict = "warning_regressed"
            $reason = "B slower than A in every pair (min=$(Fmt-Num $stats.min_ms 3) ms > floor $(Fmt-Num $effectiveNoiseFloorMs 3) ms), but 95% CI crosses zero (n=$($stats.count))"
        } else {
            $verdict = "undecided_within_noise"
            $reason = "95% CI crosses zero (sample noise scale $(Fmt-Num $sampleNoiseScaleMs 3) ms)"
        }
    }

    return [pscustomobject]@{
        metric                   = $MetricName
        verdict                  = $verdict
        reason                   = $reason
        pairs                    = $(if ($null -ne $stats) { $stats.count } else { 0 })
        mean_delta_ms            = $(if ($null -ne $stats) { $stats.mean_ms } else { $null })
        median_delta_ms          = $(if ($null -ne $stats) { $stats.median_ms } else { $null })
        stddev_ms                = $(if ($null -ne $stats) { $stats.stddev_ms } else { $null })
        spread_ms                = $(if ($null -ne $stats) { $stats.spread_ms } else { $null })
        mad_ms                   = $(if ($null -ne $stats) { $stats.mad_ms } else { $null })
        sample_noise_scale_ms    = $sampleNoiseScaleMs
        min_delta_ms             = $(if ($null -ne $stats) { $stats.min_ms } else { $null })
        max_delta_ms             = $(if ($null -ne $stats) { $stats.max_ms } else { $null })
        ci95_low_ms              = $ciLow
        ci95_high_ms             = $ciHigh
        ci95_half_ms             = $ciHalf
        noise_floor_ms           = $calibratedFloorMs
        practical_floor_ms       = $practicalFloorMs
        effective_noise_floor_ms = $effectiveNoiseFloorMs
        baseline_median_ms       = $baselineMedian
        candidate_median_ms      = $candidateMedian
        relative_delta_pct       = $relDeltaPct
        signal_to_noise          = $signalToNoise
    }
}

# Enforce homogeneous build identity (artifact_id + git_commit):
# - In -Mode aa, ALL rounds must be >= 2 copies of the exact same frozen artifact.
# - In -Mode ab, each label group ("A", "B") must have internally homogeneous build identity.
function Assert-HomogeneousGroup([object[]]$Group) {
    if ($null -eq $Group -or $Group.Count -eq 0) { return }
    $firstAid = $Group[0].artifact_id
    $firstCommit = $Group[0].git_commit
    $mismatch = $false
    foreach ($g in $Group) {
        if ([string]::IsNullOrWhiteSpace($g.artifact_id) -or [string]::IsNullOrWhiteSpace($g.git_commit)) {
            $mismatch = $true
        }
        if ($g.artifact_id -ne $firstAid -or $g.git_commit -ne $firstCommit) {
            $mismatch = $true
        }
    }
    if ($mismatch) {
        foreach ($g in $Group) {
            $g.is_valid = $false
            if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) {
                $g.invalid_reason = "build_identity_mismatch"
            } elseif ($g.invalid_reason -notmatch "build_identity_mismatch") {
                $g.invalid_reason = $g.invalid_reason + ";build_identity_mismatch"
            }
        }
    }
}

if ($MyInvocation.InvocationName -eq '.') {
    return
}

# --- Load optional A/A baseline noise floors ---
$metricNoiseMap = @{
    "steady_p50_ms"             = $NoiseFloorMs
    "steady_p99_ms"             = $NoiseFloorMs
    "moving_p50_ms"             = $NoiseFloorMs
    "moving_p99_ms"             = $NoiseFloorMs
    "main_opaque_pass_ms"       = $NoiseFloorMs
    "moving_main_opaque_pass_ms"= $NoiseFloorMs
}
if (-not [string]::IsNullOrWhiteSpace($AaBaselineToml)) {
    if (-not (Test-Path $AaBaselineToml)) {
        Write-ErrLine "AaBaselineToml not found: $AaBaselineToml"
        exit 2
    }
    $aaMap = Parse-FlatToml $AaBaselineToml
    $aaMode = [string](Get-TomlVal $aaMap "mode" "")
    $aaTotalRounds = [int](Get-TomlVal $aaMap "total_rounds" 0)
    $aaValid = [bool](Get-TomlVal $aaMap "all_rounds_valid" $false)
    $aaInvalidRounds = [int](Get-TomlVal $aaMap "invalid_rounds" 1)
    $aaThermal = [string](Get-TomlVal $aaMap "thermal_mode" "")
    $aaProfile = [string](Get-TomlVal $aaMap "profile" "")
    if ($aaMode -ne "aa") {
        Write-ErrLine "AaBaselineToml must have mode=""aa"" (got ""$aaMode""): $AaBaselineToml"
        exit 2
    }
    if ($aaTotalRounds -lt 2) {
        Write-ErrLine "AaBaselineToml must have total_rounds >= 2 (got $aaTotalRounds): $AaBaselineToml"
        exit 2
    }
    if (-not $aaValid -or $aaInvalidRounds -gt 0) {
        Write-ErrLine "AaBaselineToml is invalid (all_rounds_valid=$aaValid, invalid_rounds=$aaInvalidRounds): $AaBaselineToml"
        exit 2
    }
    if ($aaThermal -ne $ThermalMode) {
        Write-ErrLine "AaBaselineToml thermal_mode=""$aaThermal"" does not match -ThermalMode ""$ThermalMode"": $AaBaselineToml"
        exit 2
    }
    if ($aaProfile -ne $Profile) {
        Write-ErrLine "AaBaselineToml profile=""$aaProfile"" does not match -Profile ""$Profile"": $AaBaselineToml"
        exit 2
    }
    foreach ($k in @($metricNoiseMap.Keys)) {
        $sp = Get-TomlVal $aaMap "aa.$k.spread_ms" $null
        if ($null -ne $sp -and [double]$sp -gt $metricNoiseMap[$k]) {
            $metricNoiseMap[$k] = [double]$sp
        }
    }
}

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$stamp = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$roundRecords = New-Object System.Collections.Generic.List[object]

$ReplayTomls = @($ReplayTomls | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$ReplayLabels = @($ReplayLabels | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })

if ($ReplayTomls.Count -gt 0) {
    # Replay/analyze existing TOML+CSV fixtures (deterministic test or post-hoc recomputation)
    if ($Mode -eq "aa") {
        if ($ReplayTomls.Count -lt 2) {
            Write-ErrLine "-ReplayTomls requires >= 2 rounds for -Mode aa (got $($ReplayTomls.Count))"
            exit 2
        }
        $badAaLabels = @($ReplayLabels | Where-Object { $_ -ne "A" })
        if ($badAaLabels.Count -gt 0) {
            Write-ErrLine "-Mode aa requires homogeneous single-artifact rounds with label 'A' (rejected labels: $($badAaLabels -join ', '))"
            exit 2
        }
    }
    $seenReplayPaths = @{}
    foreach ($rp in $ReplayTomls) {
        $normPath = if (Test-Path $rp) { (Resolve-Path $rp).Path.ToLowerInvariant() } else { $rp.Trim().ToLowerInvariant() }
        if ($seenReplayPaths.ContainsKey($normPath)) {
            Write-ErrLine "-ReplayTomls must reference distinct report files per round (duplicate: $rp)"
            exit 2
        }
        $seenReplayPaths[$normPath] = $true
    }
    $schedule = @()
    for ($i = 0; $i -lt $ReplayTomls.Count; $i++) {
        $lbl = if ($Mode -eq "aa") { "A" } elseif ($ReplayLabels.Count -gt $i) { $ReplayLabels[$i] } else {
            switch ($i % 4) { 0 { "A" } 1 { "B" } 2 { "B" } 3 { "A" } }
        }
        $pairId = if ($Mode -eq "aa") { 0 } else { [int][Math]::Floor($i / 2) + 1 }
        $schedule += [pscustomobject]@{
            round  = ($i + 1)
            pair   = $pairId
            label  = $lbl
            toml   = $ReplayTomls[$i]
        }
    }
    foreach ($item in $schedule) {
        $rec = Recompute-RoundMetrics $item.round $item.pair $item.label $item.toml 0
        $roundRecords.Add($rec)
    }
} else {
    # Live execution mode via scripts/bench_runner.ps1
    if ([string]::IsNullOrWhiteSpace($BinaryA)) {
        $targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repoRoot "target" }
        $BinaryA = Join-Path $targetDir "release/verdantor.exe"
    }
    if (-not (Test-Path $BinaryA)) {
        Write-ErrLine "BinaryA not found: $BinaryA"
        exit 2
    }
    $BinaryA = (Resolve-Path $BinaryA).Path

    if ($Mode -eq "ab") {
        if ([string]::IsNullOrWhiteSpace($BinaryB) -or -not (Test-Path $BinaryB)) {
            Write-ErrLine "BinaryB is required in -Mode ab and must exist: $BinaryB"
            exit 2
        }
        $BinaryB = (Resolve-Path $BinaryB).Path
    }

    if ($ThermalMode -eq "hot" -and $WarmupRound.IsPresent) {
        Write-Host "[bench_ab] Running unmeasured hot warmup round (excluded from results)..."
        $warmDir = Join-Path $OutDir "runs-$stamp\warmup"
        $null = Invoke-SingleRunner $BinaryA $warmDir
    }

    $plan = @()
    if ($Mode -eq "aa") {
        if ($Rounds -lt 2) {
            Write-ErrLine "-Rounds must be >= 2 for -Mode aa"
            exit 2
        }
        for ($r = 1; $r -le $Rounds; $r++) {
            $plan += [pscustomobject]@{ round = $r; pair = 0; label = "A"; binary = $BinaryA }
        }
    } else {
        if ($Pairs -lt 1) {
            Write-ErrLine "-Pairs must be >= 1 for -Mode ab"
            exit 2
        }
        $rNum = 0
        for ($p = 1; $p -le $Pairs; $p++) {
            $order = if (($p % 2) -eq 1) { @("A", "B") } else { @("B", "A") }
            foreach ($lbl in $order) {
                $rNum += 1
                $bin = if ($lbl -eq "A") { $BinaryA } else { $BinaryB }
                $plan += [pscustomobject]@{ round = $rNum; pair = $p; label = $lbl; binary = $bin }
            }
        }
    }

    foreach ($step in $plan) {
        if ($ThermalMode -eq "cold" -and $step.round -gt 1 -and $CooldownSecs -gt 0) {
            Write-Host "[bench_ab] Cold thermal cooldown: sleeping $(Fmt-Num $CooldownSecs 1)s before round $($step.round)..."
            Start-Sleep -Milliseconds ([int][Math]::Ceiling($CooldownSecs * 1000.0))
        }
        Write-Host "[bench_ab] Round $($step.round)/$($plan.Count) (pair=$($step.pair), label=$($step.label), thermal=$ThermalMode)..."
        $roundDir = Join-Path $OutDir ("runs-$stamp\round-" + $step.round.ToString("D2") + "-" + $step.label)
        $res = Invoke-SingleRunner $step.binary $roundDir
        $rec = Recompute-RoundMetrics $step.round $step.pair $step.label $res.report_path $res.exit_code
        $roundRecords.Add($rec)
    }
}

$allRounds = @($roundRecords.ToArray())

# Require distinct raw CSV files across all rounds (prevents duplicating one run via copied TOMLs)
$seenCsvPaths = @{}
$dupCsvDetected = $false
foreach ($g in $allRounds) {
    if (-not [string]::IsNullOrWhiteSpace($g.csv_path)) {
        $normCsv = if (Test-Path $g.csv_path) { (Resolve-Path $g.csv_path).Path.ToLowerInvariant() } else { $g.csv_path.Trim().ToLowerInvariant() }
        if ($seenCsvPaths.ContainsKey($normCsv)) {
            $dupCsvDetected = $true
        } else {
            $seenCsvPaths[$normCsv] = $true
        }
    }
}
if ($dupCsvDetected) {
    foreach ($g in $allRounds) {
        $g.is_valid = $false
        if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) {
            $g.invalid_reason = "duplicate_raw_csv"
        } elseif ($g.invalid_reason -notmatch "duplicate_raw_csv") {
            $g.invalid_reason = $g.invalid_reason + ";duplicate_raw_csv"
        }
    }
}

if ($Mode -eq "aa") {
    Assert-HomogeneousGroup $allRounds
} else {
    $labelGroups = @($allRounds | ForEach-Object { $_.label } | Select-Object -Unique)
    foreach ($lbl in $labelGroups) {
        $grp = @($allRounds | Where-Object { $_.label -eq $lbl })
        Assert-HomogeneousGroup $grp
    }
}
if ($Mode -eq "aa" -and $allRounds.Count -lt 2) {
    foreach ($g in $allRounds) {
        $g.is_valid = $false
        if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) {
            $g.invalid_reason = "aa_insufficient_rounds"
        } elseif ($g.invalid_reason -notmatch "aa_insufficient_rounds") {
            $g.invalid_reason = $g.invalid_reason + ";aa_insufficient_rounds"
        }
    }
}

$invalidRounds = @($allRounds | Where-Object { -not $_.is_valid })
$anyInvalid = ($invalidRounds.Count -gt 0)
$anySteadyGpuMissing = (@($allRounds | Where-Object { (-not $_.steady_gpu_available) -or ($_.steady_main_opaque_samples -le 0) -or ($null -eq $_.steady_main_opaque_ms) }).Count -gt 0)
$anyMovingGpuMissing = (@($allRounds | Where-Object { (-not $_.moving_gpu_available) -or ($_.moving_main_opaque_samples -le 0) -or ($null -eq $_.moving_main_opaque_ms) }).Count -gt 0)

# Write raw rounds CSV (preserving ALL rounds including invalid/slow)
$roundsCsvPath = Join-Path $OutDir "ab-rounds-$Mode-$stamp.csv"
$roundCsvLines = New-Object System.Collections.Generic.List[string]
$roundCsvLines.Add("round,pair,label,thermal_mode,profile,is_valid,formal_eligible,invalid_reason,artifact_id,git_commit,runner_exit,termination,steady_samples,steady_p50_ms,steady_p99_ms,moving_samples,moving_p50_ms,moving_p99_ms,steady_gpu_available,steady_gpu_missing_reason,steady_main_opaque_samples,steady_main_opaque_ms,steady_depth_prepass_ms,steady_shadow_pass_ms,steady_gpu_total_ms,moving_gpu_available,moving_main_opaque_samples,moving_main_opaque_ms,report_path,csv_path")
foreach ($r in $allRounds) {
    $roundCsvLines.Add((@(
        $r.round, $r.pair, $r.label, $r.thermal_mode, $r.profile,
        $r.is_valid.ToString().ToLowerInvariant(), $r.formal_acceptance_eligible.ToString().ToLowerInvariant(),
        (Fmt-TomlStr $r.invalid_reason), (Fmt-TomlStr $r.artifact_id), (Fmt-TomlStr $r.git_commit),
        $r.runner_exit, $r.termination,
        $r.steady_samples, (Fmt-CsvNum $r.steady_p50_ms 4), (Fmt-CsvNum $r.steady_p99_ms 4),
        $r.moving_samples, (Fmt-CsvNum $r.moving_p50_ms 4), (Fmt-CsvNum $r.moving_p99_ms 4),
        $r.steady_gpu_available.ToString().ToLowerInvariant(), $r.steady_gpu_missing_reason,
        $r.steady_main_opaque_samples, (Fmt-CsvNum $r.steady_main_opaque_ms 4), (Fmt-CsvNum $r.steady_depth_prepass_ms 4),
        (Fmt-CsvNum $r.steady_shadow_pass_ms 4), (Fmt-CsvNum $r.steady_gpu_total_ms 4),
        $r.moving_gpu_available.ToString().ToLowerInvariant(), $r.moving_main_opaque_samples, (Fmt-CsvNum $r.moving_main_opaque_ms 4),
        (Fmt-TomlStr $r.report_path), (Fmt-TomlStr $r.csv_path)
    ) -join ","))
}
[System.IO.File]::WriteAllLines($roundsCsvPath, $roundCsvLines, [System.Text.Encoding]::UTF8)

$summaryTomlPath = Join-Path $OutDir "ab-summary-$Mode-$stamp.toml"
$tomlLines = New-Object System.Collections.Generic.List[string]
$tomlLines.Add("schema_version = 1")
$tomlLines.Add("mode = $(Fmt-TomlStr $Mode)")
$tomlLines.Add("profile = $(Fmt-TomlStr $Profile)")
$tomlLines.Add("thermal_mode = $(Fmt-TomlStr $ThermalMode)")
$tomlLines.Add("cooldown_secs = $(Fmt-Num $CooldownSecs 2)")
$tomlLines.Add("target_delta_ms = $(Fmt-Num $TargetDeltaMs 4)")
$tomlLines.Add("total_rounds = $($allRounds.Count)")
$tomlLines.Add("invalid_rounds = $($invalidRounds.Count)")
$tomlLines.Add("all_rounds_valid = $( (-not $anyInvalid).ToString().ToLowerInvariant() )")
$tomlLines.Add("rounds_csv_path = $(Fmt-TomlStr $roundsCsvPath)")

Write-Host ""
Write-Host "=== Verdantor AB/AA Summary [mode=$Mode | profile=$Profile | thermal=$ThermalMode | rounds=$($allRounds.Count) | valid=$(-not $anyInvalid)] ==="

$pairsCsvPath = ""
if ($Mode -eq "aa") {
    $metricGetters = @(
        @{ name = "steady_p50_ms"; prop = "steady_p50_ms" },
        @{ name = "steady_p99_ms"; prop = "steady_p99_ms" },
        @{ name = "moving_p50_ms"; prop = "moving_p50_ms" },
        @{ name = "moving_p99_ms"; prop = "moving_p99_ms" },
        @{ name = "main_opaque_pass_ms"; prop = "steady_main_opaque_ms" },
        @{ name = "moving_main_opaque_pass_ms"; prop = "moving_main_opaque_ms" }
    )
    foreach ($mg in $metricGetters) {
        $vals = @()
        foreach ($r in $allRounds) {
            $v = $r.$($mg.prop)
            if ($null -ne $v) { $vals += [double]$v }
        }
        $st = Compute-SpreadStats $vals
        $tomlLines.Add("")
        $tomlLines.Add("[aa.$($mg.name)]")
        if ($null -ne $st -and $allRounds.Count -ge 2 -and $vals.Count -eq $allRounds.Count -and (-not $anyInvalid)) {
            $tomlLines.Add("count = $($st.count)")
            $tomlLines.Add("min_ms = $(Fmt-Num $st.min_ms 4)")
            $tomlLines.Add("max_ms = $(Fmt-Num $st.max_ms 4)")
            $tomlLines.Add("mean_ms = $(Fmt-Num $st.mean_ms 4)")
            $tomlLines.Add("median_ms = $(Fmt-Num $st.median_ms 4)")
            $tomlLines.Add("stddev_ms = $(Fmt-Num $st.stddev_ms 4)")
            $tomlLines.Add("mad_ms = $(Fmt-Num $st.mad_ms 4)")
            $tomlLines.Add("spread_ms = $(Fmt-Num $st.spread_ms 4)")
            Write-Host ("  AA {0,-26} : n={1} min={2} max={3} mean={4} med={5} stddev={6} spread={7} ms" -f $mg.name, $st.count, (Fmt-Num $st.min_ms 3), (Fmt-Num $st.max_ms 3), (Fmt-Num $st.mean_ms 3), (Fmt-Num $st.median_ms 3), (Fmt-Num $st.stddev_ms 3), (Fmt-Num $st.spread_ms 3))
        } else {
            $tomlLines.Add("count = $($vals.Count)")
            $tomlLines.Add('status = "missing_samples"')
            Write-Host ("  AA {0,-26} : MISSING ({1}/{2} rounds)" -f $mg.name, $vals.Count, $allRounds.Count)
        }
    }
} else {
    $pairIds = @($allRounds | ForEach-Object { $_.pair } | Select-Object -Unique | Sort-Object)
    $pairRows = New-Object System.Collections.Generic.List[object]
    foreach ($pairId in $pairIds) {
        $aRun = @($allRounds | Where-Object { $_.pair -eq $pairId -and $_.label -eq "A" }) | Select-Object -First 1
        $bRun = @($allRounds | Where-Object { $_.pair -eq $pairId -and $_.label -eq "B" }) | Select-Object -First 1
        if ($null -eq $aRun -or $null -eq $bRun) {
            $anyInvalid = $true
            continue
        }
        $deltaFn = {
            param($aVal, $bVal)
            if ($null -eq $aVal -or $null -eq $bVal) { return $null }
            return ([double]$bVal - [double]$aVal)
        }
        $pairRows.Add([pscustomobject]@{
            pair                        = $pairId
            order                       = $(if ($aRun.round -lt $bRun.round) { "AB" } else { "BA" })
            pair_valid                  = ($aRun.is_valid -and $bRun.is_valid)
            a_run                       = $aRun
            b_run                       = $bRun
            delta_steady_p50_ms         = (& $deltaFn $aRun.steady_p50_ms $bRun.steady_p50_ms)
            delta_steady_p99_ms         = (& $deltaFn $aRun.steady_p99_ms $bRun.steady_p99_ms)
            delta_moving_p50_ms         = (& $deltaFn $aRun.moving_p50_ms $bRun.moving_p50_ms)
            delta_moving_p99_ms         = (& $deltaFn $aRun.moving_p99_ms $bRun.moving_p99_ms)
            delta_main_opaque_pass_ms   = (& $deltaFn $aRun.steady_main_opaque_ms $bRun.steady_main_opaque_ms)
            delta_moving_main_opaque_ms = (& $deltaFn $aRun.moving_main_opaque_ms $bRun.moving_main_opaque_ms)
        })
    }

    $pairsCsvPath = Join-Path $OutDir "ab-pairs-$Mode-$stamp.csv"
    $pairCsvLines = New-Object System.Collections.Generic.List[string]
    $pairCsvLines.Add("pair,order,pair_valid,delta_steady_p50_ms,delta_steady_p99_ms,delta_moving_p50_ms,delta_moving_p99_ms,delta_main_opaque_pass_ms,delta_moving_main_opaque_ms")
    foreach ($pr in $pairRows) {
        $pairCsvLines.Add((@(
            $pr.pair, $pr.order, $pr.pair_valid.ToString().ToLowerInvariant(),
            (Fmt-CsvNum $pr.delta_steady_p50_ms 4), (Fmt-CsvNum $pr.delta_steady_p99_ms 4),
            (Fmt-CsvNum $pr.delta_moving_p50_ms 4), (Fmt-CsvNum $pr.delta_moving_p99_ms 4),
            (Fmt-CsvNum $pr.delta_main_opaque_pass_ms 4), (Fmt-CsvNum $pr.delta_moving_main_opaque_ms 4)
        ) -join ","))
    }
    [System.IO.File]::WriteAllLines($pairsCsvPath, $pairCsvLines, [System.Text.Encoding]::UTF8)
    $tomlLines.Add("pairs_csv_path = $(Fmt-TomlStr $pairsCsvPath)")

    $abSpecs = @(
        @{ name = "steady_p50_ms"; prop = "delta_steady_p50_ms"; round_prop = "steady_p50_ms"; gpu = $false; gpu_missing = $false },
        @{ name = "steady_p99_ms"; prop = "delta_steady_p99_ms"; round_prop = "steady_p99_ms"; gpu = $false; gpu_missing = $false },
        @{ name = "moving_p50_ms"; prop = "delta_moving_p50_ms"; round_prop = "moving_p50_ms"; gpu = $false; gpu_missing = $false },
        @{ name = "moving_p99_ms"; prop = "delta_moving_p99_ms"; round_prop = "moving_p99_ms"; gpu = $false; gpu_missing = $false },
        @{ name = "main_opaque_pass_ms"; prop = "delta_main_opaque_pass_ms"; round_prop = "steady_main_opaque_ms"; gpu = $true; gpu_missing = $anySteadyGpuMissing },
        @{ name = "moving_main_opaque_pass_ms"; prop = "delta_moving_main_opaque_ms"; round_prop = "moving_main_opaque_ms"; gpu = $true; gpu_missing = $anyMovingGpuMissing }
    )
    foreach ($sp in $abSpecs) {
        $deltas = @()
        $baseVals = @()
        $candVals = @()
        foreach ($pr in $pairRows) {
            $v = $pr.$($sp.prop)
            if ($null -ne $v) { $deltas += [double]$v }
            $av = $pr.a_run.$($sp.round_prop)
            if ($null -ne $av) { $baseVals += [double]$av }
            $bv = $pr.b_run.$($sp.round_prop)
            if ($null -ne $bv) { $candVals += [double]$bv }
        }
        $eval = Evaluate-AbMetric $sp.name $sp.gpu $allRounds $deltas $metricNoiseMap[$sp.name] $anyInvalid $sp.gpu_missing $baseVals $candVals
        $tomlLines.Add("")
        $tomlLines.Add("[verdict.$($sp.name)]")
        $tomlLines.Add("verdict = $(Fmt-TomlStr $eval.verdict)")
        $tomlLines.Add("reason = $(Fmt-TomlStr $eval.reason)")
        $tomlLines.Add("pairs = $($eval.pairs)")
        $tomlLines.Add("noise_floor_ms = $(Fmt-Num $eval.noise_floor_ms 4)")
        $tomlLines.Add("practical_floor_ms = $(Fmt-Num $eval.practical_floor_ms 4)")
        $tomlLines.Add("effective_noise_floor_ms = $(Fmt-Num $eval.effective_noise_floor_ms 4)")
        if ($null -ne $eval.baseline_median_ms) {
            $tomlLines.Add("baseline_median_ms = $(Fmt-Num $eval.baseline_median_ms 4)")
        }
        if ($null -ne $eval.candidate_median_ms) {
            $tomlLines.Add("candidate_median_ms = $(Fmt-Num $eval.candidate_median_ms 4)")
        }
        if ($null -ne $eval.mean_delta_ms) {
            $tomlLines.Add("mean_delta_ms = $(Fmt-Num $eval.mean_delta_ms 4)")
            $tomlLines.Add("median_delta_ms = $(Fmt-Num $eval.median_delta_ms 4)")
            $tomlLines.Add("stddev_ms = $(Fmt-Num $eval.stddev_ms 4)")
            $tomlLines.Add("spread_ms = $(Fmt-Num $eval.spread_ms 4)")
            $tomlLines.Add("mad_ms = $(Fmt-Num $eval.mad_ms 4)")
            $tomlLines.Add("sample_noise_scale_ms = $(Fmt-Num $eval.sample_noise_scale_ms 4)")
            $tomlLines.Add("min_delta_ms = $(Fmt-Num $eval.min_delta_ms 4)")
            $tomlLines.Add("max_delta_ms = $(Fmt-Num $eval.max_delta_ms 4)")
        }
        if ($null -ne $eval.relative_delta_pct) {
            $tomlLines.Add("relative_delta_pct = $(Fmt-Num $eval.relative_delta_pct 4)")
        }
        if ($null -ne $eval.signal_to_noise) {
            $tomlLines.Add("signal_to_noise = $(Fmt-Num $eval.signal_to_noise 4)")
        }
        if ($null -ne $eval.ci95_low_ms) {
            $tomlLines.Add("ci95_low_ms = $(Fmt-Num $eval.ci95_low_ms 4)")
            $tomlLines.Add("ci95_high_ms = $(Fmt-Num $eval.ci95_high_ms 4)")
            $tomlLines.Add("ci95_half_ms = $(Fmt-Num $eval.ci95_half_ms 4)")
        }
        Write-Host ("  AB {0,-26} : verdict={1,-26} mean={2} med={3} ms noise={4} floor={5} CI=[{6}, {7}] ({8})" -f `
            $eval.metric, `
            $eval.verdict, `
            (Fmt-Num $eval.mean_delta_ms 3), `
            (Fmt-Num $eval.median_delta_ms 3), `
            (Fmt-Num $eval.sample_noise_scale_ms 3), `
            (Fmt-Num $eval.effective_noise_floor_ms 3), `
            (Fmt-Num $eval.ci95_low_ms 3), `
            (Fmt-Num $eval.ci95_high_ms 3), `
            $eval.reason)
    }
}

[System.IO.File]::WriteAllLines($summaryTomlPath, $tomlLines, [System.Text.Encoding]::UTF8)
Write-Host "artifacts : summary=$summaryTomlPath rounds_csv=$roundsCsvPath"
if ($anyInvalid) {
    exit 1
}
exit 0
