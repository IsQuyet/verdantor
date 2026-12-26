<#
.SYNOPSIS
    Verdantor outer A/A ROPE calibration & interleaved AB/BA multi-stage orchestrator (Windows PowerShell 5.1).

.DESCRIPTION
    Orchestrates single-process multi-stage benchmark suites via scripts/bench_runner.ps1 (TOML schema v3,
    quality_standard = "single_strict") in alternating AB/BA pairs, aligns all measured stages (skipping
    warmup), and classifies every stage metric using the 95% two-sided Student-t CI-vs-ROPE four-state model:

      - improved     : ci_high < -delta - eps
      - regressed    : ci_low  > +delta + eps
      - equivalent   : delta > eps && ci_low >= -delta - eps && ci_high <= +delta + eps
      - inconclusive : all remaining valid cases (n < 2, CI straddling +/-delta, noisy, or uncalibrated delta=0)

    Overall (and per-stage) deterministic aggregation rules:
      1. Any validity failure or 0 metrics                         -> invalid
      2. Any metric regressed                                      -> regressed
      3. All metrics equivalent                                    -> equivalent
      4. At least one metric improved AND zero inconclusive        -> improved
      5. Otherwise (at least one inconclusive, zero regressed)     -> inconclusive

    A/A ROPE calibration formula (transparent, zero hardcoded metric constants):
      aa_sd      = sqrt(2) * sd(aa_rounds)     (paired-difference SD estimator for independent A runs, n >= 2)
      rope_delta = k * aa_sd                   (default k = 2.0 via -AaRopeMultiplier)
#>
param(
    [ValidateSet("aa", "ab")]
    [string]$Mode = "ab",

    [AllowEmptyString()]
    [string]$Suite = "render",

    [AllowEmptyString()]
    [string]$Stages = "",

    [string]$BinaryA = "",

    [string]$BinaryB = "",

    [int]$Rounds = 3,

    [int]$Pairs = 2,

    [ValidateSet("cold", "hot")]
    [string]$ThermalMode = "cold",

    [double]$CooldownSecs = 30.0,

    [switch]$WarmupRound,

    [double]$WarmupSecs = 0,

    [double]$SteadySecs = 0,

    [double]$RopeDelta = 0.0,

    [Alias("NoiseFloor")]
    [double]$NoiseFloorMs = 0.0,

    [hashtable]$MetricRopeDeltas = @{},

    [double]$AaRopeMultiplier = 2.0,

    [string]$AaBaselineToml = "",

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

# Normalize case-insensitive ValidateSet parameters immediately so all downstream -ceq branches are exact.
$Mode = $Mode.ToLowerInvariant()
$ThermalMode = $ThermalMode.ToLowerInvariant()

$Inv = [System.Globalization.CultureInfo]::InvariantCulture
$script:BoundaryEps = 1e-6
$script:WarmupMinSecs = 3.0
$script:SteadyMinSecs = 10.0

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
    if ($null -eq $Text) { return $null }
    $trimmed = $Text.Trim()
    if ($trimmed.Length -eq 0) { return $null }
    $v = 0.0
    if ([double]::TryParse($trimmed, [System.Globalization.NumberStyles]::Float, $Inv, [ref]$v)) {
        if (-not [double]::IsNaN($v) -and -not [double]::IsInfinity($v)) {
            return $v
        }
    }
    return $null
}

function Test-FiniteDouble($Val) {
    if ($null -eq $Val -or ($Val -is [bool]) -or ($Val -is [string])) { return $false }
    try {
        $d = [double]$Val
    } catch {
        return $false
    }
    return (-not [double]::IsNaN($d) -and -not [double]::IsInfinity($d))
}

function Fmt-Num($Val, [int]$Digits = 4) {
    if (-not (Test-FiniteDouble $Val)) { return "N/A" }
    return ([double]$Val).ToString("F$Digits", $Inv)
}

function Add-TomlNumIfFinite($Lines, [string]$Key, $Val, [int]$Digits = 6) {
    if (Test-FiniteDouble $Val) {
        $Lines.Add("$Key = $(([double]$Val).ToString("F$Digits", $Inv))")
    }
}

function Fmt-CsvNum($Val, [int]$Digits = 6) {
    if (-not (Test-FiniteDouble $Val)) { return "" }
    return ([double]$Val).ToString("F$Digits", $Inv)
}

function Fmt-TomlStr([string]$Text) {
    if ($null -eq $Text) { return '""' }
    $esc = $Text.Replace('\', '\\').Replace('"', '\"').Replace("`r", '\r').Replace("`n", '\n').Replace("`t", '\t')
    return '"' + $esc + '"'
}

function Fmt-TomlStringArray([string[]]$Items) {
    if ($null -eq $Items -or $Items.Length -eq 0) { return "[]" }
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($it in $Items) {
        $parts.Add((Fmt-TomlStr $it))
    }
    return "[" + ($parts -join ", ") + "]"
}

# --- Strict Case-Sensitive TOML v3 Parser (isolates [[...]], rejects triple-quoted multi-line strings) ---

function Strip-TomlInlineComment([string]$Line) {
    $inDouble = $false
    $inSingle = $false
    $escaped = $false
    for ($i = 0; $i -lt $Line.Length; $i++) {
        $ch = $Line[$i]
        if ($inDouble) {
            if ($escaped) {
                $escaped = $false
            } elseif ($ch -eq '\') {
                $escaped = $true
            } elseif ($ch -eq '"') {
                $inDouble = $false
            }
        } elseif ($inSingle) {
            if ($ch -eq "'") {
                $inSingle = $false
            }
        } else {
            if ($ch -eq '"') {
                $inDouble = $true
            } elseif ($ch -eq "'") {
                $inSingle = $true
            } elseif ($ch -eq '#') {
                return $Line.Substring(0, $i)
            }
        }
    }
    return $Line
}

function Find-TomlBracketBalance([string]$Text) {
    $depth = 0
    $inDouble = $false
    $inSingle = $false
    $escaped = $false
    for ($i = 0; $i -lt $Text.Length; $i++) {
        $ch = $Text[$i]
        if ($inDouble) {
            if ($escaped) {
                $escaped = $false
            } elseif ($ch -eq '\') {
                $escaped = $true
            } elseif ($ch -eq '"') {
                $inDouble = $false
            }
        } elseif ($inSingle) {
            if ($ch -eq "'") {
                $inSingle = $false
            }
        } else {
            if ($ch -eq '"') {
                $inDouble = $true
            } elseif ($ch -eq "'") {
                $inSingle = $true
            } elseif ($ch -eq '[') {
                $depth++
            } elseif ($ch -eq ']') {
                $depth--
            }
        }
    }
    return [pscustomobject]@{
        depth     = $depth
        in_string = ($inDouble -or $inSingle)
    }
}

function Split-TomlArrayElements([string]$Inner) {
    $elems = New-Object System.Collections.Generic.List[string]
    $cur = New-Object System.Text.StringBuilder
    $depth = 0
    $inDouble = $false
    $inSingle = $false
    $escaped = $false

    for ($i = 0; $i -lt $Inner.Length; $i++) {
        $ch = $Inner[$i]
        if ($inDouble) {
            [void]$cur.Append($ch)
            if ($escaped) {
                $escaped = $false
            } elseif ($ch -eq '\') {
                $escaped = $true
            } elseif ($ch -eq '"') {
                $inDouble = $false
            }
        } elseif ($inSingle) {
            [void]$cur.Append($ch)
            if ($ch -eq "'") {
                $inSingle = $false
            }
        } else {
            if ($ch -eq '"') {
                $inDouble = $true
                [void]$cur.Append($ch)
            } elseif ($ch -eq "'") {
                $inSingle = $true
                [void]$cur.Append($ch)
            } elseif ($ch -eq '[') {
                $depth++
                [void]$cur.Append($ch)
            } elseif ($ch -eq ']') {
                $depth--
                if ($depth -lt 0) { return $null }
                [void]$cur.Append($ch)
            } elseif ($ch -eq ',' -and $depth -eq 0) {
                $tok = $cur.ToString().Trim()
                if ($tok.Length -eq 0) { return $null }
                $elems.Add($tok)
                [void]$cur.Clear()
            } else {
                [void]$cur.Append($ch)
            }
        }
    }
    if ($inDouble -or $inSingle -or $depth -ne 0) {
        return $null
    }
    $tail = $cur.ToString().Trim()
    if ($tail.Length -gt 0) {
        $elems.Add($tail)
    }
    return ,($elems.ToArray())
}

function Unescape-TomlBasicString([string]$RawInside) {
    $sb = New-Object System.Text.StringBuilder
    $i = 0
    while ($i -lt $RawInside.Length) {
        $ch = $RawInside[$i]
        if ($ch -eq '\') {
            if ($i + 1 -ge $RawInside.Length) { return $null }
            $next = $RawInside[$i + 1]
            switch -CaseSensitive ($next) {
                '"'  { [void]$sb.Append('"');  $i += 2 }
                '\'  { [void]$sb.Append('\');  $i += 2 }
                'n'  { [void]$sb.Append("`n"); $i += 2 }
                'r'  { [void]$sb.Append("`r"); $i += 2 }
                't'  { [void]$sb.Append("`t"); $i += 2 }
                'b'  { [void]$sb.Append([char]8);  $i += 2 }
                'f'  { [void]$sb.Append([char]12); $i += 2 }
                default { return $null }
            }
        } elseif ($ch -eq '"') {
            # Unescaped quote inside basic string -> malformed
            return $null
        } else {
            [void]$sb.Append($ch)
            $i++
        }
    }
    return $sb.ToString()
}

function Parse-TomlValue([string]$RawVal) {
    $val = $RawVal.Trim()
    if ($val.Length -eq 0) {
        return @{ kind = "invalid"; raw = $RawVal }
    }
    if ($val.StartsWith('"')) {
        if (-not $val.EndsWith('"') -or $val.Length -lt 2) {
            return @{ kind = "invalid"; raw = $RawVal }
        }
        $unq = Unescape-TomlBasicString ($val.Substring(1, $val.Length - 2))
        if ($null -eq $unq) {
            return @{ kind = "invalid"; raw = $RawVal }
        }
        return @{ kind = "string"; value = $unq }
    }
    if ($val.StartsWith("'")) {
        if (-not $val.EndsWith("'") -or $val.Length -lt 2) {
            return @{ kind = "invalid"; raw = $RawVal }
        }
        $innerLit = $val.Substring(1, $val.Length - 2)
        if ($innerLit.Contains("'")) {
            return @{ kind = "invalid"; raw = $RawVal }
        }
        return @{ kind = "string"; value = $innerLit }
    }
    if ($val -ceq "true") {
        return @{ kind = "bool"; value = $true }
    }
    if ($val -ceq "false") {
        return @{ kind = "bool"; value = $false }
    }
    if ($val.StartsWith("[")) {
        if (-not $val.EndsWith("]")) {
            return @{ kind = "invalid"; raw = $RawVal }
        }
        $inner = $val.Substring(1, $val.Length - 2)
        if ([string]::IsNullOrWhiteSpace($inner)) {
            return @{ kind = "array"; items = @() }
        }
        $elemTokens = Split-TomlArrayElements $inner
        if ($null -eq $elemTokens) {
            return @{ kind = "invalid"; raw = $RawVal }
        }
        $parsedItems = New-Object System.Collections.Generic.List[object]
        foreach ($tok in $elemTokens) {
            $p = Parse-TomlValue $tok
            if ($p.kind -ceq "invalid" -or $p.kind -ceq "nonfinite") {
                return @{ kind = "invalid"; raw = $RawVal }
            }
            $parsedItems.Add($p)
        }
        return @{ kind = "array"; items = $parsedItems.ToArray() }
    }
    if ($val -match '^[+-]?(?:nan|inf|infinity)$') {
        return @{ kind = "nonfinite"; raw = $val }
    }
    if ($val -cmatch '^[+-]?\d(?:_?\d)*$') {
        $cleanInt = $val.Replace("_", "")
        $iv = [long]0
        if ([long]::TryParse($cleanInt, [System.Globalization.NumberStyles]::Integer, $Inv, [ref]$iv)) {
            return @{ kind = "int"; value = $iv }
        }
    }
    if ($val -cmatch '^[+-]?\d(?:_?\d)*(?:\.\d(?:_?\d)*)?(?:[eE][+-]?\d(?:_?\d)*)?$') {
        $cleanFlt = $val.Replace("_", "")
        $dv = 0.0
        if ([double]::TryParse($cleanFlt, [System.Globalization.NumberStyles]::Float, $Inv, [ref]$dv)) {
            if (-not [double]::IsNaN($dv) -and -not [double]::IsInfinity($dv)) {
                return @{ kind = "float"; value = $dv }
            }
            return @{ kind = "nonfinite"; raw = $val }
        }
    }
    return @{ kind = "invalid"; raw = $RawVal }
}

function Parse-StrictTomlContent([string]$Content) {
    if ($null -eq $Content) {
        return [pscustomobject]@{ ok = $false; error = "empty_toml"; sections = $null; array_tables = $null }
    }
    if ($Content -cmatch '("""|'''''')') {
        return [pscustomobject]@{ ok = $false; error = "unsupported_multiline_string"; sections = $null; array_tables = $null }
    }

    $sections = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
    $arrayTables = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::Ordinal)
    $rootDict = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
    $sections[""] = $rootDict

    $currentSection = ""
    $inArrayTable = $false
    $rawLines = $Content -split "`r?`n"
    $lineIdx = 0

    while ($lineIdx -lt $rawLines.Length) {
        $rawLine = $rawLines[$lineIdx]
        $lineIdx++

        $stripped = (Strip-TomlInlineComment $rawLine).Trim()
        if ($stripped.Length -eq 0) {
            continue
        }

        if ($stripped -cmatch '^\[\[([^\[\]]+)\]\]$') {
            $arrName = $Matches[1].Trim()
            if ($arrName.Length -eq 0) {
                return [pscustomobject]@{ ok = $false; error = "empty_array_table_header"; sections = $null; array_tables = $null }
            }
            [void]$arrayTables.Add($arrName)
            $currentSection = "[[$arrName]]"
            $inArrayTable = $true
            continue
        }

        if ($stripped -cmatch '^\[([^\[\]]+)\]$') {
            $tblName = $Matches[1].Trim()
            if ($tblName.Length -eq 0) {
                return [pscustomobject]@{ ok = $false; error = "empty_table_header"; sections = $null; array_tables = $null }
            }
            if ($sections.ContainsKey($tblName)) {
                return [pscustomobject]@{ ok = $false; error = "duplicate_toml_table:$tblName"; sections = $null; array_tables = $null }
            }
            $currentSection = $tblName
            $inArrayTable = $false
            $sections[$currentSection] = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
            continue
        }

        $eqIdx = $stripped.IndexOf("=")
        if ($eqIdx -lt 1) {
            return [pscustomobject]@{ ok = $false; error = "malformed_toml_line"; sections = $null; array_tables = $null }
        }

        $key = $stripped.Substring(0, $eqIdx).Trim()
        $valBuf = $stripped.Substring($eqIdx + 1).Trim()

        if ($valBuf.StartsWith("[")) {
            $bal = Find-TomlBracketBalance $valBuf
            while ($bal.depth -gt 0 -and (-not $bal.in_string)) {
                if ($lineIdx -ge $rawLines.Length) {
                    return [pscustomobject]@{ ok = $false; error = "unclosed_toml_array"; sections = $null; array_tables = $null }
                }
                $nextRaw = $rawLines[$lineIdx]
                $lineIdx++
                $nextStripped = (Strip-TomlInlineComment $nextRaw).Trim()
                if ($nextStripped.Length -eq 0) { continue }
                $valBuf = $valBuf + " " + $nextStripped
                $bal = Find-TomlBracketBalance $valBuf
            }
            if ($bal.depth -ne 0 -or $bal.in_string) {
                return [pscustomobject]@{ ok = $false; error = "unbalanced_toml_array"; sections = $null; array_tables = $null }
            }
        }

        $parsed = Parse-TomlValue $valBuf
        if ($parsed.kind -ceq "invalid") {
            return [pscustomobject]@{ ok = $false; error = "invalid_toml_value:$currentSection.$key"; sections = $null; array_tables = $null }
        }
        if ($parsed.kind -ceq "nonfinite") {
            return [pscustomobject]@{ ok = $false; error = "nonfinite_toml_value:$currentSection.$key"; sections = $null; array_tables = $null }
        }

        if ($inArrayTable) {
            # Keys inside [[...]] array-of-tables are validated above and isolated from regular tables.
            continue
        }

        $secDict = $sections[$currentSection]
        if ($secDict.ContainsKey($key)) {
            return [pscustomobject]@{ ok = $false; error = "duplicate_toml_key:$currentSection.$key"; sections = $null; array_tables = $null }
        }
        $secDict[$key] = $parsed
    }

    return [pscustomobject]@{
        ok           = $true
        error        = ""
        sections     = $sections
        array_tables = $arrayTables
    }
}

function Parse-StrictToml([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path) -or -not (Test-Path $Path)) {
        return [pscustomobject]@{ ok = $false; error = "file_not_found"; sections = $null; array_tables = $null }
    }
    $raw = Get-Content -Path $Path -Raw -Encoding UTF8
    return Parse-StrictTomlContent $raw
}

function Test-TomlSection($Doc, [string]$Section) {
    if ($null -eq $Doc -or (-not $Doc.ok) -or $null -eq $Doc.sections) { return $false }
    return $Doc.sections.ContainsKey($Section)
}

function Get-TomlEntry($Doc, [string]$Section, [string]$Key) {
    if (-not (Test-TomlSection $Doc $Section)) { return $null }
    $sec = $Doc.sections[$Section]
    if ($sec.ContainsKey($Key)) { return $sec[$Key] }
    return $null
}

function Get-TomlBool($Doc, [string]$Section, [string]$Key) {
    $e = Get-TomlEntry $Doc $Section $Key
    if ($null -ne $e -and $e.kind -ceq "bool") { return [bool]$e.value }
    return $null
}

function Get-TomlInt($Doc, [string]$Section, [string]$Key) {
    $e = Get-TomlEntry $Doc $Section $Key
    if ($null -ne $e -and $e.kind -ceq "int") { return [long]$e.value }
    return $null
}

function Get-TomlNumber($Doc, [string]$Section, [string]$Key) {
    $e = Get-TomlEntry $Doc $Section $Key
    if ($null -eq $e) { return $null }
    if ($e.kind -ceq "int" -or $e.kind -ceq "float") {
        $d = [double]$e.value
        if (Test-FiniteDouble $d) { return $d }
    }
    return $null
}

function Get-TomlString($Doc, [string]$Section, [string]$Key) {
    $e = Get-TomlEntry $Doc $Section $Key
    if ($null -ne $e -and $e.kind -ceq "string") { return [string]$e.value }
    return $null
}

function Get-TomlStringArray($Doc, [string]$Section, [string]$Key) {
    $e = Get-TomlEntry $Doc $Section $Key
    if ($null -eq $e -or $e.kind -cne "array") { return $null }
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($it in $e.items) {
        if ($it.kind -cne "string") { return $null }
        $out.Add([string]$it.value)
    }
    return ,($out.ToArray())
}

function Test-StringArrayEqualOrdinal([string[]]$Actual, [string[]]$Expected) {
    if ($null -eq $Actual -or $null -eq $Expected) { return $false }
    if ($Actual.Length -ne $Expected.Length) { return $false }
    for ($i = 0; $i -lt $Actual.Length; $i++) {
        if (-not [string]::Equals($Actual[$i], $Expected[$i], [System.StringComparison]::Ordinal)) {
            return $false
        }
    }
    return $true
}

# --- Multi-Stage Metric Extraction & Alignment (TOML schema v3) ---

function New-MetricReading(
    [string]$Name,
    [string]$Unit,
    [bool]$Required,
    [bool]$IsGpu,
    $Entry,
    [bool]$GpuAvailable = $true,
    [string]$GpuMissingReason = ""
) {
    $present = ($null -ne $Entry)
    $val = $null
    $invalidVal = $false
    if ($present) {
        if ($Entry.kind -ceq "int" -or $Entry.kind -ceq "float") {
            $d = [double]$Entry.value
            if (Test-FiniteDouble $d) {
                $val = $d
            } else {
                $invalidVal = $true
            }
        } else {
            $invalidVal = $true
        }
    }
    return [pscustomobject]@{
        name               = $Name
        unit               = $Unit
        required           = $Required
        is_gpu             = $IsGpu
        present            = $present
        value              = $val
        invalid_value      = $invalidVal
        gpu_available      = $GpuAvailable
        gpu_missing_reason = $GpuMissingReason
    }
}

function Add-GpuPassReadings($List, $Doc, [string]$GpuBaseSection) {
    $avail = Get-TomlBool $Doc $GpuBaseSection "available"
    $missingReason = Get-TomlString $Doc $GpuBaseSection "missing_reason"
    if ($null -eq $missingReason) { $missingReason = "" }
    $gpuAvail = ($avail -eq $true)

    foreach ($passDef in @(
        @{ name = "main_opaque_pass_ms"; sub = "main_opaque_pass" },
        @{ name = "gpu_total_ms";        sub = "gpu_total" }
    )) {
        $subSec = "$GpuBaseSection.$($passDef.sub)"
        $samples = Get-TomlInt $Doc $subSec "samples"
        $p50Entry = Get-TomlEntry $Doc $subSec "p50_ms"
        $passAvail = ($gpuAvail -and ($null -ne $samples -and $samples -gt 0) -and ($null -ne $p50Entry))
        if ($gpuAvail -and ($null -eq $p50Entry) -and $passDef.sub -ceq "gpu_total") {
            # gpu_total is optional if only main_opaque_pass is emitted
            continue
        }
        $List.Add((New-MetricReading $passDef.name "ms" $false $true $p50Entry $passAvail $missingReason))
    }
}

function Extract-StageMetricsFromDoc($Doc, [string]$StageName) {
    $readings = New-Object System.Collections.Generic.List[object]
    $prefix = "stages.$StageName"

    switch -CaseSensitive ($StageName) {
        "steady" {
            $ftSec = "$prefix.metrics.frame_time_ms"
            $readings.Add((New-MetricReading "frame_p50_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p50_ms")))
            $readings.Add((New-MetricReading "frame_p99_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p99_ms")))
            if (Test-TomlSection $Doc "$prefix.metrics.gpu_pass_ms") {
                Add-GpuPassReadings $readings $Doc "$prefix.metrics.gpu_pass_ms"
            }
        }
        "straight" {
            $ftSec = "$prefix.moving.frame_time_ms"
            $readings.Add((New-MetricReading "frame_p50_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p50_ms")))
            $readings.Add((New-MetricReading "frame_p99_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p99_ms")))
            $readings.Add((New-MetricReading "gpu_geom_peak_mib" "mib" $false $false (Get-TomlEntry $Doc "$prefix.moving.route" "gpu_geom_peak_mib")))
            if (Test-TomlSection $Doc "$prefix.moving.gpu_pass_ms") {
                Add-GpuPassReadings $readings $Doc "$prefix.moving.gpu_pass_ms"
            }
        }
        "turnaround" {
            $ftSec = "$prefix.moving.frame_time_ms"
            $readings.Add((New-MetricReading "frame_p50_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p50_ms")))
            $readings.Add((New-MetricReading "frame_p99_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p99_ms")))
            $readings.Add((New-MetricReading "catch_up_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.catch_up.frame_time_ms" "p99_ms")))
            $readings.Add((New-MetricReading "coverage_recovery_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.delivery_probe" "coverage_recovery_ms")))
            $readings.Add((New-MetricReading "global_settle_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.delivery_probe" "global_settle_ms")))
            $readings.Add((New-MetricReading "gpu_geom_peak_mib" "mib" $false $false (Get-TomlEntry $Doc "$prefix.moving.route" "gpu_geom_peak_mib")))
            if (Test-TomlSection $Doc "$prefix.moving.gpu_pass_ms") {
                Add-GpuPassReadings $readings $Doc "$prefix.moving.gpu_pass_ms"
            }
        }
        "root_jitter" {
            $ftSec = "$prefix.moving.frame_time_ms"
            $readings.Add((New-MetricReading "frame_p50_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p50_ms")))
            $readings.Add((New-MetricReading "frame_p99_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p99_ms")))
            $readings.Add((New-MetricReading "catch_up_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.catch_up.frame_time_ms" "p99_ms")))
            $readings.Add((New-MetricReading "coverage_recovery_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.delivery_probe" "coverage_recovery_ms")))
            $readings.Add((New-MetricReading "global_settle_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.delivery_probe" "global_settle_ms")))
            $readings.Add((New-MetricReading "gpu_geom_peak_mib" "mib" $false $false (Get-TomlEntry $Doc "$prefix.moving.route" "gpu_geom_peak_mib")))
            if (Test-TomlSection $Doc "$prefix.moving.gpu_pass_ms") {
                Add-GpuPassReadings $readings $Doc "$prefix.moving.gpu_pass_ms"
            }
        }
        "edit" {
            $readings.Add((New-MetricReading "block_cpu_edit_p50_ms" "ms" $true $false (Get-TomlEntry $Doc "$prefix.block_edits.cpu_edit_ms" "p50_ms")))
            $readings.Add((New-MetricReading "block_cpu_edit_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.block_edits.cpu_edit_ms" "p99_ms")))
            $readings.Add((New-MetricReading "block_render_ack_p50_ms" "ms" $true $false (Get-TomlEntry $Doc "$prefix.block_edits.render_schedule_ack_ms" "p50_ms")))
            $readings.Add((New-MetricReading "block_render_ack_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.block_edits.render_schedule_ack_ms" "p99_ms")))
            $readings.Add((New-MetricReading "sculpt_cpu_edit_p50_ms" "ms" $true $false (Get-TomlEntry $Doc "$prefix.sculpt_edits.cpu_edit_ms" "p50_ms")))
            $readings.Add((New-MetricReading "sculpt_cpu_edit_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.sculpt_edits.cpu_edit_ms" "p99_ms")))
            $readings.Add((New-MetricReading "sculpt_render_ack_p50_ms" "ms" $true $false (Get-TomlEntry $Doc "$prefix.sculpt_edits.render_schedule_ack_ms" "p50_ms")))
            $readings.Add((New-MetricReading "sculpt_render_ack_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.sculpt_edits.render_schedule_ack_ms" "p99_ms")))
            $readings.Add((New-MetricReading "wall_ms" "ms" $false $false (Get-TomlEntry $Doc $prefix "wall_ms")))
        }
        "persist" {
            $readings.Add((New-MetricReading "flush_close_ms" "ms" $true $false (Get-TomlEntry $Doc $prefix "flush_close_ms")))
            $readings.Add((New-MetricReading "reopen_ms" "ms" $true $false (Get-TomlEntry $Doc $prefix "reopen_ms")))
            $readings.Add((New-MetricReading "reboot_reload_ms" "ms" $false $false (Get-TomlEntry $Doc $prefix "reboot_reload_ms")))
            $readings.Add((New-MetricReading "evict_384m_reload_ms" "ms" $false $false (Get-TomlEntry $Doc $prefix "evict_384m_reload_ms")))
            $readings.Add((New-MetricReading "wall_ms" "ms" $false $false (Get-TomlEntry $Doc $prefix "wall_ms")))
            $readings.Add((New-MetricReading "db_bytes" "bytes" $false $false (Get-TomlEntry $Doc $prefix "db_bytes")))
        }
        "explore" {
            $ftSec = "$prefix.moving.frame_time_ms"
            $readings.Add((New-MetricReading "frame_p50_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p50_ms")))
            $readings.Add((New-MetricReading "frame_p99_ms" "ms" $true $false (Get-TomlEntry $Doc $ftSec "p99_ms")))
            $readings.Add((New-MetricReading "catch_up_p99_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.catch_up.frame_time_ms" "p99_ms")))
            $readings.Add((New-MetricReading "coverage_recovery_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.delivery_probe" "coverage_recovery_ms")))
            $readings.Add((New-MetricReading "global_settle_ms" "ms" $false $false (Get-TomlEntry $Doc "$prefix.delivery_probe" "global_settle_ms")))
            $readings.Add((New-MetricReading "gpu_geom_peak_mib" "mib" $false $false (Get-TomlEntry $Doc "$prefix.moving.route" "gpu_geom_peak_mib")))
            if (Test-TomlSection $Doc "$prefix.moving.gpu_pass_ms") {
                Add-GpuPassReadings $readings $Doc "$prefix.moving.gpu_pass_ms"
            }
        }
        default {
            throw "Unsupported canonical stage '$StageName'"
        }
    }

    $dict = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
    $order = New-Object System.Collections.Generic.List[string]
    foreach ($rd in $readings) {
        $dict[$rd.name] = $rd
        $order.Add($rd.name)
    }
    return [pscustomobject]@{
        stage   = $StageName
        metrics = $dict
        order   = $order.ToArray()
    }
}

function Resolve-CsvPathForToml([string]$TomlPath, $Doc) {
    $rawSpec = Get-TomlString $Doc "" "raw_samples_path"
    $explicit = (-not [string]::IsNullOrWhiteSpace($rawSpec))
    if ($explicit) {
        if (Test-Path $rawSpec) {
            return [pscustomobject]@{ path = (Resolve-Path $rawSpec).Path; explicit = $true; found = $true }
        }
        $relCandidate = Join-Path (Split-Path -Parent $TomlPath) (Split-Path -Leaf $rawSpec)
        if (Test-Path $relCandidate) {
            return [pscustomobject]@{ path = (Resolve-Path $relCandidate).Path; explicit = $true; found = $true }
        }
        return [pscustomobject]@{ path = ""; explicit = $true; found = $false }
    }
    $stem = [System.IO.Path]::GetFileNameWithoutExtension($TomlPath)
    $sibling = Join-Path (Split-Path -Parent $TomlPath) "$stem.frames.csv"
    if (Test-Path $sibling) {
        return [pscustomobject]@{ path = (Resolve-Path $sibling).Path; explicit = $false; found = $true }
    }
    return [pscustomobject]@{ path = ""; explicit = $false; found = $false }
}

function Compute-NearestRankPercentile([double[]]$Values, [double]$Fraction) {
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $n = $Values.Count
    $sorted = New-Object double[] $n
    [Array]::Copy($Values, $sorted, $n)
    [Array]::Sort($sorted)
    $idx = [int][Math]::Ceiling($n * $Fraction) - 1
    if ($idx -lt 0) { $idx = 0 }
    if ($idx -ge $n) { $idx = $n - 1 }
    return $sorted[$idx]
}

function Test-StageUsesFrameCsv([string]$StageName) {
    switch -CaseSensitive ($StageName) {
        "steady"      { return $true }
        "straight"    { return $true }
        "turnaround"  { return $true }
        "root_jitter" { return $true }
        "explore"     { return $true }
        default       { return $false }
    }
}

function Validate-RawFramesCsv([string]$CsvPath, $Doc, [string[]]$MeasuredStages) {
    $rawLines = [System.IO.File]::ReadAllLines($CsvPath, [System.Text.Encoding]::UTF8)
    if ($rawLines.Count -lt 1) {
        return "empty_raw_csv"
    }
    $hdrCols = $rawLines[0].Split(",")
    $stageIdx = [Array]::IndexOf($hdrCols, "stage")
    $phaseIdx = [Array]::IndexOf($hdrCols, "phase")
    $dtIdx = [Array]::IndexOf($hdrCols, "dt_ms")
    if ($stageIdx -lt 0 -or $phaseIdx -lt 0 -or $dtIdx -lt 0) {
        return "corrupt_raw_csv_header"
    }

    $samplesByKey = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
    for ($li = 1; $li -lt $rawLines.Count; $li++) {
        $line = $rawLines[$li]
        if ([string]::IsNullOrWhiteSpace($line)) {
            return "corrupt_raw_csv_blank_row"
        }
        $cols = $line.Split(",")
        if ($cols.Count -ne $hdrCols.Count) {
            return "corrupt_raw_csv_columns"
        }
        $st = $cols[$stageIdx].Trim()
        $ph = $cols[$phaseIdx].Trim()
        $dt = Parse-InvDouble $cols[$dtIdx]
        if ($null -eq $dt -or $dt -lt 0.0) {
            return "corrupt_raw_csv_dt"
        }
        $k = "$st|$ph"
        if (-not $samplesByKey.ContainsKey($k)) {
            $samplesByKey[$k] = New-Object System.Collections.Generic.List[double]
        }
        $samplesByKey[$k].Add($dt)
    }

    $getList = {
        param([string]$s, [string[]]$phases)
        $merged = New-Object System.Collections.Generic.List[double]
        foreach ($p in $phases) {
            $key = "$s|$p"
            if ($samplesByKey.ContainsKey($key)) {
                foreach ($v in $samplesByKey[$key]) { $merged.Add($v) }
            }
        }
        return ,($merged.ToArray())
    }

    $pctTolMs = 0.015
    $verifyGroup = {
        param([string]$Tag, [string]$FramesSec, [string]$PctSec, [double[]]$CsvVals, [bool]$CheckP50, [bool]$CheckP99)
        $framesEntry = Get-TomlEntry $Doc $FramesSec "frames"
        if ($null -eq $framesEntry -or $framesEntry.kind -cne "int") {
            return "missing_or_invalid_frames_count:$Tag"
        }
        $expectedFrames = [long]$framesEntry.value
        if ($expectedFrames -le 0 -or $CsvVals.Count -ne $expectedFrames) {
            return "csv_frame_count_mismatch:$Tag"
        }
        if ($CheckP50) {
            $tomlP50 = Get-TomlNumber $Doc $PctSec "p50_ms"
            if ($null -eq $tomlP50) { return "missing_toml_p50:$Tag" }
            $csvP50 = Compute-NearestRankPercentile $CsvVals 0.50
            if ([Math]::Abs($csvP50 - $tomlP50) -gt $pctTolMs) {
                return "csv_toml_p50_mismatch:$Tag"
            }
        }
        if ($CheckP99) {
            $tomlP99 = Get-TomlNumber $Doc $PctSec "p99_ms"
            if ($null -eq $tomlP99) { return "missing_toml_p99:$Tag" }
            $csvP99 = Compute-NearestRankPercentile $CsvVals 0.99
            if ([Math]::Abs($csvP99 - $tomlP99) -gt $pctTolMs) {
                return "csv_toml_p99_mismatch:$Tag"
            }
        }
        return ""
    }

    foreach ($st in $MeasuredStages) {
        $err = ""
        switch -CaseSensitive ($st) {
            "steady" {
                $vals = & $getList "steady" @("steady")
                $err = & $verifyGroup "steady" "stages.steady.metrics" "stages.steady.metrics.frame_time_ms" $vals $true $true
            }
            "straight" {
                $vals = & $getList "straight" @("moving")
                $err = & $verifyGroup "straight" "stages.straight.moving" "stages.straight.moving.frame_time_ms" $vals $true $true
            }
            "turnaround" {
                $mv = & $getList "turnaround" @("outbound", "return")
                $err = & $verifyGroup "turnaround.moving" "stages.turnaround.moving" "stages.turnaround.moving.frame_time_ms" $mv $true $true
                if ($err -eq "" -and ((Test-TomlSection $Doc "stages.turnaround.catch_up") -or (Test-TomlSection $Doc "stages.turnaround.catch_up.frame_time_ms"))) {
                    $cu = & $getList "turnaround" @("catch_up")
                    $err = & $verifyGroup "turnaround.catch_up" "stages.turnaround.catch_up" "stages.turnaround.catch_up.frame_time_ms" $cu $false $true
                }
            }
            "root_jitter" {
                $mv = & $getList "root_jitter" @("moving")
                $err = & $verifyGroup "root_jitter.moving" "stages.root_jitter.moving" "stages.root_jitter.moving.frame_time_ms" $mv $true $true
                if ($err -eq "" -and ((Test-TomlSection $Doc "stages.root_jitter.catch_up") -or (Test-TomlSection $Doc "stages.root_jitter.catch_up.frame_time_ms"))) {
                    $cu = & $getList "root_jitter" @("catch_up")
                    $err = & $verifyGroup "root_jitter.catch_up" "stages.root_jitter.catch_up" "stages.root_jitter.catch_up.frame_time_ms" $cu $false $true
                }
            }
            "explore" {
                $mv = & $getList "explore" @("moving")
                $err = & $verifyGroup "explore.moving" "stages.explore.moving" "stages.explore.moving.frame_time_ms" $mv $true $true
                if ($err -eq "" -and ((Test-TomlSection $Doc "stages.explore.catch_up") -or (Test-TomlSection $Doc "stages.explore.catch_up.frame_time_ms"))) {
                    $cu = & $getList "explore" @("catch_up")
                    $err = & $verifyGroup "explore.catch_up" "stages.explore.catch_up" "stages.explore.catch_up.frame_time_ms" $cu $false $true
                }
            }
        }
        if ($err -ne "") {
            return $err
        }
    }
    return ""
}

function Load-RoundReport(
    [int]$RoundIdx,
    [int]$PairIdx,
    [string]$Label,
    [string]$TomlPath,
    [int]$RunnerExit,
    [bool]$RequireCsv = $false
) {
    $stageMap = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
    $record = [ordered]@{
        round                = $RoundIdx
        pair                 = $PairIdx
        label                = $Label
        thermal_mode         = $ThermalMode
        runner_exit          = $RunnerExit
        report_path          = $TomlPath
        csv_path             = ""
        suite                = ""
        schema_version       = 0
        quality_standard     = ""
        is_valid             = $false
        acceptance_eligible  = $false
        all_stages_completed = $false
        termination          = "missing_artifact"
        invalid_reason       = ""
        artifact_id          = ""
        git_commit           = ""
        stages_requested     = @()
        stages_completed     = @()
        measured_stages      = @()
        stage_metrics        = $stageMap
    }

    if ([string]::IsNullOrWhiteSpace($TomlPath) -or -not (Test-Path $TomlPath)) {
        $record.invalid_reason = "missing_artifact"
        return [pscustomobject]$record
    }

    $reasons = New-Object System.Collections.Generic.List[string]
    $doc = Parse-StrictToml $TomlPath
    if (-not $doc.ok) {
        $record.invalid_reason = "toml_parse_error:$($doc.error)"
        return [pscustomobject]$record
    }

    $schemaVer = Get-TomlInt $doc "" "schema_version"
    $suiteStr = Get-TomlString $doc "" "suite"
    $qualStd = Get-TomlString $doc "" "quality_standard"
    $reqStages = Get-TomlStringArray $doc "" "stages_requested"
    $compStages = Get-TomlStringArray $doc "" "stages_completed"

    $record.schema_version = if ($null -ne $schemaVer) { [int]$schemaVer } else { 0 }
    $record.suite = if ($null -ne $suiteStr) { $suiteStr } else { "" }
    $record.quality_standard = if ($null -ne $qualStd) { $qualStd } else { "" }
    $record.stages_requested = if ($null -ne $reqStages) { $reqStages } else { @() }
    $record.stages_completed = if ($null -ne $compStages) { $compStages } else { @() }

    $tomlIsValid = Get-TomlBool $doc "validity" "is_valid"
    $tomlAccept = Get-TomlBool $doc "validity" "acceptance_eligible"
    $tomlAllComp = Get-TomlBool $doc "validity" "all_stages_completed"
    $termStr = Get-TomlString $doc "validity" "termination"

    $record.acceptance_eligible = ($tomlAccept -eq $true)
    $record.all_stages_completed = ($tomlAllComp -eq $true)
    $record.termination = if ($null -ne $termStr) { $termStr } else { "unknown" }

    $aid = Get-TomlString $doc "meta.runner" "artifact_id"
    $gc = Get-TomlString $doc "meta.runner" "git_commit"
    $record.artifact_id = if ($null -ne $aid) { $aid } else { "" }
    $record.git_commit = if ($null -ne $gc) { $gc } else { "" }

    $valid = $true
    if ($RunnerExit -ne 0) {
        $valid = $false
        $reasons.Add("runner_exit_$RunnerExit")
    }
    if ($null -eq $schemaVer -or $schemaVer -ne 3) {
        $valid = $false
        $reasons.Add("schema_version_not_3")
    }
    if ($null -eq $qualStd -or $qualStd -cne "single_strict") {
        $valid = $false
        $reasons.Add("quality_standard_not_single_strict")
    }
    if (-not (Test-TomlSection $doc "validity")) {
        $valid = $false
        $reasons.Add("missing_validity_section")
    }
    if ($tomlIsValid -ne $true) {
        $valid = $false
        $reasons.Add("validity_is_valid_not_true")
    }
    if ($tomlAllComp -ne $true) {
        $valid = $false
        $reasons.Add("all_stages_completed_not_true")
    }
    if ($tomlAccept -ne $true) {
        $valid = $false
        $reasons.Add("acceptance_eligible_not_true")
    }
    if ($null -eq $reqStages -or $reqStages.Length -eq 0) {
        $valid = $false
        $reasons.Add("missing_or_invalid_stages_requested")
    }
    if ($null -eq $compStages -or $compStages.Length -eq 0) {
        $valid = $false
        $reasons.Add("missing_or_invalid_stages_completed")
    }
    if ($null -ne $reqStages -and $null -ne $compStages -and (-not (Test-StringArrayEqualOrdinal $compStages $reqStages))) {
        $valid = $false
        $reasons.Add("stages_completed_ne_requested")
    }

    $canonicalStagesWhitelist = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::Ordinal)
    foreach ($cs in @("warmup", "steady", "straight", "turnaround", "root_jitter", "edit", "persist", "explore")) {
        [void]$canonicalStagesWhitelist.Add($cs)
    }

    $measured = New-Object System.Collections.Generic.List[string]
    $seenStages = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::Ordinal)
    if ($null -ne $compStages) {
        foreach ($st in $compStages) {
            if (-not $canonicalStagesWhitelist.Contains($st)) {
                $valid = $false
                $reasons.Add("unknown_stage:$st")
                continue
            }
            if (-not $seenStages.Add($st)) {
                $valid = $false
                $reasons.Add("duplicate_stage:$st")
                continue
            }
            if (-not (Test-TomlSection $doc "stages.$st")) {
                $valid = $false
                $reasons.Add("missing_stage_table:stages.$st")
                continue
            }
            if ($st -cne "warmup") {
                $measured.Add($st)
                $extracted = Extract-StageMetricsFromDoc $doc $st
                $stageMap[$st] = $extracted
                foreach ($mName in $extracted.order) {
                    $rd = $extracted.metrics[$mName]
                    if ($rd.invalid_value) {
                        $valid = $false
                        $reasons.Add("nonfinite_or_invalid_metric:$st.$mName")
                    } elseif ($rd.required -and (-not $rd.present -or $null -eq $rd.value)) {
                        $valid = $false
                        $reasons.Add("missing_required_metric:$st.$mName")
                    }
                }
            }
        }
    }
    $record.measured_stages = $measured.ToArray()
    if ($measured.Count -eq 0) {
        $valid = $false
        $reasons.Add("no_measured_stages")
    }

    $needsFrameCsv = $RequireCsv
    foreach ($mst in $record.measured_stages) {
        if (Test-StageUsesFrameCsv $mst) {
            $needsFrameCsv = $true
            break
        }
    }
    $csvRes = Resolve-CsvPathForToml $TomlPath $doc
    if ($csvRes.found) {
        $record.csv_path = $csvRes.path
        $csvErr = Validate-RawFramesCsv $csvRes.path $doc $record.measured_stages
        if (-not [string]::IsNullOrWhiteSpace($csvErr)) {
            $valid = $false
            $reasons.Add($csvErr)
        }
    } elseif ($csvRes.explicit -or $needsFrameCsv) {
        $valid = $false
        $reasons.Add("missing_raw_csv")
    }

    $record.is_valid = $valid
    $record.invalid_reason = ($reasons -join ";")
    return [pscustomobject]$record
}

function Align-MeasuredStages([object[]]$RoundRecords) {
    if ($null -eq $RoundRecords -or $RoundRecords.Count -eq 0) {
        return [pscustomobject]@{ ok = $false; stages = @(); reason = "no_rounds" }
    }
    $refFull = @($RoundRecords[0].stages_completed)
    $refStages = @($RoundRecords[0].measured_stages)
    if ($refStages.Count -eq 0) {
        return [pscustomobject]@{ ok = $false; stages = @(); reason = "no_measured_stages" }
    }

    for ($i = 1; $i -lt $RoundRecords.Count; $i++) {
        $curFull = @($RoundRecords[$i].stages_completed)
        if (-not (Test-StringArrayEqualOrdinal $refFull $curFull)) {
            $expStr = ($refFull -join ",")
            $gotStr = ($curFull -join ",")
            return [pscustomobject]@{
                ok     = $false
                stages = @()
                reason = "stage_sequence_mismatch:round1=[$expStr],round$($RoundRecords[$i].round)=[$gotStr]"
            }
        }
    }
    return [pscustomobject]@{ ok = $true; stages = $refStages; reason = "" }
}

function Get-AlignedStageMetricSpecs([object[]]$RoundRecords, [string]$StageName) {
    $orderedNames = New-Object System.Collections.Generic.List[string]
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::Ordinal)
    foreach ($rec in $RoundRecords) {
        if ($rec.stage_metrics.ContainsKey($StageName)) {
            $sm = $rec.stage_metrics[$StageName]
            foreach ($mName in $sm.order) {
                if ($seen.Add($mName)) {
                    $orderedNames.Add($mName)
                }
            }
        }
    }

    $specs = New-Object System.Collections.Generic.List[object]
    foreach ($mName in $orderedNames) {
        $unit = "ms"
        $isRequired = $false
        $isGpu = $false
        $anyPresent = $false
        $gpuAvailCount = 0

        foreach ($rec in $RoundRecords) {
            if (-not $rec.stage_metrics.ContainsKey($StageName)) { continue }
            $sm = $rec.stage_metrics[$StageName]
            if ($sm.metrics.ContainsKey($mName)) {
                $rd = $sm.metrics[$mName]
                $unit = $rd.unit
                if ($rd.required) { $isRequired = $true }
                if ($rd.is_gpu) {
                    $isGpu = $true
                    if ($rd.gpu_available -and (Test-FiniteDouble $rd.value)) {
                        $gpuAvailCount++
                    }
                } elseif ($rd.present) {
                    $anyPresent = $true
                }
            }
        }

        if ($isGpu) {
            # If GPU timing is unavailable across ALL rounds (e.g. build without gpu-timing), omit cleanly.
            # If available in at least one round, include and flag missing if not available in every round.
            if ($gpuAvailCount -gt 0) {
                $specs.Add([pscustomobject]@{
                    stage           = $StageName
                    metric          = $mName
                    unit            = $unit
                    required        = $false
                    is_gpu          = $true
                    any_gpu_missing = ($gpuAvailCount -lt $RoundRecords.Count)
                })
            }
        } elseif ($isRequired -or $anyPresent) {
            $specs.Add([pscustomobject]@{
                stage           = $StageName
                metric          = $mName
                unit            = $unit
                required        = $isRequired
                is_gpu          = $false
                any_gpu_missing = $false
            })
        }
    }
    return $specs.ToArray()
}

# --- Statistical Engine: Dispersion, Student-t CI, A/A ROPE Calibration & CI-vs-ROPE Four-State Verdict ---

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
    foreach ($v in $Values) {
        if (-not (Test-FiniteDouble $v)) { return $null }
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

    $stddev = $null
    $mad = $null
    $robustSigma = $null
    $spread = $null
    if ($n -ge 2) {
        $sq = 0.0
        $absDevs = New-Object double[] $n
        for ($i = 0; $i -lt $n; $i++) {
            $d = $sorted[$i] - $mean
            $sq += $d * $d
            $absDevs[$i] = [Math]::Abs($sorted[$i] - $median)
        }
        [Array]::Sort($absDevs)
        $stddev = [Math]::Sqrt($sq / ($n - 1))
        $mad = Compute-MedianSorted $absDevs
        $robustSigma = 1.4826 * $mad
        $spread = $maxV - $minV
    }

    return [pscustomobject]@{
        count        = $n
        min          = $minV
        max          = $maxV
        mean         = $mean
        median       = $median
        sd           = $stddev
        mad          = $mad
        robust_sigma = $robustSigma
        spread       = $spread
    }
}

function Compute-AaCalibration([double[]]$AaValues, [double]$Multiplier = 2.0) {
    if (-not (Test-FiniteDouble $Multiplier) -or $Multiplier -le 0.0) {
        throw "AaRopeMultiplier must be a finite number > 0 (got $Multiplier)"
    }
    $st = Compute-SpreadStats $AaValues
    if ($null -eq $st -or $st.count -lt 2) {
        return $null
    }
    # For independent homogeneous A runs with variance sigma^2, paired difference (A_j - A_i) has SD = sqrt(2) * sigma.
    $aaSd = [Math]::Sqrt(2.0) * $st.sd
    $ropeDelta = $Multiplier * $aaSd
    $formula = "rope_delta = k * aa_sd, aa_sd = sqrt(2) * sd(aa_rounds), k = $($Multiplier.ToString('F4', $Inv))"
    return [pscustomobject]@{
        n            = $st.count
        min          = $st.min
        max          = $st.max
        mean         = $st.mean
        median       = $st.median
        sd           = $st.sd
        aa_sd        = $aaSd
        mad          = $st.mad
        robust_sigma = $st.robust_sigma
        spread       = $st.spread
        multiplier   = $Multiplier
        rope_delta   = $ropeDelta
        rope_source  = "aa_calibrated"
        rope_formula = $formula
    }
}

function Resolve-TCritFromTable([int]$Df, $Table, [double]$T30, [double]$T40, [double]$T60, [double]$T120, [double]$TInf) {
    if ($Df -lt 1) { return [double]::PositiveInfinity }
    if ($Table.ContainsKey($Df)) { return [double]$Table[$Df] }
    $invDf = 1.0 / [double]$Df
    if ($Df -lt 40) {
        $w = ($invDf - (1.0 / 40.0)) / ((1.0 / 30.0) - (1.0 / 40.0))
        return $T40 + ($T30 - $T40) * $w
    }
    if ($Df -eq 40) { return $T40 }
    if ($Df -lt 60) {
        $w = ($invDf - (1.0 / 60.0)) / ((1.0 / 40.0) - (1.0 / 60.0))
        return $T60 + ($T40 - $T60) * $w
    }
    if ($Df -eq 60) { return $T60 }
    if ($Df -lt 120) {
        $w = ($invDf - (1.0 / 120.0)) / ((1.0 / 60.0) - (1.0 / 120.0))
        return $T120 + ($T60 - $T120) * $w
    }
    if ($Df -eq 120) { return $T120 }
    return $TInf + ($T120 - $TInf) * (120.0 / [double]$Df)
}

function Get-TCrit95([int]$Df) {
    $table = @{
        1 = 12.706; 2 = 4.303; 3 = 3.182; 4 = 2.776; 5 = 2.571
        6 = 2.447; 7 = 2.365; 8 = 2.306; 9 = 2.262; 10 = 2.228
        11 = 2.201; 12 = 2.179; 13 = 2.160; 14 = 2.145; 15 = 2.131
        16 = 2.120; 17 = 2.110; 18 = 2.101; 19 = 2.093; 20 = 2.086
        21 = 2.080; 22 = 2.074; 23 = 2.069; 24 = 2.064; 25 = 2.060
        26 = 2.056; 27 = 2.052; 28 = 2.048; 29 = 2.045; 30 = 2.042
    }
    return Resolve-TCritFromTable $Df $table 2.042 2.021 2.000 1.980 1.960
}

function Evaluate-AbMetric(
    [string]$MetricName,
    [bool]$IsGpuMetric,
    [int]$ExpectedPairs,
    [double[]]$PairDeltas,
    [double]$RopeDelta,
    [bool]$AnyRoundInvalid,
    [bool]$AnyGpuMissing,
    [double[]]$BaselineValues = @(),
    [double[]]$CandidateValues = @(),
    [string]$RopeSource = "",
    [string]$StageName = "",
    [string]$Unit = "ms",
    $AaSd = $null,
    [string]$RopeFormula = ""
) {
    $eps = $script:BoundaryEps
    $hasNonFiniteDelta = $false
    if ($null -ne $PairDeltas) {
        foreach ($d in $PairDeltas) {
            if (-not (Test-FiniteDouble $d)) {
                $hasNonFiniteDelta = $true
                break
            }
        }
    }

    $stats = if (-not $hasNonFiniteDelta) { Compute-SpreadStats $PairDeltas } else { $null }
    $baseStats = Compute-SpreadStats $BaselineValues
    $candStats = Compute-SpreadStats $CandidateValues
    $baselineMedian = if ($null -ne $baseStats) { $baseStats.median } else { $null }
    $candidateMedian = if ($null -ne $candStats) { $candStats.median } else { $null }

    if (-not (Test-FiniteDouble $RopeDelta) -or $RopeDelta -lt 0.0) {
        throw "Invalid RopeDelta '$RopeDelta' (must be finite and >= 0)"
    }
    $delta = [double]$RopeDelta

    $resolvedSource = $RopeSource
    if ([string]::IsNullOrWhiteSpace($resolvedSource)) {
        $resolvedSource = if ($delta -gt $eps) { "manual_override" } else { "none" }
    } elseif ($resolvedSource -notin @("aa_calibrated", "manual_override", "none")) {
        throw "Invalid RopeSource '$resolvedSource' (expected aa_calibrated, manual_override, or none)"
    }

    $resolvedFormula = $RopeFormula
    if ([string]::IsNullOrWhiteSpace($resolvedFormula)) {
        $resolvedFormula = switch ($resolvedSource) {
            "aa_calibrated"   { "aa_calibrated" }
            "manual_override" { "manual_override" }
            default           { "none (delta=0; equivalence unprovable)" }
        }
    }

    $sampleNoiseScale = $null
    $ciLow = $null
    $ciHigh = $null
    $ciHalf = $null
    $tStat = $null
    $relDeltaPct = $null
    $directionMixed = $false

    if ($null -ne $stats) {
        if ($null -ne $baselineMedian -and $baselineMedian -gt 0.0) {
            $relDeltaPct = 100.0 * ($stats.mean / $baselineMedian)
        }
        $hasPos = $false
        $hasNeg = $false
        foreach ($d in $PairDeltas) {
            if ($d -gt $eps) { $hasPos = $true }
            if ($d -lt (-$eps)) { $hasNeg = $true }
        }
        $directionMixed = ($hasPos -and $hasNeg)

        if ($stats.count -ge 2) {
            $sampleNoiseScale = [Math]::Max($stats.sd, $stats.robust_sigma)
            $df = $stats.count - 1
            $se = $stats.sd / [Math]::Sqrt($stats.count)
            $tCrit95 = Get-TCrit95 $df
            $ciHalf = $tCrit95 * $se
            $ciLow = $stats.mean - $ciHalf
            $ciHigh = $stats.mean + $ciHalf
            if ($se -gt 0.0) {
                $tStat = $stats.mean / $se
            } elseif ($stats.mean -gt $eps) {
                $tStat = [double]::PositiveInfinity
            } elseif ($stats.mean -lt (-$eps)) {
                $tStat = [double]::NegativeInfinity
            } else {
                $tStat = 0.0
            }
        }
    }

    $verdict = "inconclusive"
    $reason = ""
    if ($AnyRoundInvalid) {
        $verdict = "invalid"
        $reason = "one or more rounds failed validity checks"
    } elseif ($hasNonFiniteDelta) {
        $verdict = "invalid"
        $reason = "non-finite pair delta encountered"
    } elseif ($IsGpuMetric -and $AnyGpuMissing) {
        $verdict = "inconclusive"
        $reason = "gpu pass samples missing or inconsistent across rounds"
    } elseif ($null -eq $stats -or $PairDeltas.Count -ne $ExpectedPairs -or $ExpectedPairs -lt 1) {
        $verdict = "invalid"
        $gotCnt = if ($null -ne $PairDeltas) { $PairDeltas.Count } else { 0 }
        $reason = "incomplete pair metric values (got $gotCnt of $ExpectedPairs pairs)"
    } elseif ($stats.count -lt 2) {
        $verdict = "inconclusive"
        $reason = "insufficient pairs (n=$($stats.count) < 2); dispersion and 95% CI undefined"
    } else {
        $mixedNote = if ($directionMixed) { "; direction_mixed=true" } else { "" }
        $ciFmt = "[$(Fmt-Num $ciLow 4), $(Fmt-Num $ciHigh 4)]"
        $ropeFmt = "[-$(Fmt-Num $delta 4), +$(Fmt-Num $delta 4)]"

        if ($ciHigh -lt (-$delta - $eps)) {
            $verdict = "improved"
            $reason = "95% CI $ciFmt strictly below -ROPE (-$(Fmt-Num $delta 4) $Unit, source=$resolvedSource)$mixedNote"
        } elseif ($ciLow -gt ($delta + $eps)) {
            $verdict = "regressed"
            $reason = "95% CI $ciFmt strictly above +ROPE (+$(Fmt-Num $delta 4) $Unit, source=$resolvedSource)$mixedNote"
        } elseif (($delta -gt $eps) -and ($ciLow -ge (-$delta - $eps)) -and ($ciHigh -le ($delta + $eps))) {
            $verdict = "equivalent"
            $statNonZero = (($ciLow -gt $eps) -or ($ciHigh -lt (-$eps)))
            if ($statNonZero) {
                $reason = "95% CI $ciFmt statistically non-zero yet fully inside ROPE $ropeFmt (source=$resolvedSource)$mixedNote"
            } else {
                $reason = "95% CI $ciFmt fully inside ROPE $ropeFmt (source=$resolvedSource)$mixedNote"
            }
        } else {
            $verdict = "inconclusive"
            if ($delta -le $eps) {
                $reason = "95% CI $ciFmt spans zero with zero-width ROPE (delta=0, source=$resolvedSource); cannot prove equivalence$mixedNote"
            } elseif (($ciLow -lt (-$delta - $eps)) -and ($ciHigh -gt ($delta + $eps))) {
                $reason = "95% CI $ciFmt spans entire ROPE $ropeFmt (excessive variance, source=$resolvedSource)$mixedNote"
            } elseif ($ciHigh -gt ($delta + $eps)) {
                $reason = "95% CI $ciFmt straddles upper ROPE boundary +$(Fmt-Num $delta 4) $Unit (source=$resolvedSource)$mixedNote"
            } else {
                $reason = "95% CI $ciFmt straddles lower ROPE boundary -$(Fmt-Num $delta 4) $Unit (source=$resolvedSource)$mixedNote"
            }
        }
    }

    return [pscustomobject]@{
        stage              = $StageName
        metric             = $MetricName
        unit               = $Unit
        verdict            = $verdict
        reason             = $reason
        n                  = $(if ($null -ne $stats) { $stats.count } else { 0 })
        direction_mixed    = $directionMixed
        rope_delta         = $delta
        rope_source        = $resolvedSource
        rope_formula       = $resolvedFormula
        aa_sd              = $(if (Test-FiniteDouble $AaSd) { [double]$AaSd } else { $null })
        mean               = $(if ($null -ne $stats) { $stats.mean } else { $null })
        median             = $(if ($null -ne $stats) { $stats.median } else { $null })
        sd                 = $(if ($null -ne $stats) { $stats.sd } else { $null })
        min                = $(if ($null -ne $stats) { $stats.min } else { $null })
        max                = $(if ($null -ne $stats) { $stats.max } else { $null })
        spread             = $(if ($null -ne $stats) { $stats.spread } else { $null })
        mad                = $(if ($null -ne $stats) { $stats.mad } else { $null })
        sample_noise_scale = $sampleNoiseScale
        ci_low             = $ciLow
        ci_high            = $ciHigh
        ci_half            = $ciHalf
        t_stat             = $tStat
        baseline_median    = $baselineMedian
        candidate_median   = $candidateMedian
        relative_delta_pct = $relDeltaPct
    }
}

function Resolve-OverallAbVerdict([object[]]$MetricEvals, [bool]$AnyInvalid = $false) {
    $improved = New-Object System.Collections.Generic.List[string]
    $regressed = New-Object System.Collections.Generic.List[string]
    $equivalent = New-Object System.Collections.Generic.List[string]
    $inconclusive = New-Object System.Collections.Generic.List[string]
    $invalid = New-Object System.Collections.Generic.List[string]

    $total = 0
    if ($null -ne $MetricEvals) {
        foreach ($ev in $MetricEvals) {
            $total++
            $tag = if (-not [string]::IsNullOrWhiteSpace($ev.stage)) { "$($ev.stage).$($ev.metric)" } else { $ev.metric }
            switch -CaseSensitive ($ev.verdict) {
                "improved"     { $improved.Add($tag) }
                "regressed"    { $regressed.Add($tag) }
                "equivalent"   { $equivalent.Add($tag) }
                "inconclusive" { $inconclusive.Add($tag) }
                default        { $invalid.Add($tag) }
            }
        }
    }

    $verdict = "inconclusive"
    $reason = ""
    if ($AnyInvalid -or $total -eq 0 -or $invalid.Count -gt 0) {
        $verdict = "invalid"
        if ($invalid.Count -gt 0) {
            $reason = "validity failure on metrics: $($invalid -join ', ')"
        } elseif ($AnyInvalid) {
            $reason = "one or more rounds failed validity or stage-alignment checks"
        } else {
            $reason = "no aligned metrics available for evaluation"
        }
    } elseif ($regressed.Count -gt 0) {
        $verdict = "regressed"
        $reason = "regressed beyond ROPE on $($regressed.Count)/$total metric(s): $($regressed -join ', ')"
    } elseif ($equivalent.Count -eq $total) {
        $verdict = "equivalent"
        $reason = "all $total aligned metric(s) confirmed practically equivalent within ROPE"
    } elseif ($improved.Count -gt 0 -and $inconclusive.Count -eq 0) {
        $verdict = "improved"
        $reason = "improved on $($improved.Count) metric(s) ($($improved -join ', ')) with all remaining $($equivalent.Count) metric(s) equivalent"
    } else {
        $verdict = "inconclusive"
        $reason = "no regression detected, but $($inconclusive.Count)/$total metric(s) remain inconclusive ($($inconclusive -join ', '))"
    }

    return [pscustomobject]@{
        verdict            = $verdict
        reason             = $reason
        total_metrics      = $total
        improved_count     = $improved.Count
        regressed_count    = $regressed.Count
        equivalent_count   = $equivalent.Count
        inconclusive_count = $inconclusive.Count
        invalid_count      = $invalid.Count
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
        if ($g.artifact_id -cne $firstAid -or $g.git_commit -cne $firstCommit) {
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

function Invoke-SingleRunner(
    [string]$BinaryPath,
    [string]$RoundOutDir,
    [bool]$UseCustomStages,
    [string]$SuiteArg,
    [string]$StagesArg,
    [bool]$HasWarmupSecs,
    [double]$WarmupSecsArg,
    [bool]$HasSteadySecs,
    [double]$SteadySecsArg
) {
    $runnerScript = Join-Path $PSScriptRoot "bench_runner.ps1"
    New-Item -ItemType Directory -Path $RoundOutDir -Force | Out-Null
    $invokeParams = @{
        Binary = $BinaryPath
        OutDir = $RoundOutDir
    }
    if ($UseCustomStages) {
        $invokeParams["Stages"] = $StagesArg
    } else {
        $invokeParams["Suite"] = $SuiteArg
    }
    if ($HasWarmupSecs) { $invokeParams["WarmupSecs"] = $WarmupSecsArg }
    if ($HasSteadySecs) { $invokeParams["SteadySecs"] = $SteadySecsArg }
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

if ($MyInvocation.InvocationName -eq '.') {
    return
}

# --- CLI Argument Validation ---
$hasSuiteParam = $PSBoundParameters.ContainsKey("Suite")
$hasStagesParam = $PSBoundParameters.ContainsKey("Stages")
$hasWarmupParam = $PSBoundParameters.ContainsKey("WarmupSecs")
$hasSteadyParam = $PSBoundParameters.ContainsKey("SteadySecs")
$hasTimeoutParam = $PSBoundParameters.ContainsKey("TimeoutSecs")
$hasRopeDeltaParam = $PSBoundParameters.ContainsKey("RopeDelta")
$hasNoiseFloorParam = $PSBoundParameters.ContainsKey("NoiseFloorMs")

if ($hasSuiteParam -and $hasStagesParam) {
    Write-ErrLine "-Suite and -Stages are mutually exclusive; specify only one."
    exit 2
}
if ($hasStagesParam -and [string]::IsNullOrWhiteSpace($Stages)) {
    Write-ErrLine "-Stages cannot be empty or whitespace."
    exit 2
}
if ($hasRopeDeltaParam -and $hasNoiseFloorParam) {
    Write-ErrLine "-RopeDelta and -NoiseFloor/-NoiseFloorMs are mutually exclusive; specify only one."
    exit 2
}
if ($hasTimeoutParam -and (-not (Test-FiniteDouble $TimeoutSecs) -or $TimeoutSecs -le 0.0)) {
    Write-ErrLine "-TimeoutSecs must be a positive finite number."
    exit 2
}
if ($hasWarmupParam -and (-not (Test-FiniteDouble $WarmupSecs) -or $WarmupSecs -lt $script:WarmupMinSecs)) {
    Write-ErrLine "-WarmupSecs must be >= $($script:WarmupMinSecs) under single_strict quality standard (got $WarmupSecs)."
    exit 2
}
if ($hasSteadyParam -and (-not (Test-FiniteDouble $SteadySecs) -or $SteadySecs -lt $script:SteadyMinSecs)) {
    Write-ErrLine "-SteadySecs must be >= $($script:SteadyMinSecs) under single_strict quality standard (got $SteadySecs)."
    exit 2
}
if (-not (Test-FiniteDouble $CooldownSecs) -or $CooldownSecs -lt 0.0) {
    Write-ErrLine "-CooldownSecs must be a finite number >= 0 (got $CooldownSecs)."
    exit 2
}
if (-not (Test-FiniteDouble $AaRopeMultiplier) -or $AaRopeMultiplier -le 0.0) {
    Write-ErrLine "-AaRopeMultiplier must be a finite number > 0 (got $AaRopeMultiplier)."
    exit 2
}

$manualOverrideBound = $false
$manualRopeDelta = 0.0
if ($hasRopeDeltaParam) {
    if (-not (Test-FiniteDouble $RopeDelta) -or $RopeDelta -lt 0.0) {
        Write-ErrLine "-RopeDelta must be a finite number >= 0 (got $RopeDelta)."
        exit 2
    }
    $manualRopeDelta = [double]$RopeDelta
    $manualOverrideBound = ($manualRopeDelta -gt 0.0)
} elseif ($hasNoiseFloorParam) {
    if (-not (Test-FiniteDouble $NoiseFloorMs) -or $NoiseFloorMs -lt 0.0) {
        Write-ErrLine "-NoiseFloor/-NoiseFloorMs must be a finite number >= 0 (got $NoiseFloorMs)."
        exit 2
    }
    $manualRopeDelta = [double]$NoiseFloorMs
    $manualOverrideBound = ($manualRopeDelta -gt 0.0)
}

$validatedMetricRopeDeltas = New-Object 'System.Collections.Generic.Dictionary[string,double]' ([System.StringComparer]::Ordinal)
if ($null -ne $MetricRopeDeltas -and $MetricRopeDeltas.Count -gt 0) {
    foreach ($mk in $MetricRopeDeltas.Keys) {
        $mv = $MetricRopeDeltas[$mk]
        if (-not (Test-FiniteDouble $mv) -or ([double]$mv) -lt 0.0) {
            Write-ErrLine "-MetricRopeDeltas entry '$mk' must be a finite number >= 0 (got '$mv')"
            exit 2
        }
        $validatedMetricRopeDeltas[[string]$mk] = [double]$mv
    }
}

$ReplayTomls = @($ReplayTomls | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$ReplayLabels = @($ReplayLabels | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$isReplayMode = ($ReplayTomls.Count -gt 0)

$validSuites = @("render", "streaming", "edit", "persist", "full")
if (-not $hasStagesParam) {
    if ($hasSuiteParam -or (-not $isReplayMode)) {
        $suiteKnown = $false
        foreach ($vs in $validSuites) {
            if ($Suite -ceq $vs) { $suiteKnown = $true; break }
        }
        if (-not $suiteKnown) {
            Write-ErrLine "Unknown -Suite '$Suite' (case-sensitive; valid: $($validSuites -join ', '))"
            exit 2
        }
    }
}

# --- Load optional A/A baseline TOML (ab_schema_version = 3) ---
$aaCalibratedMap = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)
if (-not [string]::IsNullOrWhiteSpace($AaBaselineToml)) {
    if (-not (Test-Path $AaBaselineToml)) {
        Write-ErrLine "AaBaselineToml not found: $AaBaselineToml"
        exit 2
    }
    $aaDoc = Parse-StrictToml $AaBaselineToml
    if (-not $aaDoc.ok) {
        Write-ErrLine "AaBaselineToml parse error ($($aaDoc.error)): $AaBaselineToml"
        exit 2
    }
    $aaSchema = Get-TomlInt $aaDoc "" "ab_schema_version"
    $aaMode = Get-TomlString $aaDoc "" "mode"
    $aaTotalRounds = Get-TomlInt $aaDoc "" "total_rounds"
    $aaValid = Get-TomlBool $aaDoc "" "all_rounds_valid"
    $aaInvalidRounds = Get-TomlInt $aaDoc "" "invalid_rounds"
    $aaThermal = Get-TomlString $aaDoc "" "thermal_mode"

    if ($null -eq $aaSchema -or $aaSchema -ne 3) {
        Write-ErrLine "AaBaselineToml must have ab_schema_version = 3 (got '$aaSchema'): $AaBaselineToml"
        exit 2
    }
    if ($aaMode -cne "aa") {
        Write-ErrLine "AaBaselineToml must have mode=""aa"" (got ""$aaMode""): $AaBaselineToml"
        exit 2
    }
    if ($null -eq $aaTotalRounds -or $aaTotalRounds -lt 2) {
        Write-ErrLine "AaBaselineToml must have total_rounds >= 2 (got '$aaTotalRounds'): $AaBaselineToml"
        exit 2
    }
    if ($aaValid -ne $true -or $null -eq $aaInvalidRounds -or $aaInvalidRounds -gt 0) {
        Write-ErrLine "AaBaselineToml is invalid (all_rounds_valid=$aaValid, invalid_rounds=$aaInvalidRounds): $AaBaselineToml"
        exit 2
    }
    if ($aaThermal -cne $ThermalMode) {
        Write-ErrLine "AaBaselineToml thermal_mode=""$aaThermal"" does not match -ThermalMode ""$ThermalMode"": $AaBaselineToml"
        exit 2
    }

    foreach ($secKey in $aaDoc.sections.Keys) {
        if ($secKey.StartsWith("aa.", [System.StringComparison]::Ordinal)) {
            $metricKey = $secKey.Substring(3)
            $aaStatus = Get-TomlString $aaDoc $secKey "status"
            $aaSdVal = Get-TomlNumber $aaDoc $secKey "aa_sd"
            if (($null -ne $aaStatus -and $aaStatus -ceq "missing_or_invalid_samples") -or ($null -eq $aaSdVal) -or ($aaSdVal -lt 0.0)) {
                Write-ErrLine "AaBaselineToml has invalid or missing aa_sd in [$secKey]: $AaBaselineToml"
                exit 2
            }
            $derivedDelta = $AaRopeMultiplier * $aaSdVal
            $aaCalibratedMap[$metricKey] = [pscustomobject]@{
                aa_sd        = $aaSdVal
                rope_delta   = $derivedDelta
                rope_source  = "aa_calibrated"
                rope_formula = "rope_delta = k * aa_sd, aa_sd = sqrt(2) * sd(aa_rounds), k = $($AaRopeMultiplier.ToString('F4', $Inv))"
            }
        }
    }
    if ($aaCalibratedMap.Count -eq 0) {
        Write-ErrLine "AaBaselineToml contains no [aa.<stage>.<metric>] calibration tables: $AaBaselineToml"
        exit 2
    }
}

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$stamp = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$roundRecords = New-Object System.Collections.Generic.List[object]

if ($isReplayMode) {
    if ($Mode -ceq "aa") {
        if ($ReplayTomls.Count -lt 2) {
            Write-ErrLine "-ReplayTomls requires >= 2 rounds for -Mode aa (got $($ReplayTomls.Count))"
            exit 2
        }
        $badAaLabels = @($ReplayLabels | Where-Object { $_ -cne "A" })
        if ($badAaLabels.Count -gt 0) {
            Write-ErrLine "-Mode aa requires homogeneous single-artifact rounds with label 'A' (rejected labels: $($badAaLabels -join ', '))"
            exit 2
        }
    } else {
        if (($ReplayTomls.Count % 2) -ne 0) {
            Write-ErrLine "-ReplayTomls requires an even number of rounds for -Mode ab (got $($ReplayTomls.Count))"
            exit 2
        }
    }
    $seenReplayPaths = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach ($rp in $ReplayTomls) {
        $normPath = if (Test-Path $rp) { (Resolve-Path $rp).Path } else { $rp.Trim() }
        if (-not $seenReplayPaths.Add($normPath)) {
            Write-ErrLine "-ReplayTomls must reference distinct report files per round (duplicate: $rp)"
            exit 2
        }
    }
    $schedule = @()
    for ($i = 0; $i -lt $ReplayTomls.Count; $i++) {
        $lbl = if ($Mode -ceq "aa") {
            "A"
        } elseif ($ReplayLabels.Count -gt $i) {
            $ReplayLabels[$i]
        } else {
            switch ($i % 4) { 0 { "A" } 1 { "B" } 2 { "B" } 3 { "A" } }
        }
        $pairId = if ($Mode -ceq "aa") { 0 } else { [int][Math]::Floor($i / 2) + 1 }
        $schedule += [pscustomobject]@{
            round = ($i + 1)
            pair  = $pairId
            label = $lbl
            toml  = $ReplayTomls[$i]
        }
    }
    foreach ($item in $schedule) {
        $rec = Load-RoundReport $item.round $item.pair $item.label $item.toml 0 $false
        $roundRecords.Add($rec)
    }
} else {
    # Live execution mode via scripts/bench_runner.ps1 (ISQ-69 multi-stage single-process runner)
    if ([string]::IsNullOrWhiteSpace($BinaryA)) {
        $targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repoRoot "target" }
        $BinaryA = Join-Path $targetDir "release/verdantor-bench.exe"
    }
    if (-not (Test-Path $BinaryA)) {
        Write-ErrLine "BinaryA not found: $BinaryA"
        exit 2
    }
    $BinaryA = (Resolve-Path $BinaryA).Path

    if ($Mode -ceq "ab") {
        if ([string]::IsNullOrWhiteSpace($BinaryB) -or -not (Test-Path $BinaryB)) {
            Write-ErrLine "BinaryB is required in -Mode ab and must exist: $BinaryB"
            exit 2
        }
        $BinaryB = (Resolve-Path $BinaryB).Path
    }

    if ($ThermalMode -ceq "hot" -and $WarmupRound.IsPresent) {
        Write-Host "[bench_ab] Running unmeasured hot warmup round (excluded from results)..."
        $warmDir = Join-Path $OutDir "runs-$stamp\warmup"
        $null = Invoke-SingleRunner $BinaryA $warmDir $hasStagesParam $Suite $Stages $hasWarmupParam $WarmupSecs $hasSteadyParam $SteadySecs
    }

    $plan = @()
    if ($Mode -ceq "aa") {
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
                $bin = if ($lbl -ceq "A") { $BinaryA } else { $BinaryB }
                $plan += [pscustomobject]@{ round = $rNum; pair = $p; label = $lbl; binary = $bin }
            }
        }
    }

    foreach ($step in $plan) {
        if ($ThermalMode -ceq "cold" -and $step.round -gt 1 -and $CooldownSecs -gt 0) {
            Write-Host "[bench_ab] Cold thermal cooldown: sleeping $(Fmt-Num $CooldownSecs 1)s before round $($step.round)..."
            Start-Sleep -Milliseconds ([int][Math]::Ceiling($CooldownSecs * 1000.0))
        }
        Write-Host "[bench_ab] Round $($step.round)/$($plan.Count) (pair=$($step.pair), label=$($step.label), thermal=$ThermalMode)..."
        $roundDir = Join-Path $OutDir ("runs-$stamp\round-" + $step.round.ToString("D2") + "-" + $step.label)
        $res = Invoke-SingleRunner $step.binary $roundDir $hasStagesParam $Suite $Stages $hasWarmupParam $WarmupSecs $hasSteadyParam $SteadySecs
        $rec = Load-RoundReport $step.round $step.pair $step.label $res.report_path $res.exit_code $true
        $roundRecords.Add($rec)
    }
}

$allRounds = @($roundRecords.ToArray())

# Require distinct raw CSV files across all rounds when CSVs are present
$seenCsvPaths = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
$dupCsvDetected = $false
foreach ($g in $allRounds) {
    if (-not [string]::IsNullOrWhiteSpace($g.csv_path)) {
        $normCsv = if (Test-Path $g.csv_path) { (Resolve-Path $g.csv_path).Path } else { $g.csv_path.Trim() }
        if (-not $seenCsvPaths.Add($normCsv)) {
            $dupCsvDetected = $true
        }
    }
}
if ($dupCsvDetected) {
    foreach ($g in $allRounds) {
        $g.is_valid = $false
        $g.invalid_reason = if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) { "duplicate_raw_csv" } else { "$($g.invalid_reason);duplicate_raw_csv" }
    }
}

if ($Mode -ceq "aa") {
    Assert-HomogeneousGroup $allRounds
} else {
    $labelGroups = @($allRounds | ForEach-Object { $_.label } | Select-Object -Unique)
    foreach ($lbl in $labelGroups) {
        $grp = @($allRounds | Where-Object { $_.label -ceq $lbl })
        Assert-HomogeneousGroup $grp
    }
}

if ($Mode -ceq "aa" -and $allRounds.Count -lt 2) {
    foreach ($g in $allRounds) {
        $g.is_valid = $false
        $g.invalid_reason = if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) { "aa_insufficient_rounds" } else { "$($g.invalid_reason);aa_insufficient_rounds" }
    }
}

# Enforce multi-stage set alignment across all rounds (skipping warmup)
$alignment = Align-MeasuredStages $allRounds
if (-not $alignment.ok) {
    foreach ($g in $allRounds) {
        $g.is_valid = $false
        $g.invalid_reason = if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) { $alignment.reason } else { "$($g.invalid_reason);$($alignment.reason)" }
    }
}
$alignedStages = @($alignment.stages)

# Enforce AB pair completeness (each pair has exactly one A and one B, and no unknown labels) before writing summary flags.
$preBuiltPairRuns = New-Object System.Collections.Generic.List[object]
if ($Mode -ceq "ab") {
    $badAbLabels = @($allRounds | Where-Object { $_.label -cne "A" -and $_.label -cne "B" })
    if ($badAbLabels.Count -gt 0) {
        foreach ($g in $allRounds) {
            $g.is_valid = $false
            $g.invalid_reason = if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) { "invalid_ab_label" } else { "$($g.invalid_reason);invalid_ab_label" }
        }
    }
    $pairIds = @($allRounds | ForEach-Object { $_.pair } | Select-Object -Unique | Sort-Object)
    foreach ($pairId in $pairIds) {
        $aMatches = @($allRounds | Where-Object { $_.pair -eq $pairId -and $_.label -ceq "A" })
        $bMatches = @($allRounds | Where-Object { $_.pair -eq $pairId -and $_.label -ceq "B" })
        if ($aMatches.Count -ne 1 -or $bMatches.Count -ne 1) {
            foreach ($g in $allRounds) {
                if ($g.pair -eq $pairId) {
                    $g.is_valid = $false
                    $g.invalid_reason = if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) { "incomplete_ab_pair" } else { "$($g.invalid_reason);incomplete_ab_pair" }
                }
            }
            continue
        }
        $aRun = $aMatches[0]
        $bRun = $bMatches[0]
        $preBuiltPairRuns.Add([pscustomobject]@{
            pair       = $pairId
            order      = $(if ($aRun.round -lt $bRun.round) { "AB" } else { "BA" })
            pair_valid = ($aRun.is_valid -and $bRun.is_valid)
            a_run      = $aRun
            b_run      = $bRun
        })
    }
}

# Enforce optional non-GPU metric presence parity across all rounds BEFORE writing all_rounds_valid.
if ($alignment.ok) {
    foreach ($stName in $alignedStages) {
        $specsCheck = @(Get-AlignedStageMetricSpecs $allRounds $stName)
        foreach ($sp in $specsCheck) {
            if ($sp.is_gpu) { continue }
            foreach ($g in $allRounds) {
                $hasVal = $false
                if ($g.stage_metrics.ContainsKey($stName)) {
                    $sm = $g.stage_metrics[$stName]
                    if ($sm.metrics.ContainsKey($sp.metric)) {
                        $rd = $sm.metrics[$sp.metric]
                        if ($rd.present -and (Test-FiniteDouble $rd.value)) {
                            $hasVal = $true
                        }
                    }
                }
                if (-not $hasVal) {
                    $g.is_valid = $false
                    $missTag = "inconsistent_optional_metric:$stName.$($sp.metric)"
                    $g.invalid_reason = if ([string]::IsNullOrWhiteSpace($g.invalid_reason)) { $missTag } else { "$($g.invalid_reason);$missTag" }
                }
            }
        }
    }
}

$invalidRounds = @($allRounds | Where-Object { -not $_.is_valid })
$anyInvalid = ($invalidRounds.Count -gt 0) -or (-not $alignment.ok) -or ($Mode -ceq "ab" -and $preBuiltPairRuns.Count -eq 0)

$effectiveSuite = if ($hasStagesParam) {
    "custom"
} elseif ($isReplayMode -and (-not $hasSuiteParam)) {
    if ($allRounds.Count -gt 0 -and (-not [string]::IsNullOrWhiteSpace($allRounds[0].suite))) { $allRounds[0].suite } else { "replay" }
} else {
    $Suite
}

# Write raw rounds CSV (preserving ALL rounds including invalid)
$roundsCsvPath = Join-Path $OutDir "ab-rounds-$Mode-$stamp.csv"
$roundCsvLines = New-Object System.Collections.Generic.List[string]
$roundCsvLines.Add("round,pair,label,thermal_mode,suite,is_valid,acceptance_eligible,all_stages_completed,invalid_reason,artifact_id,git_commit,runner_exit,termination,measured_stages,report_path,csv_path")
foreach ($r in $allRounds) {
    $roundCsvLines.Add((@(
        $r.round, $r.pair, $r.label, $r.thermal_mode, $r.suite,
        $r.is_valid.ToString().ToLowerInvariant(),
        $r.acceptance_eligible.ToString().ToLowerInvariant(),
        $r.all_stages_completed.ToString().ToLowerInvariant(),
        (Fmt-TomlStr $r.invalid_reason),
        (Fmt-TomlStr $r.artifact_id),
        (Fmt-TomlStr $r.git_commit),
        $r.runner_exit,
        $r.termination,
        (Fmt-TomlStr ($r.measured_stages -join ";")),
        (Fmt-TomlStr $r.report_path),
        (Fmt-TomlStr $r.csv_path)
    ) -join ","))
}
[System.IO.File]::WriteAllLines($roundsCsvPath, $roundCsvLines, [System.Text.Encoding]::UTF8)

$summaryTomlPath = Join-Path $OutDir "ab-summary-$Mode-$stamp.toml"
$tomlLines = New-Object System.Collections.Generic.List[string]
$tomlLines.Add("schema_version = 3")
$tomlLines.Add("ab_schema_version = 3")
$tomlLines.Add("mode = $(Fmt-TomlStr $Mode)")
$tomlLines.Add("suite = $(Fmt-TomlStr $effectiveSuite)")
$tomlLines.Add('quality_standard = "single_strict"')
$tomlLines.Add("thermal_mode = $(Fmt-TomlStr $ThermalMode)")
Add-TomlNumIfFinite $tomlLines "cooldown_secs" $CooldownSecs 2
$tomlLines.Add("total_rounds = $($allRounds.Count)")
$tomlLines.Add("invalid_rounds = $($invalidRounds.Count)")
$tomlLines.Add("all_rounds_valid = $( (-not $anyInvalid).ToString().ToLowerInvariant() )")
$tomlLines.Add("aligned_stages = $(Fmt-TomlStringArray $alignedStages)")
$tomlLines.Add("rounds_csv_path = $(Fmt-TomlStr $roundsCsvPath)")

Write-Host ""
Write-Host "=== Verdantor Multi-Stage AB/AA Summary [mode=$Mode | suite=$effectiveSuite | stages=$($alignedStages -join ',') | thermal=$ThermalMode | rounds=$($allRounds.Count) | valid=$(-not $anyInvalid)] ==="

if ($Mode -ceq "aa") {
    $aaFormula = "rope_delta = k * aa_sd, aa_sd = sqrt(2) * sd(aa_rounds), k = $($AaRopeMultiplier.ToString('F4', $Inv))"
    Add-TomlNumIfFinite $tomlLines "aa_rope_multiplier" $AaRopeMultiplier 4
    $tomlLines.Add("rope_formula = $(Fmt-TomlStr $aaFormula)")

    foreach ($stName in $alignedStages) {
        $specs = @(Get-AlignedStageMetricSpecs $allRounds $stName)
        foreach ($sp in $specs) {
            $vals = New-Object System.Collections.Generic.List[double]
            foreach ($r in $allRounds) {
                if ($r.stage_metrics.ContainsKey($stName)) {
                    $sm = $r.stage_metrics[$stName]
                    if ($sm.metrics.ContainsKey($sp.metric)) {
                        $rd = $sm.metrics[$sp.metric]
                        if (Test-FiniteDouble $rd.value) {
                            $vals.Add([double]$rd.value)
                        }
                    }
                }
            }
            $cal = if ((-not $anyInvalid) -and (-not $sp.any_gpu_missing) -and $vals.Count -eq $allRounds.Count -and $vals.Count -ge 2) {
                Compute-AaCalibration $vals.ToArray() $AaRopeMultiplier
            } else {
                $null
            }

            $tomlLines.Add("")
            $tomlLines.Add("[aa.$stName.$($sp.metric)]")
            $tomlLines.Add("stage = $(Fmt-TomlStr $stName)")
            $tomlLines.Add("metric = $(Fmt-TomlStr $sp.metric)")
            $tomlLines.Add("unit = $(Fmt-TomlStr $sp.unit)")
            if ($null -ne $cal) {
                $tomlLines.Add("n = $($cal.n)")
                Add-TomlNumIfFinite $tomlLines "min" $cal.min 6
                Add-TomlNumIfFinite $tomlLines "max" $cal.max 6
                Add-TomlNumIfFinite $tomlLines "mean" $cal.mean 6
                Add-TomlNumIfFinite $tomlLines "median" $cal.median 6
                Add-TomlNumIfFinite $tomlLines "sd" $cal.sd 6
                Add-TomlNumIfFinite $tomlLines "aa_sd" $cal.aa_sd 6
                Add-TomlNumIfFinite $tomlLines "mad" $cal.mad 6
                Add-TomlNumIfFinite $tomlLines "spread" $cal.spread 6
                Add-TomlNumIfFinite $tomlLines "rope_delta" $cal.rope_delta 6
                $tomlLines.Add('rope_source = "aa_calibrated"')
                Write-Host ("  AA {0,-38} : n={1} mean={2} sd={3} aa_sd={4} rope_delta={5} {6}" -f "$stName.$($sp.metric)", $cal.n, (Fmt-Num $cal.mean 3), (Fmt-Num $cal.sd 4), (Fmt-Num $cal.aa_sd 4), (Fmt-Num $cal.rope_delta 4), $sp.unit)
            } else {
                $tomlLines.Add("n = $($vals.Count)")
                $tomlLines.Add('status = "missing_or_invalid_samples"')
                Write-Host ("  AA {0,-38} : INVALID/MISSING ({1}/{2} rounds)" -f "$stName.$($sp.metric)", $vals.Count, $allRounds.Count)
            }
        }
    }
} else {
    $pairRuns = $preBuiltPairRuns
    $expectedPairs = $pairRuns.Count
    $pairsCsvPath = Join-Path $OutDir "ab-pairs-$Mode-$stamp.csv"
    $pairCsvLines = New-Object System.Collections.Generic.List[string]
    $pairCsvLines.Add("pair,order,pair_valid,stage,metric,unit,a_value,b_value,delta")

    $allEvals = New-Object System.Collections.Generic.List[object]
    $stageEvalsMap = New-Object 'System.Collections.Generic.Dictionary[string,object]' ([System.StringComparer]::Ordinal)

    foreach ($stName in $alignedStages) {
        $stEvals = New-Object System.Collections.Generic.List[object]
        $specs = @(Get-AlignedStageMetricSpecs $allRounds $stName)
        foreach ($sp in $specs) {
            $deltas = New-Object System.Collections.Generic.List[double]
            $baseVals = New-Object System.Collections.Generic.List[double]
            $candVals = New-Object System.Collections.Generic.List[double]

            foreach ($pr in $pairRuns) {
                $aVal = $null
                $bVal = $null
                if ($pr.a_run.stage_metrics.ContainsKey($stName) -and $pr.a_run.stage_metrics[$stName].metrics.ContainsKey($sp.metric)) {
                    $aVal = $pr.a_run.stage_metrics[$stName].metrics[$sp.metric].value
                }
                if ($pr.b_run.stage_metrics.ContainsKey($stName) -and $pr.b_run.stage_metrics[$stName].metrics.ContainsKey($sp.metric)) {
                    $bVal = $pr.b_run.stage_metrics[$stName].metrics[$sp.metric].value
                }
                $dVal = $null
                if ((Test-FiniteDouble $aVal) -and (Test-FiniteDouble $bVal)) {
                    $dVal = [double]$bVal - [double]$aVal
                    $deltas.Add($dVal)
                    $baseVals.Add([double]$aVal)
                    $candVals.Add([double]$bVal)
                }
                $pairCsvLines.Add((@(
                    $pr.pair, $pr.order, ($pr.a_run.is_valid -and $pr.b_run.is_valid).ToString().ToLowerInvariant(),
                    $stName, $sp.metric, $sp.unit,
                    (Fmt-CsvNum $aVal 6), (Fmt-CsvNum $bVal 6), (Fmt-CsvNum $dVal 6)
                ) -join ","))
            }

            $metricFullKey = "$stName.$($sp.metric)"
            $ropeDeltaVal = 0.0
            $ropeSrc = "none"
            $aaSdVal = $null
            $ropeFormulaStr = "none (delta=0; equivalence unprovable)"

            if ($validatedMetricRopeDeltas.ContainsKey($metricFullKey)) {
                $ovVal = $validatedMetricRopeDeltas[$metricFullKey]
                $ropeDeltaVal = $ovVal
                $ropeSrc = if ($ovVal -gt $script:BoundaryEps) { "manual_override" } else { "none" }
                $ropeFormulaStr = if ($ovVal -gt $script:BoundaryEps) { "manual_override (metric=$metricFullKey, delta=$($ovVal.ToString('F6', $Inv)) $($sp.unit))" } else { "none (delta=0; equivalence unprovable)" }
            } elseif ($manualOverrideBound -and $sp.unit -ceq "ms") {
                # Scalar -RopeDelta / -NoiseFloorMs is strictly scoped to millisecond ("ms") metrics to prevent unit mixing with MiB/bytes.
                $ropeDeltaVal = $manualRopeDelta
                $ropeSrc = "manual_override"
                $ropeFormulaStr = "manual_override (delta=$($manualRopeDelta.ToString('F6', $Inv)) ms)"
            } elseif ($aaCalibratedMap.ContainsKey($metricFullKey)) {
                $calEntry = $aaCalibratedMap[$metricFullKey]
                $ropeDeltaVal = [double]$calEntry.rope_delta
                $ropeSrc = "aa_calibrated"
                $aaSdVal = [double]$calEntry.aa_sd
                $ropeFormulaStr = [string]$calEntry.rope_formula
            }

            $eval = Evaluate-AbMetric `
                -MetricName $sp.metric `
                -IsGpuMetric $sp.is_gpu `
                -ExpectedPairs $expectedPairs `
                -PairDeltas $deltas.ToArray() `
                -RopeDelta $ropeDeltaVal `
                -AnyRoundInvalid $anyInvalid `
                -AnyGpuMissing $sp.any_gpu_missing `
                -BaselineValues $baseVals.ToArray() `
                -CandidateValues $candVals.ToArray() `
                -RopeSource $ropeSrc `
                -StageName $stName `
                -Unit $sp.unit `
                -AaSd $aaSdVal `
                -RopeFormula $ropeFormulaStr

            $stEvals.Add($eval)
            $allEvals.Add($eval)
        }
        $stageEvalsMap[$stName] = $stEvals.ToArray()
    }

    [System.IO.File]::WriteAllLines($pairsCsvPath, $pairCsvLines, [System.Text.Encoding]::UTF8)
    $tomlLines.Add("pairs_csv_path = $(Fmt-TomlStr $pairsCsvPath)")
    if (-not [string]::IsNullOrWhiteSpace($AaBaselineToml)) {
        $tomlLines.Add("aa_baseline_toml = $(Fmt-TomlStr $AaBaselineToml)")
        Add-TomlNumIfFinite $tomlLines "aa_rope_multiplier" $AaRopeMultiplier 4
    }
    $topRopeFormula = if ($validatedMetricRopeDeltas.Count -gt 0 -and $manualOverrideBound) {
        "manual_override (ms_delta=$($manualRopeDelta.ToString('F6', $Inv)), per_metric_overrides=$($validatedMetricRopeDeltas.Count))"
    } elseif ($validatedMetricRopeDeltas.Count -gt 0) {
        "manual_override (per_metric_overrides=$($validatedMetricRopeDeltas.Count))"
    } elseif ($manualOverrideBound) {
        "manual_override (delta=$($manualRopeDelta.ToString('F6', $Inv)) ms)"
    } elseif (-not [string]::IsNullOrWhiteSpace($AaBaselineToml)) {
        "rope_delta = k * aa_sd, aa_sd = sqrt(2) * sd(aa_rounds), k = $($AaRopeMultiplier.ToString('F4', $Inv))"
    } else {
        "none (delta=0; equivalence unprovable)"
    }
    $tomlLines.Add("rope_formula = $(Fmt-TomlStr $topRopeFormula)")

    $overall = Resolve-OverallAbVerdict $allEvals.ToArray() $anyInvalid
    if ($overall.verdict -ceq "invalid") {
        $anyInvalid = $true
    }
    $tomlLines.Add("")
    $tomlLines.Add("[overall]")
    $tomlLines.Add("verdict = $(Fmt-TomlStr $overall.verdict)")
    $tomlLines.Add("reason = $(Fmt-TomlStr $overall.reason)")
    $tomlLines.Add("total_metrics = $($overall.total_metrics)")
    $tomlLines.Add("improved_count = $($overall.improved_count)")
    $tomlLines.Add("regressed_count = $($overall.regressed_count)")
    $tomlLines.Add("equivalent_count = $($overall.equivalent_count)")
    $tomlLines.Add("inconclusive_count = $($overall.inconclusive_count)")
    $tomlLines.Add("invalid_count = $($overall.invalid_count)")

    Write-Host ("  OVERALL : verdict={0} (total={1}, improved={2}, regressed={3}, equivalent={4}, inconclusive={5}, invalid={6}) -- {7}" -f `
        $overall.verdict, $overall.total_metrics, $overall.improved_count, $overall.regressed_count, `
        $overall.equivalent_count, $overall.inconclusive_count, $overall.invalid_count, $overall.reason)

    foreach ($stName in $alignedStages) {
        $stArr = @($stageEvalsMap[$stName])
        $stSummary = Resolve-OverallAbVerdict $stArr $anyInvalid
        $tomlLines.Add("")
        $tomlLines.Add("[stages.$stName]")
        $tomlLines.Add("verdict = $(Fmt-TomlStr $stSummary.verdict)")
        $tomlLines.Add("reason = $(Fmt-TomlStr $stSummary.reason)")
        $tomlLines.Add("metric_count = $($stSummary.total_metrics)")
        $tomlLines.Add("improved_count = $($stSummary.improved_count)")
        $tomlLines.Add("regressed_count = $($stSummary.regressed_count)")
        $tomlLines.Add("equivalent_count = $($stSummary.equivalent_count)")
        $tomlLines.Add("inconclusive_count = $($stSummary.inconclusive_count)")
        $tomlLines.Add("invalid_count = $($stSummary.invalid_count)")
    }

    foreach ($eval in $allEvals) {
        $tomlLines.Add("")
        $tomlLines.Add("[verdict.$($eval.stage).$($eval.metric)]")
        $tomlLines.Add("stage = $(Fmt-TomlStr $eval.stage)")
        $tomlLines.Add("metric = $(Fmt-TomlStr $eval.metric)")
        $tomlLines.Add("unit = $(Fmt-TomlStr $eval.unit)")
        $tomlLines.Add("verdict = $(Fmt-TomlStr $eval.verdict)")
        $tomlLines.Add("reason = $(Fmt-TomlStr $eval.reason)")
        $tomlLines.Add("n = $($eval.n)")
        $tomlLines.Add("direction_mixed = $($eval.direction_mixed.ToString().ToLowerInvariant())")
        $tomlLines.Add("rope_source = $(Fmt-TomlStr $eval.rope_source)")
        $tomlLines.Add("rope_formula = $(Fmt-TomlStr $eval.rope_formula)")
        Add-TomlNumIfFinite $tomlLines "rope_delta" $eval.rope_delta 6
        Add-TomlNumIfFinite $tomlLines "aa_sd" $eval.aa_sd 6
        Add-TomlNumIfFinite $tomlLines "baseline_median" $eval.baseline_median 6
        Add-TomlNumIfFinite $tomlLines "candidate_median" $eval.candidate_median 6
        Add-TomlNumIfFinite $tomlLines "mean" $eval.mean 6
        Add-TomlNumIfFinite $tomlLines "median" $eval.median 6
        Add-TomlNumIfFinite $tomlLines "sd" $eval.sd 6
        Add-TomlNumIfFinite $tomlLines "min" $eval.min 6
        Add-TomlNumIfFinite $tomlLines "max" $eval.max 6
        Add-TomlNumIfFinite $tomlLines "spread" $eval.spread 6
        Add-TomlNumIfFinite $tomlLines "mad" $eval.mad 6
        Add-TomlNumIfFinite $tomlLines "sample_noise_scale" $eval.sample_noise_scale 6
        Add-TomlNumIfFinite $tomlLines "ci_low" $eval.ci_low 6
        Add-TomlNumIfFinite $tomlLines "ci_high" $eval.ci_high 6
        Add-TomlNumIfFinite $tomlLines "ci_half" $eval.ci_half 6
        Add-TomlNumIfFinite $tomlLines "t_stat" $eval.t_stat 6
        Add-TomlNumIfFinite $tomlLines "relative_delta_pct" $eval.relative_delta_pct 4

        Write-Host ("  AB {0,-38} : verdict={1,-13} n={2} mean={3} med={4} sd={5} CI=[{6}, {7}] ROPE=+/-{8}({9}) mixed={10}" -f `
            "$($eval.stage).$($eval.metric)", `
            $eval.verdict, `
            $eval.n, `
            (Fmt-Num $eval.mean 4), `
            (Fmt-Num $eval.median 4), `
            (Fmt-Num $eval.sd 4), `
            (Fmt-Num $eval.ci_low 4), `
            (Fmt-Num $eval.ci_high 4), `
            (Fmt-Num $eval.rope_delta 4), `
            $eval.rope_source, `
            $eval.direction_mixed.ToString().ToLowerInvariant())
    }
}

[System.IO.File]::WriteAllLines($summaryTomlPath, $tomlLines, [System.Text.Encoding]::UTF8)
Write-Host "artifacts : summary=$summaryTomlPath rounds_csv=$roundsCsvPath"
if ($anyInvalid) {
    exit 1
}
exit 0
