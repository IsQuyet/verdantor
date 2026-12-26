<#
.SYNOPSIS
    PowerShell 5.1 regression tests for scripts/bench_runner.ps1:
    verifies CLI conflict rejection, case-sensitive stage/suite parsing, duration/timeout scaling,
    normalized CLI flag forwarding, acceptance_eligible fail-closed vs -AllowNonAcceptance,
    and strict section-scoped case-sensitive TOML v3 readout validation.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$runnerPath = Join-Path $PSScriptRoot "bench_runner.ps1"
if (-not (Test-Path $runnerPath)) {
    throw "Missing runner script: $runnerPath"
}

# 1. PowerShell 5.1 AST syntax check on bench_runner.ps1 itself
$astTokens = $null
$astErrors = $null
[System.Management.Automation.Language.Parser]::ParseFile($runnerPath, [ref]$astTokens, [ref]$astErrors) | Out-Null
if ($astErrors.Count -gt 0) {
    throw "AST parse errors in bench_runner.ps1: $($astErrors | Out-String)"
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("verdantor_ps_bench_test_" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

$stubSource = @"
using System;
using System.IO;
using System.Threading;

public static class StubBench {
    public static int Main(string[] args) {
        string argsLog = Environment.GetEnvironmentVariable("STUB_ARGS_LOG");
        if (!string.IsNullOrEmpty(argsLog)) {
            File.WriteAllLines(argsLog, args);
        }

        string outPath = null;
        bool sawBenchScene = false;
        for (int i = 0; i < args.Length; i++) {
            string a = args[i];
            if (a == "--bench-scene") {
                sawBenchScene = true;
            } else if (a == "--bench-suite" || a == "--bench-stages" || a == "--bench-out" ||
                       a == "--bench-artifact-id" || a == "--bench-runner-id" ||
                       a == "--bench-warmup-secs" || a == "--bench-steady-secs" ||
                       a == "--bench-timeout-secs" || a == "--resolution" ||
                       a == "--bench-expected-res" || a == "--lod-max" || a == "--pack") {
                if (i + 1 >= args.Length) {
                    Console.Error.WriteLine("stub missing value for " + a);
                    return 12;
                }
                string v = args[++i];
                if (a == "--bench-out") {
                    outPath = v;
                }
            } else if (a == "--bench-max-throughput") {
                // valid boolean flag
            } else {
                // Reject any combined --flag=value or unknown flag (mirrors verdantor-bench space-separated CLI parser).
                Console.Error.WriteLine("stub rejected malformed or unexpected arg: " + a);
                return 12;
            }
        }
        if (!sawBenchScene) {
            Console.Error.WriteLine("stub missing --bench-scene");
            return 12;
        }

        string mode = Environment.GetEnvironmentVariable("STUB_MODE") ?? "ok";
        if (mode == "hang") {
            Thread.Sleep(15000);
            return 0;
        }
        if (string.IsNullOrEmpty(outPath)) {
            Console.Error.WriteLine("stub missing --bench-out");
            return 11;
        }
        string dir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(dir)) {
            Directory.CreateDirectory(dir);
        }
        string stem = Path.GetFileNameWithoutExtension(outPath);
        string csvPath = Path.Combine(dir, stem + ".frames.csv");
        File.WriteAllText(csvPath, "stage,phase,lap,frame_seq\nsteady,steady,0,1\n");

        string customToml = Environment.GetEnvironmentVariable("STUB_TOML");
        if (!string.IsNullOrEmpty(customToml)) {
            File.WriteAllText(outPath, customToml);
        }
        string exitStr = Environment.GetEnvironmentVariable("STUB_EXIT") ?? "0";
        return int.Parse(exitStr);
    }
}
"@

$stubExe = Join-Path $tempRoot "stub_verdantor_bench.exe"
$passed = 0
$failed = 0

function Assert-Case([string]$Name, [bool]$Condition, [string]$Detail) {
    if ($Condition) {
        $script:passed++
        Write-Host "[PASS] $Name"
    } else {
        $script:failed++
        [Console]::Error.WriteLine("[FAIL] ${Name}: $Detail")
    }
}

function Invoke-Runner([string[]]$RunnerArgs, [hashtable]$EnvOverrides = @{}) {
    $psExe = Join-Path $PSHOME "powershell.exe"
    $allArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $runnerPath) + $RunnerArgs
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $psExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($k in $EnvOverrides.Keys) {
        $psi.EnvironmentVariables[$k] = [string]$EnvOverrides[$k]
    }
    $escaped = foreach ($a in $allArgs) {
        if ($a.Length -eq 0 -or $a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
    }
    $psi.Arguments = ($escaped -join " ")
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    try {
        [void]$p.Start()
        $stdout = $p.StandardOutput.ReadToEnd()
        $stderr = $p.StandardError.ReadToEnd()
        $p.WaitForExit()
        return [PSCustomObject]@{
            ExitCode = $p.ExitCode
            StdOut   = $stdout
            StdErr   = $stderr
        }
    } finally {
        $p.Dispose()
    }
}

function New-StubToml(
    [int]$SchemaVersion = 3,
    [string]$Suite = "render",
    [string]$Quality = "single_strict",
    [string[]]$Requested = @("warmup", "steady"),
    [string[]]$Completed = @("warmup", "steady"),
    [string[]]$StageTables = @("warmup", "steady"),
    [bool]$IsValid = $true,
    [bool]$AllCompleted = $true,
    [Nullable[bool]]$AcceptanceEligible = $true,
    [string[]]$BuildFeatures = @(),
    [bool]$MultiLineArrays = $false
) {
    if ($MultiLineArrays) {
        $reqFmt = "`n" + (($Requested | ForEach-Object { '    "' + $_ + '",' }) -join "`n") + "`n"
        $compFmt = "`n" + (($Completed | ForEach-Object { '    "' + $_ + '",' }) -join "`n") + "`n"
    } else {
        $reqFmt = ($Requested | ForEach-Object { '"' + $_ + '"' }) -join ", "
        $compFmt = ($Completed | ForEach-Object { '"' + $_ + '"' }) -join ", "
    }
    $featFmt = ($BuildFeatures | ForEach-Object { '"' + $_ + '"' }) -join ", "
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("schema_version = $SchemaVersion")
    $lines.Add("suite = `"$Suite`"")
    $lines.Add("stages_requested = [$reqFmt]")
    $lines.Add("stages_completed = [$compFmt]")
    $lines.Add("quality_standard = `"$Quality`"")
    $lines.Add("")
    $lines.Add("[meta.runner]")
    $lines.Add("build_features = [$featFmt]")
    $lines.Add("")
    $lines.Add("[validity]")
    $lines.Add("is_valid = $($IsValid.ToString().ToLowerInvariant())")
    if ($null -ne $AcceptanceEligible) {
        $lines.Add("acceptance_eligible = $($AcceptanceEligible.ToString().ToLowerInvariant())")
    }
    $lines.Add("all_stages_completed = $($AllCompleted.ToString().ToLowerInvariant())")
    foreach ($st in $StageTables) {
        $lines.Add("")
        $lines.Add("[stages.$st]")
        $lines.Add("world_reset_before_stage = false")
    }
    return ($lines -join "`n") + "`n"
}

try {
    Add-Type -TypeDefinition $stubSource -OutputType ConsoleApplication -OutputAssembly $stubExe
    $outDir = Join-Path $tempRoot "artifacts"
    $argsLogPath = Join-Path $tempRoot "forwarded_args.txt"

    # --- Group A: CLI conflict & validation rejections (must exit 2 before running binary) ---
    $r = Invoke-Runner @("-Suite", "render", "-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects both -Suite and -Stages" ($r.ExitCode -eq 2 -and $r.StdErr -match "mutually exclusive") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects empty -Stages" ($r.ExitCode -eq 2 -and $r.StdErr -match "empty") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "   ", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects whitespace -Stages" ($r.ExitCode -eq 2 -and $r.StdErr -match "empty") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Suite", "Render", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects wrong-case -Suite" ($r.ExitCode -eq 2 -and $r.StdErr -match "case-sensitive") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "Steady", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects wrong-case -Stages" ($r.ExitCode -eq 2 -and $r.StdErr -match "case-sensitive") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "Explore", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects wrong-case -Stages Explore" ($r.ExitCode -eq 2 -and $r.StdErr -match "case-sensitive") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "warmup", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects warmup-only -Stages" ($r.ExitCode -eq 2 -and $r.StdErr -match "warmup-only") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "steady,warmup", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects non-first warmup" ($r.ExitCode -eq 2 -and $r.StdErr -match "only appear first") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "straight,ground_steady_straight_flight", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects duplicate canonical stage aliases" ($r.ExitCode -eq 2 -and $r.StdErr -match "Duplicate") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "steady", "-SteadySecs", "0.001", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects sub-floor -SteadySecs" ($r.ExitCode -eq 2 -and $r.StdErr -match "single_strict") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Suite", "render", "-WarmupSecs", "2.5", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects sub-floor -WarmupSecs" ($r.ExitCode -eq 2 -and $r.StdErr -match "single_strict") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Suite", "render", "-ExtraArgs", "--bench-suite", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects conflicting -ExtraArgs flag" ($r.ExitCode -eq 2 -and $r.StdErr -match "Conflicting") "exit=$($r.ExitCode) err=$($r.StdErr)"

    # --- Group B: Duration, timeout budget scaling & exact normalized CLI forwarding ---
    $steadyToml = New-StubToml -Suite "custom" -Requested @("steady") -Completed @("steady") -StageTables @("steady")
    $r = Invoke-Runner @("-Stages", "steady", "-SteadySecs", "60", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $steadyToml; STUB_ARGS_LOG = $argsLogPath }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $hasSteadyFlag = ($fwdArgs -contains "--bench-steady-secs") -and ($fwdArgs -contains "60")
    Assert-Case "scales outer timeout for extended -SteadySecs=60 (125s) and forwards split args" ($r.ExitCode -eq 0 -and $r.StdOut -match "timeout_s=125\b" -and $hasSteadyFlag) "exit=$($r.ExitCode) out=$($r.StdOut) args=$($fwdArgs -join '|')"

    $r = Invoke-Runner @("-Stages", "steady", "-ExtraArgs", "--bench-timeout-secs=200", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $steadyToml; STUB_ARGS_LOG = $argsLogPath }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $timeoutIdx = [Array]::IndexOf($fwdArgs, "--bench-timeout-secs")
    $normalizedPairOk = ($timeoutIdx -ge 0) -and ($timeoutIdx + 1 -lt $fwdArgs.Length) -and ($fwdArgs[$timeoutIdx + 1] -eq "200") -and (-not ($fwdArgs -contains "--bench-timeout-secs=200"))
    Assert-Case "normalizes --bench-timeout-secs=200 into two separate CLI tokens and scales timeout (230s)" ($r.ExitCode -eq 0 -and $r.StdOut -match "timeout_s=230\b" -and $normalizedPairOk) "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr) args=$($fwdArgs -join '|')"

    $renderToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady") -MultiLineArrays $true
    $r = Invoke-Runner @("-Suite", "render", "-WarmupSecs", "20", "-SteadySecs", "30", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $renderToml }
    Assert-Case "scales outer timeout for combined -WarmupSecs=20 -SteadySecs=30 (157s) and parses multi-line TOML arrays" ($r.ExitCode -eq 0 -and $r.StdOut -match "timeout_s=157\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    # --- Group B2: default --pack forwarding and explicit --pack preservation ---
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $expectedDefaultPack = [System.IO.Path]::GetFullPath((Join-Path $repoRoot "packs\core"))
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $steadyToml; STUB_ARGS_LOG = $argsLogPath }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $packCount = @($fwdArgs | Where-Object { $_ -ceq "--pack" }).Count
    $packIdx = [Array]::IndexOf($fwdArgs, "--pack")
    $defaultPackOk = ($packCount -eq 1) -and ($packIdx -ge 0) -and ($packIdx + 1 -lt $fwdArgs.Length) -and ($fwdArgs[$packIdx + 1] -ceq $expectedDefaultPack)
    Assert-Case "forwards default --pack <repoRoot>/packs/core once when omitted" ($r.ExitCode -eq 0 -and $defaultPackOk) "exit=$($r.ExitCode) packCount=$packCount expected=$expectedDefaultPack args=$($fwdArgs -join '|') err=$($r.StdErr)"

    $customPackDir = Join-Path $tempRoot "custom pack"
    $r = Invoke-Runner @("-Stages", "steady", "-ExtraArgs", "--pack=$customPackDir", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $steadyToml; STUB_ARGS_LOG = $argsLogPath }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $packCount = @($fwdArgs | Where-Object { $_ -ceq "--pack" }).Count
    $packIdx = [Array]::IndexOf($fwdArgs, "--pack")
    $customPackEqOk = ($packCount -eq 1) -and ($packIdx -ge 0) -and ($packIdx + 1 -lt $fwdArgs.Length) -and ($fwdArgs[$packIdx + 1] -ceq $customPackDir) -and (-not ($fwdArgs -contains "--pack=$customPackDir"))
    Assert-Case "normalizes explicit --pack=<dir> without appending default pack" ($r.ExitCode -eq 0 -and $customPackEqOk) "exit=$($r.ExitCode) packCount=$packCount expected=$customPackDir args=$($fwdArgs -join '|') err=$($r.StdErr)"

    $psExe = Join-Path $PSHOME "powershell.exe"
    $cmdScript = "& '$($runnerPath -replace "'", "''")' -Stages 'steady' -Binary '$($stubExe -replace "'", "''")' -OutDir '$($outDir -replace "'", "''")' -ExtraArgs @('--pack', '$($customPackDir -replace "'", "''")')"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $psExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.EnvironmentVariables["STUB_TOML"] = $steadyToml
    $psi.EnvironmentVariables["STUB_ARGS_LOG"] = $argsLogPath
    $psi.Arguments = "-NoProfile -ExecutionPolicy Bypass -Command `"$($cmdScript -replace '"', '\"')`""
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    try {
        [void]$p.Start()
        $cmdOut = $p.StandardOutput.ReadToEnd()
        $cmdErr = $p.StandardError.ReadToEnd()
        $p.WaitForExit()
        $cmdExit = $p.ExitCode
    } finally {
        $p.Dispose()
    }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $packCount = @($fwdArgs | Where-Object { $_ -ceq "--pack" }).Count
    $packIdx = [Array]::IndexOf($fwdArgs, "--pack")
    $customPackPairOk = ($packCount -eq 1) -and ($packIdx -ge 0) -and ($packIdx + 1 -lt $fwdArgs.Length) -and ($fwdArgs[$packIdx + 1] -ceq $customPackDir)
    Assert-Case "preserves explicit two-token --pack <dir> without duplicating default pack" ($cmdExit -eq 0 -and $customPackPairOk) "exit=$cmdExit packCount=$packCount expected=$customPackDir args=$($fwdArgs -join '|') out=$cmdOut err=$cmdErr"

    $r = Invoke-Runner @("-Stages", "steady", "-ExtraArgs", "--pack=", "-Binary", $stubExe, "-OutDir", $outDir)
    Assert-Case "rejects empty --pack= in -ExtraArgs" ($r.ExitCode -eq 2 -and $r.StdErr -match "--pack") "exit=$($r.ExitCode) err=$($r.StdErr)"

    # --- Group C: acceptance_eligible fail-closed vs -AllowNonAcceptance ---
    $nonAcceptToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady") -AcceptanceEligible $false
    $r = Invoke-Runner @("-Suite", "render", "-ExtraArgs", "--bench-max-throughput", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $nonAcceptToml }
    Assert-Case "fails closed (exit 9) when acceptance_eligible=false without -AllowNonAcceptance" ($r.ExitCode -eq 9 -and $r.StdErr -match "acceptance_eligible=false") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Suite", "render", "-AllowNonAcceptance", "-ExtraArgs", "--bench-max-throughput", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $nonAcceptToml }
    Assert-Case "allows diagnostic exit 0 when -AllowNonAcceptance is explicitly passed" ($r.ExitCode -eq 0 -and $r.StdOut -match "acceptance=false\(diagnostic-allowed\)") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $missingAcceptToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady") -AcceptanceEligible $null
    $r = Invoke-Runner @("-Suite", "render", "-AllowNonAcceptance", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $missingAcceptToml }
    Assert-Case "rejects missing acceptance_eligible even when -AllowNonAcceptance is passed (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "missing or invalid boolean acceptance_eligible") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    # --- Group D: Strict case-sensitive & section-scoped TOML v3 readout integrity ---
    $aliasToml = New-StubToml -Suite "custom" -Requested @("turnaround", "root_jitter") -Completed @("turnaround", "root_jitter") -StageTables @("turnaround", "root_jitter")
    $r = Invoke-Runner @("-Stages", "turnaround_384m,root-jitter", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $aliasToml; STUB_ARGS_LOG = $argsLogPath }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $stagesIdx = [Array]::IndexOf($fwdArgs, "--bench-stages")
    $canonForwarded = ($stagesIdx -ge 0) -and ($fwdArgs[$stagesIdx + 1] -eq "turnaround,root_jitter")
    Assert-Case "accepts canonicalized custom stage aliases and verifies [stages.*]" ($r.ExitCode -eq 0 -and $canonForwarded -and $r.StdOut -match "stages=turnaround,root_jitter" -and $r.StdOut -match "acceptance=true") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $wrongCaseTableToml = New-StubToml -Suite "custom" -Requested @("steady") -Completed @("steady") -StageTables @("Steady")
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $wrongCaseTableToml }
    Assert-Case "rejects wrong-case [stages.Steady] table header (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "missing required \[stages\.steady\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $nonStringCompToml = $steadyToml -replace 'stages_completed = \["steady"\]', 'stages_completed = ["steady", 1]'
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $nonStringCompToml }
    Assert-Case "rejects non-string entry in stages_completed = [""steady"", 1] (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "stages_completed mismatch") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $unquotedCompToml = $steadyToml -replace 'stages_completed = \["steady"\]', 'stages_completed = [steady, 1]'
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $unquotedCompToml }
    Assert-Case "rejects unquoted/non-string stages_completed = [steady, 1] (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "stages_completed mismatch") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $nonStringReqToml = $steadyToml -replace 'stages_requested = \["steady"\]', 'stages_requested = ["steady", 1]'
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $nonStringReqToml }
    Assert-Case "rejects non-string entry in stages_requested = [""steady"", 1] (exit 6)" ($r.ExitCode -eq 6 -and $r.StdErr -match "stages_requested mismatch") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $smuggledValidityToml = @"
schema_version = 3
suite = "custom"
stages_requested = ["steady"]
stages_completed = ["steady"]
quality_standard = "single_strict"

[validity]
is_valid = false
acceptance_eligible = true
all_stages_completed = true

[stages.steady]
is_valid = true
build_features = ["gpu-timing"]
"@
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $smuggledValidityToml }
    Assert-Case "rejects is_valid=true smuggled in [stages.steady] when [validity] is false (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "\[validity\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $smuggledArrayTableValidToml = @"
schema_version = 3
suite = "custom"
stages_requested = ["steady"]
stages_completed = ["steady"]
quality_standard = "single_strict"

[validity]
is_valid = false
acceptance_eligible = true
all_stages_completed = true

[[validity.details]]
is_valid = true

[stages.steady]
build_features = ["gpu-timing"]
"@
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $smuggledArrayTableValidToml }
    Assert-Case "rejects is_valid=true smuggled in [[validity.details]] array-of-tables (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "\[validity\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $smuggledArrayTableAcceptToml = @"
schema_version = 3
suite = "custom"
stages_requested = ["steady"]
stages_completed = ["steady"]
quality_standard = "single_strict"

[validity]
is_valid = true
all_stages_completed = true

[[validity.details]]
acceptance_eligible = true

[stages.steady]
build_features = ["gpu-timing"]
"@
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $smuggledArrayTableAcceptToml }
    Assert-Case "rejects acceptance_eligible=true smuggled in [[validity.details]] when missing in [validity] (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "acceptance_eligible") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $multilineStringToml = @"
schema_version = 3
suite = "custom"
stages_requested = ["steady"]
stages_completed = ["steady"]
quality_standard = "single_strict"
note = """
[validity]
is_valid = true
acceptance_eligible = true
all_stages_completed = true
"""

[validity]
is_valid = false
acceptance_eligible = true
all_stages_completed = true

[stages.steady]
build_features = []
"@
    $r = Invoke-Runner @("-Stages", "steady", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $multilineStringToml }
    Assert-Case "rejects unsupported multi-line triple-quoted TOML strings (exit 6)" ($r.ExitCode -eq 6 -and $r.StdErr -match "unsupported multi-line TOML string") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $smuggledFeatToml = @"
schema_version = 3
suite = "custom"
stages_requested = ["steady"]
stages_completed = ["steady"]
quality_standard = "single_strict"

[meta.runner]
build_features = []

[validity]
is_valid = true
acceptance_eligible = true
all_stages_completed = true

[stages.steady]
build_features = ["gpu-timing"]
"@
    $r = Invoke-Runner @("-Stages", "steady", "-ProfileFeatures", "gpu-timing", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $smuggledFeatToml }
    Assert-Case "rejects build_features smuggled outside [meta.runner] (exit 8)" ($r.ExitCode -eq 8 -and $r.StdErr -match "\[meta\.runner\]\.build_features") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $badReqToml = New-StubToml -Suite "render" -Requested @("warmup") -Completed @("warmup") -StageTables @("warmup", "steady")
    $r = Invoke-Runner @("-Suite", "render", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $badReqToml }
    Assert-Case "rejects stages_requested mismatch (exit 6)" ($r.ExitCode -eq 6 -and $r.StdErr -match "stages_requested mismatch") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $badCompToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup") -StageTables @("warmup", "steady")
    $r = Invoke-Runner @("-Suite", "render", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $badCompToml }
    Assert-Case "rejects stages_completed mismatch (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "stages_completed mismatch") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $missingTblToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup")
    $r = Invoke-Runner @("-Suite", "render", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $missingTblToml }
    Assert-Case "rejects missing [stages.steady] table (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "missing required \[stages\.steady\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $badSchemaToml = New-StubToml -SchemaVersion 2 -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady")
    $r = Invoke-Runner @("-Suite", "render", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $badSchemaToml }
    Assert-Case "rejects non-v3 schema_version (exit 6)" ($r.ExitCode -eq 6 -and $r.StdErr -match "schema_version") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $badQualToml = New-StubToml -Suite "render" -Quality "quick" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady")
    $r = Invoke-Runner @("-Suite", "render", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $badQualToml }
    Assert-Case "rejects non-single_strict quality_standard (exit 6)" ($r.ExitCode -eq 6 -and $r.StdErr -match "quality_standard") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Suite", "render", "-ProfileFeatures", "gpu-timing", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $renderToml }
    Assert-Case "rejects missing requested build feature (exit 8)" ($r.ExitCode -eq 8 -and $r.StdErr -match "build_features") "exit=$($r.ExitCode) err=$($r.StdErr)"

    # --- Group D2: explore stage, suite expansion, timeout budgets & [stages.explore] TOML v3 checks ---
    $exploreToml = (New-StubToml -Suite "custom" -Requested @("explore") -Completed @("explore") -StageTables @("explore")) + @"

[stages.explore.decay]
target_segments = 5
populated_segments = 5
frame_p99_slope_ms_per_km = 0.0

[[stages.explore.segments]]
index = 0
frames = 375
frame_ms_p99 = 8.2
"@
    $r = Invoke-Runner @("-Stages", "explore", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $exploreToml; STUB_ARGS_LOG = $argsLogPath }
    $fwdArgs = @(Get-Content -Path $argsLogPath)
    $stagesIdx = [Array]::IndexOf($fwdArgs, "--bench-stages")
    $exploreForwarded = ($stagesIdx -ge 0) -and ($fwdArgs[$stagesIdx + 1] -eq "explore")
    Assert-Case "runs -Stages explore with 180s outer timeout and accepts [stages.explore.decay] + [[stages.explore.segments]]" ($r.ExitCode -eq 0 -and $exploreForwarded -and $r.StdOut -match "stages=explore\b" -and $r.StdOut -match "timeout_s=180\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $warmupExploreToml = New-StubToml -Suite "custom" -Requested @("warmup", "explore") -Completed @("warmup", "explore") -StageTables @("warmup", "explore")
    $r = Invoke-Runner @("-Stages", "warmup,explore", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $warmupExploreToml }
    Assert-Case "runs -Stages warmup,explore with 225s outer timeout" ($r.ExitCode -eq 0 -and $r.StdOut -match "stages=warmup,explore\b" -and $r.StdOut -match "timeout_s=225\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $streamingStages = @("warmup", "straight", "turnaround", "root_jitter", "explore")
    $streamingToml = New-StubToml -Suite "streaming" -Requested $streamingStages -Completed $streamingStages -StageTables $streamingStages
    $r = Invoke-Runner @("-Suite", "streaming", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $streamingToml }
    Assert-Case "expands -Suite streaming with explore and 435s outer timeout" ($r.ExitCode -eq 0 -and $r.StdOut -match "stages=warmup,straight,turnaround,root_jitter,explore\b" -and $r.StdOut -match "timeout_s=435\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $fullStages = @("warmup", "steady", "straight", "turnaround", "root_jitter", "explore", "edit", "persist")
    $fullToml = New-StubToml -Suite "full" -Requested $fullStages -Completed $fullStages -StageTables $fullStages
    $r = Invoke-Runner @("-Suite", "full", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $fullToml }
    Assert-Case "expands -Suite full with explore and 585s outer timeout" ($r.ExitCode -eq 0 -and $r.StdOut -match "stages=warmup,steady,straight,turnaround,root_jitter,explore,edit,persist\b" -and $r.StdOut -match "timeout_s=585\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $missingExploreTblToml = New-StubToml -Suite "custom" -Requested @("explore") -Completed @("explore") -StageTables @()
    $r = Invoke-Runner @("-Stages", "explore", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $missingExploreTblToml }
    Assert-Case "rejects missing [stages.explore] table (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "missing required \[stages\.explore\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $wrongCaseExploreTblToml = New-StubToml -Suite "custom" -Requested @("explore") -Completed @("explore") -StageTables @("Explore")
    $r = Invoke-Runner @("-Stages", "explore", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $wrongCaseExploreTblToml }
    Assert-Case "rejects wrong-case [stages.Explore] table header (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "missing required \[stages\.explore\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    $smuggledExploreSegToml = @"
schema_version = 3
suite = "custom"
stages_requested = ["explore"]
stages_completed = ["explore"]
quality_standard = "single_strict"

[validity]
is_valid = false
acceptance_eligible = true
all_stages_completed = true

[stages.explore]
target_distance_m = 1500.0

[[stages.explore.segments]]
is_valid = true
index = 0
"@
    $r = Invoke-Runner @("-Stages", "explore", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $smuggledExploreSegToml }
    Assert-Case "rejects is_valid=true smuggled in [[stages.explore.segments]] when [validity] is false (exit 7)" ($r.ExitCode -eq 7 -and $r.StdErr -match "\[validity\]") "exit=$($r.ExitCode) err=$($r.StdErr)"

    # --- Group E: Outer wall-clock hang killer ---
    $r = Invoke-Runner @("-Suite", "render", "-TimeoutSecs", "1", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_MODE = "hang" }
    Assert-Case "kills hung child process at outer timeout (exit 124)" ($r.ExitCode -eq 124 -and $r.StdErr -match "hung past outer wall-clock timeout") "exit=$($r.ExitCode) err=$($r.StdErr)"

    # --- Group F: Default binary resolves to release/verdantor-bench.exe ---
    $emptyTarget = Join-Path $tempRoot "empty_target"
    New-Item -ItemType Directory -Path $emptyTarget -Force | Out-Null
    $r = Invoke-Runner @("-Suite", "render", "-OutDir", $outDir) @{ CARGO_TARGET_DIR = $emptyTarget }
    Assert-Case "default binary lookup targets release/verdantor-bench.exe" ($r.ExitCode -eq 2 -and $r.StdErr -match "verdantor-bench\.exe") "exit=$($r.ExitCode) err=$($r.StdErr)"

    Write-Host "Summary: $passed passed, $failed failed"
    if ($failed -gt 0) {
        exit 1
    }
    exit 0
} finally {
    if (Test-Path $tempRoot) {
        Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
