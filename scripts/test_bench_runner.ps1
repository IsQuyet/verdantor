<#
.SYNOPSIS
    PowerShell 5.1 regression tests for scripts/bench_runner.ps1:
    verifies CLI conflict rejection, case-sensitive stage/suite parsing, duration/timeout scaling,
    acceptance_eligible fail-closed vs -AllowNonAcceptance, and TOML v3 readout validation.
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
        string outPath = null;
        for (int i = 0; i < args.Length; i++) {
            if (args[i] == "--bench-out" && i + 1 < args.Length) {
                outPath = args[i + 1];
            }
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

$stubExe = Join-Path $tempRoot "stub_verdantor.exe"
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
    [bool]$AcceptanceEligible = $true,
    [string[]]$BuildFeatures = @()
) {
    $reqFmt = ($Requested | ForEach-Object { '"' + $_ + '"' }) -join ", "
    $compFmt = ($Completed | ForEach-Object { '"' + $_ + '"' }) -join ", "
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
    $lines.Add("acceptance_eligible = $($AcceptanceEligible.ToString().ToLowerInvariant())")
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

    # --- Group B: Duration & timeout budget scaling ---
    $steadyToml = New-StubToml -Suite "custom" -Requested @("steady") -Completed @("steady") -StageTables @("steady")
    $r = Invoke-Runner @("-Stages", "steady", "-SteadySecs", "60", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $steadyToml }
    Assert-Case "scales outer timeout for extended -SteadySecs=60 (125s)" ($r.ExitCode -eq 0 -and $r.StdOut -match "timeout_s=125\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Stages", "steady", "-ExtraArgs", "--bench-timeout-secs=200", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $steadyToml }
    Assert-Case "scales outer timeout for --bench-timeout-secs=200 in -ExtraArgs (230s)" ($r.ExitCode -eq 0 -and $r.StdOut -match "timeout_s=230\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $renderToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady")
    $r = Invoke-Runner @("-Suite", "render", "-WarmupSecs", "20", "-SteadySecs", "30", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $renderToml }
    Assert-Case "scales outer timeout for combined -WarmupSecs=20 -SteadySecs=30 (157s)" ($r.ExitCode -eq 0 -and $r.StdOut -match "timeout_s=157\b") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    # --- Group C: acceptance_eligible fail-closed vs -AllowNonAcceptance ---
    $nonAcceptToml = New-StubToml -Suite "render" -Requested @("warmup", "steady") -Completed @("warmup", "steady") -StageTables @("warmup", "steady") -AcceptanceEligible $false
    $r = Invoke-Runner @("-Suite", "render", "-ExtraArgs", "--bench-max-throughput", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $nonAcceptToml }
    Assert-Case "fails closed (exit 9) when acceptance_eligible=false without -AllowNonAcceptance" ($r.ExitCode -eq 9 -and $r.StdErr -match "acceptance_eligible=false") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    $r = Invoke-Runner @("-Suite", "render", "-AllowNonAcceptance", "-ExtraArgs", "--bench-max-throughput", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $nonAcceptToml }
    Assert-Case "allows diagnostic exit 0 when -AllowNonAcceptance is explicitly passed" ($r.ExitCode -eq 0 -and $r.StdOut -match "acceptance=false\(diagnostic-allowed\)") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

    # --- Group D: TOML v3 readout integrity ---
    $aliasToml = New-StubToml -Suite "custom" -Requested @("turnaround", "root_jitter") -Completed @("turnaround", "root_jitter") -StageTables @("turnaround", "root_jitter")
    $r = Invoke-Runner @("-Stages", "turnaround_384m,root-jitter", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_TOML = $aliasToml }
    Assert-Case "accepts canonicalized custom stage aliases and verifies [stages.*]" ($r.ExitCode -eq 0 -and $r.StdOut -match "stages=turnaround,root_jitter" -and $r.StdOut -match "acceptance=true") "exit=$($r.ExitCode) out=$($r.StdOut) err=$($r.StdErr)"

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

    # --- Group E: Outer wall-clock hang killer ---
    $r = Invoke-Runner @("-Suite", "render", "-TimeoutSecs", "1", "-Binary", $stubExe, "-OutDir", $outDir) @{ STUB_MODE = "hang" }
    Assert-Case "kills hung child process at outer timeout (exit 124)" ($r.ExitCode -eq 124 -and $r.StdErr -match "hung past outer wall-clock timeout") "exit=$($r.ExitCode) err=$($r.StdErr)"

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
