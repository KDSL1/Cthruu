<#
.SYNOPSIS
    Batch post-cloud helper: verify/import ALL downloaded cloud runs, evaluate on VAL ONLY,
    and rebuild VAL report tables.

.DESCRIPTION
    1. Scans -RunsDir for completed run folders containing run_meta.json, train_log.csv,
       and checkpoints/best.pth (skips _cloud_logs and *_quicktest by default).
    2. For each run folder:
         a. Runs scripts/import_colab_run.py to verify SHA-256 hashes (preprocess.yaml,
            splits.json, pack_manifest.json) and copy into experiments/phase4_unet/<run_id>.
         b. Runs scripts/eval_unet.py on the VAL split ONLY (Scene 108).
    3. Rebuilds VAL report tables via scripts/make_report_tables.py --split val.

    SAFETY GUARD: This script NEVER passes --final-test and explicitly REFUSES to run if
    --final-test / -FinalTest / test-split flags are supplied. Final held-out evaluation on
    Scene 112 must be run manually once after all model selection is locked.

.EXAMPLE
    .\scripts\after_cloud.ps1 -RunsDir "A:\CTHRU\scratch\cloud_downloads\runs"
#>

param(
    [Parameter(Position = 0)]
    [string]$RunsDir = "",

    [string]$PackDir = "data/processed/colab_pack",

    [string]$DestRoot = "experiments/phase4_unet",

    [string]$OutDir = "results",

    [switch]$Overwrite,

    [switch]$IncludeQuickTest,

    [switch]$SkipTables,

    [switch]$FinalTest,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs = @()
)

$ErrorActionPreference = "Stop"

# --- STRICT GUARD: Refuse any attempt to run final held-out test via this helper ---
$forbiddenTokens = @("--final-test", "-final-test", "-finaltest", "--finaltest", "--split", "-split")
if ($FinalTest.IsPresent) {
    Write-Error "REFUSED: after_cloud.ps1 evaluates on VAL ONLY and NEVER runs --final-test. Run final test manually once at the end with: python scripts/eval_unet.py --run-dir experiments/phase4_unet/<run_id> --split test --final-test --pack-dir data/processed/colab_pack"
    exit 2
}

foreach ($tok in $RemainingArgs) {
    if ($null -eq $tok) { continue }
    $low = $tok.Trim().ToLowerInvariant()
    if ($forbiddenTokens -contains $low -or $low -like "*final-test*" -or $low -like "*finaltest*") {
        Write-Error "REFUSED: after_cloud.ps1 evaluates on VAL ONLY and NEVER accepts '$tok' (--final-test / test split). Final test must be run manually once at the end."
        exit 2
    }
}

if ($RemainingArgs.Count -gt 0) {
    Write-Error ("Unrecognized argument(s): " + ($RemainingArgs -join " ") + ". Usage: .\scripts\after_cloud.ps1 -RunsDir <downloaded_runs_folder>")
    exit 2
}

if ([string]::IsNullOrWhiteSpace($RunsDir)) {
    Write-Error "Missing required -RunsDir argument. Example: .\scripts\after_cloud.ps1 -RunsDir `"A:\CTHRU\scratch\cloud_downloads\runs`""
    exit 2
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ResolvedRunsDir = if (Test-Path $RunsDir) { (Resolve-Path $RunsDir).Path } else { $RunsDir }

if (-not (Test-Path -Path $ResolvedRunsDir -PathType Container)) {
    Write-Error "Downloaded cloud runs directory not found: $ResolvedRunsDir"
    exit 1
}

# Discover candidate run directories
$CandidateDirs = Get-ChildItem -Path $ResolvedRunsDir -Directory | Sort-Object Name
$ValidRunDirs = @()
foreach ($d in $CandidateDirs) {
    if ($d.Name.StartsWith("_")) { continue }
    if ((-not $IncludeQuickTest.IsPresent) -and ($d.Name.ToLowerInvariant().Contains("quicktest"))) {
        Write-Host "Skipping quicktest folder (pass -IncludeQuickTest to include): $($d.Name)"
        continue
    }
    $metaF = Join-Path $d.FullName "run_meta.json"
    $logF  = Join-Path $d.FullName "train_log.csv"
    $bestF = Join-Path (Join-Path $d.FullName "checkpoints") "best.pth"
    if ((Test-Path -Path $metaF -PathType Leaf) -and (Test-Path -Path $logF -PathType Leaf) -and (Test-Path -Path $bestF -PathType Leaf)) {
        $ValidRunDirs += $d
    } else {
        Write-Host "Skipping incomplete folder (missing run_meta.json / train_log.csv / checkpoints/best.pth): $($d.Name)"
    }
}

if ($ValidRunDirs.Count -eq 0) {
    Write-Error "No valid completed run folders found inside '$ResolvedRunsDir'."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "===================================================================================="
    Write-Host "C-THRU AFTER-CLOUD BATCH HELPER (VAL SPLIT ONLY — NEVER TOUCHES TEST SPLIT)"
    Write-Host "  Runs directory : $ResolvedRunsDir"
    Write-Host "  Runs detected  : $($ValidRunDirs.Count)"
    Write-Host "  Pack directory : $PackDir"
    Write-Host "===================================================================================="

    $ImportedIds = @()
    $idx = 0
    foreach ($runFolder in $ValidRunDirs) {
        $idx++
        $metaObj = Get-Content -Path (Join-Path $runFolder.FullName "run_meta.json") -Raw -Encoding UTF8 | ConvertFrom-Json
        $runId = [string]$metaObj.run_id
        if ([string]::IsNullOrWhiteSpace($runId)) {
            Write-Error "run_meta.json in '$($runFolder.FullName)' does not contain a valid 'run_id'."
            exit 1
        }

        Write-Host "`n[$idx/$($ValidRunDirs.Count)] Importing & verifying hashes for $runId..."
        $importArgs = @(
            "scripts/import_colab_run.py",
            "--src", $runFolder.FullName,
            "--dest-root", $DestRoot
        )
        if ($Overwrite.IsPresent) {
            $importArgs += "--overwrite"
        }
        & python @importArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Import failed for $runId with exit code $LASTEXITCODE. Stopping."
            exit $LASTEXITCODE
        }

        $importedRunDir = Join-Path $DestRoot $runId
        Write-Host "[$idx/$($ValidRunDirs.Count)] Evaluating $runId on VAL split (Scene 108) only..."
        $evalArgs = @(
            "scripts/eval_unet.py",
            "--run-dir", $importedRunDir,
            "--split", "val",
            "--pack-dir", $PackDir,
            "--out-dir", $OutDir
        )
        & python @evalArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Error "VAL evaluation failed for $runId with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }

        $ImportedIds += $runId
    }

    if (-not $SkipTables.IsPresent) {
        Write-Host "`nRebuilding VAL report tables (strict file-only aggregation)..."
        & python "scripts/make_report_tables.py" "--split" "val"
        if ($LASTEXITCODE -ne 0) {
            Write-Error "make_report_tables.py --split val failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
    }

    Write-Host "`n===================================================================================="
    Write-Host "AFTER-CLOUD BATCH VAL EVALUATION COMPLETE ($($ImportedIds.Count) run(s))"
    foreach ($rid in $ImportedIds) {
        Write-Host "  [OK] $rid"
    }
    Write-Host "------------------------------------------------------------------------------------"
    Write-Host "Reminder: Test split (Scene 112) was NOT evaluated."
    Write-Host "After selecting the winning model strictly on VAL SSIM & SAM, run final test ONCE:"
    Write-Host "  python scripts/eval_unet.py --run-dir experiments/phase4_unet/<winning_run_id> --split test --final-test --pack-dir $PackDir"
    Write-Host "===================================================================================="
}
finally {
    Pop-Location
}
