<#
.SYNOPSIS
    One-command post-Colab helper: verify/import a downloaded Colab run and evaluate on VAL ONLY.

.DESCRIPTION
    1. Runs scripts/import_colab_run.py to verify SHA-256 hashes (preprocess.yaml, splits.json,
       pack_manifest.json) and copy the run into experiments/phase4_unet/<run_id>.
    2. Runs scripts/eval_unet.py on the VAL split ONLY (Scene 108).
    3. Prints exact paths to the saved results CSVs and visual comparison PNGs.

    SAFETY GUARD: This script NEVER passes --final-test and explicitly REFUSES to run if
    --final-test / -FinalTest / test-split flags are supplied. Final test evaluation on
    Scene 112 must be run manually once at the end.

.EXAMPLE
    .\scripts\after_colab.ps1 -RunDir "A:\CTHRU\scratch\colab_downloads\unet_sar_opt_mask_seed42"
#>

param(
    [Parameter(Position = 0)]
    [string]$RunDir = "",

    [string]$PackDir = "data/processed/colab_pack",

    [string]$DestRoot = "experiments/phase4_unet",

    [string]$OutDir = "results",

    [switch]$Overwrite,

    [switch]$FinalTest,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs = @()
)

$ErrorActionPreference = "Stop"

# --- STRICT GUARD: Refuse any attempt to run final held-out test via this helper ---
$forbiddenTokens = @("--final-test", "-final-test", "-finaltest", "--finaltest", "--split", "-split")
if ($FinalTest.IsPresent) {
    Write-Error "REFUSED: after_colab.ps1 evaluates on VAL ONLY and NEVER runs --final-test. Run final test manually once at the end with: python scripts/eval_unet.py --run-dir experiments/phase4_unet/<run_id> --split test --final-test --pack-dir data/processed/colab_pack"
    exit 2
}

foreach ($tok in $RemainingArgs) {
    if ($null -eq $tok) { continue }
    $low = $tok.Trim().ToLowerInvariant()
    if ($forbiddenTokens -contains $low -or $low -like "*final-test*" -or $low -like "*finaltest*") {
        Write-Error "REFUSED: after_colab.ps1 evaluates on VAL ONLY and NEVER accepts '$tok' (--final-test / test split). Final test must be run manually once at the end."
        exit 2
    }
}

if ($RemainingArgs.Count -gt 0) {
    Write-Error ("Unrecognized argument(s): " + ($RemainingArgs -join " ") + ". Usage: .\scripts\after_colab.ps1 -RunDir <downloaded_run_folder>")
    exit 2
}

if ([string]::IsNullOrWhiteSpace($RunDir)) {
    Write-Error "Missing required -RunDir argument. Example: .\scripts\after_colab.ps1 -RunDir `"A:\CTHRU\scratch\colab_downloads\<run_id>`""
    exit 2
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ResolvedRunDir = if (Test-Path $RunDir) { (Resolve-Path $RunDir).Path } else { $RunDir }

if (-not (Test-Path -Path $ResolvedRunDir -PathType Container)) {
    Write-Error "Downloaded run folder not found: $ResolvedRunDir"
    exit 1
}

$MetaFile = Join-Path $ResolvedRunDir "run_meta.json"
if (-not (Test-Path -Path $MetaFile -PathType Leaf)) {
    Write-Error "Missing run_meta.json inside '$ResolvedRunDir'. Make sure you passed the run folder itself (not a parent folder)."
    exit 1
}

$MetaObj = Get-Content -Path $MetaFile -Raw -Encoding UTF8 | ConvertFrom-Json
$RunId = [string]$MetaObj.run_id
if ([string]::IsNullOrWhiteSpace($RunId)) {
    Write-Error "run_meta.json does not contain a valid 'run_id'."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "===================================================================================="
    Write-Host "C-THRU AFTER-COLAB HELPER (VAL SPLIT ONLY — NEVER TOUCHES TEST SPLIT)"
    Write-Host "  Source run folder : $ResolvedRunDir"
    Write-Host "  Run ID            : $RunId"
    Write-Host "  Pack directory    : $PackDir"
    Write-Host "===================================================================================="

    # Step 1: Verify hashes and import run
    Write-Host "`n[1/2] Verifying hashes and importing Colab run..."
    $importArgs = @(
        "scripts/import_colab_run.py",
        "--src", $ResolvedRunDir,
        "--dest-root", $DestRoot
    )
    if ($Overwrite.IsPresent) {
        $importArgs += "--overwrite"
    }
    & python @importArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Import failed with exit code $LASTEXITCODE. Stopping before evaluation."
        exit $LASTEXITCODE
    }

    # Step 2: Evaluate on VAL split ONLY (never passes --final-test)
    $ImportedRunDir = Join-Path $DestRoot $RunId
    Write-Host "`n[2/2] Evaluating imported checkpoint on VAL split (Scene 108) only..."
    $evalArgs = @(
        "scripts/eval_unet.py",
        "--run-dir", $ImportedRunDir,
        "--split", "val",
        "--pack-dir", $PackDir,
        "--out-dir", $OutDir
    )
    & python @evalArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Validation evaluation failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }

    # Resolve saved output paths for clear summary
    $OutDirFull = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }
    $FilePrefix = if ($RunId.ToLowerInvariant().StartsWith("cgan")) { "cgan" } else { "unet" }
    $SummaryCsv = Join-Path $OutDirFull "${FilePrefix}_${RunId}.csv"
    $PerTileCsv = Join-Path $OutDirFull "${FilePrefix}_${RunId}_per_tile.csv"
    $PairedCsv  = Join-Path $OutDirFull "${FilePrefix}_${RunId}_paired_vs_baselines.csv"
    $MetaOut    = Join-Path $OutDirFull "${FilePrefix}_${RunId}_run_meta.json"
    $VisualsDir = Join-Path $OutDirFull (Join-Path "visuals" "${FilePrefix}_${RunId}")
    $BestPng    = Join-Path $VisualsDir "best_6_cloud_err.png"
    $WorstPng   = Join-Path $VisualsDir "worst_6_cloud_err.png"

    Write-Host "`n===================================================================================="
    Write-Host "AFTER-COLAB VAL EVALUATION COMPLETE"
    Write-Host "  Imported run folder  : $(Join-Path $RepoRoot $ImportedRunDir)"
    Write-Host "  Summary CSV          : $SummaryCsv"
    Write-Host "  Per-tile CSV         : $PerTileCsv"
    Write-Host "  Paired vs Baselines  : $PairedCsv"
    Write-Host "  Eval Metadata JSON   : $MetaOut"
    Write-Host "  Visuals (6 best PNG) : $BestPng"
    Write-Host "  Visuals (6 worst PNG): $WorstPng"
    Write-Host "------------------------------------------------------------------------------------"
    Write-Host "Reminder: Test split (Scene 112) was NOT evaluated."
    Write-Host "When ALL training & model selection is finished, run final test ONCE manually:"
    Write-Host "  python scripts/eval_unet.py --run-dir $ImportedRunDir --split test --final-test --pack-dir $PackDir"
    Write-Host "===================================================================================="
}
finally {
    Pop-Location
}
