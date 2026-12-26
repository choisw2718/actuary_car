# Rebuild Project 2 locally with the existing environment and the frozen Project 1 files.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$inputs = @(
    '.venv/Scripts/python.exe',
    '../01_data_analysis/data/raw/freMTPL2freq.rda',
    '../01_data_analysis/data/raw/freMTPL2sev.rda',
    '../01_data_analysis/data/processed/policies.parquet',
    '../01_data_analysis/data/processed/claims.parquet',
    '../01_data_analysis/data/processed/policy_split.parquet',
    '../01_data_analysis/outputs/tables/data_audit.json',
    '../01_data_analysis/outputs/tables/eda_sample.json'
)
foreach ($path in $inputs) {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot $path) -PathType Leaf)) {
        throw "Missing local input. See Project 2 README for setup. $path"
    }
}
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Project 2 dependency check failed.' }
foreach ($step in 'fit_baseline.py', 'run_credibility.py', 'plot_holdout.py', 'plot_credibility.py', 'review_credibility.py') {
    & $python -u (Join-Path $PSScriptRoot "src/$step")
    if ($LASTEXITCODE -ne 0) { throw "Project 2 failed at $step" }
}
& $python -m unittest discover -s (Join-Path $PSScriptRoot 'tests') -v
if ($LASTEXITCODE -ne 0) { throw 'Project 2 scoring or regression tests failed.' }
