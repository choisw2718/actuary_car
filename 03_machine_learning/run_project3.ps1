param([switch]$Resume)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8 = "1"
    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python)) {
        throw "Create .venv and install requirements.txt in 03_machine_learning first."
    }
    function Invoke-ProjectThreeStep([string[]]$Arguments) {
        & $python -u @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Project 3 failed at $Arguments" }
    }
    Invoke-ProjectThreeStep -Arguments @("src/data3.py")
    foreach ($family in @("lgb","mlp")) {
        $trainArguments = @("src/train.py","--family",$family)
        if ($Resume) { $trainArguments += "--resume" }
        Invoke-ProjectThreeStep -Arguments $trainArguments
    }
    foreach ($step in @("freeze","compare","interpret","summarize","figures","verify")) {
        Invoke-ProjectThreeStep -Arguments @("src/$step.py")
    }
} finally {
    Pop-Location
}
