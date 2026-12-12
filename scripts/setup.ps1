param(
    [ValidateSet('cpu', 'cuda')][string]$Runtime = 'cpu',
    [switch]$DependenciesOnly
)

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
$setupLock = $null
try {
    New-Item -ItemType Directory -Force -Path 'runtime' | Out-Null
    try {
        $setupLock = [System.IO.File]::Open((Join-Path (Get-Location).Path 'runtime/setup.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [System.IO.IOException] {
        throw 'Cannot lock setup. Close any other Fortuna setup running in this checkout and try again.'
    }

    $python = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        $pathPython = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($pathPython) {
            & $pathPython.Source -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'
            if ($LASTEXITCODE -ne 0) { $pathPython = $null }
        }
        if ($pathPython) {
            & $pathPython.Source -m venv .venv
        } elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
            & py.exe -3.12 -m venv .venv
        } else {
            throw 'Install Python 3.12 x64, then reopen PowerShell.'
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Check that Python 3.12 x64 is installed.' }
    }

    & $python -m pip install -r api/requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }

    & npm.cmd --prefix frontend ci
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }

    if (-not $DependenciesOnly) {
        & $python scripts/setup_local_assets.py --runtime $Runtime
        if ($LASTEXITCODE -ne 0) { throw 'Local asset setup failed. Run npm run setup again to resume model downloads.' }
    }

    Write-Host 'Setup complete. Launch Fortuna with npm run desktop:dev.'
} finally {
    if ($null -ne $setupLock) { $setupLock.Dispose() }
    Pop-Location
}
