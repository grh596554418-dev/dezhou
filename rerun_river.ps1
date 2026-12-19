$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$lib=Join-Path $env:TEMP poker_solver_v2
if (!(Test-Path "$lib/scipy-1.15.3.dist-info")) {
 python -m pip install --target $lib scipy==1.15.3 numpy==2.2.6 --only-binary=:all: --index-url https://pypi.org/simple
 if ($LASTEXITCODE) {throw 'Dependency installation failed'}
}
$previous=$env:PYTHONPATH
try {
 $env:PYTHONPATH=$lib
 python solve_restricted_river.py
 if ($LASTEXITCODE) {throw 'Solve failed'}
} finally {$env:PYTHONPATH=$previous}
