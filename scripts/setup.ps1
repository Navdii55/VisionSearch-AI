[CmdletBinding()]
param(
    [ValidateSet('Auto', 'Cuda', 'Cpu')]
    [string]$Device = 'Auto',
    [string]$PythonExecutable
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
$pythonCheck = 'import sys, sysconfig; sys.exit(sys.version_info[:2] != (3, 12) or sysconfig.get_platform() != ''win-amd64'')'

function Invoke-Python {
    & $python @args
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment command failed with exit code $LASTEXITCODE."
    }
}

if (!(Test-Path -LiteralPath $python)) {
    if (!$PythonExecutable) {
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($launcher) {
            $candidate = & $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $PythonExecutable = $candidate }
        }
        if (!$PythonExecutable) {
            $PythonExecutable = (Get-Command python.exe -ErrorAction Stop).Source
        }
    }
    & $PythonExecutable -c $pythonCheck
    if ($LASTEXITCODE -ne 0) {
        throw 'Pass the path to a 64-bit Windows Python 3.12 interpreter via -PythonExecutable.'
    }
    & $PythonExecutable -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv.' }
}

Invoke-Python -c $pythonCheck
Invoke-Python -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)'

if ($Device -eq 'Auto') {
    $Device = 'Cpu'
    $nvidia = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($nvidia) {
        $gpuInfo = & $nvidia.Source --query-gpu=driver_version,compute_cap --format=csv,noheader
        if ($LASTEXITCODE -eq 0) {
            foreach ($line in $gpuInfo) {
                if ($line -match '^([\d.]+),\s*([\d.]+)$' -and
                    [version]$Matches[1] -ge [version]'560.76' -and
                    [version]$Matches[2] -ge [version]'5.0') {
                    $Device = 'Cuda'
                    break
                }
            }
        }
    }
}

$variant = if ($Device -eq 'Cuda') { 'cu126' } else { 'cpu' }
$requirements = Join-Path $root 'requirements.txt'
$torchPins = Get-Content -LiteralPath $requirements | Where-Object { $_ -match '^(torch|torchvision)==' }
$torchWheels = $torchPins | ForEach-Object { "$_+$variant" }
$pip = @('-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-cache-dir')
$pypi = @('--index-url', 'https://pypi.org/simple')

Write-Host "Installing the $variant build into $venv"
Invoke-Python @pip install @pypi --only-binary=:all: pip==25.3 setuptools==80.9.0 wheel==0.45.1
Invoke-Python @pip install --index-url "https://download.pytorch.org/whl/$variant" --only-binary=:all: -c $requirements @torchWheels
Invoke-Python @pip install @pypi --only-binary=:all: -r $requirements
Invoke-Python @pip check

Push-Location -LiteralPath $root
try {
    if ($Device -eq 'Cuda') {
        Invoke-Python -m scripts.check_environment --require-cuda
    } else {
        Invoke-Python -m scripts.check_environment
    }
} finally {
    Pop-Location
}
