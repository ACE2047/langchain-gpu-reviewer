# PowerShell mirror of Makefile. Usage: ./make.ps1 <target>
param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "test", "lint", "format", "run", "clean")]
    [string]$Target = "test"
)

$ErrorActionPreference = "Stop"
$Venv = ".venv"
$Bin = Join-Path $Venv "Scripts"
$Python = "python"

function Setup {
    & $Python -m venv $Venv
    & "$Bin\pip" install --upgrade pip
    & "$Bin\pip" install -r requirements.txt
}

function Test  { & "$Bin\pytest" -q }
function Lint  { & "$Bin\ruff" check .; & "$Bin\ruff" format --check . }
function Format { & "$Bin\ruff" format .; & "$Bin\ruff" check --fix . }
function Run   { & "$Bin\streamlit" run app.py }
function Clean {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .pytest_cache, .ruff_cache
}

switch ($Target) {
    "setup"  { Setup }
    "test"   { Test }
    "lint"   { Lint }
    "format" { Format }
    "run"    { Run }
    "clean"  { Clean }
}
