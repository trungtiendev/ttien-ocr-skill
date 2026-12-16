$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Installer = Join-Path $Root "install.py"

$pyCmd = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
    $pyCmd = @("python")
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pyCmd = @("py", "-3")
} else {
    throw "Python >= 3.10 is required. Please install Python or uv first."
}

if ($pyCmd.Length -eq 2) {
    & $pyCmd[0] $pyCmd[1] $Installer @args
} else {
    & $pyCmd[0] $Installer @args
}
exit $LASTEXITCODE
