param(
    [string]$RequirementsFile = "requirements.txt",
    [string]$PythonDir = "python",
    [string]$OutputZip = "layer.zip"
)

$ErrorActionPreference = "Stop"

Write-Host "Preparing FC layer build..."
if (Test-Path $PythonDir) {
    Remove-Item -Recurse -Force $PythonDir
}

python -m pip install --upgrade pip
pip install -r $RequirementsFile -t $PythonDir

if (Test-Path $OutputZip) {
    Remove-Item -Force $OutputZip
}

Compress-Archive -Path $PythonDir -DestinationPath $OutputZip -Force
Write-Host "Layer package created:" $OutputZip
