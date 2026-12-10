param(
    [string]$PythonPath = 'python',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ResearchArguments
)
$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& $PythonPath -B (Join-Path $repositoryRoot 'reproduce.py') @ResearchArguments
exit $LASTEXITCODE
