param(
    [ValidateNotNullOrEmpty()][string]$PythonPath = 'python',
    [string]$OutputRoot = '',
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
$toolArguments = @{
    Tool = 'quality'
    PythonPath = $PythonPath
    SkipTests = $SkipTests
}
if (-not [string]::IsNullOrWhiteSpace($OutputRoot)) { $toolArguments.OutputRoot = $OutputRoot }
& (Join-Path $PSScriptRoot 'Run-ProjectTool.ps1') @toolArguments
exit $LASTEXITCODE
