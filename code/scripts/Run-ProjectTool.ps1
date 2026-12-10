param(
    [ValidateSet('quality', 'demo', 'test', 'check-data', 'check-package', 'list')]
    [string]$Tool = 'quality',
    [ValidateNotNullOrEmpty()][string]$PythonPath = 'python',
    [string]$OutputRoot = '',
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($PythonPath)) { throw 'PythonPath must name an interpreter.' }
$repositoryRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($Tool -eq 'quality') {
    $taskArguments = @('-B', (Join-Path $PSScriptRoot 'check_project.py'))
    if ($SkipTests) { $taskArguments += '--skip-tests' }
    if (-not [string]::IsNullOrWhiteSpace($OutputRoot)) {
        $taskArguments += @('--output-root', $OutputRoot)
    }
    & $PythonPath @taskArguments
} else {
    if (-not [string]::IsNullOrWhiteSpace($OutputRoot)) {
        throw 'OutputRoot is supported only for the quality tool.'
    }
    & $PythonPath -B (Join-Path $repositoryRoot 'reproduce.py') $Tool
}
exit $LASTEXITCODE
