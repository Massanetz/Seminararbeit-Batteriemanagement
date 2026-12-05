<#
Task runner. Usage: .\tasks.ps1 <task>
  setup      create .venv and install pinned dependencies
  format     format the code
  lint       ruff lint and format check
  typecheck  mypy (strict)
  test       unit and integration tests
  test-e2e   end-to-end tests of the command line
  audit      scan dependencies for known vulnerabilities
  check      everything CI would run: lint, typecheck, test, test-e2e, audit
  analyze    run the evaluation on the course data: separation, example session, comparison
  report     build report/main.pdf
#>
param([Parameter(Mandatory = $true)][string]$Task)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$ExampleSession = '011'

function Invoke-Step([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

Push-Location $Root
try {
    switch ($Task) {
        'setup' {
            Invoke-Step 'python' @('-m', 'venv', '.venv')
            Invoke-Step $Python @('-m', 'pip', 'install', '-r', 'requirements.lock')
            Invoke-Step $Python @('-m', 'pip', 'install', '--no-deps', '-e', '.')
        }
        'format' { Invoke-Step $Python @('-m', 'ruff', 'format', 'src', 'tests') }
        'lint' {
            Invoke-Step $Python @('-m', 'ruff', 'check', 'src', 'tests')
            Invoke-Step $Python @('-m', 'ruff', 'format', '--check', 'src', 'tests')
        }
        'typecheck' { Invoke-Step $Python @('-m', 'mypy', 'src', 'tests') }
        'test' { Invoke-Step $Python @('-m', 'pytest', '-q', '-m', 'not end_to_end') }
        'test-e2e' { Invoke-Step $Python @('-m', 'pytest', '-q', '-m', 'end_to_end') }
        'audit' {
            $Ignored = Get-Content (Join-Path $Root 'audit-ignore.txt') | Where-Object { $_ -and -not $_.StartsWith('#') } |
                ForEach-Object { @('--ignore-vuln', ($_ -split ' ')[1]) }
            Invoke-Step $Python (@('-m', 'pip_audit', '-r', 'requirements.lock') + $Ignored)
        }
        'check' {
            foreach ($Step in @('lint', 'typecheck', 'test', 'test-e2e', 'audit')) { & $PSCommandPath $Step }
        }
        'analyze' {
            Invoke-Step $Python @('-m', 'charging_analysis', 'separation')
            Invoke-Step $Python @('-m', 'charging_analysis', 'session', $ExampleSession)
            Invoke-Step $Python @('-m', 'charging_analysis', 'comparison', '--reference-session', $ExampleSession)
        }
        'report' {
            Push-Location (Join-Path $Root 'report')
            try { Invoke-Step 'latexmk' @('-pdf', '-interaction=nonstopmode', '-outdir=build', 'main.tex') }
            finally { Pop-Location }
            Copy-Item (Join-Path $Root 'report\build\main.pdf') (Join-Path $Root 'report\main.pdf') -Force
        }
        default { throw "unknown task '$Task'" }
    }
}
finally { Pop-Location }
