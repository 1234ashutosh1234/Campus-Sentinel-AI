$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$SourceScripts = Join-Path $PSScriptRoot 'scripts'
$DestinationScripts = Join-Path $ProjectRoot 'scripts'
$SourceYaml = Join-Path $PSScriptRoot 'datasets\person_eval\person_eval.yaml.example'
$DestinationDataset = Join-Path $ProjectRoot 'datasets\person_eval'
$DestinationYaml = Join-Path $DestinationDataset 'person_eval.yaml.example'

$SourceDashboard = Join-Path $PSScriptRoot 'dashboard\campus_sentinel_person_dashboard.py'
$DestinationDashboardDir = Join-Path $ProjectRoot 'dashboard'
$DestinationDashboard = Join-Path $DestinationDashboardDir 'campus_sentinel_person_dashboard.py'
New-Item -ItemType Directory -Force $DestinationDashboardDir | Out-Null
if (Test-Path -LiteralPath $DestinationDashboard) {
    $Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    Copy-Item -LiteralPath $DestinationDashboard -Destination "$DestinationDashboard.bak_$Stamp" -Force
    Write-Host 'Backed up existing campus_sentinel_person_dashboard.py'
}
Copy-Item -LiteralPath $SourceDashboard -Destination $DestinationDashboard -Force
Write-Host 'Installed dashboard with benchmark comparison table'

New-Item -ItemType Directory -Force $DestinationScripts | Out-Null
New-Item -ItemType Directory -Force $DestinationDataset | Out-Null

foreach ($File in Get-ChildItem -LiteralPath $SourceScripts -File -Filter '*.py') {
    $Destination = Join-Path $DestinationScripts $File.Name
    if (Test-Path -LiteralPath $Destination) {
        $Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        Copy-Item -LiteralPath $Destination -Destination "$Destination.bak_$Stamp" -Force
        Write-Host "Backed up existing $($File.Name)"
    }
    Copy-Item -LiteralPath $File.FullName -Destination $Destination -Force
    Write-Host "Installed $($File.Name)"
}

if (-not (Test-Path -LiteralPath $DestinationYaml)) {
    Copy-Item -LiteralPath $SourceYaml -Destination $DestinationYaml
    Write-Host 'Installed person_eval.yaml.example'
} else {
    Write-Host 'Existing person_eval.yaml.example preserved'
}

$ReadmeSource = Join-Path $PSScriptRoot 'README.md'
$ReadmeDestination = Join-Path $ProjectRoot 'docs\PERSON_DETECTION_ACCURACY_KIT.md'
New-Item -ItemType Directory -Force (Split-Path -Parent $ReadmeDestination) | Out-Null
Copy-Item -LiteralPath $ReadmeSource -Destination $ReadmeDestination -Force
Write-Host "`nKit installed into: $ProjectRoot"
Write-Host 'Existing script backups, if any, have .bak_YYYYMMDD_HHMMSS suffixes.'
