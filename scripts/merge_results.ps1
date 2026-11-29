# merge_results.ps1 - copy machine B's results back into machine A, tagging rows.
# Usage:  .\scripts\merge_results.ps1 -Source "E:\usb\gujarati-24gb"
param(
    [Parameter(Mandatory=$true)][string]$Source,
    [string]$Dest = "$PSScriptRoot\..\results\raw",
    [string]$IncomingDir = "$PSScriptRoot\..\results\raw\incoming_B"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Source)) { throw "Source not found: $Source" }
$srcRaw = Join-Path $Source "results\raw"
if (-not (Test-Path $srcRaw)) { throw "No results\raw in source: $srcRaw" }

New-Item -ItemType Directory -Force -Path $IncomingDir | Out-Null
Write-Host "Copying machine B raw results -> $IncomingDir"
Copy-Item -Path (Join-Path $srcRaw "*") -Destination $IncomingDir -Recurse -Force

$files = Get-ChildItem -Path $IncomingDir -File
Write-Host "Copied $($files.Count) files."
Write-Host "NOTE: rows carry a 'machine' column; the decision table keeps A and B separate."
Write-Host "Next: python src/decision_table.py  (joins raw/ and raw/incoming_B/)"
