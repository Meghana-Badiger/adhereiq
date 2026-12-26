# generate_synthea.ps1
# Generates the AdhereIQ synthetic dataset with Synthea + the custom GLP-1 module.
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\generate_synthea.ps1                 # full CSV run
#   powershell -ExecutionPolicy Bypass -File scripts\generate_synthea.ps1 -Fhir -Population 300   # small FHIR run

param(
    [int]$Population = 2500,                         # number of diabetic patients to keep
    [int]$Seed = 42,                                 # fixed seed = same patients every run (reproducible)
    [string]$OutDir = "D:/dev/data/synthea_full/",   # output folder, outside the repo
    [switch]$Fhir,                                   # if set: export FHIR JSON instead of CSV
    [string]$Java = "D:\dev\tools\jdk-17.0.21.1+2\bin\java.exe",       # Java 17 (portable)
    [string]$Jar  = "D:\dev\tools\synthea\synthea-with-dependencies.jar" # Synthea program
)

# Path to our custom modules folder, built from this script's own location
$Modules = (Resolve-Path (Join-Path $PSScriptRoot "..\synthea\modules")).Path -replace '\\', '/'

# Arguments passed to Synthea
$SyntheaArgs = @(
    "-p", $Population,                     # population size
    "-s", $Seed,                           # random seed
    "-a", "45-75",                         # ages 45-75 (typical type 2 diabetes age range)
    "-k", "keep_diabetes.json",            # keep only patients with diabetes (built into Synthea)
    "-d", $Modules,                        # load our custom GLP-1 module
    "--exporter.baseDirectory", $OutDir    # where output files go
)

if ($Fhir) {
    # FHIR run: JSON bundles only, no CSV
    $SyntheaArgs += @("--exporter.fhir.export", "true", "--exporter.csv.export", "false")
} else {
    # CSV run: only the 5 files the pipeline needs (skips large claims files)
    $SyntheaArgs += @(
        "--exporter.fhir.export", "false",
        "--exporter.csv.export", "true",
        "--exporter.csv.included_files", "patients.csv,encounters.csv,conditions.csv,medications.csv,observations.csv"
    )
}

Write-Host "Running Synthea: population=$Population seed=$Seed fhir=$Fhir out=$OutDir"
& $Java -jar $Jar @SyntheaArgs    # @SyntheaArgs passes each array item as a separate argument