param(
    [string]$Scenario = 'nobel_eu_baseline',
    [string]$Loads = '100 150 200 250 300',
    [int]$NumSeeds = 32,
    [int]$NumSteps = 1000,
    [string]$Policy = 'first_fit',
    [string]$OutputJson = ''
)

$wslCmd = "XLA_PYTHON_CLIENT_PREALLPCATE=false PYTHONPATH=/mnt/c/Users/LLM/Documents/Simulador/OpticalNetworkingGymV2/src ~/jax_gpu_env/bin/python /mnt/c/Users/LLM/Documents/Simulador/OpticalNetworkingGymV2/simulation_scripts/run_jax_gpu_sweep.py --scenario " + $Scenario + " --loads " + $Loads + " --num-seeds " + $NumSeeds + " --num-steps " + $NumSteps + " --policy " + $Policy

if ($OutputJson -ne '') {
    $wslCmd += " --output-json " + $OutputJson
}

Write-Host "Iniciando simulacao na GPU NVIDIA RTX 5090 via WSL2..." -ForegroundColor Cyan
wsl -d Ubuntu bash -c $wslCmd
