# Train / resume the Phase3 task on Windows (PowerShell).
#
#   .\scripts\train_phase3.ps1                      # resume newest Phase3 checkpoint, stage 1, +400 iters
#   .\scripts\train_phase3.ps1 -Stage 2 -Iters 1500 -From runs\p3_s1d\model_4299.pt   # stairs stage, first launch
#   .\scripts\train_phase3.ps1 -Stage 3 -Iters 1500 -Envs 2048 -From <run>\model_5800.pt   # stair stepping
#   .\scripts\train_phase3.ps1 -Stage 4 -Iters 600 -Envs 2048 -From runs\p3_s3\model_7299.pt   # yaw robustness
#   .\scripts\train_phase3.ps1 -Stage 5 -Iters 1500 -Envs 2048 -From <s4m run>\model_7800.pt   # speed: cap 6 m/s, bound gait
#   .\scripts\train_phase3.ps1 -Stage 2 -Iters 800  # after a crash: continue from the newest checkpoint
#   Stage 5c (clock teacher -> distilled student) is a different task: see scripts/train_teacher.sh,
#   scripts/train_student.sh (cluster) or the smoke commands in CHANGES.md "Stage 5c".
#   .\scripts\train_phase3.ps1 -From runs\p2_run5\model_3500.pt   # start from a specific checkpoint
#   .\scripts\train_phase3.ps1 -Envs 2560           # fewer envs if the GPU/laptop struggles
#
# "Newest" = the highest-iteration model_*.pt in the most recently modified
# run under logs\him_rsl_rl\mjlab\highspeed\phase3. The resume is FULL
# (weights, optimizer, iteration, speed cap, terrain levels) via --resume_from.
# Keep -Envs the same across resumes or terrain levels restart.

param(
    [int]$Stage = 1,
    [int]$Iters = 400,
    [int]$Envs = 3072,
    [string]$From = "",
    [string]$RunName = ""
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

if (-not $From) {
    $root = Join-Path $repo "logs\him_rsl_rl\mjlab\highspeed\phase3"
    # model_<N>_jit.pt (TorchScript export for submission) is not a checkpoint.
    $run = Get-ChildItem $root -Directory -ErrorAction SilentlyContinue |
        Where-Object { Get-ChildItem $_.FullName -Filter "model_*.pt" | Where-Object { $_.BaseName -notmatch '_jit$' } } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $run) { throw "No Phase3 checkpoints found; pass -From <checkpoint.pt>." }
    $ckpt = Get-ChildItem $run.FullName -Filter "model_*.pt" |
        Where-Object { $_.BaseName -notmatch '_jit$' } |
        Sort-Object { [int]($_.BaseName -replace 'model_', '') } -Descending | Select-Object -First 1
    $From = $ckpt.FullName
}
if (-not (Test-Path $From)) { throw "Checkpoint not found: $From" }
if (-not $RunName) { $RunName = "p3_s$Stage" }

$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:PYTHONUTF8 = "1"
$env:XT_STAGE = "$Stage"

Write-Host "[phase3] stage $Stage | +$Iters iterations | $Envs envs | run $RunName"
Write-Host "[phase3] resuming from $From"

& .\.venv\Scripts\python.exe scripts\mjlab\train.py `
    --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3 `
    --num_envs $Envs --device cuda:0 --max_iterations $Iters `
    --experiment_name mjlab/dhav1w/highspeed --run_name $RunName `
    --logger tensorboard --headless --resume_from $From
