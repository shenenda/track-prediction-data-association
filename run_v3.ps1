$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONNOUSERSITE = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PATH = "D:\Anaconda\envs\sleep33;D:\Anaconda\envs\sleep33\Library\mingw-w64\bin;D:\Anaconda\envs\sleep33\Library\usr\bin;D:\Anaconda\envs\sleep33\Library\bin;D:\Anaconda\envs\sleep33\Scripts;" + $env:PATH
$PY = "D:\Anaconda\envs\sleep33\python.exe"

Write-Output "=== 1) GPU 端到端可微递推训练 (8k trajectories, d=128, 22 epochs) ==="
& $PY -W ignore train.py --ntr 8000 --nva 1500 --nte 2000 --epochs 22 --bs 500 --out_sub rec_e2e

Write-Output "=== 2) 开环 (2000条) + 多目标 JPDA 闭环完整评估 (50 MC) ==="
& $PY -W ignore evaluate.py --model_dir rec_e2e --tag rec_e2e --mc 50

Write-Output "=== 3) 绘图与制表 ==="
& $PY -W ignore plots.py rec_e2e
& $PY -W ignore make_tables.py rec_e2e
