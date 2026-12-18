$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONNOUSERSITE = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PATH = "D:\Anaconda\envs\sleep33;D:\Anaconda\envs\sleep33\Library\mingw-w64\bin;D:\Anaconda\envs\sleep33\Library\usr\bin;D:\Anaconda\envs\sleep33\Library\bin;D:\Anaconda\envs\sleep33\Scripts;" + $env:PATH
$PY = "D:\Anaconda\envs\sleep33\python.exe"

Write-Output "=== 1) v4 GPU 门控感知端到端可微递推训练 (20k tracks x 80 frames, 45 epochs, bs=640) ==="
& $PY -W ignore train.py --ntr 20000 --nva 2000 --nte 2000 --len 80 --epochs 45 --bs 640 --lr 2e-3 --gate_w 0.025 --tag v4_main --skip_existing

Write-Output "=== 2) 全套评估：开环 (2000条) + 跨 Pd 泛化 (1000条) + 多目标 JPDA 闭环 (50 MC) ==="
& $PY -W ignore evaluate.py --model_dir v4_main --tag v4_main --mc 50

Write-Output "=== 3) 绘图与制表 ==="
& $PY -W ignore plots.py v4_main
& $PY -W ignore make_tables.py v4_main
