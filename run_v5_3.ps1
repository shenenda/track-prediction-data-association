$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PATH = "D:\Anaconda\envs\sleep33;D:\Anaconda\envs\sleep33\Library\bin;D:\Anaconda\envs\sleep33\Scripts;" + $env:PATH

Set-Location $PSScriptRoot

Write-Host "=== [1/3] v5.3 阶段 1：E1(M5) / E2(M6) / E4(GRU-D) 无邻机增强（真实泊松门内杂波 + 鲁棒 NLL, 36 轮） ==="
python train_v5.py --tag v5_3_formal --kinds direct_full,phys_add,grud --epochs 36 --bs 512 --lr 1.5e-3 --seed 42 --use_nb 0 --loss_type robust_nll --skip_existing
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [2/3] v5.3 阶段 1：E3(M6+nb) 开启邻机增强单因素对照（同随机流背景杂波 + 鲁棒 NLL, 36 轮） ==="
python train_v5.py --tag v5_3_formal --kinds phys_add --out_name phys_add_nb --epochs 36 --bs 512 --lr 1.5e-3 --seed 42 --use_nb 1 --loss_type robust_nll --skip_existing
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [3/3] v5.3 独立验证集评估（split=val, 2,000 验证航迹 + 20-MC 独立闭环验证场次，复用冻结 LSTM/InforMTP） ==="
python eval_v5.py --tag v5_3_formal --split val --baseline_dir outputs_v5/v5_2_formal --mc 20 --open_n 2000 --pd_n 1000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== v5.3 阶段 1 训练与独立验证评估全部完成 ==="
