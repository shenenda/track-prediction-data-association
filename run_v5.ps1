$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PATH = "D:\Anaconda\envs\sleep33;D:\Anaconda\envs\sleep33\Library\bin;D:\Anaconda\envs\sleep33\Scripts;" + $env:PATH

Set-Location $PSScriptRoot

Write-Host "=== [1/3] v5.2 严格同预算 GPU 训练（20,000 轨迹 × 80 帧 × 36 轮，收缩型 Phys-Calib + 平滑贝叶斯 PDA 门控） ==="
python train_v5.py --ntr 20000 --nva 2000 --nte 2000 --len 80 --epochs 36 --bs 512 --lr 1.5e-3 --tag v5_2_formal --skip_existing
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [2/3] v5.2 严谨全套评估（修正 CV-KF / mode[k] / 漏检分组 / 目标漏跟与 ID 保持 / Bootstrap 95% CI） ==="
python eval_v5.py --tag v5_2_formal --mc 50 --open_n 2000 --pd_n 1000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [3/3] 生成 v5.2 主对比与协方差三向对照正式图表（9 张） ==="
python plots_v5.py v5_2_formal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== v5.2 全部完成 ==="
