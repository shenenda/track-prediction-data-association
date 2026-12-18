$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$kinds = @("full", "phys", "diag", "mse")

# 1) 离线自举训练（四种网络并行）
$env:TORCH_THREADS = "2"
$ps = @()
foreach ($k in $kinds) {
    $ps += Start-Process -FilePath python -ArgumentList "-W", "ignore", "train.py", "--kinds", $k, "--out_sub", "offline_v2" `
        -RedirectStandardOutput "outputs\v2_train_$k.out" -RedirectStandardError "outputs\v2_train_$k.err" -NoNewWindow -PassThru
}
$ps | Wait-Process
Copy-Item outputs\offline_v2\const_cov_mse.npy outputs\offline_v2\const_cov_mse.npy -ErrorAction SilentlyContinue

# 2) JPDA 多目标闭环微调（并行）
$ps = @()
foreach ($k in $kinds) {
    $ps += Start-Process -FilePath python -ArgumentList "-W", "ignore", "finetune.py", "--kind", $k, "--src", "offline_v2", "--dst", "closedloop_v2" `
        -RedirectStandardOutput "outputs\v2_ft_$k.out" -RedirectStandardError "outputs\v2_ft_$k.err" -NoNewWindow -PassThru
}
$ps | Wait-Process

# 3) 评估（两版并行）
$env:TORCH_THREADS = "4"
$ps = @()
foreach ($t in @("offline_v2", "closedloop_v2")) {
    $ps += Start-Process -FilePath python -ArgumentList "-W", "ignore", "evaluate.py", "--model_dir", $t, "--tag", $t, "--kf_sigma", "20" `
        -RedirectStandardOutput "outputs\eval_$t.out" -RedirectStandardError "outputs\eval_$t.err" -NoNewWindow -PassThru
}
$ps | Wait-Process
foreach ($k in $kinds) { Write-Output "== train $k"; Get-Content "outputs\v2_train_$k.out" | Select-Object -Last 4 }
foreach ($k in $kinds) { Write-Output "== ft $k"; Get-Content "outputs\v2_ft_$k.out" | Select-Object -Last 3 }
foreach ($t in @("offline_v2", "closedloop_v2")) { Write-Output "== eval $t"; Get-Content "outputs\eval_$t.out" }
