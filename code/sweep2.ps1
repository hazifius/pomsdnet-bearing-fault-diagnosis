$py = "D:\桌面\待删除\计算机视觉与应用\yolo_env\Scripts\python.exe"
Set-Location "C:\Users\86173\Doubao\chats\2026-12-28\new-chat-1\dl_bearing\code"
$models = @("ours", "wdcnn", "resnet1d", "transformer1d", "abl_noorder", "abl_noprior", "abl_noms", "abl_nocoral")
foreach ($m in $models) {
    foreach ($s in @(1, 2, 3)) {
        & $py train.py --model $m --epochs 30 --seed $s --tag ("s" + $s)
    }
}
foreach ($m in $models) {
    $names = @()
    foreach ($s in @(1, 2, 3)) { $names += ($m + "_s" + $s) }
    if ($m -eq "ours") {
        & $py evaluate.py --runs $names --mc 20
    } else {
        & $py evaluate.py --runs $names --mc 1
    }
}
Write-Output "SWEEP2_DONE"
