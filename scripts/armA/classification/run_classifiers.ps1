$ErrorActionPreference = "Stop"

Set-Location C:\HydroMinority

$models = @(
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
    "vit_b_16",
    "swin_t"
)

$seeds = @(43, 44, 45, 46)

$epochs = 40
$batchSize = 16

$startTime = Get-Date

foreach ($model in $models) {
    foreach ($seed in $seeds) {

        Write-Host "`n================================"
        Write-Host "Model: $model | Seed: $seed"
        Write-Host "================================"

        $out = "results\runs\armA\classification\$model\seed$seed"

        python scripts\train_classifier.py `
            --model $model `
            --coco data\processed\clean\unique_all.coco.json `
            --images data\raw\roboflow_export `
            --splits-dir data\processed\splits `
            --seed $seed `
            --epochs $epochs `
            --batch-size $batchSize `
            --out $out

        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: $model, seed $seed"
        }

        Write-Host "Completed: $model | Seed: $seed"
    }
}

$elapsed = (Get-Date) - $startTime

Write-Host "`nAll training runs completed."
Write-Host "Total duration: $elapsed"
