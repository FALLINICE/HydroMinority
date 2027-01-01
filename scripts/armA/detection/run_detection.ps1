$ErrorActionPreference = "Stop"

# Project root
Set-Location "C:\HydroMinority"

# Experimental configuration
$models = @(
    "fasterrcnn",
    "retinanet",
    "fcos"
)


$seeds = @(42, 43, 44, 45, 46)

$epochs = 40
$patience = 10
$batchSize = 2
$minSize = 512
$maxSize = 640
$lr = 0.0025

$results = @()
$totalRuns = $models.Count * $seeds.Count
$currentRun = 0

$totalTimer = [System.Diagnostics.Stopwatch]::StartNew()

$resultsRoot = "results\runs\armA\detection"

New-Item -ItemType Directory `
    -Path $resultsRoot -Force | Out-Null

foreach ($seed in $seeds) {
    foreach ($model in $models) {

        $currentRun++

        $out = "$resultsRoot\$model\seed$seed"

        Write-Host ""
        Write-Host "========================================" -ForegroundColor Cyan
        Write-Host "Run $currentRun / $totalRuns" -ForegroundColor Cyan
        Write-Host "Model: $model"
        Write-Host "Seed: $seed"
        Write-Host "Epochs: $epochs"
        Write-Host "Batch Size: $batchSize"
        Write-Host "Output: $out"
        Write-Host "========================================" -ForegroundColor Cyan

        # Protect existing experimental results
        if (Test-Path $out) {
            Write-Host "Output directory already exists. Skipping." `
                -ForegroundColor Yellow

            $results += [PSCustomObject]@{
                Model = $model
                Seed = $seed
                Status = "SKIPPED"
                DurationMinutes = 0
                Output = $out
            }

            continue
        }

        $timer = [System.Diagnostics.Stopwatch]::StartNew()

        python -u scripts\common\train_detector.py `
            --model $model `
            --seed $seed `
            --epochs $epochs `
            --patience $patience `
            --batch-size $batchSize `
            --min-size $minSize `
            --max-size $maxSize `
            --lr $lr `
            --out $out

        $exitCode = $LASTEXITCODE
        $timer.Stop()

        $duration = [math]::Round(
            $timer.Elapsed.TotalMinutes, 2
        )

        if ($exitCode -eq 0) {
            $status = "COMPLETED"

            Write-Host "$model | Seed $seed completed." `
                -ForegroundColor Green
        }
        else {
            $status = "FAILED"

            Write-Host "$model | Seed $seed failed." `
                -ForegroundColor Red
        }

        $results += [PSCustomObject]@{
            Model = $model
            Seed = $seed
            Status = $status
            DurationMinutes = $duration
            Output = $out
        }

        # Save progress after every experiment
        $results | Export-Csv `
            -Path "$resultsRoot\training_summary.csv" `
            -NoTypeInformation

        Write-Host "Run duration: $duration minutes"

        # Stop if training fails
        if ($exitCode -ne 0) {
            throw "Training failed: $model, seed $seed"
        }
    }
}

$totalTimer.Stop()

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "FINAL TRAINING SUMMARY" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$results | Format-Table -AutoSize

$results | Export-Csv `
    -Path "$resultsRoot\training_summary.csv" `
    -NoTypeInformation

Write-Host "Total duration: $($totalTimer.Elapsed)"
Write-Host "All scheduled runs processed." -ForegroundColor Green