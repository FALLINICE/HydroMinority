
param(
    [int]$BatchSize = 2,
    [int]$Size = 640,
    [string]$Checkpoint = 'PekingU/rtdetr_r18vd'
)

$ErrorActionPreference = 'Stop'

$seeds = @(42,43,44,45,46)
$summary = @()
$root = 'results\runs\armA\detection\rtdetr'

New-Item -ItemType Directory -Force -Path $root | Out-Null

foreach ($seed in $seeds) {

    $out = Join-Path $root "seed$seed"
    $status = 'COMPLETED'
    $sw = [System.Diagnostics.Stopwatch]::StartNew()

    if (Test-Path $out) {

        $complete = $false

        if ((Test-Path "$out\metrics.json") -and
            (Test-Path "$out\test_predictions.jsonl") -and
            (Test-Path "$out\best.pt")) {

            $m = Get-Content "$out\metrics.json" -Raw |
                ConvertFrom-Json

            $complete = (
                $null -ne $m.test.natural.map -and
                $m.seed -eq $seed -and
                $m.model -eq 'rtdetr' -and
                $m.checkpoint -eq $Checkpoint -and
                $m.size -eq $Size -and
                $m.batch_size -eq $BatchSize -and
                $m.epochs -eq 40 -and
                $m.patience -eq 10 -and
                $m.lr -eq 0.0001 -and
                -not $m.smoke
            )
        }

        if (-not $complete) {
            throw "Unverified or incompatible existing directory: $out. Inspect and rename it before retrying."
        }

        $status = 'SKIPPED_COMPLETED'

    } else {

        Write-Host "RT-DETR | Seed $seed | Batch $BatchSize | Size $Size"

        python -u scripts\common\train_rtdetr.py `
            --checkpoint $Checkpoint `
            --seed $seed `
            --epochs 40 `
            --patience 10 `
            --batch-size $BatchSize `
            --size $Size `
            --lr 0.0001 `
            --out $out

        if ($LASTEXITCODE -ne 0) {
            $status = 'FAILED'
        }
    }

    $sw.Stop()

    $summary += [PSCustomObject]@{
        Model = 'rtdetr'
        Seed = $seed
        Status = $status
        DurationMinutes = [math]::Round(
            $sw.Elapsed.TotalMinutes, 2
        )
        Output = $out
    }

    $summary | Export-Csv `
        (Join-Path $root 'training_summary.csv') `
        -NoTypeInformation

    if ($status -eq 'FAILED') {
        throw "Training failed: RT-DETR seed $seed"
    } 
}

$summary | Format-Table -AutoSize
