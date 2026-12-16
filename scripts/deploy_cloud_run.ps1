# Deploy lightweight ONNX Histopathology App to Google Cloud Run (Free-tier friendly)
# Usage: .\scripts\deploy_cloud_run.ps1

param(
    [string]$ProjectId = "trail-40623",
    [string]$Region = "us-central1",
    [string]$ServiceName = "histo-cancer-detection",
    [string]$GcsBucket = "gs://trail-40623-histo-cancer-mvp",
    [switch]$SyncFromGcs
)

$ErrorActionPreference = "Stop"

if ($SyncFromGcs) {
    Write-Host "Syncing ONNX model and WSI comparison images from $GcsBucket ..."
    New-Item -ItemType Directory -Force -Path "app/models" | Out-Null
    New-Item -ItemType Directory -Force -Path "app/static/wsi_results" | Out-Null
    gcloud storage cp "$GcsBucket/artifacts/model.onnx" "app/models/model.onnx"
    gcloud storage cp "$GcsBucket/artifacts/wsi_results/*/wsi_4panel_comparison.png" "app/static/wsi_results/"
}

Write-Host "Deploying $ServiceName to Cloud Run (project=$ProjectId, region=$Region)..."
gcloud config set project $ProjectId

gcloud run deploy $ServiceName `
    --source . `
    --region $Region `
    --allow-unauthenticated `
    --cpu 1 `
    --memory 1Gi `
    --min-instances 0 `
    --max-instances 2 `
    --concurrency 20 `
    --timeout 60

Write-Host "Deployment complete!"
