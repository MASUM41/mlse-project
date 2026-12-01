# cleanup_and_relaunch.md — run these in PowerShell (as your user).
# Frees ~48 GB on C: (Docker stale vhdx + pip cache + temp + Ollama), then
# tells you how to relaunch the grid.

## 1. Stop the running grid (WSL)
wsl -e bash -lc "pkill -f night_run.sh; pkill -f quality.py; pkill -f quantize.py; pkill -f vllm; sleep 2; echo stopped"

## 2. Shut down WSL (unlocks the vhdx files)
wsl --shutdown
Start-Sleep 3

## 3. Delete reclaimable data (~48 GB)
# Docker stale disk (daemon is off) — 34.1 GB
Remove-Item "$env:LOCALAPPDATA\Docker\wsl\disk\docker_data.vhdx" -Force -ErrorAction SilentlyContinue
# pip cache — 5.6 GB
Remove-Item "$env:LOCALAPPDATA\pip\Cache\*" -Recurse -Force -ErrorAction SilentlyContinue
# temp — ~0.6 GB
Remove-Item "$env:LOCALAPPDATA\Temp\*" -Recurse -Force -ErrorAction SilentlyContinue

## 4. Delete Ollama models — ~7.6 GB (only if you don't need them)
# Stop Ollama first if running, then remove the model blobs:
Remove-Item "$env:USERPROFILE\.ollama\models\*" -Recurse -Force -ErrorAction SilentlyContinue

## 5. Verify free space
Get-PSDrive C | Select-Object @{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}}

## 6. Relaunch the full grid (resumes: skips done cells)
wsl --cd /mnt/c/Users/masum/gujarati-24gb -e bash scripts/wsl_launch_night.sh
