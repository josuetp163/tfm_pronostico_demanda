@echo off
rem Abre el panel local de MLflow en http://127.0.0.1:5000 (cerrar esta ventana para pararlo)
rem Se ejecuta en Ubuntu (WSL), donde se entrenan los modelos.
start "" /min cmd /c "timeout /t 12 /nobreak >/dev/null & start http://127.0.0.1:5000"
wsl.exe -d Ubuntu-24.04 --cd /mnt/c/Master/TFM/tfm_pronostico_demanda -- env MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true /home/josue/venvs/tfm/bin/python -m mlflow ui --backend-store-uri sqlite:////mnt/c/Master/TFM/tfm_pronostico_demanda/registros/mlflow.db --host 127.0.0.1 --port 5000
pause
