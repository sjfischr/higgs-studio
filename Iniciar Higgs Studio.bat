@echo off
title Higgs Studio
cd /d "%~dp0"
echo Iniciando Higgs Studio... O navegador abrira automaticamente.
echo Para encerrar o servidor, feche esta janela.
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0app.py"
if errorlevel 1 (
    echo.
    echo Ocorreu um erro ao iniciar o Higgs Studio.
    pause
)

