@echo off
REM Windows Make wrapper for domain-llm-agent

if "%1"=="" goto help
if "%1"=="help" goto help
if "%1"=="install" goto install
if "%1"=="test" goto test
if "%1"=="smoke" goto smoke
if "%1"=="clean" goto clean

:help
echo Available commands:
echo   make install
echo   make test
echo   make smoke
echo   make clean
goto end

:install
python -m pip install -r requirements.txt
goto end

:test
python -m pytest tests/ -v
goto end

:smoke
python scripts/run_smoke_test.py
goto end

:clean
for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
if exist ".pytest_cache" rd /s /q ".pytest_cache"
goto end

:end
