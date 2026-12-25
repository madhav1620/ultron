@echo off
cd /d "%~dp0"
title Ultron

where ollama >nul 2>&1 || (echo Install Ollama from https://ollama.com/download then run this again. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  where uv >nul 2>&1 || (echo Install uv from https://docs.astral.sh/uv then run this again. & pause & exit /b 1)
  echo First run: installing his voice...
  uv venv --python 3.12 .venv || goto failed
)
.venv\Scripts\python.exe -c "import kokoro_onnx" >nul 2>&1 || uv pip install --python .venv\Scripts\python.exe kokoro-onnx || goto failed
if not exist models mkdir models
call :get kokoro-v1.0.int8.onnx || goto failed
call :get voices-v1.0.bin || goto failed
ollama show llama3.2:3b >nul 2>&1 || ollama pull llama3.2:3b || goto failed

.venv\Scripts\python.exe server.py --open
pause
exit /b

:get
if exist "models\%1" exit /b 0
echo Downloading %1...
curl -fL --retry 3 -o "models\%1.part" https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/%1 || exit /b 1
move /y "models\%1.part" "models\%1" >nul
exit /b

:failed
echo.
echo Setup did not finish. Check your internet and that Ollama is open, then run this again.
pause
exit /b 1
