@echo off
setlocal

REM Always run from the BrandPulse AI project root
cd /d "%~dp0"

set "PYTHON_EXE=C:\venvs\brandpulse\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Approved Python interpreter was not found:
    echo         %PYTHON_EXE%
    echo [ACTION] Please verify the C:\venvs\brandpulse virtual environment before running BrandPulse AI.
    echo          No environments or packages were modified automatically.
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] Could not find app.py in project root: %CD%
    exit /b 1
)

echo [BrandPulse AI] Checking Python dependencies in %PYTHON_EXE%...
set "TF_CPP_MIN_LOG_LEVEL=2"
"%PYTHON_EXE%" -c "import streamlit, tensorflow, keras, nltk, pandas, numpy, sklearn, plotly" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] One or more required Python dependencies are missing or failed to import in:
    echo         %PYTHON_EXE%
    echo [ACTION] Check requirements.txt and repair C:\venvs\brandpulse manually.
    echo          No packages were installed automatically.
    exit /b 1
)

for %%F in (
    "models\tfidf_vectorizer.joblib"
    "models\logistic_regression.joblib"
    "models\lstm_model.keras"
    "models\lstm_tokenizer.json"
    "models\lstm_config.json"
) do (
    if not exist %%F (
        echo [ERROR] Missing required saved model artifact: %%~F
        exit /b 1
    )
)

echo [BrandPulse AI] Starting Streamlit Analytics Console at http://localhost:8501 ...
"%PYTHON_EXE%" -m streamlit run app.py --server.port 8501 %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo [ERROR] BrandPulse AI exited with status code %EXIT_CODE%.
    exit /b %EXIT_CODE%
)

endlocal
