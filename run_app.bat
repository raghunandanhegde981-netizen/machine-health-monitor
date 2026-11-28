@echo off
title Machine Health Monitor - predictive maintenance application
echo.
echo ============================================
echo  Machine Health Monitor - Phase 12
echo ============================================
echo.
echo  Starting the Streamlit application...
echo.
cd /d "%~dp0"
rem Activate virtual environment if present
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
)
rem Install requirements if needed
if not exist .venv\Scripts\streamlit.exe (
    echo.
    echo Installing required packages...
    pip install -r requirements.txt --quiet
)
rem Start the Streamlit application
echo.
echo starting streamlit server...
echo.
streamlit run app/streamlit_app.py
echo.
echo The application should now be opening in your default web browser.
echo Access it at: http://localhost:8501
echo.
pause