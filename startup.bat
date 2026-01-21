@echo off
REM Apollo Hospital Chatbot - Startup Script for Windows
REM This script helps you run the voice assistant project

echo 🏥 Apollo Hospital Chatbot - Starting...
echo.

REM Check if we're in the right directory
if not exist "backend" (
    echo ❌ Error: Please run this script from the project root directory
    pause
    exit /b 1
)

if not exist "ui" (
    echo ❌ Error: Please run this script from the project root directory
    pause
    exit /b 1
)

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Error: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist "backend\venv" (
    echo ⚠️  Virtual environment not found. Creating one...
    cd backend
    python -m venv venv
    cd ..
    echo ✅ Virtual environment created
)

REM Activate virtual environment
echo 📦 Activating virtual environment...
call backend\venv\Scripts\activate.bat

REM Install/update dependencies
echo 📥 Installing/updating dependencies...
cd backend
python -m pip install --upgrade pip
pip install -r requirements.txt
cd ..

REM Check for .env file
if not exist "backend\.env" (
    echo ⚠️  .env file not found in backend\ directory
    echo    Please create backend\.env with your API keys:
    echo.
    echo    GEMINI_API_KEY=your_gemini_api_key
    echo    GOOGLE_TTS_API_KEY=your_google_tts_api_key
    echo    MINDSDB_API_KEY=your_mindsdb_api_key (optional)
    echo    MINDSDB_HOST=your_mindsdb_host (optional)
    echo.
    pause
)

REM Start the server
echo.
echo 🚀 Starting FastAPI server...
echo    Server will be available at: http://localhost:8000
echo    UI will be available at: http://localhost:8000
echo.
echo    Press Ctrl+C to stop the server
echo.

cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause










