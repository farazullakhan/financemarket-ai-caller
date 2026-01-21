#!/bin/bash

# Apollo Hospital Chatbot - Startup Script
# This script helps you run the voice assistant project

set -e  # Exit on error

echo "🏥 Apollo Hospital Chatbot - Starting..."
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if we're in the right directory
if [ ! -d "backend" ] || [ ! -d "ui" ]; then
    echo -e "${RED}❌ Error: Please run this script from the project root directory${NC}"
    exit 1
fi

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Error: Python 3 is not installed${NC}"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "backend/venv" ]; then
    echo -e "${YELLOW}⚠️  Virtual environment not found. Creating one...${NC}"
    cd backend
    python3 -m venv venv
    cd ..
    echo -e "${GREEN}✅ Virtual environment created${NC}"
fi

# Activate virtual environment
echo -e "${YELLOW}📦 Activating virtual environment...${NC}"
source backend/venv/bin/activate

# Install/update dependencies
echo -e "${YELLOW}📥 Installing/updating dependencies...${NC}"
cd backend
pip install --upgrade pip
pip install -r requirements.txt
cd ..

# Check for .env file
if [ ! -f "backend/.env" ]; then
    echo -e "${YELLOW}⚠️  .env file not found in backend/ directory${NC}"
    echo -e "${YELLOW}   Please create backend/.env with your API keys:${NC}"
    echo ""
    echo "   GEMINI_API_KEY=your_gemini_api_key"
    echo "   GOOGLE_TTS_API_KEY=your_google_tts_api_key"
    echo "   MINDSDB_API_KEY=your_mindsdb_api_key (optional)"
    echo "   MINDSDB_HOST=your_mindsdb_host (optional)"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Start the server
echo ""
echo -e "${GREEN}🚀 Starting FastAPI server...${NC}"
echo -e "${GREEN}   Server will be available at: http://localhost:8000${NC}"
echo -e "${GREEN}   UI will be available at: http://localhost:8000${NC}"
echo ""
echo -e "${YELLOW}   Press Ctrl+C to stop the server${NC}"
echo ""

cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload










