# Apollo Hospital Voice Assistant

A real-time speech-to-speech voice assistant powered by Google Gemini Live API, featuring RAG (Retrieval-Augmented Generation), function calling, and native audio streaming.

## Features

- 🎤 **Real-time Speech-to-Speech**: Bidirectional voice conversation using Gemini Live API
- 🧠 **RAG Integration**: Context-aware responses using knowledge base retrieval
- 🔧 **Function Calling**: Dynamic tool execution for appointments, pharmacy, lab reports, etc.
- 🌐 **Multilingual Support**: English, Hindi, Marathi, Gujarati
- ⚡ **Low Latency**: Optimized for real-time conversation flow
- 🎯 **Intent Classification**: Smart routing to appropriate hospital services

## Prerequisites

### macOS Requirements

- **macOS 10.15 (Catalina) or later**
- **Python 3.9 or higher** (Python 3.12 recommended)
- **Homebrew** (for installing system dependencies)
- **Google Cloud Service Account** with Vertex AI API enabled
- **Microphone access** (for speech-to-speech feature)

### System Dependencies

Install required system packages using Homebrew:

```bash
# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python (if not already installed)
brew install python@3.12

# Install PortAudio (required for PyAudio)
brew install portaudio

# Install FFmpeg (required for audio processing)
brew install ffmpeg
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd voice-assistant
```

### 2. Set Up Python Virtual Environment

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip
```

### 3. Install Python Dependencies

```bash
# Install all dependencies
pip install -r requirements.txt
```

**Note**: If PyAudio installation fails, you may need to install it separately:

```bash
# Install PyAudio (may require portaudio to be installed first)
pip install pyaudio
```

If you encounter issues with PyAudio on macOS, try:

```bash
# Install portaudio via Homebrew first
brew install portaudio

# Then install PyAudio
pip install pyaudio
```

### 4. Configure Environment Variables

Create a `.env` file in the `backend/` directory:

```bash
cd backend
touch .env
```

Add the following configuration to `.env`:

```env
# Gemini API Settings
GEMINI_API_KEY=your_gemini_api_key_here

# Google Cloud Settings (for Vertex AI and Gemini Live API)
GOOGLE_APPLICATION_CREDENTIALS=voice-v2-team-841111b3c905.json
GOOGLE_CLOUD_PROJECT_ID=voice-v2-team
GEMINI_LIVE_PROJECT_ID=voice-v2-team
GEMINI_LIVE_LOCATION=us-central1

# Gemini Live API Model
GEMINI_LIVE_MODEL=gemini-live-2.5-flash-native-audio

# Optional: Langfuse Observability
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
ENABLE_LANGFUSE=false

# Optional: MindsDB Settings
MINDSDB_HOST=your_mindsdb_host
MINDSDB_PORT=3306
MINDSDB_USER=your_mindsdb_user
MINDSDB_PASSWORD=your_mindsdb_password
MINDSDB_DATABASE=your_mindsdb_database
```

### 5. Set Up Google Cloud Service Account

1. **Create a Service Account**:
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Navigate to "IAM & Admin" > "Service Accounts"
   - Create a new service account or use an existing one

2. **Enable Required APIs**:
   - Vertex AI API
   - Gemini API
   - Cloud Text-to-Speech API (if using TTS fallback)

3. **Download Service Account Key**:
   - Create a JSON key for your service account
   - Download the JSON file
   - Place it in the `backend/` directory
   - Update `GOOGLE_APPLICATION_CREDENTIALS` in `.env` to match the filename

4. **Grant Permissions**:
   - Ensure the service account has "Vertex AI User" role
   - Grant necessary permissions for Gemini API access

### 6. Grant Microphone Permions (macOS)

The app needs microphone access for speech-to-speech functionality:

1. Go to **System Settings** > **Privacy & Security** > **Microphone**
2. Enable microphone access for **Terminal** (if running from terminal) or your IDE
3. When you first run the app, macOS will prompt for microphone access - click "Allow"

## Running the Application

### Option 1: Using the Startup Script (Recommended)

```bash
# Make the script executable
chmod +x startup.sh

# Run the startup script
./startup.sh
```

The script will:
- Check for virtual environment
- Install/update dependencies
- Start the FastAPI server

### Option 2: Manual Start

```bash
# Navigate to backend directory
cd backend

# Activate virtual environment
source venv/bin/activate

# Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Access the Application

Once the server is running:

- **Web UI**: Open your browser and navigate to `http://localhost:8000`
- **API Documentation**: `http://localhost:8000/docs` (Swagger UI)
- **Alternative API Docs**: `http://localhost:8000/redoc`

## Project Structure

```
voice-assistant/
├── backend/
│   ├── app/
│   │   ├── config.py          # Configuration settings
│   │   ├── main.py            # FastAPI application entry point
│   │   ├── routes/            # API routes
│   │   │   ├── chat.py        # Chat endpoints
│   │   │   ├── speech_to_speech.py  # Speech-to-speech endpoints
│   │   │   └── websocket.py   # WebSocket endpoints
│   │   ├── services/          # Business logic services
│   │   │   ├── gemini_service.py      # Gemini API integration
│   │   │   ├── chat_service.py       # Chat processing
│   │   │   └── speech_to_text_service.py
│   │   ├── rag/               # RAG implementation
│   │   └── mcp/               # MCP (Model Context Protocol) integrations
│   ├── data/
│   │   └── knowledge_base/    # Knowledge base JSON files
│   ├── requirements.txt       # Python dependencies
│   └── .env                   # Environment variables (create this)
├── ui/
│   ├── index.html            # Main web UI
│   ├── app.js                # Frontend JavaScript
│   └── styles.css            # UI styles
├── startup.sh                # Startup script for macOS/Linux
└── README.md                 # This file
```

## Troubleshooting

### PyAudio Installation Issues

If PyAudio fails to install:

```bash
# Install portaudio via Homebrew
brew install portaudio

# Try installing PyAudio again
pip install pyaudio
```

If you still encounter issues, you may need to specify the portaudio path:

```bash
export CPPFLAGS=-I/opt/homebrew/include
export LDFLAGS=-L/opt/homebrew/lib
pip install pyaudio
```

### Microphone Not Working

1. **Check macOS Permissions**:
   - System Settings > Privacy & Security > Microphone
   - Ensure Terminal/IDE has microphone access

2. **Test Microphone**:
   ```bash
   # List available audio devices
   python3 -c "import pyaudio; p = pyaudio.PyAudio(); [print(f'{i}: {p.get_device_info_by_index(i)[\"name\"]}') for i in range(p.get_device_count())]"
   ```

3. **Check Audio Input Device**:
   - The app should automatically detect your default microphone
   - If issues persist, check system audio settings

### Session Closing Prematurely

If you see "Session closing (close_code=1000)" errors:

1. **Check Google Cloud Credentials**:
   - Verify service account JSON file exists and is correct
   - Ensure `GOOGLE_APPLICATION_CREDENTIALS` path is correct

2. **Verify API Access**:
   - Check that Vertex AI API is enabled
   - Verify service account has proper permissions

3. **Check Network**:
   - Ensure stable internet connection
   - Check firewall settings

### Port Already in Use

If port 8000 is already in use:

```bash
# Find process using port 8000
lsof -i :8000

# Kill the process (replace PID with actual process ID)
kill -9 <PID>

# Or use a different port
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

## Development

### Running in Development Mode

The server runs with `--reload` flag by default, which enables auto-reload on code changes.

### Testing Speech-to-Speech

1. Open the web UI at `http://localhost:8000`
2. Click the microphone/voice toggle button
3. Allow microphone access when prompted
4. Start speaking - the system will process your speech and respond with audio

### Debugging

Enable verbose logging by modifying `backend/app/main.py`:

```python
# Change logging level to INFO or DEBUG
logging.basicConfig(level=logging.INFO)
```

## API Endpoints

### Chat Endpoints

- `POST /api/v1/chat` - Text-based chat
- `POST /api/v1/chat/audio` - Chat with audio response
- `GET /api/v1/session/{session_id}` - Get session details

### Speech-to-Speech

- `POST /api/v1/speech-to-speech` - Start speech-to-speech session
- `WebSocket /api/v1/ws/speech-to-speech` - Real-time speech-to-speech via WebSocket

### WebSocket

- `WebSocket /api/v1/ws/chat` - Real-time chat with streaming responses

## Configuration Options

Key configuration options in `backend/app/config.py`:

- `USE_GEMINI_LIVE`: Enable/disable Gemini Live API (default: `True`)
- `GEMINI_LIVE_MODEL`: Model to use for speech-to-speech
- `ENABLE_VOICE_RESPONSE`: Enable voice responses
- `TEMPERATURE`: Model temperature (default: `0.3`)
- `ENABLE_SAFETY_CHECKS`: Enable safety filtering

## Support

For issues or questions:

1. Check the troubleshooting section above
2. Review server logs for error messages
3. Check Google Cloud Console for API errors
4. Verify all environment variables are set correctly

## License

[Add your license information here]

## Acknowledgments

- Google Gemini API for AI capabilities
- FastAPI for the web framework
- PyAudio for audio input/output

