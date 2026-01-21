// Configuration - Using ADK endpoint
// Get hostname and port from current page URL
const hostname = window.location.hostname || 'localhost';
// Use the current page's port, or default to 8000
const port = window.location.port || (window.location.protocol === 'https:' ? '443' : '8000');
const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const userId = `user_${Date.now()}`;
const sessionId = `speech_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
// Build WebSocket URL - use same hostname and port as current page
const wsHost = port ? `${hostname}:${port}` : hostname;
const WS_URL = `${protocol}//${wsHost}/api/v1/ws/live-speech-rag-adk`;

// Log configuration on load
console.log('═══════════════════════════════════════');
console.log('🚀 ADK Live Voice Agent - Configuration');
console.log('═══════════════════════════════════════');
console.log('🔧 WebSocket URL:', WS_URL);
console.log('✅ Using ADK endpoint: live-speech-rag-adk');
console.log('📝 User ID:', userId);
console.log('📝 Session ID:', sessionId);
console.log('═══════════════════════════════════════');

// State
// sessionId and userId are now set in configuration above
let conversationHistory = [];
let ws = null;
let isConnecting = false;
let reconnectAttempts = 0;
const maxReconnectAttempts = 5;

// Audio Recording State - Using AudioWorklet (like bidi-demo)
let audioRecorderNode = null;
let audioRecorderContext = null;
let micStream = null; // Microphone stream from AudioWorklet
let isRecording = false;

// Audio Playback State - Using AudioWorklet for smooth playback (no gaps)
let audioPlayerNode = null;
let audioPlayerContext = null;
let audioPlayerModule = null;

// Legacy audio queue (for fallback if AudioWorklet not available)
let audioQueue = new Map();
let nextAudioSequence = 1;
let isPlayingAudio = false;
let currentAudioElement = null;

// Anti-Robotic Features (Added for natural feel)
let isThinking = false;
let isWaitingForDelay = false;
let responseBufferQueue = [];
let thinkingTimeout = null;

// Import AudioWorklet modules (will be loaded dynamically)
let audioRecorderModule = null;

// DOM Elements
const chatContainer = document.getElementById('chatContainer');
const micButton = document.getElementById('micButton');
const micLabel = micButton ? micButton.querySelector('.mic-label') : null;

// Global state for message tracking (following bidi-demo pattern)
window.hasSeenTranscriptionThisTurn = false;
window.activeAssistantMessageId = null;
window.currentAudioCaptureMsg = null;
const recordingStatus = document.getElementById('recordingStatus');
const statusIndicator = recordingStatus.querySelector('.status-indicator');
const statusText = recordingStatus.querySelector('.status-text');
const connectionStatus = document.getElementById('connectionStatus');
const clearBtn = document.getElementById('clearBtn');

// Permission Popup Elements
const permissionPopup = document.getElementById('permissionPopup');
const closePermissionPopup = document.getElementById('closePermissionPopup');
const micPermissionStatus = document.getElementById('micPermissionStatus');
const audioPermissionStatus = document.getElementById('audioPermissionStatus');
const micStatusText = document.getElementById('micStatusText');
const audioStatusText = document.getElementById('audioStatusText');
const testMicButton = document.getElementById('testMicButton');

// Setup Permission Popup
function setupPermissionPopup() {
    if (!permissionPopup) return;

    // Close button
    if (closePermissionPopup) {
        closePermissionPopup.addEventListener('click', () => {
            hidePermissionPopup();
        });
    }

    // Test microphone button
    if (testMicButton) {
        testMicButton.addEventListener('click', async () => {
            try {
                // Check if getUserMedia is available
                const isSecure = window.location.protocol === 'https:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';

                if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                    if (!isSecure) {
                        throw new Error('Microphone access requires HTTPS. Please access the site via HTTPS or use localhost.');
                    }
                    throw new Error('getUserMedia is not supported in this browser. Please use a modern browser.');
                }
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                stream.getTracks().forEach(track => track.stop());
                updateMicPermissionStatus('granted');
                checkAndHidePermissionPopup();
            } catch (error) {
                console.error('Microphone access denied:', error);
                updateMicPermissionStatus('denied');
            }
        });
    }

    // Close on click outside
    if (permissionPopup) {
        permissionPopup.addEventListener('click', (e) => {
            if (e.target === permissionPopup) {
                hidePermissionPopup();
            }
        });
    }
}

// Show Permission Popup
function showPermissionPopup() {
    if (!permissionPopup) return;
    permissionPopup.classList.remove('hidden');
    updateMicPermissionStatus('checking');
    updateAudioPermissionStatus();
}

// Hide Permission Popup
function hidePermissionPopup() {
    if (!permissionPopup) return;
    permissionPopup.classList.add('hidden');
}

// Check if both permissions are granted and hide popup
function checkAndHidePermissionPopup() {
    const micGranted = micPermissionStatus?.classList.contains('granted');
    const audioGranted = audioPermissionStatus?.classList.contains('granted');

    if (micGranted && audioGranted) {
        // Hide popup after a short delay
        setTimeout(() => {
            hidePermissionPopup();
        }, 1000);
    }
}

// Update Microphone Permission Status
async function updateMicPermissionStatus(status = null) {
    if (!micPermissionStatus || !micStatusText) return;

    if (status === null) {
        // Check current permission status
        try {
            const result = await navigator.permissions.query({ name: 'microphone' });
            status = result.state;
        } catch (e) {
            // Fallback: try to get user media
            try {
                const isSecure = window.location.protocol === 'https:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';

                if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                    if (!isSecure) {
                        console.warn('⚠️ getUserMedia requires HTTPS. Microphone access may not work over HTTP.');
                    }
                    status = 'prompt';
                } else {
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    stream.getTracks().forEach(track => track.stop());
                    status = 'granted';
                }
            } catch (error) {
                status = 'prompt';
            }
        }
    }

    // Update UI
    micPermissionStatus.className = 'permission-status-item';
    if (status === 'granted') {
        micPermissionStatus.classList.add('granted');
        micStatusText.textContent = 'Allowed ✓';
    } else if (status === 'denied') {
        micPermissionStatus.classList.add('denied');
        micStatusText.textContent = 'Blocked ✗';
    } else {
        micPermissionStatus.classList.add('pending');
        micStatusText.textContent = 'Click "Test Microphone" to allow';
    }
}

// Update Audio Permission Status
function updateAudioPermissionStatus() {
    if (!audioPermissionStatus || !audioStatusText) return;

    if (audioPlayerContext && audioPlayerContext.state === 'running') {
        audioPermissionStatus.className = 'permission-status-item granted';
        audioStatusText.textContent = 'Enabled ✓';
    } else {
        audioPermissionStatus.className = 'permission-status-item pending';
        audioStatusText.textContent = 'Click anywhere to enable';
    }
}

// Initialize
document.addEventListener('DOMContentLoaded', async () => {
    setupEventListeners();
    setupPermissionPopup();
    updateConnectionStatus('connecting');

    // Show permission popup initially
    showPermissionPopup();

    // CRITICAL: Initialize AudioPlayer Worklet FIRST before WebSocket connects
    // This must be done before any audio chunks arrive from ADK
    try {
        if (!audioPlayerModule) {
            const audioPlayerPath = '/audio-player.js';
            console.log('🎵 Initializing AudioPlayer Worklet for smooth playback...');
            audioPlayerModule = await import(audioPlayerPath);
            const [node, ctx] = await audioPlayerModule.startAudioPlayerWorklet();
            audioPlayerNode = node;
            audioPlayerContext = ctx;
            console.log('✅ AudioPlayer Worklet initialized - smooth playback ready');
            console.log('   AudioContext state:', audioPlayerContext.state);
            console.log('   audioPlayerNode:', audioPlayerNode ? 'ready' : 'null');
            updateAudioPermissionStatus();
        }
    } catch (error) {
        console.error('❌ Failed to initialize AudioPlayer Worklet:', error);
        console.error('   Error details:', error.message, error.stack);
        console.warn('⚠️ Will use fallback playback (may have gaps between chunks)');
        audioPlayerNode = null;
        audioPlayerContext = null;
        audioPlayerModule = null;
    }

    // Request microphone access (for recording)
    await requestMicrophoneAccess();

    // Connect WebSocket AFTER AudioPlayer is initialized
    connectWebSocket();

    // Enable audio by resuming AudioContext on user interaction
    // Browsers require user interaction before allowing audio playback (autoplay policy)
    let audioEnabled = false;
    const enableAudio = async () => {
        if (!audioEnabled && audioPlayerContext) {
            // Resume AudioContext to enable device audio output
            if (audioPlayerContext.state === 'suspended') {
                try {
                    await audioPlayerContext.resume();
                    console.log('✅ AudioContext resumed - device audio enabled');
                    console.log('   AudioContext state:', audioPlayerContext.state);
                    console.log('   Using device default audio output');
                    audioEnabled = true;
                    updateAudioPermissionStatus();
                    checkAndHidePermissionPopup();
                } catch (e) {
                    console.warn('⚠️ Could not resume AudioContext:', e);
                }
            } else if (audioPlayerContext.state === 'running') {
                console.log('✅ AudioContext already running - device audio ready');
                audioEnabled = true;
                updateAudioPermissionStatus();
                checkAndHidePermissionPopup();
            }
        }
    };

    // Enable audio on any user interaction (click, touch, keypress)
    // This unlocks the device audio output for playback (required by browser autoplay policy)
    const enableAudioOnInteraction = () => {
        enableAudio().catch(() => {
            // Silent fail - will retry on next interaction
        });
    };

    document.addEventListener('click', enableAudioOnInteraction, { once: true });
    document.addEventListener('touchstart', enableAudioOnInteraction, { once: true });
    document.addEventListener('keydown', enableAudioOnInteraction, { once: true });

    // Also enable audio when user clicks the microphone button (common first interaction)
    if (micButton) {
        micButton.addEventListener('click', enableAudioOnInteraction, { once: true });
    }
});

// Request Microphone Access - Using AudioWorklet (like bidi-demo)
async function requestMicrophoneAccess() {
    try {
        // Stop any existing AudioWorklet recorder
        if (audioRecorderContext) {
            try {
                if (audioRecorderNode) {
                    audioRecorderNode.disconnect();
                }
                if (audioRecorderContext.state !== 'closed') {
                    await audioRecorderContext.close();
                }
            } catch (e) {
                console.warn('Error closing AudioWorklet:', e);
            }
            audioRecorderNode = null;
            audioRecorderContext = null;
        }

        // Stop microphone stream if exists
        if (micStream) {
            micStream.getTracks().forEach(track => track.stop());
            micStream = null;
        }

        // Load AudioWorklet modules dynamically
        // Use absolute path from root (since backend serves them from root)
        if (!audioRecorderModule) {
            const audioRecorderPath = '/audio-recorder.js';
            console.log('Loading AudioRecorder Worklet module from:', audioRecorderPath);
            audioRecorderModule = await import(audioRecorderPath);
        }

        // AudioPlayer Worklet should already be initialized in DOMContentLoaded
        // Only initialize here if it wasn't initialized earlier
        if (!audioPlayerNode && !audioPlayerModule) {
            const audioPlayerPath = '/audio-player.js';
            console.log('⚠️ AudioPlayer not initialized earlier, initializing now...');
            try {
                audioPlayerModule = await import(audioPlayerPath);
                const [node, ctx] = await audioPlayerModule.startAudioPlayerWorklet();
                audioPlayerNode = node;
                audioPlayerContext = ctx;
                console.log('✅ AudioPlayer Worklet started - smooth playback enabled');
            } catch (error) {
                console.error('❌ Error starting AudioPlayer Worklet:', error);
                console.warn('⚠️ Will use fallback playback (may have gaps)');
                // Continue without AudioWorklet - will use fallback
                audioPlayerModule = null;
                audioPlayerNode = null;
                audioPlayerContext = null;
            }
        } else if (audioPlayerNode) {
            console.log('✅ AudioPlayer Worklet already initialized');
        }

        console.log('✅ AudioWorklet modules loaded');
        updateRecordingStatus('ready', 'Ready to speak');
    } catch (error) {
        console.error('❌ Error loading AudioWorklet:', error);
        updateRecordingStatus('error', 'Audio setup failed');
        micButton.disabled = true;
        micButton.classList.add('disabled');
    }
}

// Event Listeners - ChatGPT-style: Single click to start/stop
function setupEventListeners() {
    // Single click to toggle recording (ChatGPT Voice style)
    micButton.addEventListener('click', (e) => {
        e.preventDefault();
        if (isRecording) {
            console.log('🛑 Clicked to stop recording');
            stopRecording();
        } else {
            console.log('🎤 Clicked to start recording');
            startRecording();
        }
    });

    clearBtn.addEventListener('click', clearChat);

    console.log('✅ Event listeners set up for microphone button (ChatGPT-style toggle)');
}

// WebSocket Connection
function connectWebSocket() {
    if (ws && ws.readyState === WebSocket.OPEN) {
        return;
    }

    if (isConnecting) {
        return;
    }

    isConnecting = true;
    updateConnectionStatus('connecting');

    try {
        // Verify we're using ADK endpoint
        if (!WS_URL.includes('live-speech-rag-adk')) {
            console.error('❌ ERROR: Not using ADK endpoint! URL:', WS_URL);
            updateConnectionStatus('error');
            alert('Configuration error: Not using ADK endpoint. Please refresh the page (Ctrl+F5 to clear cache).');
            return;
        }

        console.log(`🔌 Connecting to ADK WebSocket: ${WS_URL}`);
        console.log('✅ Using ADK endpoint (live-speech-rag-adk)');
        console.log('⚠️ If you see errors from speech-to-speech route, clear browser cache (Ctrl+F5)');
        ws = new WebSocket(WS_URL);

        ws.onopen = () => {
            console.log('✅ ADK WebSocket connected');
            isConnecting = false;
            reconnectAttempts = 0;
            updateConnectionStatus('connected');
            updateRecordingStatus('ready', 'Ready to speak');

            // ADK automatically starts session on connection, no need to send start message
        };

        ws.onmessage = async (event) => {
            try {
                // ADK sends binary audio directly and JSON events as text
                // Handle binary audio data (PCM audio from ADK)
                if (event.data instanceof Blob || event.data instanceof ArrayBuffer) {
                    console.log('🔊 Received binary audio from ADK:', event.data.byteLength || event.data.size, 'bytes');
                    await handleAudioResponse(event.data);
                    return;
                }

                // Handle JSON messages (ADK events)
                if (typeof event.data === 'string') {
                    try {
                        const data = JSON.parse(event.data);
                        // Only log to console, don't display raw JSON in UI
                        console.log('📨 ADK event received:', data.type || 'unknown', Object.keys(data));
                        await handleWebSocketMessage(data);
                    } catch (parseError) {
                        // If it's not JSON, might be plain text - only display if it looks like actual text
                        const trimmedData = event.data.trim();
                        if (trimmedData && !trimmedData.startsWith('{') && !trimmedData.startsWith('[')) {
                            // Only display if it's not JSON-like
                            console.log('📝 Received text (non-JSON):', trimmedData.substring(0, 100));
                            updateStreamingMessage(trimmedData);
                        }
                    }
                }
            } catch (error) {
                console.error('❌ Error handling ADK WebSocket message:', error);
            }
        };

        ws.onerror = (error) => {
            console.error('❌ WebSocket error:', error);
            updateConnectionStatus('error');
        };

        ws.onclose = (event) => {
            console.log('⚠️ WebSocket closed:', event.code, event.reason);
            isConnecting = false;
            updateConnectionStatus('disconnected');

            // Attempt reconnection
            if (reconnectAttempts < maxReconnectAttempts) {
                reconnectAttempts++;
                setTimeout(() => {
                    connectWebSocket();
                }, 2000 * reconnectAttempts);
            }
        };
    } catch (error) {
        console.error('❌ WebSocket connection error:', error);
        isConnecting = false;
        updateConnectionStatus('error');
    }
}

// Start Session - Not needed for ADK (auto-starts on connection)
// Kept for backward compatibility if needed
function startSession() {
    // ADK automatically starts session on connection
    // No need to send start message
    console.log('✅ ADK session auto-started on connection');
}

// usePyAudioMode is declared at top level - no need to redeclare

// Start Recording - Using AudioWorklet (like bidi-demo)
async function startRecording() {
    if (isRecording) {
        console.warn('⚠️ Already recording');
        return;
    }

    if (!ws || ws.readyState !== WebSocket.OPEN) {
        console.error('❌ WebSocket not connected');
        updateRecordingStatus('error', 'Not connected');
        return;
    }

    try {
        // Check if we're on HTTP (getUserMedia requires HTTPS)
        const isSecure = window.location.protocol === 'https:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';

        if (!isSecure) {
            const errorMsg = 'Microphone access requires HTTPS. Please access the site via HTTPS.\n\n' +
                'Current URL: ' + window.location.href + '\n\n' +
                'For development, you can use localhost which works over HTTP.';
            console.error('❌', errorMsg);
            alert('⚠️ Microphone Access Required\n\n' +
                'Microphone access requires HTTPS for security.\n\n' +
                'Please:\n' +
                '1. Access the site via HTTPS (https://...)\n' +
                '2. Or use localhost for development\n\n' +
                'Current: ' + window.location.protocol + '//' + window.location.host);
            updateRecordingStatus('error', 'HTTPS required');
            return;
        }

        // Load AudioWorklet module if not loaded
        if (!audioRecorderModule) {
            audioRecorderModule = await import('./audio-recorder.js');
        }

        // Start AudioWorklet recorder
        const [node, context, stream] = await audioRecorderModule.startAudioRecorderWorklet(
            audioRecorderHandler
        );

        audioRecorderNode = node;
        audioRecorderContext = context;
        micStream = stream;

        isRecording = true;
        micButton.classList.add('recording');
        if (micLabel) micLabel.textContent = 'Click to Stop';
        updateRecordingStatus('recording', '🎤 Speaking...');

        // Add visual feedback message in chat
        const audioCaptureMsg = addMessage('user-audio', '🎤 Listening... Speak naturally', { isPlaceholder: true });
        window.currentAudioCaptureMsg = audioCaptureMsg;

        // Show recording indicator
        addRecordingIndicator();

        console.log('✅ AudioWorklet recording started');
    } catch (error) {
        console.error('❌ Error starting AudioWorklet recording:', error);

        // Check if it's an HTTPS error
        if (error.message && error.message.includes('HTTPS')) {
            alert('⚠️ Microphone Access Required\n\n' +
                'Microphone access requires HTTPS for security.\n\n' +
                'Please access the site via HTTPS:\n' +
                'https://' + window.location.host + window.location.pathname);
        } else if (error.message && error.message.includes('not supported')) {
            alert('⚠️ Browser Not Supported\n\n' +
                'Your browser does not support microphone access.\n\n' +
                'Please use:\n' +
                '- Chrome (recommended)\n' +
                '- Edge\n' +
                '- Firefox');
        } else {
            alert('❌ Microphone Error\n\n' +
                'Could not access microphone.\n\n' +
                'Error: ' + error.message + '\n\n' +
                'Please check:\n' +
                '1. Microphone permissions are granted\n' +
                '2. Browser supports microphone access\n' +
                '3. Site is accessed via HTTPS');
        }

        isRecording = false;
        micButton.classList.remove('recording');
        if (micLabel) micLabel.textContent = 'Click to Speak';
        updateRecordingStatus('error', 'Recording error');
    }
}

// Audio recorder handler - receives PCM data from AudioWorklet
function audioRecorderHandler(pcmData) {
    if (ws && ws.readyState === WebSocket.OPEN && isRecording) {
        // Send PCM data directly as binary (no conversion needed)
        ws.send(pcmData);
        console.log(`[CLIENT TO AGENT] Sent PCM audio chunk: ${pcmData.byteLength} bytes`);
    }
}

// Stop Recording - Using AudioWorklet
function stopRecording() {
    if (!isRecording) {
        return;
    }

    isRecording = false;
    micButton.classList.remove('recording');
    if (micLabel) micLabel.textContent = 'Click to Speak';
    if (micLabel) micLabel.textContent = 'Click to Speak';
    updateRecordingStatus('processing', 'Processing...');

    // Set Thinking state (reset)
    isThinking = false;
    isWaitingForDelay = false;
    responseBufferQueue = [];
    isWaitingForDelay = false;
    responseBufferQueue = [];
    isWaitingForDelay = false;
    responseBufferQueue = [];

    // Stop AudioWorklet recorder
    if (audioRecorderModule && micStream) {
        audioRecorderModule.stopMicrophone(micStream);
        micStream = null;
    }

    // Disconnect AudioWorklet node
    if (audioRecorderNode) {
        try {
            audioRecorderNode.disconnect();
        } catch (e) {
            console.warn('Error disconnecting AudioWorklet node:', e);
        }
        audioRecorderNode = null;
    }

    // Close AudioContext
    if (audioRecorderContext && audioRecorderContext.state !== 'closed') {
        audioRecorderContext.close().catch(e => {
            console.warn('Error closing AudioContext:', e);
        });
        audioRecorderContext = null;
    }

    // Update the audio capture message to show it was sent
    if (window.currentAudioCaptureMsg) {
        const msgElement = document.getElementById(window.currentAudioCaptureMsg);
        if (msgElement) {
            const textDiv = msgElement.querySelector('.message-text');
            if (textDiv) {
                textDiv.textContent = '🎤 Audio sent - processing...';
            }
        }
        window.currentAudioCaptureMsg = null;
    }

    // Remove recording indicator
    removeRecordingIndicator();

    // Set timeout to clear "Processing..." if no response after 30 seconds
    if (window.processingTimeout) {
        clearTimeout(window.processingTimeout);
    }
    window.processingTimeout = setTimeout(() => {
        console.warn('⚠️ No response received after 30 seconds, clearing processing status');
        updateRecordingStatus('ready', 'Ready to speak');
        addMessage('assistant', 'No response received. Please try again.');
    }, 30000); // 30 second timeout

    console.log('🛑 AudioWorklet recording stopped');
}

// sendAudioChunk is no longer needed - audio is sent directly from audioRecorderHandler
// Keeping for backward compatibility but it won't be called
function sendAudioChunk(audioBlob, isFinal = false) {
    console.warn('⚠️ sendAudioChunk called but AudioWorklet handles audio directly');
}

// Handle WebSocket Messages - ADK Event Format
async function handleWebSocketMessage(adkEvent) {
    // ADK sends events as JSON with various event types
    // Based on bidi-demo implementation

    console.log('📨 Processing ADK event:', {
        hasContent: !!adkEvent.content,
        hasParts: !!(adkEvent.content && adkEvent.content.parts),
        hasInputTranscription: !!adkEvent.inputTranscription,
        hasOutputTranscription: !!adkEvent.outputTranscription,
        turnComplete: adkEvent.turnComplete,
        interrupted: adkEvent.interrupted
    });

    // Handle input transcription (user's spoken words)
    if (adkEvent.inputTranscription && adkEvent.inputTranscription.text) {
        const transcriptionText = adkEvent.inputTranscription.text;
        const isFinished = adkEvent.inputTranscription.finished;

        // Update the user audio message with transcription
        if (window.currentAudioCaptureMsg) {
            const msgElement = document.getElementById(window.currentAudioCaptureMsg);
            if (msgElement) {
                const textDiv = msgElement.querySelector('.message-text');
                if (textDiv) {
                    if (isFinished) {
                        textDiv.textContent = transcriptionText;
                        textDiv.style.color = ''; // Reset color
                        window.currentAudioCaptureMsg = null; // Clear after final transcription
                    } else {
                        textDiv.textContent = transcriptionText + '...';
                    }
                }
            }
        }

        console.log(`📝 Input transcription: "${transcriptionText}" (finished: ${isFinished})`);
    }

    // Handle output transcription (model's spoken words)
    // Following bidi-demo: This is the primary source of text to display
    if (adkEvent.outputTranscription && adkEvent.outputTranscription.text) {
        const transcriptionText = adkEvent.outputTranscription.text.trim();
        if (!transcriptionText) return;

        const isFinished = adkEvent.outputTranscription.finished;
        window.hasSeenTranscriptionThisTurn = true; // Mark that we are using transcription

        // Update or create assistant message with transcription
        if (!window.activeAssistantMessageId) {
            window.activeAssistantMessageId = addMessage('assistant', transcriptionText + (isFinished ? '' : '...'), { isPlaceholder: false });
        } else {
            const msgElement = document.getElementById(window.activeAssistantMessageId);
            if (msgElement) {
                const textDiv = msgElement.querySelector('.message-text');
                if (textDiv) {
                    textDiv.textContent = transcriptionText + (isFinished ? '' : '...');
                }
            } else {
                // Re-create if missing
                window.activeAssistantMessageId = addMessage('assistant', transcriptionText + (isFinished ? '' : '...'), { isPlaceholder: false });
            }
        }

        console.log(`📝 Output transcription: "${transcriptionText}" (finished: ${isFinished})`);
        return;
    }

    // Handle content events (text or audio) - ADK format: content.parts[]
    if (adkEvent.content && adkEvent.content.parts) {
        const parts = adkEvent.content.parts;

        for (const part of parts) {
            // Handle audio data (PCM audio from ADK)
            if (part.inlineData) {
                const mimeType = part.inlineData.mimeType;
                const data = part.inlineData.data; // Base64 encoded audio

                if (mimeType && mimeType.startsWith("audio/pcm")) {
                    // ADK sends PCM audio as base64 in inlineData.data
                    console.log(`🔊 Received PCM audio chunk: ${data ? data.length : 0} chars (base64)`);

                    // Check if AudioPlayer is available
                    if (!audioPlayerNode || !audioPlayerContext) {
                        console.warn('⚠️ AudioWorklet not initialized yet, attempting to initialize now...');
                        // Try to initialize AudioPlayer if not already done
                        try {
                            if (!audioPlayerModule) {
                                audioPlayerModule = await import('/audio-player.js');
                            }
                            const [node, ctx] = await audioPlayerModule.startAudioPlayerWorklet();
                            audioPlayerNode = node;
                            audioPlayerContext = ctx;
                            console.log('✅ AudioPlayer Worklet initialized on-demand');
                        } catch (initError) {
                            console.error('❌ Failed to initialize AudioPlayer on-demand:', initError);
                            // Fallback to queue-based playback
                            if (data) {
                                queueAudioChunk(data, nextAudioSequence);
                                nextAudioSequence++;
                            }
                            return; // Skip this chunk
                        }
                    }

                    if (data && audioPlayerNode && audioPlayerContext) {
                        // Use AudioWorklet for smooth playback (no gaps)
                        try {
                            // Ensure AudioContext is running (resume if suspended)
                            // This ensures audio plays through device default output
                            if (audioPlayerContext.state === 'suspended') {
                                console.log('⏸️ AudioContext suspended, resuming to enable device audio...');
                                try {
                                    await audioPlayerContext.resume();
                                    console.log('✅ AudioContext resumed - device audio enabled, state:', audioPlayerContext.state);
                                } catch (e) {
                                    console.warn('⚠️ Could not resume AudioContext (may need user interaction):', e.message);
                                }
                            }

                            // Verify AudioContext is actually running
                            if (audioPlayerContext.state !== 'running') {
                                console.warn(`⚠️ AudioContext state is ${audioPlayerContext.state}, not running. Audio may not play through device.`);
                                console.warn('   User interaction may be required to enable device audio output.');
                            } else {
                                console.log('✅ AudioContext running - ready to play through device audio');
                            }

                            // Decode base64 to ArrayBuffer (Int16 PCM)
                            const pcmBuffer = base64ToArrayBuffer(data);

                            const playAudioChunk = async (chunkBuffer) => {
                                // Check if AudioContext is running
                                if (audioPlayerContext.state === 'suspended') {
                                    try { await audioPlayerContext.resume(); } catch (e) { }
                                }
                                audioPlayerNode.port.postMessage(chunkBuffer);
                            };

                            // Direct playback - no delay
                            await playAudioChunk(pcmBuffer);
                        } catch (error) {
                            console.error('❌ Error sending audio to AudioWorklet:', error);
                            console.error('   Error details:', error.message);
                            // Fallback to queue-based playback
                            queueAudioChunk(data, nextAudioSequence);
                            nextAudioSequence++;
                        }
                    } else if (data) {
                        // Fallback: queue for playback if AudioWorklet not available
                        console.warn('⚠️ AudioWorklet not available, using fallback playback');
                        queueAudioChunk(data, nextAudioSequence);
                        nextAudioSequence++;
                    }
                } else {
                    console.log(`🔊 Received audio with mimeType: ${mimeType}`);
                }
            }

            // Handle text content (only if we don't have transcription)
            // Following bidi-demo: transcription is preferred. 
            // We only use part.text if we haven't seen a transcription yet for this turn.
            if (part.text && !window.hasSeenTranscriptionThisTurn) {
                const textContent = part.text.trim();
                if (!textContent) continue;

                console.log(`💬 Received text part (fallback): "${textContent}"`);

                if (!window.activeAssistantMessageId) {
                    window.activeAssistantMessageId = addMessage('assistant', textContent, { isPlaceholder: false });
                } else {
                    const msgElement = document.getElementById(window.activeAssistantMessageId);
                    if (msgElement) {
                        const textDiv = msgElement.querySelector('.message-text');
                        if (textDiv) {
                            const existingText = textDiv.textContent || '';
                            if (!existingText.includes(textContent)) {
                                textDiv.textContent = existingText + (existingText ? ' ' : '') + textContent;
                            }
                        }
                    }
                }
            }
        }
    }

    // Handle turn complete
    if (adkEvent.turnComplete === true) {
        console.log('✅ Turn complete');
        window.activeAssistantMessageId = null;
        window.hasSeenTranscriptionThisTurn = false; // Reset for next turn
        updateRecordingStatus('ready', 'Ready to speak');

        // Clear processing timeout
        if (window.processingTimeout) {
            clearTimeout(window.processingTimeout);
            window.processingTimeout = null;
        }
    }

    // Handle interrupted
    if (adkEvent.interrupted === true) {
        console.log('⚠️ Turn interrupted');
        window.activeAssistantMessageId = null; // Important: Clear to avoid appending to interrupted message
        window.hasSeenTranscriptionThisTurn = false;
        // Stop any playing audio (AudioWorklet)
        if (audioPlayerNode) {
            audioPlayerNode.port.postMessage({ command: 'endOfAudio' });
        }
        // Stop any playing audio (fallback)
        if (currentAudioElement) {
            currentAudioElement.pause();
            currentAudioElement = null;
        }
        isPlayingAudio = false;
    }

    // Check for text content in ADK events (legacy format) - REMOVED
    // This was causing raw JSON to be displayed. We now only use:
    // 1. outputTranscription.text (for AI spoken words)
    // 2. content.parts[].text (for text content)
    // Both are handled above, so this legacy handler is no longer needed

    // Handle tool calls (RAG) - ADK format
    if (adkEvent.toolCall || adkEvent.tool_call) {
        const toolCall = adkEvent.toolCall || adkEvent.tool_call;
        console.log('🔍 ADK RAG tool call:', toolCall);
        // Optionally show user that RAG is being used
        if (toolCall.name === 'search_knowledge_base') {
            const query = toolCall.args?.query || toolCall.arguments?.query || '';
            if (query) {
                console.log('📚 Searching knowledge base for:', query);
            }
        }
    }

    // Handle errors from ADK
    if (adkEvent.error || adkEvent.type === 'error') {
        const errorMsg = adkEvent.error || adkEvent.message || 'Unknown error';
        console.error('❌ ADK error:', errorMsg);
        updateRecordingStatus('error', 'Error: ' + errorMsg);
        addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
    }

    // Legacy message types for backward compatibility (if needed)
    if (adkEvent.type === 'session_started') {
        sessionId = adkEvent.session_id;
        updateRecordingStatus('ready', 'Ready to speak');
        console.log('✅ Session started:', sessionId);
    }
}

// Handle Binary Audio Response
async function handleAudioResponse(audioData) {
    // Convert to base64 and queue
    if (audioData instanceof Blob) {
        const arrayBuffer = await audioData.arrayBuffer();
        const base64 = btoa(
            new Uint8Array(arrayBuffer)
                .reduce((data, byte) => data + String.fromCharCode(byte), '')
        );
        queueAudioChunk(base64, nextAudioSequence);
    }
}

// Queue Audio Chunk
function queueAudioChunk(audioBase64, sequence) {
    audioQueue.set(sequence, audioBase64);
    tryPlayNextAudioChunk();
}

// Play Next Audio Chunk
function tryPlayNextAudioChunk() {
    if (isPlayingAudio) {
        return;
    }

    const audioBase64 = audioQueue.get(nextAudioSequence);
    if (!audioBase64) {
        return;
    }

    isPlayingAudio = true;
    audioQueue.delete(nextAudioSequence);
    nextAudioSequence++;

    playAudioChunk(audioBase64);
}

// OPTIMIZED: Pre-buffer next audio chunk while current is playing
let nextAudioBlob = null;
let nextAudioUrl = null;

// Decode Base64 data to ArrayBuffer
// Handles both standard base64 and base64url encoding (like bidi-demo)
// Returns ArrayBuffer containing Int16 PCM data (for AudioWorklet)
function base64ToArrayBuffer(base64) {
    // Convert base64url to standard base64
    // Replace URL-safe characters: - with +, _ with /
    let standardBase64 = base64.replace(/-/g, '+').replace(/_/g, '/');

    // Add padding if needed
    while (standardBase64.length % 4) {
        standardBase64 += '=';
    }

    try {
        const binaryString = window.atob(standardBase64);
        const len = binaryString.length;
        const bytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            bytes[i] = binaryString.charCodeAt(i);
        }
        // Return ArrayBuffer (AudioWorklet expects ArrayBuffer with Int16 data)
        return bytes.buffer;
    } catch (error) {
        console.error('Base64 decode error:', error, 'Input length:', base64.length, 'First 50 chars:', base64.substring(0, 50));
        throw error;
    }
}

// Play Audio Chunk (Fallback - only used if AudioWorklet not available)
function playAudioChunk(audioBase64) {
    try {
        // Decode base64 (handles both standard and base64url)
        // For fallback, we need Uint8Array, not ArrayBuffer
        const standardBase64 = audioBase64.replace(/-/g, '+').replace(/_/g, '/');
        let paddedBase64 = standardBase64;
        while (paddedBase64.length % 4) {
            paddedBase64 += '=';
        }
        const binaryString = window.atob(paddedBase64);
        const len = binaryString.length;
        const audioBytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            audioBytes[i] = binaryString.charCodeAt(i);
        }

        // ADK sends PCM audio as base64 - need to convert to WAV format for HTML5 Audio
        // Check if this is raw PCM (no header) or already formatted
        let audioType = 'audio/wav';
        let audioData = audioBytes;

        // Check for WAV header (RIFF)
        const hasWavHeader = len >= 4 &&
            audioBytes[0] === 0x52 && audioBytes[1] === 0x49 &&
            audioBytes[2] === 0x46 && audioBytes[3] === 0x46;

        // Check for OGG header
        const hasOggHeader = len >= 4 &&
            audioBytes[0] === 0x4F && audioBytes[1] === 0x67 &&
            audioBytes[2] === 0x67 && audioBytes[3] === 0x53;

        if (hasOggHeader) {
            audioType = 'audio/ogg';
        } else if (!hasWavHeader) {
            // Raw PCM data - convert to WAV format
            // ADK sends 16kHz, 16-bit, mono PCM
            const sampleRate = 16000;
            const numChannels = 1;
            const bitsPerSample = 16;
            const dataLength = len;
            const fileSize = 36 + dataLength;

            // Create WAV header
            const wavHeader = new ArrayBuffer(44);
            const view = new DataView(wavHeader);

            // RIFF header
            view.setUint8(0, 0x52); // 'R'
            view.setUint8(1, 0x49); // 'I'
            view.setUint8(2, 0x46); // 'F'
            view.setUint8(3, 0x46); // 'F'
            view.setUint32(4, fileSize, true);
            view.setUint8(8, 0x57); // 'W'
            view.setUint8(9, 0x41); // 'A'
            view.setUint8(10, 0x56); // 'V'
            view.setUint8(11, 0x45); // 'E'

            // fmt chunk
            view.setUint8(12, 0x66); // 'f'
            view.setUint8(13, 0x6D); // 'm'
            view.setUint8(14, 0x74); // 't'
            view.setUint8(15, 0x20); // ' '
            view.setUint32(16, 16, true); // fmt chunk size
            view.setUint16(20, 1, true); // audio format (PCM)
            view.setUint16(22, numChannels, true);
            view.setUint32(24, sampleRate, true);
            view.setUint32(28, sampleRate * numChannels * bitsPerSample / 8, true); // byte rate
            view.setUint16(32, numChannels * bitsPerSample / 8, true); // block align
            view.setUint16(34, bitsPerSample, true);

            // data chunk
            view.setUint8(36, 0x64); // 'd'
            view.setUint8(37, 0x61); // 'a'
            view.setUint8(38, 0x74); // 't'
            view.setUint8(39, 0x61); // 'a'
            view.setUint32(40, dataLength, true);

            // Combine header + PCM data
            const wavFile = new Uint8Array(wavHeader.byteLength + audioBytes.length);
            wavFile.set(new Uint8Array(wavHeader), 0);
            wavFile.set(audioBytes, wavHeader.byteLength);
            audioData = wavFile;
        }

        // OPTIMIZED: Reuse blob URL if available (from pre-buffering)
        let audioUrl;
        if (nextAudioUrl && nextAudioBlob) {
            audioUrl = nextAudioUrl;
            nextAudioUrl = null;
            nextAudioBlob = null;
        } else {
            const blob = new Blob([audioData], { type: audioType });
            audioUrl = URL.createObjectURL(blob);
        }

        const audioElement = new Audio(audioUrl);
        currentAudioElement = audioElement;

        // OPTIMIZED: Pre-buffer next chunk while current is playing
        const nextChunkBase64 = audioQueue.get(nextAudioSequence);
        if (nextChunkBase64) {
            preBufferNextAudio(nextChunkBase64);
        }

        // Update status while playing
        updateRecordingStatus('listening', 'Playing response...');

        // OPTIMIZED: Use single event handler for cleanup
        const cleanup = () => {
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
            isPlayingAudio = false;
            updateRecordingStatus('ready', 'Ready to speak');
            tryPlayNextAudioChunk();
        };

        audioElement.addEventListener('ended', cleanup, { once: true });
        audioElement.addEventListener('error', (e) => {
            console.error('Audio play error:', e);
            cleanup();
        }, { once: true });

        // OPTIMIZED: Start playback immediately (no delay)
        audioElement.play().catch(error => {
            console.error('Audio play failed:', error);
            cleanup();
            currentAudioElement = null;
            isPlayingAudio = false;
            updateRecordingStatus('ready', 'Ready to speak');
            tryPlayNextAudioChunk();
        });

    } catch (error) {
        console.error('Error playing audio:', error);
        isPlayingAudio = false;
        updateRecordingStatus('ready', 'Ready to speak');
        tryPlayNextAudioChunk();
    }
}

// OPTIMIZED: Pre-buffer next audio chunk for seamless playback
function preBufferNextAudio(audioBase64) {
    try {
        // Decode base64 (for fallback playback, we need Uint8Array)
        const standardBase64 = audioBase64.replace(/-/g, '+').replace(/_/g, '/');
        let paddedBase64 = standardBase64;
        while (paddedBase64.length % 4) {
            paddedBase64 += '=';
        }
        const binaryString = window.atob(paddedBase64);
        const len = binaryString.length;
        const audioBytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            audioBytes[i] = binaryString.charCodeAt(i);
        }

        // Detect format
        let audioType = 'audio/mpeg';
        if (len >= 4) {
            if (audioBytes[0] === 0x52 && audioBytes[1] === 0x49 &&
                audioBytes[2] === 0x46 && audioBytes[3] === 0x46) {
                audioType = 'audio/wav';
            } else if (audioBytes[0] === 0x4F && audioBytes[1] === 0x67 &&
                audioBytes[2] === 0x67 && audioBytes[3] === 0x53) {
                audioType = 'audio/ogg';
            }
        }

        nextAudioBlob = new Blob([audioBytes], { type: audioType });
        nextAudioUrl = URL.createObjectURL(nextAudioBlob);

        // Pre-load the audio
        const preloadAudio = new Audio(nextAudioUrl);
        preloadAudio.preload = 'auto';
    } catch (error) {
        // Silent fail - pre-buffering is optional
    }
}

// Add Message
let streamingMessageElement = null;
let currentStreamingMessage = null;

function addMessage(role, content, options = {}) {
    const messageId = `msg_${Date.now()}_${Math.random()}`;
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    messageDiv.id = messageId;

    if (options.isPlaceholder) {
        messageDiv.dataset.placeholder = 'true';
    }

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const textDiv = document.createElement('div');
    textDiv.className = 'message-text';
    textDiv.textContent = content;
    contentDiv.appendChild(textDiv);

    messageDiv.appendChild(contentDiv);
    chatContainer.appendChild(messageDiv);

    // Remove welcome message
    const welcomeMsg = chatContainer.querySelector('.welcome-message');
    if (welcomeMsg) {
        welcomeMsg.remove();
    }

    scrollToBottom();
    return messageId;
}

// Update Streaming Message
function updateStreamingMessage(chunk) {
    if (!streamingMessageElement) {
        // Remove typing indicator
        const typing = chatContainer.querySelector('.typing-indicator');
        if (typing) {
            typing.parentElement.remove();
        }

        // Create new streaming message
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message assistant';
        messageDiv.id = 'streaming_message';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';

        const textDiv = document.createElement('div');
        textDiv.className = 'message-text';
        contentDiv.appendChild(textDiv);

        messageDiv.appendChild(contentDiv);
        chatContainer.appendChild(messageDiv);

        streamingMessageElement = messageDiv;
        currentStreamingMessage = textDiv;

        // Remove welcome message
        const welcomeMsg = chatContainer.querySelector('.welcome-message');
        if (welcomeMsg) {
            welcomeMsg.remove();
        }
    }

    if (currentStreamingMessage) {
        currentStreamingMessage.textContent = (currentStreamingMessage.textContent || '') + chunk;
        scrollToBottom();
    }
}

// Finalize Streaming Message
function finalizeStreamingMessage(data) {
    if (streamingMessageElement) {
        const textDiv = streamingMessageElement.querySelector('.message-text');
        if (textDiv && data.text) {
            textDiv.textContent = data.text;
        }

        // Update conversation history
        if (data.text) {
            conversationHistory.push({ role: 'assistant', content: data.text });
        }

        streamingMessageElement.id = `msg_${Date.now()}_${Math.random()}`;
        streamingMessageElement = null;
        currentStreamingMessage = null;
    }
}

// Add Recording Indicator
function addRecordingIndicator() {
    // Remove any existing indicator first
    removeRecordingIndicator();

    const indicator = document.createElement('div');
    indicator.className = 'message user-audio recording-indicator';
    indicator.id = 'recording_indicator';

    const content = document.createElement('div');
    content.className = 'message-content';
    content.innerHTML = '<div class="audio-visualizer">' +
        '<div class="audio-bar"></div><div class="audio-bar"></div>' +
        '<div class="audio-bar"></div><div class="audio-bar"></div>' +
        '<div class="audio-bar"></div></div>' +
        '<div class="recording-text">🎤 Audio being captured...</div>';

    indicator.appendChild(content);
    chatContainer.appendChild(indicator);
    scrollToBottom();

    // Animate the indicator
    if (window.recordingIndicatorInterval) {
        clearInterval(window.recordingIndicatorInterval);
    }
    window.recordingIndicatorInterval = setInterval(() => {
        const bars = indicator.querySelectorAll('.audio-bar');
        bars.forEach((bar, index) => {
            const height = 20 + Math.random() * 30;
            bar.style.height = height + 'px';
            bar.style.opacity = 0.6 + Math.random() * 0.4;
        });
    }, 100);
}

// Remove Recording Indicator
function removeRecordingIndicator() {
    const indicator = document.getElementById('recording_indicator');
    if (indicator) {
        indicator.remove();
    }
    // Clear animation interval
    if (window.recordingIndicatorInterval) {
        clearInterval(window.recordingIndicatorInterval);
        window.recordingIndicatorInterval = null;
    }
}

// Update Recording Status
function updateRecordingStatus(status, text) {
    statusIndicator.className = 'status-indicator';
    statusText.textContent = text;

    switch (status) {
        case 'ready':
            statusIndicator.classList.add('ready');
            break;
        case 'recording':
            statusIndicator.classList.add('recording');
            break;
        case 'listening':
            statusIndicator.classList.add('listening');
            break;
        case 'processing':
            statusIndicator.classList.add('processing');
            break;
        case 'error':
            statusIndicator.style.background = 'var(--danger-color)';
            break;
    }
}

// Update Connection Status
function updateConnectionStatus(status) {
    const statusDot = connectionStatus.querySelector('.status-dot');
    const statusText = connectionStatus.querySelector('.status-text');

    statusDot.className = 'status-dot';

    switch (status) {
        case 'connected':
            statusDot.classList.add('connected');
            statusText.textContent = 'Connected';
            break;
        case 'disconnected':
            statusDot.classList.add('disconnected');
            statusText.textContent = 'Disconnected';
            break;
        case 'error':
            statusDot.classList.add('disconnected');
            statusText.textContent = 'Connection Error';
            break;
        case 'connecting':
            statusText.textContent = 'Connecting...';
            break;
    }
}

// Clear Chat
function clearChat() {
    if (confirm('Clear chat history?')) {
        chatContainer.innerHTML = `
            <div class="welcome-message">
                <h2>Welcome! 👋</h2>
                <p>I can help you with:</p>
                <ul>
                    <li>Finding doctors and booking appointments</li>
                    <li>Hospital information and services</li>
                    <li>Lab tests and reports</li>
                    <li>Pharmacy and medicines</li>
                    <li>Billing and insurance</li>
                    <li>Emergency assistance</li>
                </ul>
                <p class="hint">Click the microphone button to start speaking. Click again to stop. AI will respond when you pause.</p>
                <p class="hint" style="font-size: 0.85em; color: #666; margin-top: 5px;">💡 Tip: Use headphones to avoid feedback</p>
            </div>
        `;
        sessionId = null;
        conversationHistory = [];
        streamingMessageElement = null;
        currentStreamingMessage = null;
        audioQueue.clear();
        nextAudioSequence = 1;
    }
}

// Scroll to Bottom
function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

