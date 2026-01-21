// Configuration - Multi-Agent System (BankBazaar)
// Reusing proven logic from speech-app.js and bidi-demo for robust audio and response handling
const hostname = window.location.hostname || 'localhost';
const port = window.location.port || (window.location.protocol === 'https:' ? '443' : '8000');
const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const wsHost = port ? `${hostname}:${port}` : hostname;

// Use window.AGENT_ID to determine route
const agentId = window.AGENT_ID || 'default';
const WS_URL = `${protocol}//${wsHost}/api/v1/ws/agents/${agentId}`;

console.log('═══════════════════════════════════════');
console.log('🚀 BankBazaar Voice Agent - Configuration');
console.log('═══════════════════════════════════════');
console.log('🔧 WebSocket URL:', WS_URL);
console.log('🤖 Agent ID:', agentId);

// State
let ws = null;
let isConnecting = false;
let reconnectAttempts = 0;
const maxReconnectAttempts = 5;

// Audio Recording State
let audioRecorderModule = null;
let audioRecorderNode = null;
let audioRecorderContext = null;
let micStream = null;
let isRecording = false;

// Audio Playback State
let audioPlayerNode = null;
let audioPlayerContext = null;
let audioPlayerModule = null;

// UI Elements
const micButton = document.getElementById('micButton');
const micStatus = document.getElementById('micStatus');
const micLabel = document.querySelector('.mic-label');
const statusIndicator = document.querySelector('.status-indicator');
const statusText = document.querySelector('.status-text');
const chatContainer = document.getElementById('chatContainer');
const connectionStatus = document.getElementById('connectionStatus');
const permissionPopup = document.getElementById('permissionPopup');
const micPermissionStatus = document.getElementById('micPermissionStatus');
const micStatusText = document.getElementById('micStatusText');
const audioPermissionStatus = document.getElementById('audioPermissionStatus');
const audioStatusText = document.getElementById('audioStatusText');
const clearBtn = document.getElementById('clearBtn');

// Streaming Message State
window.activeAssistantMessageId = null;
window.activeTranscriptionMessageId = null;
window.inputTranscriptionFinished = false;

// Helper function to clean spaces between CJK characters
function cleanCJKSpaces(text) {
    const cjkPattern = /[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u4e00-\u9faf\uff00-\uffef]/;
    return text.replace(/(\S)\s+(?=\S)/g, (match, char1) => {
        const nextCharMatch = text.match(new RegExp(char1 + '\\s+(.)', 'g'));
        if (nextCharMatch && nextCharMatch.length > 0) {
            const char2 = nextCharMatch[0].slice(-1);
            if (cjkPattern.test(char1) && cjkPattern.test(char2)) {
                return char1;
            }
        }
        return match;
    });
}

// Initialize
document.addEventListener('DOMContentLoaded', async () => {
    setupEventListeners();
    setupPermissionPopup();
    updateConnectionStatus('connecting');
    showPermissionPopup();

    try {
        if (!audioPlayerModule) {
            const audioPlayerPath = '/audio-player.js';
            audioPlayerModule = await import(audioPlayerPath);
            const [node, ctx] = await audioPlayerModule.startAudioPlayerWorklet();
            audioPlayerNode = node;
            audioPlayerContext = ctx;
            console.log('✅ AudioPlayer Worklet initialized');
            updateAudioPermissionStatus();
        }
    } catch (error) {
        console.error('❌ Failed to initialize AudioPlayer Worklet:', error);
    }

    await requestMicrophoneAccess();
    connectWebSocket();

    // Auto-resume audio on interaction
    const enableAudioOnInteraction = async () => {
        if (audioPlayerContext && audioPlayerContext.state === 'suspended') {
            try {
                await audioPlayerContext.resume();
                updateAudioPermissionStatus();
                checkAndHidePermissionPopup();
            } catch (e) {
                console.warn('⚠️ Could not resume AudioContext:', e);
            }
        }
    };

    document.addEventListener('click', enableAudioOnInteraction, { once: true });
    document.addEventListener('touchstart', enableAudioOnInteraction, { once: true });
    if (micButton) micButton.addEventListener('click', enableAudioOnInteraction, { once: true });
});

function setupEventListeners() {
    micButton.addEventListener('click', (e) => {
        e.preventDefault();
        if (isRecording) {
            stopRecording();
        } else {
            startRecording();
        }
    });

    if (clearBtn) {
        clearBtn.addEventListener('click', clearChat);
    }
}

async function requestMicrophoneAccess() {
    try {
        if (audioRecorderContext) {
            try {
                if (audioRecorderNode) audioRecorderNode.disconnect();
                if (audioRecorderContext.state !== 'closed') await audioRecorderContext.close();
            } catch (e) { }
            audioRecorderNode = null;
            audioRecorderContext = null;
        }

        if (micStream) {
            micStream.getTracks().forEach(track => track.stop());
            micStream = null;
        }

        if (!audioRecorderModule) {
            audioRecorderModule = await import('/audio-recorder.js');
        }

        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            stream.getTracks().forEach(track => track.stop());
            updateMicPermissionStatus('granted');
        } catch (e) {
            updateMicPermissionStatus('denied');
        }

        updateRecordingStatus('ready', 'Ready to speak');
    } catch (error) {
        console.error('❌ Error loading AudioWorklet:', error);
        updateRecordingStatus('error', 'Audio setup failed');
        micButton.disabled = true;
        micButton.classList.add('disabled');
    }
}

function connectWebSocket() {
    if (ws && ws.readyState === WebSocket.OPEN) return;
    if (isConnecting) return;

    isConnecting = true;
    updateConnectionStatus('connecting');

    try {
        ws = new WebSocket(WS_URL);

        ws.onopen = () => {
            console.log('✅ WebSocket connected');
            isConnecting = false;
            reconnectAttempts = 0;
            updateConnectionStatus('connected');
            updateRecordingStatus('ready', 'Ready to speak');
        };

        ws.onmessage = async (event) => {
            try {
                if (typeof event.data === 'string') {
                    const data = JSON.parse(event.data);
                    await handleWebSocketMessage(data);
                }
            } catch (error) {
                console.error('❌ Error handling message:', error);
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

async function startRecording() {
    if (isRecording) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
        updateRecordingStatus('error', 'Not connected');
        return;
    }

    try {
        if (!audioRecorderModule) {
            audioRecorderModule = await import('/audio-recorder.js');
        }

        const [node, context, stream] = await audioRecorderModule.startAudioRecorderWorklet(
            audioRecorderHandler
        );

        audioRecorderNode = node;
        audioRecorderContext = context;
        micStream = stream;

        if (audioPlayerContext && audioPlayerContext.state === 'suspended') {
            try { await audioPlayerContext.resume(); } catch (e) { }
        }

        isRecording = true;
        micButton.classList.add('recording');
        if (micLabel) micLabel.textContent = 'Click to Stop';
        updateRecordingStatus('recording', '🎤 Listening...');

        addRecordingIndicator();
    } catch (error) {
        console.error('❌ Error starting recording:', error);
        isRecording = false;
        micButton.classList.remove('recording');
        updateRecordingStatus('error', 'Recording error');
        alert('Could not access microphone.');
    }
}

function audioRecorderHandler(pcmData) {
    if (ws && ws.readyState === WebSocket.OPEN && isRecording) {
        ws.send(pcmData);
    }
}

function stopRecording() {
    if (!isRecording) return;
    isRecording = false;
    micButton.classList.remove('recording');
    if (micLabel) micLabel.textContent = 'Click to Speak';
    updateRecordingStatus('processing', 'Processing...');

    if (audioRecorderModule && micStream) {
        audioRecorderModule.stopMicrophone(micStream);
        micStream = null;
    }

    if (audioRecorderNode) {
        try { audioRecorderNode.disconnect(); } catch (e) { }
        audioRecorderNode = null;
    }

    if (audioRecorderContext && audioRecorderContext.state !== 'closed') {
        audioRecorderContext.close().catch(e => { });
        audioRecorderContext = null;
    }

    removeRecordingIndicator();

    if (window.processingTimeout) clearTimeout(window.processingTimeout);
    window.processingTimeout = setTimeout(() => {
        updateRecordingStatus('ready', 'Ready to speak');
    }, 45000);
}

// Handle WebSocket Messages - ADK Event Format
async function handleWebSocketMessage(adkEvent) {
    // 1. Handle Turn Completion / Interruption
    if (adkEvent.turnComplete || adkEvent.interrupted) {
        console.log(`🏁 Turn ended (${adkEvent.turnComplete ? 'complete' : 'interrupted'})`);

        if (adkEvent.interrupted && audioPlayerNode) {
            audioPlayerNode.port.postMessage({ command: "endOfAudio" });
        }

        // Finalize visual state
        if (window.activeAssistantMessageId) {
            const msgElement = document.getElementById(window.activeAssistantMessageId);
            if (msgElement) {
                const textDiv = msgElement.querySelector('.message-text');
                if (textDiv && textDiv.textContent.endsWith('...')) {
                    textDiv.textContent = textDiv.textContent.slice(0, -3);
                }
            }
        }

        window.activeAssistantMessageId = null;
        window.activeTranscriptionMessageId = null;
        window.inputTranscriptionFinished = false;

        if (window.processingTimeout) clearTimeout(window.processingTimeout);
        if (!isRecording) updateRecordingStatus('ready', 'Ready to speak');
        return;
    }

    // 2. Handle Audio Data (Both standard 'content' and 'serverContent' from Gemini Live)
    let parts = [];
    if (adkEvent.serverContent && adkEvent.serverContent.modelTurn && adkEvent.serverContent.modelTurn.parts) {
        parts = adkEvent.serverContent.modelTurn.parts;
    } else if (adkEvent.content && adkEvent.content.parts) {
        parts = adkEvent.content.parts;
    }

    for (const part of parts) {
        // Handle Audio
        if (part.inlineData && part.inlineData.data) {
            const data = part.inlineData.data;
            const mimeType = part.inlineData.mimeType || "";

            if (mimeType.startsWith("audio/pcm")) {
                if (!audioPlayerNode || !audioPlayerContext) {
                    try {
                        if (!audioPlayerModule) audioPlayerModule = await import('/audio-player.js');
                        const [node, ctx] = await audioPlayerModule.startAudioPlayerWorklet();
                        audioPlayerNode = node;
                        audioPlayerContext = ctx;
                    } catch (e) { console.error(e); continue; }
                }

                if (audioPlayerContext.state === 'suspended') {
                    showUnmuteOverlay();
                    try { await audioPlayerContext.resume(); } catch (e) { }
                }

                if (audioPlayerNode) {
                    const pcmBuffer = base64ToArrayBuffer(data);
                    // Standard message to AudioWorklet
                    audioPlayerNode.port.postMessage(pcmBuffer.buffer, [pcmBuffer.buffer]);
                }
            }
        }

        // Handle Direct Text in Content (Fallback/Legacy)
        if (part.text && !window.activeTranscriptionMessageId) {
            const text = part.text.trim();
            if (text) {
                if (!window.activeAssistantMessageId) {
                    window.activeAssistantMessageId = addMessage('assistant', text + '...');
                } else {
                    updateMessageText(window.activeAssistantMessageId, text + '...');
                }
            }
        }
    }

    // 3. Handle Input Transcription (User side)
    if (adkEvent.inputTranscription && adkEvent.inputTranscription.text) {
        const text = adkEvent.inputTranscription.text;
        const finished = adkEvent.inputTranscription.finished;

        if (!window.inputTranscriptionFinished) {
            if (finished) {
                addMessage('user', cleanCJKSpaces(text));
                window.inputTranscriptionFinished = true;
            }
        }
    }

    // 4. Handle Output Transcription (Assistant side - Primary source for Live)
    if (adkEvent.outputTranscription && adkEvent.outputTranscription.text) {
        const text = adkEvent.outputTranscription.text.trim();
        if (!text) return;

        const finished = adkEvent.outputTranscription.finished;

        if (!window.activeTranscriptionMessageId) {
            // New transcription started
            window.activeTranscriptionMessageId = addMessage('assistant', text + (finished ? '' : '...'));
            window.activeAssistantMessageId = window.activeTranscriptionMessageId; // Sync
        } else {
            // Update existing
            const msgId = window.activeTranscriptionMessageId;
            updateMessageText(msgId, text + (finished ? '' : '...'));
        }

        if (finished) {
            // Keep the ID until turnComplete to prevent flash/doubling
            if (window.processingTimeout) clearTimeout(window.processingTimeout);
            if (!isRecording) updateRecordingStatus('ready', 'Ready to speak');
        }
    }

    // 5. Handle simple session session_started
    if (adkEvent.type === 'session_started') {
        console.log('✅ Session started:', adkEvent.session_id);
    }
}

// Robust Message Update Helper
function updateMessageText(id, text) {
    const el = document.getElementById(id);
    if (el) {
        const textDiv = el.querySelector('.message-text');
        if (textDiv) textDiv.textContent = text;
    }
}

// Helper: Base64 to ArrayBuffer (Handles URL-safe and standard)
function base64ToArrayBuffer(base64) {
    let standardBase64 = base64.replace(/-/g, '+').replace(/_/g, '/');
    while (standardBase64.length % 4) standardBase64 += '=';

    const binaryString = window.atob(standardBase64);
    const len = binaryString.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
        bytes[i] = binaryString.charCodeAt(i);
    }
    return bytes;
}

// UI Functions
function addMessage(role, content) {
    if (!content) return null;
    const messageId = `msg_${Date.now()}_${Math.random().toString(36).substr(2, 5)}`;
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    messageDiv.id = messageId;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const textDiv = document.createElement('div');
    textDiv.className = 'message-text';
    textDiv.textContent = content;
    contentDiv.appendChild(textDiv);

    messageDiv.appendChild(contentDiv);
    chatContainer.appendChild(messageDiv);

    const welcomeMsg = chatContainer.querySelector('.welcome-message');
    if (welcomeMsg) welcomeMsg.remove();

    scrollToBottom();
    return messageId;
}

function showUnmuteOverlay() {
    if (document.getElementById('unmuteOverlay')) return;
    const overlay = document.createElement('div');
    overlay.id = 'unmuteOverlay';
    overlay.style.cssText = 'position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,0.8);z-index:99999;display:flex;align-items:center;justify-content:center;color:white;font-family:sans-serif;flex-direction:column;gap:20px;backdrop-filter:blur(5px);cursor:pointer;';
    overlay.innerHTML = '<div style="font-size:50px;animation:pulse 2s infinite">🔊</div><div style="font-size:24px;font-weight:bold">Tap to Start Audio</div><div style="font-size:14px;opacity:0.8">Agent is speaking...</div>';

    overlay.onclick = async () => {
        if (audioPlayerContext) {
            try { await audioPlayerContext.resume(); } catch (e) { }
        }
        overlay.remove();
    };
    document.body.appendChild(overlay);
}

function updateRecordingStatus(status, text) {
    statusIndicator.className = 'status-indicator';
    statusText.textContent = text;
    switch (status) {
        case 'ready': statusIndicator.classList.add('ready'); break;
        case 'recording': statusIndicator.classList.add('recording'); break;
        case 'processing': statusIndicator.classList.add('processing'); break;
        case 'error': statusIndicator.style.background = 'var(--danger-color)'; break;
    }
}

function updateConnectionStatus(status) {
    const statusDot = connectionStatus.querySelector('.status-dot');
    const statusTextEl = connectionStatus.querySelector('.status-text');
    statusDot.className = 'status-dot';
    switch (status) {
        case 'connected':
            statusDot.classList.add('connected');
            statusTextEl.textContent = 'Connected';
            break;
        case 'disconnected':
            statusDot.classList.add('disconnected');
            statusTextEl.textContent = 'Disconnected';
            break;
        case 'connecting':
            statusTextEl.textContent = 'Connecting...';
            break;
    }
}

function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function clearChat() {
    if (confirm('Clear chat history?')) {
        chatContainer.innerHTML = '';
        location.reload();
    }
}

function setupPermissionPopup() {
    const closeBtn = document.querySelector('.permission-popup-close');
    if (closeBtn) closeBtn.addEventListener('click', hidePermissionPopup);
}
function showPermissionPopup() {
    if (permissionPopup) permissionPopup.classList.remove('hidden');
    updateMicPermissionStatus();
    updateAudioPermissionStatus();
}
function hidePermissionPopup() {
    if (permissionPopup) permissionPopup.classList.add('hidden');
}
function checkAndHidePermissionPopup() {
    if (micPermissionStatus?.classList.contains('granted') && audioPermissionStatus?.classList.contains('granted')) {
        setTimeout(hidePermissionPopup, 1000);
    }
}
async function updateMicPermissionStatus(status = null) {
    if (!micPermissionStatus) return;
    if (status === 'granted') {
        micPermissionStatus.classList.add('granted');
        micStatusText.textContent = 'Allowed ✓';
    }
}
function updateAudioPermissionStatus() {
    if (!audioPermissionStatus) return;
    if (audioPlayerContext && audioPlayerContext.state === 'running') {
        audioPermissionStatus.classList.add('granted');
        audioStatusText.textContent = 'Enabled ✓';
    }
}
function addRecordingIndicator() {
    removeRecordingIndicator();
    const indicator = document.createElement('div');
    indicator.className = 'message user-audio recording-indicator';
    indicator.id = 'recording_indicator';
    indicator.innerHTML = '<div class="message-content"><div class="recording-text">🎤 Listening...</div></div>';
    chatContainer.appendChild(indicator);
    scrollToBottom();
}
function removeRecordingIndicator() {
    const ind = document.getElementById('recording_indicator');
    if (ind) ind.remove();
}
