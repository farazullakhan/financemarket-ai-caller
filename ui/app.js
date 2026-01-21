// Configuration - Dynamic URLs based on current page location
const hostname = window.location.hostname || 'localhost';
const port = window.location.port || (window.location.protocol === 'https:' ? '443' : '8000');
const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';

// Build URLs dynamically
const API_URL = `${protocol}//${hostname}:${port}/api/v1`;
const WS_URL = `${wsProtocol}//${hostname}:${port}/api/v1/ws/chat`;

// State
let sessionId = null;
let userId = `user_${Date.now()}`;
let conversationHistory = [];
let ws = null;
let isConnecting = false;
let reconnectAttempts = 0;
const maxReconnectAttempts = 5;

// DOM Elements
const chatContainer = document.getElementById('chatContainer');
const messageInput = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const clearBtn = document.getElementById('clearBtn');
const voiceToggle = document.getElementById('voiceToggle');
const connectionStatus = document.getElementById('connectionStatus');
// audioPlayer removed - using audio queue instead

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    connectWebSocket();
    setupEventListeners();
    updateConnectionStatus('connecting');
});

// Event Listeners
function setupEventListeners() {
    sendBtn.addEventListener('click', sendMessage);
    clearBtn.addEventListener('click', clearChat);
    
    messageInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // Auto-resize input
    messageInput.addEventListener('input', () => {
        messageInput.style.height = 'auto';
        messageInput.style.height = messageInput.scrollHeight + 'px';
    });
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
        console.log(`🔌 Attempting to connect to WebSocket: ${WS_URL}`);
        ws = new WebSocket(WS_URL);

        ws.onopen = () => {
            console.log('✅ WebSocket connected successfully');
            isConnecting = false;
            reconnectAttempts = 0;
            updateConnectionStatus('connected');
        };

        ws.onmessage = (event) => {
            try {
                // Handle binary data (audio)
                if (event.data instanceof Blob || event.data instanceof ArrayBuffer) {
                    handleWebSocketAudio(event.data);
                    return;
                }
                
                // Handle text/JSON data
                const data = JSON.parse(event.data);
                handleWebSocketMessage(data);
            } catch (error) {
                console.error('Error parsing WebSocket message:', error);
            }
        };

        ws.onerror = (error) => {
            console.error('❌ WebSocket error:', error);
            console.error('WebSocket URL:', WS_URL);
            console.error('WebSocket readyState:', ws.readyState);
            updateConnectionStatus('error');
        };

        ws.onclose = (event) => {
            console.log('⚠️ WebSocket closed:', {
                code: event.code,
                reason: event.reason,
                wasClean: event.wasClean
            });
            isConnecting = false;
            updateConnectionStatus('disconnected');
            
            // Attempt reconnection
            if (reconnectAttempts < maxReconnectAttempts) {
                reconnectAttempts++;
                console.log(`🔄 Attempting to reconnect (${reconnectAttempts}/${maxReconnectAttempts})...`);
                setTimeout(() => {
                    connectWebSocket();
                }, 2000 * reconnectAttempts);
            } else {
                console.error('❌ Max reconnection attempts reached');
            }
        };
    } catch (error) {
        console.error('❌ WebSocket connection error:', error);
        console.error('Error details:', {
            message: error.message,
            stack: error.stack,
            url: WS_URL
        });
        isConnecting = false;
        updateConnectionStatus('error');
    }
}

// Send Message
async function sendMessage() {
    const message = messageInput.value.trim();
    if (!message) return;

    // Disable input
    messageInput.disabled = true;
    sendBtn.disabled = true;

    // Store message for conversation history
    const userMessage = message;
    
    // Add user message to UI
    addMessage('user', userMessage);
    messageInput.value = '';
    messageInput.style.height = 'auto';
    
    // Add to conversation history
    conversationHistory.push({ role: 'user', content: userMessage });
    
    // Add typing indicator
    const typingId = addTypingIndicator();
    resetStreamingMessage();  // This will also reset audio queue

    try {
        const enableVoice = voiceToggle.checked;

        // Always try WebSocket first (primary method)
        if (ws && ws.readyState === WebSocket.OPEN) {
            // Use WebSocket (primary method)
            // Using WebSocket - no log needed
            sendWebSocketMessage(message, enableVoice);
        } else if (ws && ws.readyState === WebSocket.CONNECTING) {
            // Wait a bit for connection
            console.log('WebSocket connecting, waiting...');
            await new Promise(resolve => setTimeout(resolve, 1000));
            if (ws && ws.readyState === WebSocket.OPEN) {
                sendWebSocketMessage(message, enableVoice);
            } else {
                console.warn('WebSocket still not ready, using HTTP fallback');
                await sendHttpMessage(message, enableVoice, typingId);
            }
        } else {
            // WebSocket not available - try to reconnect first
            console.warn('WebSocket not available, attempting reconnect...');
            connectWebSocket();
            await new Promise(resolve => setTimeout(resolve, 500));
            
            if (ws && ws.readyState === WebSocket.OPEN) {
                sendWebSocketMessage(message, enableVoice);
            } else {
                // Fallback to HTTP
                // Using HTTP fallback - no log needed
                await sendHttpMessage(message, enableVoice, typingId);
            }
        }
    } catch (error) {
        console.error('Error sending message:', error);
        removeTypingIndicator(typingId);
        addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
    } finally {
        // Re-enable input
        messageInput.disabled = false;
        sendBtn.disabled = false;
        messageInput.focus();
    }
}

// WebSocket Message Sending
function sendWebSocketMessage(message, includeAudio) {
    const payload = {
        text: message,
        session_id: sessionId,
        user_id: userId,
        include_audio: includeAudio,
        stream: true,  // Enable streaming
        conversation_history: conversationHistory.slice(-10) // Last 10 messages
    };

    // Sending via WebSocket - no log needed
    ws.send(JSON.stringify(payload));
}

// HTTP Fallback
async function sendHttpMessage(message, includeAudio, typingId) {
    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                session_id: sessionId,
                user_id: userId,
                include_audio: includeAudio,
                conversation_history: conversationHistory.slice(-10)
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        removeTypingIndicator(typingId);
        handleChatResponse(data);
    } catch (error) {
        console.error('HTTP request error:', error);
        removeTypingIndicator(typingId);
        addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
    }
}

// Handle WebSocket Messages
let audioQueue = new Map();  // Map chunk_sequence -> audio data
let currentAudioElement = null;  // Currently playing audio element
let nextAudioSequence = 1;  // Next expected audio chunk sequence
let isPlayingAudio = false;  // Whether audio is currently playing
let currentSessionId = null;  // Current session ID for audio chunks
let displayedTextChunks = new Set();  // Track text chunks that have been displayed

function handleWebSocketMessage(data) {
    if (data.type === 'chunk' || data.type === 'text_chunk') {
        // Text chunk - display immediately for streaming
        const chunk = data.chunk || data.content;
        // Process all chunks (including whitespace for proper formatting)
        if (chunk !== null && chunk !== undefined) {
            updateStreamingMessage(chunk);
            // Track this text chunk ID for synchronization
            if (data.chunk_id) {
                displayedTextChunks.add(data.chunk_id);
            }
        }
        
        // Reset audio queue for new session
        if (data.session_id && data.session_id !== currentSessionId) {
            resetAudioQueue();
            currentSessionId = data.session_id;
        }
        
    } else if (data.type === 'audio_chunk') {
        // Audio chunk received - queue it for playback (synchronized with text)
        // Reset audio queue for new session
        if (data.session_id && data.session_id !== currentSessionId) {
            resetAudioQueue();
            currentSessionId = data.session_id;
        }
        
        if (voiceToggle.checked && data.audio_base64) {
            const chunkSeq = data.chunk_sequence || 0;
            const textChunkId = data.text_chunk_id;
            
            // Queue audio chunk for playback
            // Text chunks are always sent before audio (audio is generated after sentences complete)
            // so the corresponding text has already been displayed
            audioQueue.set(chunkSeq, {
                audioBase64: data.audio_base64,
                text: data.text || '',
                textChunkId: textChunkId  // Track which text chunk this audio corresponds to
            });
            // Try to play next chunk in sequence
            tryPlayNextAudioChunk();
        }
        
    } else if (data.type === 'complete' || data.type === 'done') {
        // Complete response received - finalize the streaming message
        // Always finalize if we have a streaming message element
        if (streamingMessageElement) {
            // Finalize the streaming message (uses streamed text from DOM)
            finalizeStreamingMessage(data);
        } else if (data.response || data.full_response) {
            // No streaming message existed, but we have a complete response
            // Create and display it
            const fullText = data.response || data.full_response || '';
            updateStreamingMessage(fullText);
            // Now finalize it
            finalizeStreamingMessage(data);
        }
        
        // Audio chunks are handled separately via audio_chunk messages
        // No need to do anything here for audio
        
    } else if (data.type === 'message') {
        // Non-streaming message
        resetStreamingMessage();
        handleChatResponse(data);
        
    } else if (data.type === 'error') {
        console.error('WebSocket error:', data.error || data.message);
        resetStreamingMessage();
        addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
        
    } else {
        // Unknown message type
        console.warn('Unknown WebSocket message type:', data.type);
        if (data.response || data.full_response) {
            resetStreamingMessage();
            handleChatResponse(data);
        }
    }
}


// Handle WebSocket Binary Audio
function handleWebSocketAudio(audioData) {
    // Convert to base64 for playback
    if (audioData instanceof Blob) {
        const reader = new FileReader();
        reader.onloadend = () => {
            const base64 = btoa(
                new Uint8Array(reader.result)
                    .reduce((data, byte) => data + String.fromCharCode(byte), '')
            );
            
            if (voiceToggle.checked) {
                playAudio(base64);
            }
        };
        reader.readAsArrayBuffer(audioData);
    } else if (audioData instanceof ArrayBuffer) {
        const base64 = btoa(
            new Uint8Array(audioData)
                .reduce((data, byte) => data + String.fromCharCode(byte), '')
        );
        
        if (voiceToggle.checked) {
            playAudio(base64);
        }
    }
}

// Handle Chat Response (for non-streaming responses)
function handleChatResponse(data) {
    // Update session ID
    if (data.session_id && !sessionId) {
        sessionId = data.session_id;
    }

    // Remove typing indicator
    const lastMessage = chatContainer.querySelector('.message.assistant:last-child');
    if (lastMessage && lastMessage.querySelector('.typing-indicator')) {
        lastMessage.remove();
    }

    // Add assistant message (only if not already streaming)
    if (!streamingMessageElement) {
        const messageId = addMessage('assistant', data.response || data.full_response || '', {
            sources: data.sources,
            audioBase64: data.audio_base64 || data.audio_bytes
        });

        // Update conversation history
        const lastUserMsg = conversationHistory[conversationHistory.length - 1];
        if (!lastUserMsg || lastUserMsg.role !== 'user') {
            conversationHistory.push({ role: 'user', content: 'last message' });
        }
        conversationHistory.push({ 
            role: 'assistant', 
            content: data.response || data.full_response || '' 
        });

        // Auto-play audio if available and enabled
        if (voiceToggle.checked && (data.audio_base64 || data.audio_bytes)) {
            playAudio(data.audio_base64 || data.audio_bytes);
        }
    }
}

// Add Message to UI
function addMessage(role, content, options = {}) {
    const messageId = `msg_${Date.now()}_${Math.random()}`;
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    messageDiv.id = messageId;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const textDiv = document.createElement('div');
    textDiv.className = 'message-text';
    textDiv.innerHTML = formatMessage(content);
    contentDiv.appendChild(textDiv);

    // Auto-play audio if available and voice is enabled
    if (options.audioBase64 && voiceToggle.checked) {
        playAudio(options.audioBase64);
    }

    // Add sources if available
    if (options.sources && options.sources.length > 0) {
        const sourcesDiv = createSourcesElement(options.sources);
        contentDiv.appendChild(sourcesDiv);
    }

    messageDiv.appendChild(contentDiv);
    chatContainer.appendChild(messageDiv);

    // Remove welcome message if exists
    const welcomeMsg = chatContainer.querySelector('.welcome-message');
    if (welcomeMsg) {
        welcomeMsg.remove();
    }

    // Scroll to bottom
    scrollToBottom();

    return messageId;
}

// Update Streaming Message
let currentStreamingMessage = null;
let streamingMessageElement = null;

function updateStreamingMessage(chunk) {
    // Accept all chunks including empty strings (for proper formatting)
    if (chunk === null || chunk === undefined) {
        return;
    }
    
    // Always check if we need to create a new streaming message
    // Remove any existing streaming message from DOM first (shouldn't exist if properly reset, but safety check)
    const existingStreaming = chatContainer.querySelector('#streaming_message');
    if (existingStreaming && existingStreaming !== streamingMessageElement) {
        // Old streaming message exists but not tracked - remove it
        existingStreaming.remove();
        streamingMessageElement = null;
        currentStreamingMessage = null;
    }
    
    // Create new streaming message element if it doesn't exist
    if (!streamingMessageElement) {
        // Remove typing indicator
        const typing = chatContainer.querySelector('.typing-indicator');
        if (typing) {
            typing.parentElement.remove();
        }
        
        // Create new message element (always create fresh for each new message)
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message assistant';
        messageDiv.id = 'streaming_message';
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        const textDiv = document.createElement('div');
        textDiv.className = 'message-text';
        textDiv.textContent = '';  // Initialize empty - fresh start for each message
        contentDiv.appendChild(textDiv);
        
        messageDiv.appendChild(contentDiv);
        chatContainer.appendChild(messageDiv);
        
        // Make sure the element is visible
        messageDiv.style.display = 'block';
        
        streamingMessageElement = messageDiv;
        currentStreamingMessage = textDiv;
        
        // Remove welcome message
        const welcomeMsg = chatContainer.querySelector('.welcome-message');
        if (welcomeMsg) {
            welcomeMsg.remove();
        }
    }

    if (currentStreamingMessage) {
        // Append chunk to text content for smooth streaming display
        const currentText = currentStreamingMessage.textContent || '';
        const newText = currentText + chunk;
        currentStreamingMessage.textContent = newText;
        
        // Apply basic formatting for display (convert newlines to visual breaks)
        // Note: Using textContent preserves raw text, formatting will be applied on finalize
        
        // Scroll to bottom to show latest text
        scrollToBottom();
        
        // Force a reflow to ensure the update is visible immediately
        void currentStreamingMessage.offsetHeight;
    }
}

// Finalize streaming message (when complete)
function finalizeStreamingMessage(data) {
    if (streamingMessageElement) {
        const textDiv = streamingMessageElement.querySelector('.message-text');
        
        // Get the actual streamed text from the DOM (this is the most accurate)
        // Read textContent before applying any HTML formatting
        let finalText = '';
        if (textDiv) {
            // Always read from textContent first (raw text accumulated during streaming)
            finalText = textDiv.textContent || textDiv.innerText || '';
        }
        
        // Use data.response as fallback if DOM text is empty or seems incomplete
        // Compare lengths to detect if streamed text might be incomplete
        const responseText = data.response || data.full_response || '';
        if ((!finalText || (responseText && responseText.length > finalText.length + 10)) && responseText) {
            // Use response text if it's longer (likely more complete)
            finalText = responseText;
        }
        
        // Apply formatting to the final text
        if (textDiv && finalText) {
            textDiv.innerHTML = formatMessage(finalText);
        }
        
        // Add sources if available
        if (data.sources && data.sources.length > 0) {
            const sourcesDiv = createSourcesElement(data.sources);
            const contentDiv = streamingMessageElement.querySelector('.message-content');
            if (contentDiv && !contentDiv.querySelector('.message-sources')) {
                contentDiv.appendChild(sourcesDiv);
            }
        }
        
        // Update conversation history using the streamed text
        if (finalText) {
            // Ensure last message is user message, then add assistant response
            const lastMsg = conversationHistory[conversationHistory.length - 1];
            if (!lastMsg || lastMsg.role !== 'user') {
                // If no last message or it's not a user message, something went wrong
                // But don't clear history, just add the assistant response
                conversationHistory.push({ role: 'assistant', content: finalText });
            } else {
                // Last message is user message, add assistant response
                conversationHistory.push({ role: 'assistant', content: finalText });
            }
        }
        
        // Change ID to final message ID
        streamingMessageElement.id = `msg_${Date.now()}_${Math.random()}`;
        
        // Reset for next message
        streamingMessageElement = null;
        currentStreamingMessage = null;
    } else {
        // No streaming message, create new one
        resetStreamingMessage();
        handleChatResponse(data);
    }
}

// Reset streaming message
function resetStreamingMessage() {
    // Remove any existing streaming message from DOM
    const existing = chatContainer.querySelector('#streaming_message');
    if (existing) {
        existing.remove();
    }
    // Clear references
    streamingMessageElement = null;
    currentStreamingMessage = null;
    // Reset audio queue
    resetAudioQueue();
}

// Reset audio queue
function resetAudioQueue() {
    // Stop any currently playing audio
    if (currentAudioElement) {
        currentAudioElement.pause();
        currentAudioElement = null;
    }
    // Clear queue and tracking
    audioQueue.clear();
    displayedTextChunks.clear();
    nextAudioSequence = 1;
    isPlayingAudio = false;
    currentSessionId = null;
}

// Try to play the next audio chunk in sequence
function tryPlayNextAudioChunk() {
    // If already playing, wait for current audio to finish
    if (isPlayingAudio) {
        return;
    }
    
    // Check if we have the next expected chunk
    const audioData = audioQueue.get(nextAudioSequence);
    if (!audioData) {
        // Next chunk not ready yet, wait for it
        return;
    }
    
    // We have the next chunk, play it
    isPlayingAudio = true;
    audioQueue.delete(nextAudioSequence);
    nextAudioSequence++;
    
    // Create and play audio
    try {
        const audioBase64 = audioData.audioBase64;
        const audioDataBytes = atob(audioBase64);
        const audioBytes = new Uint8Array(audioDataBytes.length);
        for (let i = 0; i < audioDataBytes.length; i++) {
            audioBytes[i] = audioDataBytes.charCodeAt(i);
        }
        
        // Detect audio format (MP3 or WAV) from first bytes
        let audioType = 'audio/mpeg'; // Default to MP3
        if (audioBytes.length >= 4) {
            // Check for WAV header (RIFF)
            if (audioBytes[0] === 0x52 && audioBytes[1] === 0x49 && 
                audioBytes[2] === 0x46 && audioBytes[3] === 0x46) {
                audioType = 'audio/wav';
            }
        }
        
        const blob = new Blob([audioBytes], { type: audioType });
        const audioUrl = URL.createObjectURL(blob);
        
        // Create and play audio element
        const audioElement = new Audio(audioUrl);
        currentAudioElement = audioElement;
        
        // When this chunk finishes, try to play the next one
        audioElement.addEventListener('ended', () => {
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
            isPlayingAudio = false;
            // Try to play next chunk
            tryPlayNextAudioChunk();
        }, { once: true });
        
        // Handle errors
        audioElement.addEventListener('error', (e) => {
            console.error('Audio chunk play error:', e);
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
            isPlayingAudio = false;
            // Try to play next chunk even if this one fails
            tryPlayNextAudioChunk();
        }, { once: true });
        
        // Start playing
        audioElement.play().catch(error => {
            console.error('Audio chunk play failed:', error);
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
            isPlayingAudio = false;
            // Try to play next chunk
            tryPlayNextAudioChunk();
        });
    } catch (error) {
        console.error('Error creating audio chunk:', error);
        isPlayingAudio = false;
        // Try to play next chunk
        tryPlayNextAudioChunk();
    }
}

// Format Message (Markdown-like)
function formatMessage(text) {
    // Simple formatting - convert newlines to <br>
    return text
        .replace(/\n/g, '<br>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.*?)\*/g, '<em>$1</em>');
}

// Create Audio Element
function createAudioElement(audioBase64) {
    const audioDiv = document.createElement('div');
    audioDiv.className = 'message-audio';

    const audio = document.createElement('audio');
    audio.controls = true;
        // OPTIMIZED: Fast format detection inline
        try {
            const first4 = atob(audioBase64.substring(0, 6)); // Only decode first few chars
            const isWav = first4.length >= 4 && first4.charCodeAt(0) === 0x52 && 
                         first4.charCodeAt(1) === 0x49 && first4.charCodeAt(2) === 0x46 && 
                         first4.charCodeAt(3) === 0x46;
            audio.src = `data:audio/${isWav ? 'wav' : 'mpeg'};base64,${audioBase64}`;
        } catch (e) {
            audio.src = `data:audio/mpeg;base64,${audioBase64}`;
        }
    
    const label = document.createElement('div');
    label.className = 'audio-label';
    label.innerHTML = '🔊 Audio Response';

    audioDiv.appendChild(label);
    audioDiv.appendChild(audio);

    return audioDiv;
}

// Play Audio - simple single audio playback
function playAudio(audioBase64) {
    try {
        // Stop any currently playing audio
        if (currentAudioElement) {
            currentAudioElement.pause();
            currentAudioElement = null;
        }
        
        // Create blob URL for audio
        const audioData = atob(audioBase64);
        const audioBytes = new Uint8Array(audioData.length);
        for (let i = 0; i < audioData.length; i++) {
            audioBytes[i] = audioData.charCodeAt(i);
        }
        
        // Detect audio format (MP3 or WAV) from first bytes
        let audioType = 'audio/mpeg'; // Default to MP3
        if (audioBytes.length >= 4) {
            // Check for WAV header (RIFF)
            if (audioBytes[0] === 0x52 && audioBytes[1] === 0x49 && 
                audioBytes[2] === 0x46 && audioBytes[3] === 0x46) {
                audioType = 'audio/wav';
            }
        }
        
        const blob = new Blob([audioBytes], { type: audioType });
        const audioUrl = URL.createObjectURL(blob);
        
        // Create and play audio element
        const audioElement = new Audio(audioUrl);
        currentAudioElement = audioElement;
        
        // Clean up blob URL when audio ends
        audioElement.addEventListener('ended', () => {
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
        }, { once: true });
        
        // Handle errors
        audioElement.addEventListener('error', (e) => {
            console.error('Audio play error:', e);
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
        }, { once: true });
        
        // Start playing
        audioElement.play().catch(error => {
            console.error('Audio play failed:', error);
            URL.revokeObjectURL(audioUrl);
            currentAudioElement = null;
        });
    } catch (error) {
        console.error('Error creating audio:', error);
    }
}

// Create Sources Element
function createSourcesElement(sources) {
    const sourcesDiv = document.createElement('div');
    sourcesDiv.className = 'message-sources';

    const toggle = document.createElement('div');
    toggle.className = 'sources-toggle';
    toggle.textContent = `📚 Sources (${sources.length})`;
    toggle.addEventListener('click', () => {
        const list = sourcesDiv.querySelector('.sources-list');
        list.classList.toggle('show');
    });

    const list = document.createElement('ul');
    list.className = 'sources-list';
    sources.forEach(source => {
        const li = document.createElement('li');
        li.textContent = source;
        list.appendChild(li);
    });

    sourcesDiv.appendChild(toggle);
    sourcesDiv.appendChild(list);

    return sourcesDiv;
}

// Add Typing Indicator
function addTypingIndicator() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    const id = `typing_${Date.now()}`;
    messageDiv.id = id;

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const typingDiv = document.createElement('div');
    typingDiv.className = 'typing-indicator';
    for (let i = 0; i < 3; i++) {
        const dot = document.createElement('div');
        dot.className = 'typing-dot';
        typingDiv.appendChild(dot);
    }

    contentDiv.appendChild(typingDiv);
    messageDiv.appendChild(contentDiv);
    chatContainer.appendChild(messageDiv);

    scrollToBottom();
    return id;
}

// Remove Typing Indicator
function removeTypingIndicator(id) {
    const element = document.getElementById(id);
    if (element) {
        element.remove();
    }
    // Also remove any typing indicators
    const typing = chatContainer.querySelector('.typing-indicator');
    if (typing) {
        typing.closest('.message').remove();
    }
}

// Clear Chat
function clearChat() {
    if (confirm('Are you sure you want to clear the chat?')) {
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
                <p class="hint">Type your question below to get started!</p>
            </div>
        `;
        sessionId = null;
        conversationHistory = [];
        resetStreamingMessage();
    }
}

// Update Connection Status
function updateConnectionStatus(status) {
    const statusDot = connectionStatus.querySelector('.status-dot');
    const statusText = connectionStatus.querySelector('.status-text');

    statusDot.className = 'status-dot';
    statusText.textContent = 'Connecting...';

    switch (status) {
        case 'connected':
            statusDot.classList.add('connected');
            statusText.textContent = 'WebSocket Connected';
            break;
        case 'disconnected':
            statusDot.classList.add('disconnected');
            statusText.textContent = 'WebSocket Disconnected';
            break;
        case 'error':
            statusDot.classList.add('disconnected');
            statusText.textContent = 'WebSocket Error';
            break;
        case 'connecting':
            statusText.textContent = 'Connecting WebSocket...';
            break;
        default:
            statusText.textContent = 'Connecting...';
    }
}

// Scroll to Bottom
function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// Handle page visibility (reconnect when tab becomes visible)
document.addEventListener('visibilitychange', () => {
    if (!document.hidden && (!ws || ws.readyState !== WebSocket.OPEN)) {
        // Page visible, reconnecting - no log needed
        connectWebSocket();
    }
});

// Periodic WebSocket health check
setInterval(() => {
    if (ws && ws.readyState !== WebSocket.OPEN && ws.readyState !== WebSocket.CONNECTING) {
        // WebSocket reconnecting - no log needed
        connectWebSocket();
    }
}, 30000); // Check every 30 seconds

