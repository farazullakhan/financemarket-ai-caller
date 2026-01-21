/**
 * Gemini Live Component
 * React component for native speech-to-speech using Gemini Live API
 * 
 * Features:
 * - AudioWorklet-based PCM recording and playback
 * - WebSocket binary streaming
 * - Barge-in support (interrupts model when user speaks)
 */
import React, { useEffect, useRef, useState } from 'react';

interface LiveComponentProps {
  wsUrl?: string;
  onError?: (error: Error) => void;
}

const LiveComponent: React.FC<LiveComponentProps> = ({ 
  wsUrl = 'ws://localhost:8000/api/v1/ws/gemini-live',
  onError 
}) => {
  const [isConnected, setIsConnected] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const recorderNodeRef = useRef<AudioWorkletNode | null>(null);
  const playerNodeRef = useRef<AudioWorkletNode | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const destinationNodeRef = useRef<AudioDestinationNode | null>(null);

  // Initialize audio context and worklets
  useEffect(() => {
    const initAudio = async () => {
      try {
        // Create audio context with 16kHz sample rate
        const audioContext = new AudioContext({ sampleRate: 16000 });
        audioContextRef.current = audioContext;

        // Load and register AudioWorklet processors
        try {
          await audioContext.audioWorklet.addModule('/static/worklets/pcm-processor.js');
        } catch (e) {
          // Fallback: try relative path
          try {
            await audioContext.audioWorklet.addModule('./worklets/pcm-processor.js');
          } catch (e2) {
            throw new Error('Failed to load AudioWorklet processor. Make sure pcm-processor.js is accessible.');
          }
        }

        // Create recorder processor
        const recorderNode = new AudioWorkletNode(audioContext, 'pcm-recorder-processor');
        recorderNodeRef.current = recorderNode;

        // Create player processor
        const playerNode = new AudioWorkletNode(audioContext, 'pcm-player-processor');
        playerNodeRef.current = playerNode;

        // Connect player to audio output
        playerNode.connect(audioContext.destination);
        destinationNodeRef.current = audioContext.destination;

        // Handle PCM data from recorder
        recorderNode.port.onmessage = (event) => {
          if (event.data.type === 'pcm-data' && wsRef.current?.readyState === WebSocket.OPEN) {
            // Convert Int16Array to ArrayBuffer for WebSocket
            const pcmData = event.data.data;
            const buffer = pcmData.buffer.slice(
              pcmData.byteOffset,
              pcmData.byteOffset + pcmData.byteLength
            );
            wsRef.current.send(buffer);
          }
        };

        // Handle player events
        playerNode.port.onmessage = (event) => {
          if (event.data.type === 'interrupted') {
            setIsPlaying(false);
          }
        };

      } catch (err) {
        const error = err instanceof Error ? err : new Error(String(err));
        setError(error.message);
        onError?.(error);
      }
    };

    initAudio();

    return () => {
      // Cleanup
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach(track => track.stop());
      }
      if (audioContextRef.current) {
        audioContextRef.current.close();
      }
    };
  }, [onError]);

  // Connect to WebSocket
  const connect = () => {
    try {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setIsConnected(true);
        setError(null);
        console.log('✅ WebSocket connected');
      };

      ws.onmessage = async (event) => {
        if (event.data instanceof ArrayBuffer) {
          // Binary audio data from Gemini
          const pcmData = new Int16Array(event.data);
          
          // Send to player processor
          if (playerNodeRef.current) {
            playerNodeRef.current.port.postMessage({
              type: 'audio-chunk',
              data: pcmData
            });
            setIsPlaying(true);
          }
        } else if (typeof event.data === 'string') {
          // JSON control message
          try {
            const message = JSON.parse(event.data);
            
            if (message.type === 'interrupted') {
              // Barge-in: clear audio buffer
              if (playerNodeRef.current) {
                playerNodeRef.current.port.postMessage({ type: 'interrupt' });
              }
              setIsPlaying(false);
            } else if (message.type === 'error') {
              setError(message.error);
              onError?.(new Error(message.error));
            }
          } catch (e) {
            console.warn('Failed to parse WebSocket message:', e);
          }
        }
      };

      ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        setError('WebSocket connection error');
        setIsConnected(false);
      };

      ws.onclose = () => {
        console.log('WebSocket closed');
        setIsConnected(false);
        setIsRecording(false);
        setIsPlaying(false);
      };

    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      setError(error.message);
      onError?.(error);
    }
  };

  // Start recording
  const startRecording = async () => {
    try {
      if (!audioContextRef.current || !recorderNodeRef.current) {
        throw new Error('Audio context not initialized');
      }

      // Request microphone access
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          channelCount: 1, // Mono
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: true
        } 
      });
      
      mediaStreamRef.current = stream;

      // Create source node from microphone
      const sourceNode = audioContextRef.current.createMediaStreamSource(stream);
      sourceNodeRef.current = sourceNode;

      // Connect microphone to recorder processor
      sourceNode.connect(recorderNodeRef.current);

      setIsRecording(true);
      console.log('🎤 Recording started');

    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      setError(error.message);
      onError?.(error);
    }
  };

  // Stop recording
  const stopRecording = () => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach(track => track.stop());
      mediaStreamRef.current = null;
    }
    if (sourceNodeRef.current) {
      sourceNodeRef.current.disconnect();
      sourceNodeRef.current = null;
    }
    setIsRecording(false);
    console.log('🛑 Recording stopped');
  };

  // Disconnect
  const disconnect = () => {
    stopRecording();
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setIsConnected(false);
  };

  return (
    <div style={{ 
      padding: '20px', 
      fontFamily: 'system-ui, -apple-system, sans-serif',
      maxWidth: '600px',
      margin: '0 auto'
    }}>
      <h1 style={{ marginBottom: '20px' }}>Gemini Live</h1>
      
      {error && (
        <div style={{ 
          padding: '10px', 
          backgroundColor: '#fee', 
          color: '#c00',
          borderRadius: '4px',
          marginBottom: '20px'
        }}>
          Error: {error}
        </div>
      )}

      <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
        {!isConnected ? (
          <button
            onClick={connect}
            style={{
              padding: '12px 24px',
              fontSize: '16px',
              backgroundColor: '#4CAF50',
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer'
            }}
          >
            Connect
          </button>
        ) : (
          <>
            {!isRecording ? (
              <button
                onClick={startRecording}
                disabled={!isConnected}
                style={{
                  padding: '12px 24px',
                  fontSize: '16px',
                  backgroundColor: '#f44336',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  cursor: isConnected ? 'pointer' : 'not-allowed',
                  opacity: isConnected ? 1 : 0.5
                }}
              >
                🎤 Start Recording
              </button>
            ) : (
              <button
                onClick={stopRecording}
                style={{
                  padding: '12px 24px',
                  fontSize: '16px',
                  backgroundColor: '#ff9800',
                  color: 'white',
                  border: 'none',
                  borderRadius: '4px',
                  cursor: 'pointer'
                }}
              >
                ⏹️ Stop Recording
              </button>
            )}
            
            <button
              onClick={disconnect}
              style={{
                padding: '12px 24px',
                fontSize: '16px',
                backgroundColor: '#666',
                color: 'white',
                border: 'none',
                borderRadius: '4px',
                cursor: 'pointer'
              }}
            >
              Disconnect
            </button>
          </>
        )}
      </div>

      <div style={{ marginTop: '20px', fontSize: '14px', color: '#666' }}>
        <div>Status: {isConnected ? '✅ Connected' : '❌ Disconnected'}</div>
        <div>Recording: {isRecording ? '🔴 Active' : '⚪ Inactive'}</div>
        <div>Playing: {isPlaying ? '🔊 Active' : '🔇 Inactive'}</div>
      </div>

      <div style={{ 
        marginTop: '20px', 
        padding: '15px', 
        backgroundColor: '#f5f5f5', 
        borderRadius: '4px',
        fontSize: '12px',
        color: '#666'
      }}>
        <strong>Instructions:</strong>
        <ul style={{ marginTop: '10px', paddingLeft: '20px' }}>
          <li>Click "Connect" to establish WebSocket connection</li>
          <li>Click "Start Recording" to begin speaking</li>
          <li>The model will respond with audio automatically</li>
          <li>You can interrupt the model by speaking (barge-in)</li>
        </ul>
      </div>
    </div>
  );
};

export default LiveComponent;




