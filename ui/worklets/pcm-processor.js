/**
 * PCM Audio Worklet Processor
 * Handles low-latency PCM recording and playback for Gemini Live API
 * 
 * Features:
 * - PCMRecorderProcessor: Captures mic input, converts to 16-bit Int16 PCM at 16kHz
 * - PCMPlayerProcessor: Receives PCM chunks, converts to Float32, plays with zero-stutter
 */

// PCM Recorder Processor - Captures microphone input
class PCMRecorderProcessor extends AudioWorkletProcessor {
    constructor(options) {
        super(options);
        this.sampleRate = 16000; // 16kHz for Gemini Live API
        this.bufferSize = 4096; // Buffer size for processing
        this.buffer = new Int16Array(this.bufferSize);
        this.bufferIndex = 0;
        this.port.onmessage = (event) => {
            if (event.data.command === 'reset') {
                this.bufferIndex = 0;
            }
        };
    }

    process(inputs, outputs, parameters) {
        const input = inputs[0];
        
        if (input && input.length > 0) {
            const inputChannel = input[0]; // Mono input
            
            for (let i = 0; i < inputChannel.length; i++) {
                // Convert Float32 (-1.0 to 1.0) to Int16 (-32768 to 32767)
                const sample = Math.max(-1, Math.min(1, inputChannel[i]));
                this.buffer[this.bufferIndex] = sample < 0 
                    ? sample * 0x8000 
                    : sample * 0x7FFF;
                
                this.bufferIndex++;
                
                // Send buffer when full
                if (this.bufferIndex >= this.bufferSize) {
                    // Send Int16 PCM data to main thread
                    this.port.postMessage({
                        type: 'pcm-data',
                        data: this.buffer.slice(0, this.bufferIndex)
                    });
                    this.bufferIndex = 0;
                }
            }
        }
        
        return true; // Keep processor alive
    }
}

// PCM Player Processor - Plays received audio chunks
class PCMPlayerProcessor extends AudioWorkletProcessor {
    constructor(options) {
        super(options);
        this.audioQueue = [];
        this.currentBuffer = null;
        this.bufferIndex = 0;
        this.isInterrupted = false;
        
        this.port.onmessage = (event) => {
            if (event.data.type === 'audio-chunk') {
                // Received PCM audio chunk (Int16)
                const pcmData = event.data.data;
                
                // Convert Int16 to Float32
                const float32Buffer = new Float32Array(pcmData.length);
                for (let i = 0; i < pcmData.length; i++) {
                    // Convert Int16 (-32768 to 32767) to Float32 (-1.0 to 1.0)
                    float32Buffer[i] = pcmData[i] / (pcmData[i] < 0 ? 0x8000 : 0x7FFF);
                }
                
                // Add to queue
                this.audioQueue.push(float32Buffer);
            } else if (event.data.type === 'interrupt') {
                // Clear queue and stop playback (barge-in)
                this.audioQueue = [];
                this.currentBuffer = null;
                this.bufferIndex = 0;
                this.isInterrupted = true;
                this.port.postMessage({ type: 'interrupted' });
            } else if (event.data.type === 'reset') {
                this.audioQueue = [];
                this.currentBuffer = null;
                this.bufferIndex = 0;
                this.isInterrupted = false;
            }
        };
    }

    process(inputs, outputs, parameters) {
        const output = outputs[0];
        
        if (!output || output.length === 0) {
            return true;
        }
        
        const outputChannel = output[0]; // Mono output
        const frameCount = outputChannel.length;
        
        // If interrupted, output silence
        if (this.isInterrupted) {
            for (let i = 0; i < frameCount; i++) {
                outputChannel[i] = 0;
            }
            this.isInterrupted = false; // Reset after one frame
            return true;
        }
        
        // Fill output buffer
        for (let i = 0; i < frameCount; i++) {
            // Get next sample from current buffer
            if (this.currentBuffer && this.bufferIndex < this.currentBuffer.length) {
                outputChannel[i] = this.currentBuffer[this.bufferIndex];
                this.bufferIndex++;
            } else {
                // Move to next buffer in queue
                if (this.audioQueue.length > 0) {
                    this.currentBuffer = this.audioQueue.shift();
                    this.bufferIndex = 0;
                    if (this.currentBuffer && this.bufferIndex < this.currentBuffer.length) {
                        outputChannel[i] = this.currentBuffer[this.bufferIndex];
                        this.bufferIndex++;
                    } else {
                        outputChannel[i] = 0; // Silence if no data
                    }
                } else {
                    outputChannel[i] = 0; // Silence if queue is empty
                    this.currentBuffer = null;
                    this.bufferIndex = 0;
                }
            }
        }
        
        return true; // Keep processor alive
    }
}

// Register both processors
registerProcessor('pcm-recorder-processor', PCMRecorderProcessor);
registerProcessor('pcm-player-processor', PCMPlayerProcessor);




