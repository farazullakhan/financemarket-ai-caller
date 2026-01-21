/**
 * Audio Player Worklet - Plays PCM audio smoothly using AudioWorklet
 * Based on bidi-demo implementation
 */

let audioPlayerNode = null;
let audioPlayerContext = null;

export async function startAudioPlayerWorklet() {
    try {
        // Check if we're on HTTP (AudioWorklet requires HTTPS in most browsers)
        const isSecure = window.location.protocol === 'https:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';
        
        // Check if AudioWorklet is supported
        if (!window.AudioWorklet) {
            if (!isSecure) {
                throw new Error('AudioWorklet requires HTTPS. Please access the site via HTTPS or use localhost.');
            }
            throw new Error('AudioWorklet is not supported in this browser. Please use Chrome, Edge, or Firefox.');
        }
        
        if (!window.AudioContext) {
            throw new Error('AudioContext is not supported in this browser.');
        }
        
        // 1. Create an AudioContext with 24kHz sample rate (ADK audio output rate)
        // This will use the device's default audio output automatically
        const audioContext = new AudioContext({
            sampleRate: 24000,
            // Use device's default audio output (this is the default behavior)
        });
        
        console.log('🎵 AudioContext created, state:', audioContext.state);
        console.log('   Using device default audio output:', audioContext.destination.channelCount, 'channels');
        
        // Check if audioWorklet is available (more robust check)
        if (!audioContext.audioWorklet || typeof audioContext.audioWorklet.addModule !== 'function') {
            const errorMsg = 'AudioWorklet is not available in this AudioContext. ' +
                           'This browser may not support AudioWorklet, or it may require HTTPS.';
            console.error('❌', errorMsg);
            console.error('   AudioContext.audioWorklet:', audioContext.audioWorklet);
            throw new Error(errorMsg);
        }
        
        // 2. Load the AudioWorklet processor module
        // Use absolute path since backend serves worklets from /worklets/{filename}
        const workletURL = '/worklets/pcm-player-processor.js';
        console.log('Loading AudioWorklet player processor from:', workletURL);
        
        try {
            await audioContext.audioWorklet.addModule(workletURL);
        } catch (moduleError) {
            console.error('❌ Failed to load AudioWorklet module:', moduleError);
            throw new Error(`Failed to load AudioWorklet module: ${moduleError.message}`);
        }
        console.log('✅ AudioWorklet processor module loaded');
        
        // 3. Create an AudioWorkletNode
        const audioPlayerNode = new AudioWorkletNode(audioContext, 'pcm-player-processor');
        console.log('✅ AudioWorkletNode created');
        
        // 4. Connect to the device's default audio output (speakers/headphones)
        // audioContext.destination is the device's default audio output
        audioPlayerNode.connect(audioContext.destination);
        console.log('✅ AudioWorkletNode connected to device default audio output');
        
        // 5. Don't try to resume AudioContext here - browsers require user interaction
        // AudioContext will be resumed on first user interaction (click, touch, keypress)
        if (audioContext.state === 'suspended') {
            console.log('⏸️ AudioContext suspended (normal - will resume on user interaction)');
            console.log('   Audio will be enabled automatically on first user interaction');
        }
        
        console.log('✅ AudioPlayer Worklet started, AudioContext state:', audioContext.state);
        console.log('   Ready to play audio through device default output after user interaction');
        
        // The audioPlayerNode.port is how we send messages (audio data) to the processor
        return [audioPlayerNode, audioContext];
    } catch (error) {
        console.error('❌ Error starting AudioPlayer Worklet:', error);
        throw error;
    }
}

export function stopAudioPlayer() {
    if (audioPlayerNode) {
        audioPlayerNode.port.postMessage({ command: 'endOfAudio' });
        audioPlayerNode.disconnect();
        audioPlayerNode = null;
    }
    if (audioPlayerContext && audioPlayerContext.state !== 'closed') {
        audioPlayerContext.close();
        audioPlayerContext = null;
    }
}

