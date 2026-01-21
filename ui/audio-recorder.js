/**
 * Audio Recorder Worklet - Captures PCM audio directly from microphone
 * Based on bidi-demo implementation
 */

let micStream;

export async function startAudioRecorderWorklet(audioRecorderHandler) {
  // Check if AudioWorklet is supported
  if (!window.AudioWorklet || !window.AudioContext) {
    throw new Error('AudioWorklet is not supported in this browser');
  }

  // Create an AudioContext with 16kHz sample rate (required by ADK)
  const audioRecorderContext = new AudioContext({ sampleRate: 16000 });
  console.log("AudioContext sample rate:", audioRecorderContext.sampleRate);

  // Check if audioWorklet is available
  if (!audioRecorderContext.audioWorklet) {
    throw new Error('AudioWorklet is not available in this AudioContext');
  }

  // Load the AudioWorklet module
  // Use URL constructor with import.meta.url for proper path resolution
  const workletURL = "/worklets/pcm-recorder-processor.js";
  console.log('Loading AudioWorklet processor from:', workletURL);
  await audioRecorderContext.audioWorklet.addModule(workletURL);
  console.log('✅ AudioWorklet recorder processor loaded');

  // Check if getUserMedia is available
  const isSecure = window.location.protocol === 'https:' || window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    if (!isSecure) {
      throw new Error('Microphone access requires HTTPS. Please access the site via HTTPS or use localhost.');
    }
    throw new Error('getUserMedia is not supported in this browser. Please use a modern browser.');
  }

  // Request access to the microphone
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1 }, // Mono audio
  });
  const source = audioRecorderContext.createMediaStreamSource(micStream);

  // Create an AudioWorkletNode that uses the PCMProcessor
  const audioRecorderNode = new AudioWorkletNode(
    audioRecorderContext,
    "pcm-recorder-processor"
  );

  // Connect the microphone source to the worklet.
  source.connect(audioRecorderNode);
  audioRecorderNode.port.onmessage = (event) => {
    // Convert to 16-bit PCM
    const pcmData = convertFloat32ToPCM(event.data);

    // Send the PCM data to the handler.
    audioRecorderHandler(pcmData);
  };
  return [audioRecorderNode, audioRecorderContext, micStream];
}

/**
 * Stop the microphone.
 */
export function stopMicrophone(micStream) {
  if (micStream) {
    micStream.getTracks().forEach((track) => track.stop());
    console.log("stopMicrophone(): Microphone stopped.");
  }
}

// Convert Float32 samples to 16-bit PCM.
function convertFloat32ToPCM(inputData) {
  // Create an Int16Array of the same length.
  const pcm16 = new Int16Array(inputData.length);
  for (let i = 0; i < inputData.length; i++) {
    // Multiply by 0x7fff (32767) to scale the float value to 16-bit PCM range.
    pcm16[i] = inputData[i] * 0x7fff;
  }
  // Return the underlying ArrayBuffer.
  return pcm16.buffer;
}

