
import asyncio
import websockets
import json
import base64
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

AGENT_ID = "qualifier"
URI = f"ws://localhost:8000/api/v1/ws/agents/{AGENT_ID}"

async def test_agent_audio():
    logger.info(f"Connecting to {URI}...")
    try:
        async with websockets.connect(URI) as websocket:
            logger.info("✅ Connected to WebSocket")
            
            # Wait for session_started
            response = await websocket.recv()
            data = json.loads(response)
            logger.info(f"Received: {data['type']}")
            if data['type'] == 'session_started':
                logger.info("✅ Session started successfully")
            
            # Send a text message to trigger a response
            message = {
                "type": "text",
                "text": "Hello, can you hear me?"
            }
            await websocket.send(json.dumps(message))
            logger.info(f"Sent message: {message['text']}")
            
            # Listen for responses
            audio_chunks_received = 0
            text_chunks_received = 0
            
            try:
                while True:
                    response = await asyncio.wait_for(websocket.recv(), timeout=10.0)
                    # Try to parse as JSON
                    try:
                        data = json.loads(response)
                        msg_type = data.get('type')
                        
                        logger.info(f"Received message type: {msg_type}")
                        if msg_type is None:
                             logger.info(f"Raw message content (snippet): {str(data)[:200]}")

                        if msg_type == 'audio_chunk':
                            audio_chunks_received += 1
                            audio_len = len(data.get('audio_base64', ''))
                            if audio_chunks_received == 1:
                                logger.info(f"✅ Received FIRST audio chunk! (Size: {audio_len} chars)")
                            if audio_chunks_received % 10 == 0:
                                logger.info(f"Received {audio_chunks_received} audio chunks so far...")
                                
                        elif msg_type == 'text_chunk':
                            text_chunks_received += 1
                            logger.info(f"Received text chunk: {data.get('text')}")
                            
                        elif msg_type == 'complete':
                            logger.info("✅ Received 'complete' message - Turn finished")
                            break
                            
                        elif msg_type == 'error':
                            logger.error(f"❌ Received error: {data.get('error')}")
                            break
                            
                    except json.JSONDecodeError:
                        logger.info(f"Received non-JSON message: {response[:100]}...")
                        pass
                        
                    if audio_chunks_received > 5:
                        logger.info("✅ Received sufficient audio chunks. Test Passed!")
                        break
                        
            except asyncio.TimeoutError:
                logger.warning("Timeout waiting for response")
            
            if audio_chunks_received > 0:
                logger.info(f"TEST PASSED: Received {audio_chunks_received} audio chunks and {text_chunks_received} text chunks")
                return True
            else:
                logger.error("TEST FAILED: No audio chunks received")
                return False
                
    except ConnectionRefusedError:
        logger.error("❌ Connection refused. Is the server running on localhost:8000?")
        return False
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = asyncio.run(test_agent_audio())
    if not success:
        sys.exit(1)
