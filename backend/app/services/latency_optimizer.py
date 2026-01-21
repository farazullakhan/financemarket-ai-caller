"""
Latency Optimization Utilities for Speech-to-Speech
"""
import time
import logging
from typing import Dict, Optional
from collections import deque
import asyncio

logger = logging.getLogger(__name__)

class LatencyTracker:
    """Track latency at each stage of the pipeline"""
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.metrics: Dict[str, float] = {}
        self.start_time = time.time()
    
    def mark(self, stage: str):
        """Mark a latency checkpoint"""
        self.metrics[stage] = time.time() - self.start_time
    
    def get_latency(self, stage: str) -> Optional[float]:
        """Get latency for a specific stage"""
        return self.metrics.get(stage)
    
    def get_total_latency(self) -> float:
        """Get total latency so far"""
        return time.time() - self.start_time
    
    def get_summary(self) -> Dict[str, float]:
        """Get latency summary with intervals"""
        summary = {}
        prev_time = 0.0
        
        for stage, timestamp in sorted(self.metrics.items(), key=lambda x: x[1]):
            summary[stage] = timestamp - prev_time
            prev_time = timestamp
        
        summary['total'] = self.get_total_latency()
        return summary

class AudioChunkBuffer:
    """Buffer audio chunks for optimal latency"""
    
    def __init__(self, max_chunk_size_ms: int = 30, min_chunk_size_ms: int = 10):
        """
        Args:
            max_chunk_size_ms: Maximum chunk size in milliseconds (default: 30ms for low latency)
            min_chunk_size_ms: Minimum chunk size in milliseconds (default: 10ms)
        """
        self.max_chunk_size_ms = max_chunk_size_ms
        self.min_chunk_size_ms = min_chunk_size_ms
        self.buffer = deque()
        self.sample_rate = 16000  # 16kHz
        self.bytes_per_ms = (self.sample_rate * 2) // 1000  # 16-bit mono = 2 bytes per sample
    
    def add_chunk(self, audio_bytes: bytes, timestamp: float = None):
        """Add audio chunk to buffer"""
        if timestamp is None:
            timestamp = time.time()
        self.buffer.append((audio_bytes, timestamp))
    
    def get_optimal_chunk(self) -> Optional[bytes]:
        """Get optimally sized chunk from buffer"""
        if not self.buffer:
            return None
        
        # Calculate target size
        target_size = (self.max_chunk_size_ms * self.bytes_per_ms)
        min_size = (self.min_chunk_size_ms * self.bytes_per_ms)
        
        # Collect chunks until we reach target size
        collected = []
        total_size = 0
        
        while self.buffer and total_size < target_size:
            chunk, _ = self.buffer[0]
            if total_size + len(chunk) <= target_size * 1.5:  # Allow some overflow
                collected.append(self.buffer.popleft()[0])
                total_size += len(chunk)
            else:
                break
        
        if not collected:
            return None
        
        # If we have enough data, return it
        if total_size >= min_size:
            return b''.join(collected)
        
        # Otherwise, wait for more data
        # Put chunks back if we don't have enough
        for chunk in collected:
            self.buffer.appendleft((chunk, time.time()))
        
        return None
    
    def clear(self):
        """Clear the buffer"""
        self.buffer.clear()

class LatencyOptimizer:
    """Optimize latency for speech-to-speech pipeline"""
    
    @staticmethod
    def optimize_audio_chunk_size(sample_rate: int = 16000, target_latency_ms: int = 30) -> int:
        """
        Calculate optimal audio chunk size for target latency
        
        Args:
            sample_rate: Audio sample rate (default: 16kHz)
            target_latency_ms: Target latency in milliseconds (default: 30ms)
        
        Returns:
            Optimal chunk size in bytes
        """
        # 16-bit mono = 2 bytes per sample
        bytes_per_sample = 2
        samples_per_ms = sample_rate // 1000
        bytes_per_ms = samples_per_ms * bytes_per_sample
        optimal_size = target_latency_ms * bytes_per_ms
        return int(optimal_size)
    
    @staticmethod
    def should_start_rag_early(transcription_length: int, min_length: int = 10) -> bool:
        """
        Determine if RAG retrieval should start early based on partial transcription
        
        Args:
            transcription_length: Length of current transcription
            min_length: Minimum length to start RAG (default: 10 characters)
        
        Returns:
            True if RAG should start early
        """
        return transcription_length >= min_length
    
    @staticmethod
    def should_start_response_early(transcription_complete: bool, has_rag_context: bool) -> bool:
        """
        Determine if response generation should start early
        
        Args:
            transcription_complete: Whether transcription is complete
            has_rag_context: Whether RAG context is available
        
        Returns:
            True if response should start early
        """
        # Start response as soon as we have transcription and RAG context
        return transcription_complete and has_rag_context
    
    @staticmethod
    async def parallel_rag_and_transcription(
        transcription_task: asyncio.Task,
        rag_retriever,
        query: str,
        category: Optional[str] = None
    ):
        """
        Run RAG retrieval in parallel with transcription completion
        
        Args:
            transcription_task: Async task for transcription
            rag_retriever: RAG retriever instance
            query: Query string (may be partial)
            category: Optional category filter
        
        Returns:
            Tuple of (transcription, rag_context)
        """
        # Start RAG retrieval as soon as we have enough text
        rag_task = None
        if len(query) >= 10:  # Start RAG early if we have enough text
            rag_task = asyncio.create_task(
                asyncio.to_thread(
                    rag_retriever.retrieve_context,
                    query=query,
                    category=category
                )
            )
        
        # Wait for transcription
        transcription = await transcription_task
        
        # Wait for RAG if it was started
        rag_context = None
        if rag_task:
            try:
                retrieved_docs = await rag_task
                if retrieved_docs:
                    rag_context = rag_retriever.format_context_for_llm(retrieved_docs)
            except Exception as e:
                logger.warning(f"RAG retrieval error: {e}")
        
        return transcription, rag_context



