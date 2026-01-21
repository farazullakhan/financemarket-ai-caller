from typing import Optional
import re
from app.config import settings

def detect_language(text: str) -> str:
    """
    Simple language detection based on script and common words.
    For production, use langdetect or similar library.
    """
    # Check for Hindi/Devanagari script
    if re.search(r'[\u0900-\u097F]', text):
        return "hi"
    
    # Check for common Hindi words
    hindi_words = ['है', 'कर', 'के', 'से', 'में', 'या']
    if any(word in text for word in hindi_words):
        return "hi"
    
    # Default to English
    return settings.DEFAULT_LANGUAGE

