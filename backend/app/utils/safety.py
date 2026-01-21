import re
from typing import List, Tuple
from app.config import settings

# Prohibited medical terms for diagnosis/treatment
PROHIBITED_TERMS = [
    r'\bdiagnos(e|is|ed|ing)\b',
    r'\btreat(ment|ed|ing)\b',
    r'\bprescrib(e|ed|ing|ption)\b',
    r'\bmedicat(e|ion|ed)\b',
    r'\bcure\b',
    r'\btherap(y|ies)\b',
]

# Warning patterns
WARNING_PATTERNS = [
    r'\bpain\b.*\b(severe|acute|chronic)',
    r'\bemergency\b',
    r'\bbleeding\b',
    r'\bchest pain\b',
    r'\bheart attack\b',
    r'\bstroke\b',
]

def check_medical_safety(user_query: str, assistant_response: str) -> Tuple[bool, List[str]]:
    """
    Check if response violates medical safety rules.
    Returns (is_safe, violations)
    """
    violations = []
    
    # Check for prohibited diagnostic/treatment language
    response_lower = assistant_response.lower()
    for pattern in PROHIBITED_TERMS:
        if re.search(pattern, response_lower, re.IGNORECASE):
            violations.append(f"Potential medical advice detected: {pattern}")
    
    # Check for emergency keywords
    query_lower = user_query.lower()
    is_emergency = any(re.search(pattern, query_lower, re.IGNORECASE) for pattern in WARNING_PATTERNS)
    
    if is_emergency:
        violations.append("Emergency keywords detected - ensure proper escalation")
    
    is_safe = len([v for v in violations if "Potential medical advice" in v]) == 0
    
    return is_safe, violations

def add_medical_disclaimer(response: str) -> str:
    """Add medical disclaimer to response if needed"""
    if settings.ENABLE_SAFETY_CHECKS:
        # Check if response contains health-related content
        health_keywords = ['doctor', 'medical', 'health', 'disease', 'symptom', 'test', 'treatment']
        if any(keyword in response.lower() for keyword in health_keywords):
            return f"{response}\n\n{settings.MEDICAL_DISCLAIMER}"
    return response

def mask_phi(text: str) -> str:
    """Mask Protected Health Information"""
    # Mask phone numbers
    text = re.sub(r'\b\d{10}\b', '[PHONE]', text)
    # Mask email
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    # Mask potential medical record numbers
    text = re.sub(r'\bMRN[:\s]*\d+\b', '[MRN]', text, re.IGNORECASE)
    return text

