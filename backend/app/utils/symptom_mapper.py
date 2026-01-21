"""
Symptom to Medical Department/Specialty Mapping
Maps common symptoms to appropriate medical specialties
"""
from typing import Optional, List, Dict

# Symptom to Department/Specialty mapping
SYMPTOM_MAPPING = {
    # Neurology & Head related
    "headache": ["Neurology", "General Medicine"],
    "migraine": ["Neurology"],
    "dizziness": ["Neurology", "General Medicine"],
    "seizure": ["Neurology"],
    "memory problem": ["Neurology"],
    "stroke": ["Neurology"],
    "head pain": ["Neurology", "General Medicine"],
    
    # Cardiology & Heart related
    "chest pain": ["Cardiology", "General Medicine"],
    "heart": ["Cardiology"],
    "cardiac": ["Cardiology"],
    "palpitation": ["Cardiology"],
    "breathing": ["Cardiology", "Pulmonology", "General Medicine"],
    "shortness of breath": ["Cardiology", "Pulmonology"],
    
    # General Medicine
    "fever": ["General Medicine"],
    "cold": ["General Medicine"],
    "cough": ["General Medicine", "Pulmonology"],
    "vomiting": ["General Medicine", "Gastroenterology"],
    "diarrhea": ["General Medicine", "Gastroenterology"],
    "nausea": ["General Medicine", "Gastroenterology"],
    
    # Gastrointestinal
    "stomach": ["Gastroenterology", "General Medicine"],
    "abdominal pain": ["Gastroenterology", "General Medicine"],
    "digestion": ["Gastroenterology"],
    "acid reflux": ["Gastroenterology"],
    
    # Orthopedic
    "joint pain": ["Orthopedics"],
    "back pain": ["Orthopedics", "General Medicine"],
    "knee pain": ["Orthopedics"],
    "bone": ["Orthopedics"],
    "fracture": ["Orthopedics"],
    
    # Dermatology
    "skin": ["Dermatology"],
    "rash": ["Dermatology"],
    "acne": ["Dermatology"],
    "hair": ["Dermatology"],
    
    # Women's Health
    "pregnancy": ["Gynecology"],
    "gynec": ["Gynecology"],
    "menstrual": ["Gynecology"],
    "pregnancy": ["Gynecology"],
    
    # Pediatrics
    "child": ["Pediatrics"],
    "baby": ["Pediatrics"],
    "infant": ["Pediatrics"],
    "pediatric": ["Pediatrics"],
    
    # Mental Health
    "depression": ["Psychiatry"],
    "anxiety": ["Psychiatry"],
    "stress": ["Psychiatry", "General Medicine"],
    "mental": ["Psychiatry"],
    
    # Ophthalmology
    "eye": ["Ophthalmology"],
    "vision": ["Ophthalmology"],
    "sight": ["Ophthalmology"],
    
    # ENT
    "ear": ["ENT"],
    "nose": ["ENT"],
    "throat": ["ENT"],
    "hearing": ["ENT"],
}

def map_symptom_to_department(symptom_text: str) -> Optional[str]:
    """
    Map symptom text to primary medical department
    
    Args:
        symptom_text: User's symptom description (e.g., "headache", "I have a headache")
    
    Returns:
        Primary department name or None if no match
    """
    symptom_lower = symptom_text.lower()
    
    # Check for direct matches
    for symptom, departments in SYMPTOM_MAPPING.items():
        if symptom in symptom_lower:
            return departments[0]  # Return primary department
    
    return None

def map_symptom_to_departments(symptom_text: str) -> List[str]:
    """
    Map symptom text to all relevant medical departments
    
    Args:
        symptom_text: User's symptom description
    
    Returns:
        List of department names
    """
    symptom_lower = symptom_text.lower()
    departments = []
    
    for symptom, depts in SYMPTOM_MAPPING.items():
        if symptom in symptom_lower:
            departments.extend(depts)
    
    # Remove duplicates while preserving order
    seen = set()
    unique_departments = []
    for dept in departments:
        if dept not in seen:
            seen.add(dept)
            unique_departments.append(dept)
    
    return unique_departments if unique_departments else ["General Medicine"]

def extract_symptom_from_text(text: str) -> Optional[str]:
    """
    Extract symptom keywords from user text
    
    Args:
        text: User's message (e.g., "I want to see doctor for my headache")
    
    Returns:
        Extracted symptom keyword or None
    """
    text_lower = text.lower()
    
    # Common patterns
    patterns = [
        "for my",
        "for a",
        "about my",
        "regarding",
        "suffering from",
        "having",
        "with",
    ]
    
    for pattern in patterns:
        if pattern in text_lower:
            # Extract text after pattern
            parts = text_lower.split(pattern, 1)
            if len(parts) > 1:
                symptom_part = parts[1].strip().split()[0:3]  # Get first few words
                symptom_phrase = " ".join(symptom_part)
                
                # Check if this maps to a known symptom
                if map_symptom_to_department(symptom_phrase):
                    return symptom_phrase
    
    # Direct symptom check in text
    for symptom in SYMPTOM_MAPPING.keys():
        if symptom in text_lower:
            return symptom
    
    return None

