"""
Intent Classification Service using RoBERTa (facebook/bart-large-mnli)
Zero-shot classification for hospital assistant intents
"""
from transformers import pipeline
from typing import Dict, List, Optional
import logging
from app.config import settings

logger = logging.getLogger(__name__)

class IntentClassificationService:
    """Service for zero-shot intent classification using RoBERTa"""
    
    def __init__(self):
        self.classifier = None
        if settings.USE_INTENT_CLASSIFICATION:
            try:
                # Suppress transformers device messages
                import os
                os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
                
                # Initialize zero-shot classification pipeline
                self.classifier = pipeline(
                    "zero-shot-classification",
                    model=settings.INTENT_MODEL_NAME,
                    device=-1  # Use CPU (-1) or GPU (0, 1, etc.)
                )
                logger.info(f"Intent classification service initialized with {settings.INTENT_MODEL_NAME}")
            except Exception as e:
                logger.warning(f"Failed to initialize intent classifier: {e}")
                logger.warning("Intent classification will be disabled")
    
    def classify_intent(self, text: str, candidate_labels: Optional[List[str]] = None) -> Dict[str, any]:
        """
        Classify user intent using zero-shot classification
        
        Args:
            text: User input text
            candidate_labels: List of possible intent labels
        
        Returns:
            Dictionary with 'label', 'score', and 'scores' for all labels
        """
        if not self.classifier:
            return {"label": "general", "score": 1.0}
        
        # Default intent labels for hospital assistant
        if not candidate_labels:
            candidate_labels = [
                "doctor_search",
                "appointment_booking",
                "hospital_information",
                "lab_test_query",
                "pharmacy_inquiry",
                "billing_inquiry",
                "emergency_assistance",
                "general_query"
            ]
        
        try:
            result = self.classifier(text, candidate_labels, multi_label=False)
            
            return {
                "label": result["labels"][0],  # Top predicted label
                "score": result["scores"][0],  # Confidence score
                "scores": dict(zip(result["labels"], result["scores"]))  # All scores
            }
        except Exception as e:
            logger.error(f"Intent classification error: {e}")
            return {"label": "general", "score": 1.0}
    
    def classify_with_custom_labels(self, text: str, labels: List[str]) -> Dict[str, any]:
        """
        Classify intent with custom labels
        
        Args:
            text: User input text
            labels: Custom intent labels
        
        Returns:
            Classification result
        """
        return self.classify_intent(text, labels)

