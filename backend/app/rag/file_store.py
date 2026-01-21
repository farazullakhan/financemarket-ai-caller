"""
File-based storage fallback for when MindsDB is not available
Uses JSON files to store knowledge base
"""
import json
import os
import re
from typing import List, Dict, Optional
from pathlib import Path
from app.config import settings
import logging

logger = logging.getLogger(__name__)

class FileVectorStore:
    """File-based storage for knowledge base (fallback when MindsDB unavailable)"""
    
    def __init__(self):
        # Create storage directory
        self.storage_dir = Path(__file__).parent.parent.parent / "data" / "vector_storage"
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.knowledge_file = self.storage_dir / "knowledge_base.json"
        self.knowledge_base_dir = Path(__file__).parent.parent.parent / "data" / "knowledge_base"
        self._load_data()
    
    def _load_data(self):
        """Load knowledge base from file, or load directly from JSON files if file doesn't exist"""
        if self.knowledge_file.exists():
            try:
                with open(self.knowledge_file, 'r', encoding='utf-8') as f:
                    self.data = json.load(f)
                    if self.data:
                        logger.info(f"Loaded {len(self.data)} documents from knowledge_base.json")
                        return
            except Exception as e:
                logger.warning(f"Error loading knowledge base file: {e}")
        
        # If file doesn't exist or is empty, load directly from JSON files
        self.data = []
        self._load_from_json_files()
    
    def _load_from_json_files(self):
        """Load knowledge base directly from JSON files in data/knowledge_base/"""
        if not self.knowledge_base_dir.exists():
            logger.warning(f"Knowledge base directory not found: {self.knowledge_base_dir}")
            return
        
        # Load lab_tests.json
        lab_tests_file = self.knowledge_base_dir / "lab_tests.json"
        if lab_tests_file.exists():
            try:
                with open(lab_tests_file, 'r', encoding='utf-8') as f:
                    lab_tests = json.load(f)
                    for test in lab_tests:
                        doc_text = f"""Test: {test.get('name', '')}
Description: {test.get('description', '')}
Preparation: {test.get('preparation', '')}
Price: ₹{test.get('price', '')}
Report Time: {test.get('report_time', '')}
Sample Type: {test.get('sample_type', '')}"""
                        self.data.append({
                            "content": doc_text,
                            "metadata": {
                                "category": "lab_tests",
                                "source": "lab_tests.json",
                                "test_id": test.get('id', '')
                            },
                            "category": "lab_tests"
                        })
                logger.info(f"Loaded {len(lab_tests)} lab tests from JSON")
            except Exception as e:
                logger.error(f"Error loading lab_tests.json: {e}")
        
        # Load doctors.json
        doctors_file = self.knowledge_base_dir / "doctors.json"
        if doctors_file.exists():
            try:
                with open(doctors_file, 'r', encoding='utf-8') as f:
                    doctors = json.load(f)
                    for doc in doctors:
                        doc_text = f"""Doctor: {doc.get('name', '')}
Specialization: {doc.get('specialization', '')}
Experience: {doc.get('experience', '')} years
Hospital: {doc.get('hospital', '')}
Location: {doc.get('location', '')}
Languages: {', '.join(doc.get('languages', []))}
Consultation Fee: ₹{doc.get('fee', '')}
Available: {doc.get('available', 'Yes')}"""
                        self.data.append({
                            "content": doc_text,
                            "metadata": {
                                "category": "doctors",
                                "source": "doctors.json",
                                "doctor_id": doc.get('id', ''),
                                "specialization": doc.get('specialization', '')
                            },
                            "category": "doctors"
                        })
                logger.info(f"Loaded {len(doctors)} doctors from JSON")
            except Exception as e:
                logger.error(f"Error loading doctors.json: {e}")
        
        # Load hospitals.json
        hospitals_file = self.knowledge_base_dir / "hospitals.json"
        if hospitals_file.exists():
            try:
                with open(hospitals_file, 'r', encoding='utf-8') as f:
                    hospitals = json.load(f)
                    for hosp in hospitals:
                        pharmacy_info = hosp.get('pharmacy', '')
                        pharmacy_timings = hosp.get('pharmacy_timings', '')
                        if pharmacy_timings:
                            pharmacy_info = f"{pharmacy_info} (Timings: {pharmacy_timings})"
                        
                        doc_text = f"""Hospital: {hosp.get('name', '')}
Location: {hosp.get('location', '')}
Address: {hosp.get('address', '')}
Departments: {', '.join(hosp.get('departments', []))}
OPD Timings: {hosp.get('opd_timings', '')}
Emergency: {hosp.get('emergency', '')}
Parking: {hosp.get('parking', '')}
Pharmacy: {pharmacy_info}
Cafeteria: {hosp.get('cafeteria', '')}"""
                        self.data.append({
                            "content": doc_text,
                            "metadata": {
                                "category": "hospitals",
                                "source": "hospitals.json",
                                "hospital_id": hosp.get('id', '')
                            },
                            "category": "hospitals"
                        })
                logger.info(f"Loaded {len(hospitals)} hospitals from JSON")
            except Exception as e:
                logger.error(f"Error loading hospitals.json: {e}")
        
        # Load pharmacy.json
        pharmacy_file = self.knowledge_base_dir / "pharmacy.json"
        if pharmacy_file.exists():
            try:
                with open(pharmacy_file, 'r', encoding='utf-8') as f:
                    pharmacy_items = json.load(f)
                    for item in pharmacy_items:
                        doc_text = f"""Medicine: {item.get('name', '')}
Description: {item.get('description', '')}
Price: ₹{item.get('price', '')}
Available: {item.get('available', 'Yes')}
Category: {item.get('category', '')}"""
                        self.data.append({
                            "content": doc_text,
                            "metadata": {
                                "category": "pharmacy",
                                "source": "pharmacy.json",
                                "medicine_id": item.get('id', '')
                            },
                            "category": "pharmacy"
                        })
                logger.info(f"Loaded {len(pharmacy_items)} pharmacy items from JSON")
            except Exception as e:
                logger.error(f"Error loading pharmacy.json: {e}")
        
        logger.info(f"Total loaded: {len(self.data)} documents from knowledge base JSON files")
    
    def _save_data(self):
        """Save knowledge base to file"""
        try:
            with open(self.knowledge_file, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving knowledge base file: {e}")
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        category: Optional[str] = None
    ):
        """Add documents to knowledge base"""
        for i, doc in enumerate(documents):
            doc_id = ids[i] if ids and i < len(ids) else f"doc_{len(self.data)}"
            metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
            cat = category or metadata.get("category", "general")
            
            # Check if document already exists
            existing = next((item for item in self.data if item.get("id") == doc_id), None)
            if existing:
                existing["content"] = doc
                existing["category"] = cat
                existing["metadata"] = metadata
            else:
                self.data.append({
                    "id": doc_id,
                    "content": doc,
                    "category": cat,
                    "metadata": metadata
                })
        
        self._save_data()
        logger.info(f"Added {len(documents)} documents to file storage")
    
    def search(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Search for similar documents using simple text matching
        Improved to handle acronyms, case-insensitive matching, and partial word matches
        """
        query_lower = query.lower().strip()
        # Remove common question words for better matching
        stop_words = {"what", "is", "are", "the", "a", "an", "for", "with", "about", "how", "when", "where", "why"}
        query_words = [w for w in query_lower.split() if w not in stop_words and len(w) > 1]
        
        # If no meaningful words after filtering, use original query words
        if not query_words:
            query_words = query_lower.split()
        
        # Also check for the full query as a substring (for acronyms like "cbc")
        query_as_phrase = query_lower.replace("?", "").replace("!", "").strip()
        
        results = []
        for item in self.data:
            # Filter by category if specified
            if category and item.get("category") != category:
                continue
            
            content_lower = item.get("content", "").lower()
            content_original = item.get("content", "")
            
            score = 0
            
            # 1. Exact phrase match (highest priority) - for "cbc" matching "cbc" in content
            if query_as_phrase and query_as_phrase in content_lower:
                score += 10  # High score for exact phrase
            
            # 2. Check if any query word is found as substring (for acronyms)
            for word in query_words:
                if word in content_lower:
                    # Check if it's a whole word match or substring
                    if re.search(r'\b' + re.escape(word) + r'\b', content_lower):
                        score += 3  # Whole word match
                    else:
                        score += 2  # Substring match (like "cbc" in "cbc")
            
            # 3. Check for acronym expansion (e.g., "cbc" -> "complete blood count")
            # If query is a short acronym (2-5 chars), check if it appears in parentheses
            if len(query_as_phrase) <= 5 and len(query_as_phrase) >= 2:
                # Look for pattern like "Complete Blood Count (CBC)"
                acronym_pattern = rf'\([^)]*{re.escape(query_as_phrase.upper())}[^)]*\)'
                if re.search(acronym_pattern, content_original, re.IGNORECASE):
                    score += 5  # Acronym match in parentheses
            
            if score > 0:
                results.append({
                    "content": content_original,
                    "metadata": item.get("metadata", {}),
                    "category": item.get("category", ""),
                    "score": score
                })
        
        # Sort by score (higher is better) and return top_k
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results[:top_k]

