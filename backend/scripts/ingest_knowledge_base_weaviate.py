"""
Script to ingest knowledge base documents into Weaviate
"""
import json
import sys
import os
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.rag.weaviate_store import WeaviateVectorStore
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_json_data(file_path: str) -> list:
    """Load JSON data file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def ingest_knowledge_base():
    """Ingest all knowledge base files into Weaviate"""
    vector_store = WeaviateVectorStore()
    
    if not vector_store.client:
        logger.error("Weaviate not available. Please check your connection.")
        return
    
    data_dir = Path(__file__).parent.parent / "data" / "knowledge_base"
    
    # Ingest doctors
    doctors_file = data_dir / "doctors.json"
    if doctors_file.exists():
        doctors = load_json_data(str(doctors_file))
        documents = []
        metadatas = []
        ids = []
        
        for doc in doctors:
            doc_text = f"""Doctor: {doc.get('name', '')}
Specialization: {doc.get('specialization', '')}
Experience: {doc.get('experience', '')} years
Hospital: {doc.get('hospital', '')}
Location: {doc.get('location', '')}
Languages: {', '.join(doc.get('languages', []))}
Consultation Fee: ₹{doc.get('fee', '')}
Available: {doc.get('available', 'Yes')}"""
            documents.append(doc_text)
            metadatas.append({
                "category": "doctors",
                "source": "doctors.json",
                "doctor_id": doc.get('id', ''),
                "specialization": doc.get('specialization', '')
            })
            ids.append(f"doctor_{doc.get('id', '')}")
        
        vector_store.add_documents(documents, metadatas, ids, category="doctors")
        logger.info(f"Ingested {len(doctors)} doctor profiles")
    
    # Ingest hospitals
    hospitals_file = data_dir / "hospitals.json"
    if hospitals_file.exists():
        hospitals = load_json_data(str(hospitals_file))
        documents = []
        metadatas = []
        ids = []
        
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
            documents.append(doc_text)
            metadatas.append({
                "category": "hospitals",
                "source": "hospitals.json",
                "hospital_id": hosp.get('id', '')
            })
            ids.append(f"hospital_{hosp.get('id', '')}")
        
        vector_store.add_documents(documents, metadatas, ids, category="hospitals")
        logger.info(f"Ingested {len(hospitals)} hospital records")
    
    # Ingest lab tests
    lab_tests_file = data_dir / "lab_tests.json"
    if lab_tests_file.exists():
        lab_tests = load_json_data(str(lab_tests_file))
        documents = []
        metadatas = []
        ids = []
        
        for test in lab_tests:
            doc_text = f"""Test: {test.get('name', '')}
Description: {test.get('description', '')}
Preparation: {test.get('preparation', '')}
Price: ₹{test.get('price', '')}
Report Time: {test.get('report_time', '')}
Sample Type: {test.get('sample_type', '')}"""
            documents.append(doc_text)
            metadatas.append({
                "category": "lab_tests",
                "source": "lab_tests.json",
                "test_id": test.get('id', '')
            })
            ids.append(f"lab_test_{test.get('id', '')}")
        
        vector_store.add_documents(documents, metadatas, ids, category="lab_tests")
        logger.info(f"Ingested {len(lab_tests)} lab test records")
    
    vector_store.close()
    logger.info("Knowledge base ingestion complete!")

if __name__ == "__main__":
    ingest_knowledge_base()

