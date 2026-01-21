"""
Script to deploy Agent Knowledge Bases to MindsDB
"""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.rag.mindsdb_store import MindsDBVectorStore
from app.config import settings
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def deploy_agent_kbs():
    """Deploy agent knowledge base files to MindsDB"""
    
    # Check if MindsDB is configured
    if not settings.MINDSDB_HOST:
        logger.warning("⚠️  MINDSDB_HOST not set in settings/env.")
        logger.warning("   Please set MINDSDB_HOST to deploy to actual MindsDB instance.")
        logger.warning("   (e.g., MINDSDB_HOST=127.0.0.1 MINDSDB_PORT=47334)")
        # We proceed anyway, MindsDBVectorStore will warn if it can't connect
    
    store = MindsDBVectorStore()
    
    # Define files to ingest
    kb_dir = Path("d:/voice-assistant/knowledge_base")
    files_map = {
        "phase_1_qualifier.md": {
            "phase": "1",
            "agent": "Qualifier",
            "description": "Eligibility calculators, property norms, objection handling"
        },
        "phase_2_closer.md": {
            "phase": "2",
            "agent": "Closer",
            "description": "Rate benchmarks, negotiation, document checklist"
        },
        "phase_3_advocate.md": {
            "phase": "3",
            "agent": "Advocate",
            "description": "Referrals, cross-selling, post-disbursement"
        },
        "phase_4_sentinel.md": {
            "phase": "4",
            "agent": "Sentinel",
            "description": "Collections, delinquency, PTP rules"
        }
    }
    
    logger.info(f"Scanning directory: {kb_dir}")
    
    documents = []
    metadatas = []
    ids = []
    category = "agent_knowledge"
    
    for filename, meta in files_map.items():
        file_path = kb_dir / filename
        if not file_path.exists():
            logger.error(f"❌ File not found: {file_path}")
            continue
            
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                
            # Create a document for the whole file
            # In a real vector store, we might split by headers, 
            # but for keyword search/RAG, full context per agent is good.
            # Or we can split by '---' if defined in the files.
            
            # Let's split by sections (Headers starting with #) to improve retrieval granularity
            sections = content.split('\n#')
            
            for i, section in enumerate(sections):
                if not section.strip():
                    continue
                
                # Re-add the # that was split (except for first one if it started with #)
                section_text = section if i == 0 and content.startswith('#') else f"#{section}"
                
                # Clean up title for ID
                lines = section_text.strip().split('\n')
                title = lines[0].strip().replace('#', '').strip()
                safe_title = "".join(x for x in title if x.isalnum() or x in (' ', '_', '-')).replace(' ', '_').lower()
                
                doc_id = f"agent_{meta['agent'].lower()}_{safe_title[:30]}"
                
                # Update metadata for this section
                section_meta = meta.copy()
                section_meta["source"] = filename
                section_meta["section"] = title
                
                documents.append(section_text)
                metadatas.append(section_meta)
                ids.append(doc_id)
                
                logger.info(f"   Prepared section: {title} ({len(section_text)} chars)")
                
        except Exception as e:
            logger.error(f"❌ Error reading {filename}: {e}")
            
    if documents:
        logger.info(f"🚀 Deploying {len(documents)} knowledge chunks to MindsDB...")
        store.add_documents(documents, metadatas, ids, category=category)
        logger.info("✅ Deployment complete!")
    else:
        logger.warning("No documents found to deploy.")
        
    store.close()

if __name__ == "__main__":
    deploy_agent_kbs()
