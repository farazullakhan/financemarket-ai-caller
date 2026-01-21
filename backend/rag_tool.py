
import logging
from app.rag.retrieval import RAGRetriever

logger = logging.getLogger(__name__)

# Initialize RAG retriever
_rag_retriever = None

def get_rag_retriever():
    global _rag_retriever
    if _rag_retriever is None:
        _rag_retriever = RAGRetriever()
    return _rag_retriever

def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for relevant information about Apollo Hospitals, 
    doctors, departments, facilities, etc.
    
    Args:
        query: The search query string.
    """
    try:
        retriever = get_rag_retriever()
        logger.info(f"🔍 RAG Tool: Searching for '{query}'")
        
        retrieved_docs = retriever.retrieve_context(
            query=query,
            category=None,
            top_k=5
        )
        
        if not retrieved_docs:
            return "No relevant information found in the hospital records."
        
        context = retriever.format_context_for_llm(retrieved_docs)
        return context
        
    except Exception as e:
        logger.error(f"Error in RAG tool: {e}")
        return f"Error retrieving information: {str(e)}"

# Schema for Gemini Function Calling
SEARCH_KNOWLEDGE_BASE_SCHEMA = {
    "name": "search_knowledge_base",
    "description": "Search the knowledge base for hospital information, doctors, and services.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": "The search query (e.g., 'doctors for headache', 'pharmacy timings')"
            }
        },
        "required": ["query"]
    }
}
