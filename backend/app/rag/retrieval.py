from typing import List, Dict, Optional
from app.rag.mindsdb_store import MindsDBVectorStore

class RAGRetriever:
    """RAG retrieval system using MindsDB project"""
    
    def __init__(self):
        # Use MindsDB project directly (no separate database needed)
        self.vector_store = MindsDBVectorStore()
    
    def retrieve_context(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Retrieve relevant context from knowledge base
        """
        results = self.vector_store.search(
            query=query,
            category=category,
            top_k=top_k
        )
        
        return results
    
    def format_context_for_llm(self, retrieved_docs: List[Dict]) -> str:
        """Format retrieved documents as context for LLM"""
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            source = metadata.get("source", f"Document {i}")
            context_parts.append(f"[{source}]\n{content}")
        
        return "\n\n".join(context_parts)

