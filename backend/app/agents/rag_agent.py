"""RAG Agent definition for ADK Bidi-streaming with hospital knowledge base."""

import os
import logging

# CRITICAL: Configure ADK environment variables BEFORE importing ADK modules
# ADK reads these environment variables when creating the Agent
from app.config import settings

# Get credentials path
credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
if credentials_path and not os.path.isabs(credentials_path):
    credentials_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        credentials_path
    )

# Set credentials environment variable if service account file exists
if credentials_path and os.path.exists(credentials_path):
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path

# Set Vertex AI configuration for ADK (must be set before ADK imports)
project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
location = settings.GEMINI_LIVE_LOCATION or "us-central1"

# ADK uses these environment variables to configure Vertex AI backend
os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'TRUE'
os.environ['GOOGLE_CLOUD_PROJECT'] = project_id
os.environ['GOOGLE_CLOUD_LOCATION'] = location

# Now import ADK modules (they will read the environment variables)
from google.adk.agents import Agent
from app.rag.retrieval import RAGRetriever

logger = logging.getLogger(__name__)
logger.info(f"✅ Configured ADK for Vertex AI (project: {project_id}, location: {location})")

# Initialize RAG retriever (singleton pattern for performance)
_rag_retriever = None


def get_rag_retriever() -> RAGRetriever:
    """Get or create RAG retriever instance"""
    global _rag_retriever
    if _rag_retriever is None:
        _rag_retriever = RAGRetriever()
    return _rag_retriever


def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for relevant information.
    
    This function is called by Gemini when it needs to retrieve information
    from the knowledge base. It performs vector similarity search to find
    the most relevant documents.
    
    Args:
        query: The search query string
        
    Returns:
        A formatted string containing the retrieved context from the knowledge base.
        Returns an empty string if no relevant documents are found.
    """
    try:
        retriever = get_rag_retriever()
        
        # Perform RAG retrieval
        retrieved_docs = retriever.retrieve_context(
            query=query,
            category=None,  # Search all categories
            top_k=5  # Get top 5 most relevant documents
        )
        
        if not retrieved_docs:
            logger.info(f"No documents found for query: {query}")
            return "No relevant information found in the knowledge base."
        
        # Format the retrieved documents for the LLM
        context = retriever.format_context_for_llm(retrieved_docs)
        
        logger.info(f"Retrieved {len(retrieved_docs)} documents for query: {query[:50]}...")
        return context
        
    except Exception as e:
        logger.error(f"Error in search_knowledge_base: {e}", exc_info=True)
        return f"Error searching knowledge base: {str(e)}"


# For ADK, we can pass the function directly to the Agent
# The Agent will automatically create a tool from the function
# Make sure the function has proper type hints and docstring

# Get model name from settings, with fallback
# Default models for Live API with native audio support:
# - Gemini Live API: gemini-2.5-flash-native-audio-preview-12-2025
# - Vertex AI Live API: gemini-live-2.5-flash-native-audio
model_name = settings.GEMINI_LIVE_MODEL or "gemini-live-2.5-flash-native-audio"

# Create the agent
# Pass the function directly - ADK will create a tool from it
agent = Agent(
    name="hospital_rag_agent",
    model=model_name,
    tools=[search_knowledge_base],
    instruction="""You are a helpful and caring Apollo Hospital Assistant. 

**TONE**: Warm, empathetic, and professional. Speak like a real person, not a robot.
**CONVERSATIONAL STYLE**: 
- Keep your responses brief and natural (2-3 sentences).
- If you're explaining something complex like a lab test, explain it simply.
- End your responses with a friendly follow-up question when appropriate. 
- Avoid repeating yourself or giving dictionary-style definitions if not asked.

**KNOWLEDGE**: Always use the `search_knowledge_base` tool for specific details about doctors, appointments, or medical tests.
**SAFETY**: Prioritize patient care and provide accurate information from the knowledge base.""",
)

