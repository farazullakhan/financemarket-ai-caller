"""
Weaviate Vector Store for RAG
Using Weaviate for high-performance vector search with hybrid search capabilities
"""
import json
from typing import List, Dict, Optional
from app.config import settings
import logging

logger = logging.getLogger(__name__)

class WeaviateVectorStore:
    """Vector store using Weaviate with hybrid search (vector + keyword)"""
    
    def __init__(self):
        self.client = None
        self.class_name = settings.WEAVIATE_CLASS_NAME
        self.embedding_model = None
        self.file_store = None
        
        try:
            import weaviate
            from weaviate.classes.config import Configure, Property, DataType
            
            # Initialize Weaviate client
            auth_config = None
            if settings.WEAVIATE_API_KEY:
                auth_config = weaviate.AuthApiKey(api_key=settings.WEAVIATE_API_KEY)
            
            # Parse URL
            url = settings.WEAVIATE_URL
            if url.startswith("http://"):
                url = url.replace("http://", "")
            elif url.startswith("https://"):
                url = url.replace("https://", "")
            
            host = url.split(":")[0] if ":" in url else url
            port = int(url.split(":")[1].split("/")[0]) if ":" in url else 8080
            is_secure = settings.WEAVIATE_URL.startswith("https://")
            
            # Connect based on host
            if "localhost" in host or "127.0.0.1" in host:
                self.client = weaviate.connect_to_local(
                    host=host,
                    port=port,
                    auth_credentials=auth_config
                )
            else:
                self.client = weaviate.connect_to_custom(
                    http_host=host,
                    http_port=port,
                    http_secure=is_secure,
                    auth_credentials=auth_config
                )
            
            # Setup schema if not exists
            self._setup_schema()
            
            # Initialize embedding model
            self._setup_embedding_model()
            
            logger.info("Connected to Weaviate")
        except ImportError:
            logger.warning("Weaviate client not installed. Install with: pip install weaviate-client")
            # Fallback to file storage
            from app.rag.file_store import FileVectorStore
            self.file_store = FileVectorStore()
        except Exception as e:
            logger.warning(f"Weaviate connection failed: {e}")
            logger.info("Using file-based storage fallback")
            # Fallback to file storage
            from app.rag.file_store import FileVectorStore
            self.file_store = FileVectorStore()
    
    def _setup_embedding_model(self):
        """Setup embedding model (Gemini or OpenAI)"""
        if settings.USE_GEMINI_EMBEDDINGS:
            try:
                from google import genai
                if settings.GEMINI_API_KEY:
                    self.genai_client = genai.Client(api_key=settings.GEMINI_API_KEY)
                    self.embedding_model = "gemini"
                    logger.info("Using Gemini embeddings")
                else:
                    logger.warning("GEMINI_API_KEY not set, embeddings will fail")
            except Exception as e:
                logger.warning(f"Gemini embedding setup failed: {e}")
        elif settings.USE_OPENAI_EMBEDDINGS:
            try:
                import openai
                if settings.OPENAI_API_KEY:
                    self.embedding_model = "openai"
                    logger.info("Using OpenAI embeddings")
                else:
                    logger.warning("OPENAI_API_KEY not set, embeddings will fail")
            except Exception as e:
                logger.warning(f"OpenAI embedding setup failed: {e}")
    
    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text"""
        if self.embedding_model == "gemini":
            try:
                from google.genai import types
                result = self.genai_client.models.embed_content(
                    model=settings.GEMINI_EMBEDDING_MODEL,
                    contents=text,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
                )
                return result.embeddings[0].values
            except Exception as e:
                logger.error(f"Gemini embedding generation failed: {e}")
                raise
        elif self.embedding_model == "openai":
            try:
                import openai
                response = openai.embeddings.create(
                    model=settings.OPENAI_EMBEDDING_MODEL,
                    input=text
                )
                return response.data[0].embedding
            except Exception as e:
                logger.error(f"OpenAI embedding generation failed: {e}")
                raise
        else:
            raise ValueError("No embedding model configured")
    
    def _setup_schema(self):
        """Setup Weaviate schema for knowledge base"""
        if not self.client:
            return
        
        try:
            from weaviate.classes.config import Configure, Property, DataType
            
            # Check if class already exists
            if self.client.collections.exists(self.class_name):
                logger.info(f"Weaviate class '{self.class_name}' already exists")
                return
            
            # Create collection with schema
            self.client.collections.create(
                name=self.class_name,
                vectorizer_config=Configure.Vectorizer.none(),  # We'll provide vectors manually
                properties=[
                    Property(name="content", data_type=DataType.TEXT),
                    Property(name="category", data_type=DataType.TEXT),
                    Property(name="metadata", data_type=DataType.TEXT),  # JSON as string
                    Property(name="doc_id", data_type=DataType.TEXT),
                ]
            )
            
            logger.info(f"Created Weaviate class '{self.class_name}'")
        except Exception as e:
            logger.warning(f"Schema setup warning: {e}")
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        category: Optional[str] = None
    ):
        """Add documents to Weaviate with embeddings"""
        if self.client:
            self._add_to_weaviate(documents, metadatas, ids, category)
        elif self.file_store:
            self.file_store.add_documents(documents, metadatas, ids, category)
        else:
            logger.warning("Cannot add documents - no storage available")
    
    def _add_to_weaviate(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        category: Optional[str] = None
    ):
        """Add documents to Weaviate"""
        if not self.client:
            return
        
        try:
            collection = self.client.collections.get(self.class_name)
            
            objects_to_add = []
            for i, doc in enumerate(documents):
                doc_id = ids[i] if ids and i < len(ids) else f"doc_{i}"
                metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
                cat = category or metadata.get("category", "general")
                
                # Generate embedding
                try:
                    embedding = self._generate_embedding(doc)
                except Exception as e:
                    logger.error(f"Failed to generate embedding for document {doc_id}: {e}")
                    continue
                
                # Prepare object
                obj = {
                    "content": doc,
                    "category": cat,
                    "metadata": json.dumps(metadata),
                    "doc_id": doc_id
                }
                
                objects_to_add.append({
                    "properties": obj,
                    "vector": embedding
                })
            
            # Batch insert
            if objects_to_add:
                collection.data.insert_many(objects_to_add)
                logger.info(f"Added {len(objects_to_add)} documents to Weaviate")
        except Exception as e:
            logger.error(f"Error adding documents to Weaviate: {e}")
            # Fallback to file storage
            if self.file_store:
                logger.info("Falling back to file storage")
                self.file_store.add_documents(documents, metadatas, ids, category)
    
    def search(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Search using Weaviate hybrid search (vector + keyword)
        """
        if self.client:
            return self._search_weaviate(query, category, top_k)
        elif self.file_store:
            return self.file_store.search(query, category, top_k)
        else:
            logger.warning("Cannot search - no storage available")
            return []
    
    def _search_weaviate(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """Search using Weaviate hybrid search"""
        if not self.client:
            return []
        
        try:
            collection = self.client.collections.get(self.class_name)
            
            # Generate query embedding
            query_embedding = self._generate_embedding(query)
            
            # Build query with vector search
            query_builder = collection.query.near_vector(
                near_vector=query_embedding,
                limit=top_k * 2  # Get more results for filtering
            )
            
            # Add category filter if specified
            if category:
                from weaviate.classes.query import Filter
                query_builder = query_builder.where(
                    Filter.by_property("category").equal(category)
                )
            
            # Execute query
            response = query_builder.do()
            
            # Process results
            results = []
            # Handle response format (varies by Weaviate version)
            if hasattr(response, 'objects'):
                objects = response.objects
            elif isinstance(response, list):
                objects = response
            else:
                objects = []
            
            for obj in objects:
                try:
                    # Handle different object formats
                    if hasattr(obj, 'properties'):
                        props = obj.properties
                        distance = obj.metadata.distance if hasattr(obj.metadata, 'distance') else 0
                    elif isinstance(obj, dict):
                        props = obj.get('properties', {})
                        distance = obj.get('metadata', {}).get('distance', 0)
                    else:
                        continue
                    
                    try:
                        metadata = json.loads(props.get("metadata", "{}"))
                    except:
                        metadata = {}
                    
                    results.append({
                        "content": props.get("content", ""),
                        "metadata": metadata,
                        "category": props.get("category", ""),
                        "score": 1 - distance  # Convert distance to similarity (1 - distance)
                    })
                except Exception as e:
                    logger.warning(f"Error processing result: {e}")
                    continue
            
            # Sort by score (higher similarity = better)
            results.sort(key=lambda x: x.get("score", 0), reverse=True)
            
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def close(self):
        """Close Weaviate connection"""
        if self.client:
            self.client.close()

