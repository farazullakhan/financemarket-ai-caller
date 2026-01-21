"""
MindsDB Vector Store for RAG
Using MindsDB SDK (HTTP API) for better cloud compatibility
"""
import json
from typing import List, Dict, Optional
from app.config import settings
import logging
import signal
import threading
import requests

logger = logging.getLogger(__name__)

class MindsDBVectorStore:
    """Vector store using MindsDB SDK with file-based fallback"""
    
    def __init__(self):
        self.server = None
        self.project = None
        self.database = None
        self.project_name = None
        self.connection = None
        self.cursor = None
        self.file_store = None
        self._connection_attempted = False
        self._connection_successful = False
        
        # Don't connect during init - use lazy connection
        # Connection will happen on first use
        logger.info("MindsDBVectorStore initialized (lazy connection - will connect on first use)")
    
    def _ensure_connection(self):
        """Lazy connection - only connect when needed (non-blocking)"""
        if self._connection_attempted:
            return self._connection_successful
        
        self._connection_attempted = True
        
        # Initialize file store as fallback first (fast, no connection needed)
        if not self.file_store:
            from app.rag.file_store import FileVectorStore
            self.file_store = FileVectorStore()
        
        # Check if MindsDB is configured
        if not settings.MINDSDB_HOST:
            logger.debug("MindsDB not configured, using file-based storage")
            self._connection_successful = False
            return False
        
        # Try MindsDB SDK first (for cloud instances) - in background thread to not block
        try:
            import mindsdb_sdk
            
            # Check if MindsDB settings are configured
            if not settings.MINDSDB_HOST:
                raise ValueError("MINDSDB_HOST not configured")
            
            # Build connection URL - use HTTP for cloud instances
            # Handle different URL formats
            if settings.MINDSDB_HOST.startswith('http://') or settings.MINDSDB_HOST.startswith('https://'):
                api_url = settings.MINDSDB_HOST.rstrip('/')  # Remove trailing slash
            elif 'cloud.mindsdb.com' in settings.MINDSDB_HOST or (settings.MINDSDB_PORT and settings.MINDSDB_PORT == 443):
                api_url = f"https://{settings.MINDSDB_HOST}"
            else:
                port = settings.MINDSDB_PORT or 47334  # Default port
                api_url = f"http://{settings.MINDSDB_HOST}:{port}"
            
            # Ensure URL doesn't have trailing slash (MindsDB SDK might be sensitive to this)
            api_url = api_url.rstrip('/')
            logger.info(f"Attempting to connect to MindsDB at: {api_url}")
            logger.info(f"Using credentials - User: {settings.MINDSDB_USER or 'mindsdb'}, Password: {'*' * len(settings.MINDSDB_PASSWORD) if settings.MINDSDB_PASSWORD else 'None'}")
            
            # Connect using SDK directly (simpler, like it was before)
            logger.info("Connecting to MindsDB via SDK...")
            # MindsDB SDK connect - it will append /cloud/login automatically
            self.server = mindsdb_sdk.connect(
                api_url,
                login=settings.MINDSDB_USER or 'mindsdb',
                password=settings.MINDSDB_PASSWORD or ''
            )
            logger.info("✅ MindsDB SDK connection successful")
            
            # Get the project (in MindsDB, 'mindsdb' is a project, not a database)
            # Try projects first, then databases as fallback
            try:
                self.project = self.server.projects.get(settings.MINDSDB_DATABASE)
                self.database = self.project  # Use project for queries
                logger.info(f"Using project: {settings.MINDSDB_DATABASE}")
            except Exception as e1:
                # Fallback to databases if projects doesn't work
                try:
                    self.database = self.server.databases.get(settings.MINDSDB_DATABASE)
                    logger.info(f"Using database: {settings.MINDSDB_DATABASE}")
                except Exception as e2:
                    # If neither works, we'll use server.query() with database name in SQL
                    self.database = None
                    self.project_name = settings.MINDSDB_DATABASE
                    logger.info(f"Will use SQL queries with database name: {settings.MINDSDB_DATABASE}")
                    logger.debug(f"Projects error: {e1}, Databases error: {e2}")
            
            self._setup_tables()
            logger.info("Connected to MindsDB via SDK")
            self._connection_successful = True
            return True
        except ImportError:
            logger.debug("MindsDB SDK not installed, trying pymysql fallback...")
            # Try pymysql as fallback
            try:
                import pymysql
                logger.info("Attempting pymysql connection...")
                self.connection = pymysql.connect(
                    host=settings.MINDSDB_HOST,
                    port=settings.MINDSDB_PORT or 47334,
                    user=settings.MINDSDB_USER or 'mindsdb',
                    password=settings.MINDSDB_PASSWORD or '',
                    database=settings.MINDSDB_DATABASE,
                    cursorclass=pymysql.cursors.DictCursor,
                    connect_timeout=5
                )
                self.cursor = self.connection.cursor()
                self._setup_tables()
                logger.info("✅ Connected to MindsDB via pymysql")
                self._connection_successful = True
                return True
            except Exception as e:
                logger.info(f"MindsDB pymysql connection unavailable, using file-based storage: {type(e).__name__}")
                logger.debug(f"Connection details: {e}")
                self.connection = None
                self.cursor = None
                self._connection_successful = False
                return False
                
        except Exception as e:
            # SDK connection failed - try pymysql as fallback
            logger.debug(f"MindsDB SDK connection failed: {type(e).__name__}, trying pymysql fallback...")
            try:
                if not settings.MINDSDB_HOST:
                    raise ValueError("MINDSDB_HOST not configured")
                
                import pymysql
                logger.info("Attempting pymysql fallback connection...")
                self.connection = pymysql.connect(
                    host=settings.MINDSDB_HOST,
                    port=settings.MINDSDB_PORT or 47334,
                    user=settings.MINDSDB_USER or 'mindsdb',
                    password=settings.MINDSDB_PASSWORD or '',
                    database=settings.MINDSDB_DATABASE,
                    cursorclass=pymysql.cursors.DictCursor,
                    connect_timeout=5
                )
                self.cursor = self.connection.cursor()
                self._setup_tables()
                logger.info("✅ Connected to MindsDB via pymysql (fallback)")
                self._connection_successful = True
                return True
            except Exception as e2:
                logger.info(f"All MindsDB connection methods failed, using file-based storage")
                logger.debug(f"SDK error: {type(e).__name__}, pymysql error: {type(e2).__name__}")
                self._connection_successful = False
                return False
    
    def _execute_sql(self, sql: str, params: Optional[tuple] = None):
        """Execute SQL query using MindsDB SDK or pymysql"""
        if self.server:
            # Use MindsDB SDK
            try:
                # If we have a project/database object, use it
                if self.database:
                    result = self.database.query(sql)
                elif self.project_name:
                    # Use server.query() with project name in SQL
                    # MindsDB requires database/project name in SQL: USE mindsdb; SELECT ...
                    sql_with_db = f"USE {self.project_name}; {sql}"
                    result = self.server.query(sql_with_db)
                else:
                    # Try with default database name from project_name or settings
                    db_name = self.project_name or settings.MINDSDB_DATABASE
                    sql_with_db = f"USE {db_name}; {sql}"
                    result = self.server.query(sql_with_db)
                
                # Convert Query object to list of dicts
                # MindsDB SDK Query object has different methods
                if hasattr(result, 'fetchall'):
                    rows = result.fetchall()
                    # Convert to list of dicts if needed
                    if rows and isinstance(rows[0], dict):
                        return rows
                    elif rows:
                        # Convert tuple rows to dicts
                        return [dict(zip([col[0] for col in result.description], row)) for row in rows] if hasattr(result, 'description') else rows
                    return rows
                elif hasattr(result, 'fetch_dict'):
                    return result.fetch_dict()
                elif hasattr(result, 'rows'):
                    return result.rows
                elif hasattr(result, 'data'):
                    return result.data
                elif hasattr(result, '__iter__') and not isinstance(result, str):
                    try:
                        return list(result)
                    except:
                        return []
                else:
                    # Try to get data attribute or return empty
                    return getattr(result, 'data', [])
            except Exception as e:
                logger.error(f"SQL execution error: {e}")
                # If query with USE fails, try without it
                try:
                    result = self.server.query(sql)
                    if hasattr(result, '__iter__'):
                        return list(result)
                    return []
                except:
                    raise
        elif self.cursor:
            # Use pymysql fallback
            if params:
                self.cursor.execute(sql, params)
            else:
                self.cursor.execute(sql)
            return self.cursor.fetchall()
        else:
            raise Exception("No database connection available")
    
    def _setup_tables(self):
        """Setup required tables in MindsDB project (not separate database)"""
        self._ensure_connection()  # Ensure connection before setup
        if not self.server and not self.connection:
            return
            
        try:
            # Create knowledge_base table in MindsDB project
            create_table_sql = """
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id VARCHAR(255) PRIMARY KEY,
                content TEXT,
                category VARCHAR(100),
                metadata JSON,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            self._execute_sql(create_table_sql)
            
            # Create chat_sessions table in MindsDB project
            create_session_sql = """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id VARCHAR(255) PRIMARY KEY,
                user_id VARCHAR(255),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                language VARCHAR(10) DEFAULT 'en'
            )
            """
            self._execute_sql(create_session_sql)
            
            # Create chat_messages table in MindsDB project
            create_messages_sql = """
            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id VARCHAR(255) PRIMARY KEY,
                session_id VARCHAR(255),
                role VARCHAR(20),
                content TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata JSON,
                INDEX idx_session (session_id)
            )
            """
            self._execute_sql(create_messages_sql)
            
            if self.connection:
                self.connection.commit()
            
            logger.info("MindsDB project tables setup complete")
                
        except Exception as e:
            logger.warning(f"Table setup warning: {e}")
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        category: Optional[str] = None
    ):
        """Add documents to knowledge base"""
        self._ensure_connection()  # Lazy connection
        if self.server or self.connection:
            # Use MindsDB if available
            self._add_to_mindsdb(documents, metadatas, ids, category)
        elif self.file_store:
            # Use file-based storage as fallback
            self.file_store.add_documents(documents, metadatas, ids, category)
        else:
            logger.warning("Cannot add documents - no storage available")
    
    def _add_to_mindsdb(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
        category: Optional[str] = None
    ):
        """Add documents to MindsDB"""
            
        try:
            for i, doc in enumerate(documents):
                doc_id = ids[i] if ids and i < len(ids) else f"doc_{i}"
                metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
                cat = category or metadata.get("category", "general")
                
                insert_sql = """
                INSERT INTO knowledge_base (id, content, category, metadata)
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE content = %s, category = %s, metadata = %s
                """
                params = (doc_id, doc, cat, json.dumps(metadata), doc, cat, json.dumps(metadata))
                self._execute_sql(insert_sql, params)
            
            if self.connection:
                self.connection.commit()
            
            logger.info(f"Added {len(documents)} documents to MindsDB")
        except Exception as e:
            logger.error(f"Error adding documents to MindsDB: {e}")
            if self.connection:
                self.connection.rollback()
            # Fallback to file storage if MindsDB fails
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
        Search for similar documents using file store first (always available), then MindsDB if available
        """
        results = []
        
        # Always try file store first (it loads directly from JSON files, always available)
        if self.file_store:
            file_results = self.file_store.search(query, category, top_k)
            if file_results:
                results.extend(file_results)
                logger.debug(f"File store found {len(file_results)} results for query: {query[:50]}")
        
        # Also try MindsDB if available (may have additional indexed data)
        self._ensure_connection()  # Lazy connection
        if self.server or self.connection:
            mindsdb_results = self._search_mindsdb(query, category, top_k)
            if mindsdb_results:
                # Merge results, avoiding duplicates based on content
                existing_content = {r.get("content", "")[:100] for r in results}  # Use first 100 chars as key
                for r in mindsdb_results:
                    content_key = r.get("content", "")[:100]
                    if content_key not in existing_content:
                        results.append(r)
                        existing_content.add(content_key)
                logger.debug(f"MindsDB found {len(mindsdb_results)} additional results")
        
        # Return top_k results sorted by score
        if results:
            results.sort(key=lambda x: x.get("score", 0), reverse=True)
            return results[:top_k]
        
        logger.warning(f"No results found for query: {query[:50]}")
        return []
    
    def _search_mindsdb(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict]:
        """Search using MindsDB with improved matching for acronyms"""
            
        try:
            # Simple text search (can be enhanced with vector search later)
            where_clause = f"category = '{category}'" if category else "1=1"
            
            # Clean query: remove question words and extract meaningful terms
            query_lower = query.lower().strip()
            stop_words = {"what", "is", "are", "the", "a", "an", "for", "with", "about", "how", "when", "where", "why"}
            query_words = [w for w in query_lower.split() if w not in stop_words and len(w) > 1]
            if not query_words:
                query_words = query_lower.split()
            
            # Build LIKE conditions - check both case-sensitive and case-insensitive
            # Also include the full query phrase for acronym matching
            query_phrase = query_lower.replace("?", "").replace("!", "").strip()
            
            # Create multiple LIKE conditions
            like_conditions = []
            params = []
            
            # Add phrase match (for acronyms like "cbc")
            if query_phrase:
                like_conditions.append("LOWER(content) LIKE %s")
                params.append(f"%{query_phrase}%")
            
            # Add word matches (case-insensitive)
            for word in query_words[:3]:  # Limit to first 3 meaningful words
                like_conditions.append("LOWER(content) LIKE %s")
                params.append(f"%{word}%")
            
            # Special handling for common acronyms - expand them for better matching
            acronym_expansions = {
                "cbc": "complete blood count",
                "ecg": "electrocardiogram",
                "mri": "magnetic resonance imaging",
                "ct": "computed tomography",
                "xray": "x-ray",
                "tft": "thyroid function test",
                "hba1c": "hemoglobin a1c"
            }
            query_lower_clean = query_lower.replace("?", "").replace("!", "").strip()
            if query_lower_clean in acronym_expansions:
                expanded = acronym_expansions[query_lower_clean]
                like_conditions.append("LOWER(content) LIKE %s")
                params.append(f"%{expanded}%")
            
            # If no conditions, use a catch-all
            if not like_conditions:
                like_conditions.append("1=1")
            
            search_sql = f"""
            SELECT content, metadata, category
            FROM knowledge_base
            WHERE {where_clause}
            AND ({' OR '.join(like_conditions)})
            LIMIT {top_k * 2}
            """
            
            results = self._execute_sql(search_sql, tuple(params) if params else None)
            
            # Handle different result formats (SDK vs pymysql)
            if isinstance(results, list):
                rows = results
            elif hasattr(results, '__iter__'):
                rows = list(results)
            else:
                rows = []
            
            # Score and rank results (similar to file_store logic)
            scored_results = []
            for row in rows:
                # Handle dict or tuple results
                if isinstance(row, dict):
                    content_lower = row.get("content", "").lower()
                    content_original = row.get("content", "")
                    row_category = row.get("category", "")
                    row_metadata = row.get("metadata", {})
                else:
                    # Handle tuple results (fallback)
                    content_original = str(row[0]) if len(row) > 0 else ""
                    content_lower = content_original.lower()
                    row_category = str(row[2]) if len(row) > 2 else ""
                    row_metadata = json.loads(row[1]) if len(row) > 1 and isinstance(row[1], str) else {}
                
                score = 0
                # Exact phrase match
                if query_phrase and query_phrase in content_lower:
                    score += 10
                # Word matches
                for word in query_words:
                    if word in content_lower:
                        score += 2
                
                try:
                    if isinstance(row_metadata, str):
                        metadata = json.loads(row_metadata)
                    else:
                        metadata = row_metadata or {}
                except:
                    metadata = {}
                    
                scored_results.append({
                    "content": content_original,
                    "metadata": metadata,
                    "category": row_category,
                    "score": score
                })
            
            # Sort by score and return top_k
            scored_results.sort(key=lambda x: x.get("score", 0), reverse=True)
            return scored_results[:top_k]
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
    
    def save_chat_session(self, session_id: str, user_id: str, language: str = "en"):
        """Save chat session (MindsDB only, no file fallback for sessions)"""
        if not self.server and not self.connection:
            return
            
        try:
            insert_sql = """
            INSERT INTO chat_sessions (session_id, user_id, language)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE updated_at = CURRENT_TIMESTAMP, language = %s
            """
            params = (session_id, user_id, language, language)
            self._execute_sql(insert_sql, params)
            
            if self.connection:
                self.connection.commit()
        except Exception as e:
            logger.error(f"Error saving session: {e}")
    
    def save_message(self, message: Dict):
        """Save chat message (MindsDB only, no file fallback for messages)"""
        if not self.server and not self.connection:
            return
            
        try:
            metadata_json = json.dumps(message.get("metadata", {}))
            insert_sql = """
            INSERT INTO chat_messages (message_id, session_id, role, content, metadata)
            VALUES (%s, %s, %s, %s, %s)
            """
            params = (
                message.get("message_id"),
                message.get("session_id"),
                message.get("role"),
                message.get("content"),
                metadata_json
            )
            self._execute_sql(insert_sql, params)
            
            if self.connection:
                self.connection.commit()
        except Exception as e:
            logger.error(f"Error saving message: {e}")
    
    def close(self):
        """Close database connection"""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
        # MindsDB SDK doesn't need explicit close
