"""
Setup MindsDB database and tables
Using MindsDB SDK for cloud compatibility
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_mindsdb():
    """Setup MindsDB database structure"""
    # Try MindsDB SDK first
    try:
        import mindsdb_sdk
        
        # Build connection URL
        if not settings.MINDSDB_HOST:
            raise ValueError("MINDSDB_HOST not configured")
        
        if settings.MINDSDB_HOST.startswith('http'):
            api_url = settings.MINDSDB_HOST
        elif 'cloud.mindsdb.com' in settings.MINDSDB_HOST or (settings.MINDSDB_PORT and settings.MINDSDB_PORT == 443):
            api_url = f"https://{settings.MINDSDB_HOST}"
        else:
            port = settings.MINDSDB_PORT or 47334  # Default port
            api_url = f"http://{settings.MINDSDB_HOST}:{port}"
        
        logger.info(f"Connecting to MindsDB at {api_url}...")
        server = mindsdb_sdk.connect(
            api_url,
            login=settings.MINDSDB_USER or 'mindsdb',
            password=settings.MINDSDB_PASSWORD or ''
        )
        
        logger.info("Connected to MindsDB via SDK")
        
        # Try to get project, fallback to database
        project = None
        try:
            project = server.projects.get(settings.MINDSDB_DATABASE)
            logger.info(f"Using project: {settings.MINDSDB_DATABASE}")
        except:
            try:
                project = server.databases.get(settings.MINDSDB_DATABASE)
                logger.info(f"Using database: {settings.MINDSDB_DATABASE}")
            except:
                logger.info(f"Will use SQL queries with database name: {settings.MINDSDB_DATABASE}")
        
        # Create tables - use project if available, otherwise use SQL with database name
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS knowledge_base (
            id VARCHAR(255) PRIMARY KEY,
            content TEXT,
            category VARCHAR(100),
            metadata JSON,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        if project:
            project.query(create_table_sql)
        else:
            server.query(f"USE {settings.MINDSDB_DATABASE}; {create_table_sql}")
        
        create_session_sql = """
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id VARCHAR(255) PRIMARY KEY,
            user_id VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            language VARCHAR(10) DEFAULT 'en'
        )
        """
        if project:
            project.query(create_session_sql)
        else:
            server.query(f"USE {settings.MINDSDB_DATABASE}; {create_session_sql}")
        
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
        if project:
            project.query(create_messages_sql)
        else:
            server.query(f"USE {settings.MINDSDB_DATABASE}; {create_messages_sql}")
        
        logger.info("MindsDB setup complete!")
        return True
        
    except ImportError:
        logger.info("MindsDB SDK not installed. Trying pymysql fallback...")
        # Try pymysql as fallback
        try:
            import pymysql
            import pymysql.err
            
            connection = pymysql.connect(
                host=settings.MINDSDB_HOST,
                port=settings.MINDSDB_PORT or 47334,  # Default port
                user=settings.MINDSDB_USER or 'mindsdb',
                password=settings.MINDSDB_PASSWORD or '',
                database=settings.MINDSDB_DATABASE,
                cursorclass=pymysql.cursors.DictCursor,
                connect_timeout=5
            )
            
            cursor = connection.cursor()
            logger.info("Connected to MindsDB via pymysql")
            
            # Create tables
            create_table_sql = """
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id VARCHAR(255) PRIMARY KEY,
                content TEXT,
                category VARCHAR(100),
                metadata JSON,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            cursor.execute(create_table_sql)
            
            create_session_sql = """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id VARCHAR(255) PRIMARY KEY,
                user_id VARCHAR(255),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                language VARCHAR(10) DEFAULT 'en'
            )
            """
            cursor.execute(create_session_sql)
            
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
            cursor.execute(create_messages_sql)
            
            connection.commit()
            cursor.close()
            connection.close()
            
            logger.info("MindsDB setup complete!")
            return True
            
        except pymysql.err.OperationalError as e:
            logger.warning(f"⚠️  MindsDB connection failed: {e}")
            logger.info("ℹ️  MindsDB is OPTIONAL - the application will work without it")
            logger.info("ℹ️  You can skip this step and continue with the setup")
            logger.info("ℹ️  To use MindsDB later, install MindsDB SDK: pip install mindsdb-sdk")
            return False
        except Exception as e:
            logger.error(f"Error setting up MindsDB: {e}")
            logger.info("ℹ️  MindsDB is OPTIONAL - the application will work without it")
            return False
    
    except Exception as e:
        logger.error(f"Error setting up MindsDB: {e}")
        logger.info("ℹ️  MindsDB is OPTIONAL - the application will work without it")
        logger.info("ℹ️  Install MindsDB SDK: pip install mindsdb-sdk")
        return False

if __name__ == "__main__":
    success = setup_mindsdb()
    if not success:
        print("\n" + "="*60)
        print("NOTE: MindsDB setup failed, but this is OK!")
        print("The application will work without MindsDB.")
        print("You can continue with the setup and run the server.")
        print("="*60 + "\n")
