"""Quick script to inspect MindsDB Query object"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
import mindsdb_sdk

if not settings.MINDSDB_HOST:
    raise ValueError("MINDSDB_HOST not configured")

port = settings.MINDSDB_PORT or 47334  # Default port
api_url = f"http://{settings.MINDSDB_HOST}:{port}"
server = mindsdb_sdk.connect(
    api_url,
    login=settings.MINDSDB_USER or 'mindsdb',
    password=settings.MINDSDB_PASSWORD or ''
)

project = server.projects.get(settings.MINDSDB_DATABASE)
result = project.query("SELECT 1 as test")

print("Query object type:", type(result))
print("Query object dir:", [x for x in dir(result) if not x.startswith('_')])
print("\nTrying different methods:")

# Try fetchall
if hasattr(result, 'fetchall'):
    print("fetchall() exists")
    try:
        data = result.fetchall()
        print(f"fetchall() result: {data}, type: {type(data)}")
    except Exception as e:
        print(f"fetchall() error: {e}")

# Try rows
if hasattr(result, 'rows'):
    print(f"rows attribute: {result.rows}")

# Try data
if hasattr(result, 'data'):
    print(f"data attribute: {result.data}")

# Try to iterate
try:
    print("Trying to iterate:")
    for row in result:
        print(f"Row: {row}")
except Exception as e:
    print(f"Iteration error: {e}")

