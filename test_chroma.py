"""Test ChromaDB collection"""
import chromadb
import traceback

try:
    print("Creating client...")
    client = chromadb.PersistentClient(path="./Vector_Database")
    
    print("Getting collection...")
    collection = client.get_collection(name="company_documents")
    
    print("Getting count...")
    count = collection.count()
    print(f"Count: {count}")
    
    print("Testing peek...")
    peek = collection.peek(limit=1)
    print(f"Peek: {peek}")
    
except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
