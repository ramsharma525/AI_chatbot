"""Simple test to build vector database"""

import sys
import traceback

try:
    print("Step 1: Importing modules...")
    from document_processor import DocumentProcessor
    from vector_store import VectorStore
    
    print("Step 2: Processing documents...")
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    documents = processor.process_directory("Company_docs")
    
    print(f"\nProcessed {len(documents)} chunks")
    
    print("\nStep 3: Creating vector store...")
    vector_store = VectorStore()
    
    print(f"\nCurrent count: {vector_store.collection.count()}")
    
    if vector_store.collection.count() == 0:
        print("\nStep 4: Adding documents...")
        vector_store.add_documents(documents)
    else:
        print(f"\nCollection already has {vector_store.collection.count()} documents")
        print("Run with --clear to rebuild")
    
    print("\nStep 5: Testing query...")
    results = vector_store.query("Tell me about Patliputra University", n_results=3)
    
    print(f"\nFound {len(results['documents'])} results")
    for i, (doc, meta, dist) in enumerate(zip(
        results['documents'][:2],
        results['metadatas'][:2],
        results['distances'][:2]
    ), 1):
        print(f"\nResult {i}:")
        print(f"  Source: {meta['source']}")
        print(f"  Similarity: {1-dist:.4f}")
        print(f"  Preview: {doc[:150]}...")
    
    print("\n✓ SUCCESS! Vector database is ready!")
    
except Exception as e:
    print(f"\n✗ ERROR: {str(e)}")
    traceback.print_exc()
    sys.exit(1)
