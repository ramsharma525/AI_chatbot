"""
Build Vector Database from Company Documents
Main script to process documents and store them in ChromaDB
"""

import os
import sys
from datetime import datetime
from document_processor import DocumentProcessor
from vector_store import VectorStore
import json


def build_vector_database(
    docs_directory: str = "Company_docs",
    collection_name: str = "company_documents",
    persist_directory: str = "./Vector_Database",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    clear_existing: bool = False
):
    """
    Build vector database from documents
    
    Args:
        docs_directory: Directory containing source documents
        collection_name: Name for the vector database collection
        persist_directory: Where to store the vector database
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        clear_existing: Whether to clear existing data
    """
    
    print("\n" + "="*80)
    print("RAG SYSTEM - VECTOR DATABASE BUILDER")
    print("="*80)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Documents Directory: {docs_directory}")
    print(f"Vector DB Directory: {persist_directory}")
    print(f"Collection Name: {collection_name}")
    print(f"Chunk Size: {chunk_size} | Overlap: {chunk_overlap}")
    print("="*80 + "\n")
    
    # Verify documents directory exists
    if not os.path.exists(docs_directory):
        print(f"✗ Error: Documents directory not found: {docs_directory}")
        sys.exit(1)
    
    # Step 1: Initialize Document Processor
    print("STEP 1: Initializing Document Processor")
    print("-" * 80)
    processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    # Step 2: Process all documents
    print("\nSTEP 2: Processing Documents")
    print("-" * 80)
    documents = processor.process_directory(docs_directory)
    
    if not documents:
        print("✗ No documents were processed. Exiting.")
        sys.exit(1)
    
    # Step 3: Initialize Vector Store
    print("\nSTEP 3: Initializing Vector Store")
    print("-" * 80)
    vector_store = VectorStore(
        collection_name=collection_name,
        persist_directory=persist_directory
    )
    
    # Clear existing data if requested
    if clear_existing and vector_store.collection.count() > 0:
        print(f"\n⚠ Clearing existing collection ({vector_store.collection.count()} documents)...")
        vector_store.clear_collection()
    
    # Step 4: Add documents to vector store
    print("\nSTEP 4: Generating Embeddings and Storing to Vector Database")
    print("-" * 80)
    vector_store.add_documents(documents)
    
    # Step 5: Display final stats
    print("\nSTEP 5: Final Statistics")
    print("-" * 80)
    stats = vector_store.get_stats()
    print(json.dumps(stats, indent=2))
    
    # Save embedding info to file
    embeddings_dir = "./Embeddings"
    os.makedirs(embeddings_dir, exist_ok=True)
    
    info_file = os.path.join(embeddings_dir, "embedding_info.json")
    with open(info_file, 'w') as f:
        json.dump({
            **stats,
            'build_timestamp': datetime.now().isoformat(),
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            'source_directory': docs_directory
        }, f, indent=2)
    
    print(f"\n✓ Embedding info saved to: {info_file}")
    
    # Step 6: Test query
    print("\n" + "="*80)
    print("TESTING VECTOR DATABASE WITH SAMPLE QUERY")
    print("="*80)
    
    test_query = "Tell me about Patliputra University"
    print(f"\nQuery: '{test_query}'")
    print("-" * 80)
    
    results = vector_store.query(test_query, n_results=3)
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results['documents'], 
        results['metadatas'], 
        results['distances']
    ), 1):
        print(f"\nResult {i}:")
        print(f"  Source: {metadata['source']}")
        print(f"  Chunk: {metadata['chunk_id'] + 1}/{metadata['total_chunks']}")
        print(f"  Similarity Score: {1 - distance:.4f}")
        print(f"  Preview: {doc[:200]}...")
        print("-" * 80)
    
    print("\n" + "="*80)
    print("✓ VECTOR DATABASE BUILD COMPLETE!")
    print("="*80)
    print(f"\nYour vector database is ready for production RAG system!")
    print(f"Location: {os.path.abspath(persist_directory)}")
    print(f"Total Documents: {stats['total_documents']}")
    print(f"\nNext steps:")
    print("  1. Use 'rag_query.py' to query your vector database")
    print("  2. Integrate with your production RAG pipeline")
    print("  3. Add more documents anytime using this script")
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Build vector database from company documents")
    parser.add_argument("--docs-dir", default="Company_docs", help="Directory containing documents")
    parser.add_argument("--collection", default="company_documents", help="Collection name")
    parser.add_argument("--persist-dir", default="./Vector_Database", help="Vector DB directory")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap")
    parser.add_argument("--clear", action="store_true", help="Clear existing collection")
    
    args = parser.parse_args()
    
    build_vector_database(
        docs_directory=args.docs_dir,
        collection_name=args.collection,
        persist_directory=args.persist_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        clear_existing=args.clear
    )
