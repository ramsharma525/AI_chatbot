"""
Vector Store Manager for RAG System
Handles embedding generation and ChromaDB operations
"""

import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import json


class VectorStore:
    """Manage vector embeddings and ChromaDB storage"""
    
    def __init__(
        self, 
        collection_name: str = "company_documents",
        persist_directory: str = "./Vector_Database",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize vector store with ChromaDB and Sentence Transformers
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the vector database
            embedding_model: Sentence Transformers model name (free tier)
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Initialize embedding model (free, runs locally)
        print(f"Loading embedding model: {embedding_model}...")
        self.embedding_model = SentenceTransformer(embedding_model)
        print(f"✓ Embedding model loaded (Dimension: {self.embedding_model.get_sentence_embedding_dimension()})")
        
        # Initialize ChromaDB client with persistence
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"✓ Loaded existing collection: {collection_name}")
            print(f"  Current document count: {self.collection.count()}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✓ Created new collection: {collection_name}")
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        embeddings = self.embedding_model.encode(
            texts, 
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    def add_documents(self, documents: List[Dict[str, str]], batch_size: int = 100):
        """
        Add documents to the vector store
        
        Args:
            documents: List of document dicts with 'text' and 'metadata' keys
            batch_size: Number of documents to process at once
        """
        if not documents:
            print("✗ No documents to add")
            return
        
        print(f"\n{'='*60}")
        print(f"Adding {len(documents)} documents to vector store")
        print(f"{'='*60}\n")
        
        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            # Extract texts and metadata
            texts = [doc['text'] for doc in batch]
            metadatas = [doc['metadata'] for doc in batch]
            
            # Generate unique IDs
            ids = [f"doc_{j}" for j in range(i, i + len(batch))]
            
            # Generate embeddings
            print(f"Generating embeddings for batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}...")
            embeddings = self.generate_embeddings(texts)
            
            # Add to ChromaDB
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"✓ Added batch {i//batch_size + 1} ({len(batch)} documents)")
        
        print(f"\n{'='*60}")
        print(f"✓ Successfully added all documents!")
        print(f"Total documents in collection: {self.collection.count()}")
        print(f"{'='*60}\n")
    
    def query(
        self, 
        query_text: str, 
        n_results: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Query the vector store for similar documents
        
        Args:
            query_text: Text to search for
            n_results: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            Dictionary with query results
        """
        # Generate query embedding
        query_embedding = self.generate_embeddings([query_text])[0]
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_metadata
        )
        
        return {
            'documents': results['documents'][0],
            'metadatas': results['metadatas'][0],
            'distances': results['distances'][0]
        }
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        count = self.collection.count()
        return {
            'collection_name': self.collection_name,
            'total_documents': count,
            'persist_directory': self.persist_directory,
            'embedding_model': self.embedding_model.get_model_card_data().model_name if hasattr(self.embedding_model.get_model_card_data(), 'model_name') else 'all-MiniLM-L6-v2',
            'embedding_dimension': self.embedding_model.get_sentence_embedding_dimension()
        }
    
    def clear_collection(self):
        """Clear all documents from the collection"""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"✓ Cleared collection: {self.collection_name}")


if __name__ == "__main__":
    # Test the vector store
    store = VectorStore()
    print(f"\nVector Store Stats: {json.dumps(store.get_stats(), indent=2)}")
