"""
RAG Query Interface
Query the vector database and retrieve relevant context
"""

import sys
from vector_store import VectorStore
from typing import List, Dict
import json


class RAGQuery:
    """RAG Query Interface for retrieving relevant context"""
    
    def __init__(
        self, 
        collection_name: str = "company_documents",
        persist_directory: str = "./Vector_Database"
    ):
        """
        Initialize RAG Query system
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory where vector database is stored
        """
        print("Initializing RAG Query System...")
        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory
        )
        
        stats = self.vector_store.get_stats()
        print(f"✓ Connected to collection: {collection_name}")
        print(f"✓ Available documents: {stats['total_documents']}")
        print()
    
    def query(
        self, 
        query_text: str, 
        n_results: int = 5,
        show_details: bool = True
    ) -> Dict:
        """
        Query the vector database
        
        Args:
            query_text: Question or search query
            n_results: Number of relevant chunks to retrieve
            show_details: Whether to print detailed results
            
        Returns:
            Dictionary with query results
        """
        if not query_text.strip():
            print("✗ Query cannot be empty")
            return {}
        
        print(f"Query: {query_text}")
        print(f"Retrieving top {n_results} relevant chunks...")
        print("-" * 80)
        
        results = self.vector_store.query(query_text, n_results=n_results)
        
        if show_details:
            self._display_results(results)
        
        return results
    
    def _display_results(self, results: Dict):
        """Display query results in a formatted way"""
        
        if not results['documents']:
            print("No results found.")
            return
        
        print(f"\nFound {len(results['documents'])} relevant chunks:\n")
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'],
            results['metadatas'],
            results['distances']
        ), 1):
            similarity = 1 - distance
            print(f"Result {i}:")
            print(f"  📄 Source: {metadata['source']}")
            print(f"  📊 Chunk: {metadata['chunk_id'] + 1}/{metadata['total_chunks']}")
            print(f"  🎯 Similarity: {similarity:.4f} ({similarity*100:.2f}%)")
            print(f"  📝 Content:")
            print(f"     {doc[:300]}{'...' if len(doc) > 300 else ''}")
            print("-" * 80)
    
    def get_context_for_llm(
        self, 
        query_text: str, 
        n_results: int = 5,
        max_context_length: int = 2000
    ) -> str:
        """
        Get formatted context for LLM prompts
        
        Args:
            query_text: Question or search query
            n_results: Number of relevant chunks to retrieve
            max_context_length: Maximum context length
            
        Returns:
            Formatted context string for LLM
        """
        results = self.vector_store.query(query_text, n_results=n_results)
        
        if not results['documents']:
            return "No relevant context found."
        
        context_parts = []
        current_length = 0
        
        for i, (doc, metadata) in enumerate(zip(
            results['documents'],
            results['metadatas']
        ), 1):
            chunk_text = f"[Source: {metadata['source']}, Chunk {metadata['chunk_id'] + 1}]\n{doc}\n"
            
            if current_length + len(chunk_text) > max_context_length:
                break
            
            context_parts.append(chunk_text)
            current_length += len(chunk_text)
        
        return "\n---\n".join(context_parts)
    
    def interactive_mode(self):
        """Run interactive query mode"""
        print("\n" + "="*80)
        print("RAG INTERACTIVE QUERY MODE")
        print("="*80)
        print("Enter your questions (type 'exit' or 'quit' to stop)")
        print("Type 'stats' to see database statistics")
        print("="*80 + "\n")
        
        while True:
            try:
                query = input("\n🔍 Your Question: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if query.lower() == 'stats':
                    stats = self.vector_store.get_stats()
                    print("\n📊 Database Statistics:")
                    print(json.dumps(stats, indent=2))
                    continue
                
                print()
                self.query(query, n_results=3)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n✗ Error: {str(e)}")


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Query the RAG vector database")
    parser.add_argument("query", nargs="*", help="Query text (or use -i for interactive mode)")
    parser.add_argument("-i", "--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("-n", "--num-results", type=int, default=5, help="Number of results")
    parser.add_argument("--collection", default="company_documents", help="Collection name")
    parser.add_argument("--db-dir", default="./Vector_Database", help="Vector DB directory")
    parser.add_argument("--context", action="store_true", help="Output context for LLM")
    
    args = parser.parse_args()
    
    try:
        rag = RAGQuery(
            collection_name=args.collection,
            persist_directory=args.db_dir
        )
        
        if args.interactive:
            rag.interactive_mode()
        elif args.query:
            query_text = " ".join(args.query)
            if args.context:
                context = rag.get_context_for_llm(query_text, n_results=args.num_results)
                print("\nFormatted Context for LLM:")
                print("="*80)
                print(context)
            else:
                rag.query(query_text, n_results=args.num_results)
        else:
            parser.print_help()
    
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
