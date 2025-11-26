"""
Document Processor for RAG System
Handles PDF and Markdown file processing and chunking
"""

import os
from typing import List, Dict
from pathlib import Path
import pypdf
import re


class DocumentProcessor:
    """Process documents (PDF, MD) and split them into chunks"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        chunks = []
        separators = ["\n\n", "\n", ". ", " ", ""]
        
        # Recursively split by separators
        def recursive_split(txt: str, seps: List[str]) -> List[str]:
            if not seps or len(txt) <= self.chunk_size:
                return [txt]
            
            separator = seps[0]
            splits = txt.split(separator)
            
            result = []
            current_chunk = ""
            
            for split in splits:
                if len(current_chunk) + len(split) + len(separator) <= self.chunk_size:
                    current_chunk += (separator if current_chunk else "") + split
                else:
                    if current_chunk:
                        result.append(current_chunk)
                    if len(split) > self.chunk_size:
                        # Split further with next separator
                        result.extend(recursive_split(split, seps[1:]))
                        current_chunk = ""
                    else:
                        current_chunk = split
            
            if current_chunk:
                result.append(current_chunk)
            
            return result
        
        initial_chunks = recursive_split(text, separators)
        
        # Add overlap
        for i, chunk in enumerate(initial_chunks):
            if i > 0 and self.chunk_overlap > 0:
                # Add overlap from previous chunk
                prev_chunk = initial_chunks[i-1]
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
                chunk = overlap_text + " " + chunk
            chunks.append(chunk)
        
        return chunks
    
    def read_pdf(self, file_path: str) -> str:
        """
        Extract text from PDF file
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Extracted text content
        """
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            print(f"✓ Successfully read PDF: {os.path.basename(file_path)} ({len(pdf_reader.pages)} pages)")
        except Exception as e:
            print(f"✗ Error reading PDF {file_path}: {str(e)}")
        return text
    
    def read_markdown(self, file_path: str) -> str:
        """
        Read markdown file
        
        Args:
            file_path: Path to markdown file
            
        Returns:
            File content
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
            print(f"✓ Successfully read Markdown: {os.path.basename(file_path)}")
            return text
        except Exception as e:
            print(f"✗ Error reading Markdown {file_path}: {str(e)}")
            return ""
    
    def process_document(self, file_path: str) -> List[Dict[str, str]]:
        """
        Process a single document and split into chunks
        
        Args:
            file_path: Path to document
            
        Returns:
            List of document chunks with metadata
        """
        file_ext = Path(file_path).suffix.lower()
        filename = os.path.basename(file_path)
        
        # Read document based on type
        if file_ext == '.pdf':
            text = self.read_pdf(file_path)
        elif file_ext in ['.md', '.markdown']:
            text = self.read_markdown(file_path)
        else:
            print(f"✗ Unsupported file type: {file_ext}")
            return []
        
        if not text.strip():
            print(f"✗ No text extracted from {filename}")
            return []
        
        # Split text into chunks
        chunks = self.split_text(text)
        
        # Create documents with metadata
        documents = []
        for i, chunk in enumerate(chunks):
            documents.append({
                'text': chunk,
                'metadata': {
                    'source': filename,
                    'chunk_id': i,
                    'total_chunks': len(chunks),
                    'file_path': file_path,
                    'file_type': file_ext
                }
            })
        
        print(f"✓ Created {len(documents)} chunks from {filename}")
        return documents
    
    def process_directory(self, directory_path: str) -> List[Dict[str, str]]:
        """
        Process all supported documents in a directory
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of all document chunks with metadata
        """
        all_documents = []
        supported_extensions = ['.pdf', '.md', '.markdown']
        
        print(f"\n{'='*60}")
        print(f"Processing documents from: {directory_path}")
        print(f"{'='*60}\n")
        
        # Get all files in directory
        files = [f for f in os.listdir(directory_path) 
                if os.path.isfile(os.path.join(directory_path, f))]
        
        supported_files = [f for f in files 
                          if Path(f).suffix.lower() in supported_extensions]
        
        if not supported_files:
            print(f"✗ No supported documents found in {directory_path}")
            return []
        
        print(f"Found {len(supported_files)} supported documents\n")
        
        # Process each file
        for filename in supported_files:
            file_path = os.path.join(directory_path, filename)
            documents = self.process_document(file_path)
            all_documents.extend(documents)
        
        print(f"\n{'='*60}")
        print(f"Total chunks created: {len(all_documents)}")
        print(f"{'='*60}\n")
        
        return all_documents


if __name__ == "__main__":
    # Test the processor
    processor = DocumentProcessor()
    docs = processor.process_directory("Company_docs")
    print(f"\nProcessed {len(docs)} total chunks")
