import json
import os
from typing import List, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import tiktoken
import logging
from config import (
    CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHUNKS, 
    EMBEDDING_MODEL, EMBEDDING_DIMENSION,
    DATA_DIR, EMBEDDINGS_FILE, CHUNKS_FILE
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextProcessor:
    def __init__(self):
        """Initialize the text processor with embedding model."""
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def split_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
        """Split text into overlapping chunks based on token count."""
        if chunk_size is None:
            chunk_size = CHUNK_SIZE
        if chunk_overlap is None:
            chunk_overlap = CHUNK_OVERLAP
            
        # Tokenize the text
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(tokens):
            end = start + chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            # Clean up the chunk text
            chunk_text = self._clean_chunk(chunk_text)
            
            if chunk_text.strip():
                chunks.append(chunk_text)
            
            # Move start position with overlap
            start = end - chunk_overlap
            
            # Prevent infinite loops
            if start >= len(tokens):
                break
                
        return chunks[:MAX_CHUNKS]
    
    def _clean_chunk(self, chunk: str) -> str:
        """Clean individual text chunks."""
        # Remove leading/trailing whitespace
        chunk = chunk.strip()
        
        # Remove incomplete sentences at the beginning
        if chunk and not chunk[0].isupper():
            first_sentence_end = chunk.find('.')
            if first_sentence_end > 0:
                chunk = chunk[first_sentence_end + 1:].strip()
        
        # Remove incomplete sentences at the end
        if chunk and not chunk.endswith(('.', '!', '?')):
            last_sentence_start = chunk.rfind('.')
            if last_sentence_start > 0:
                chunk = chunk[:last_sentence_start + 1].strip()
        
        return chunk
    
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for a list of texts."""
        logger.info(f"Creating embeddings for {len(texts)} text chunks")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        return embeddings
    
    def save_chunks_and_embeddings(self, chunks: List[str], embeddings: np.ndarray, 
                                 metadata: List[Dict[str, Any]] = None) -> None:
        """Save text chunks and embeddings to disk."""
        # Save chunks
        chunks_data = {
            'chunks': chunks,
            'metadata': metadata or [{'index': i} for i in range(len(chunks))]
        }
        
        chunks_path = os.path.join(DATA_DIR, CHUNKS_FILE)
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        
        # Save embeddings using FAISS
        embeddings_path = os.path.join(DATA_DIR, EMBEDDINGS_FILE)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add vectors to index
        index.add(embeddings.astype('float32'))
        
        # Save index
        faiss.write_index(index, embeddings_path)
        
        logger.info(f"Saved {len(chunks)} chunks and embeddings to {DATA_DIR}")
    
    def load_chunks_and_embeddings(self) -> tuple:
        """Load text chunks and embeddings from disk."""
        chunks_path = os.path.join(DATA_DIR, CHUNKS_FILE)
        embeddings_path = os.path.join(DATA_DIR, EMBEDDINGS_FILE)
        
        if not (os.path.exists(chunks_path) and os.path.exists(embeddings_path)):
            raise FileNotFoundError("Chunks or embeddings files not found. Please run processing first.")
        
        # Load chunks
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks_data = json.load(f)
        
        # Load embeddings
        index = faiss.read_index(embeddings_path)
        
        return chunks_data['chunks'], index, chunks_data['metadata']
    
    def process_texts(self, texts: List[str], metadata: List[Dict[str, Any]] = None) -> None:
        """Process a list of texts: split, embed, and save."""
        all_chunks = []
        all_metadata = []
        
        for i, text in enumerate(texts):
            chunks = self.split_text(text)
            all_chunks.extend(chunks)
            
            # Create metadata for each chunk
            for j, chunk in enumerate(chunks):
                chunk_metadata = {
                    'source_index': i,
                    'chunk_index': j,
                    'chunk_size': len(chunk),
                    'total_chunks': len(chunks)
                }
                
                if metadata and i < len(metadata):
                    chunk_metadata.update(metadata[i])
                
                all_metadata.append(chunk_metadata)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(texts)} texts")
        
        # Create embeddings
        embeddings = self.create_embeddings(all_chunks)
        
        # Save everything
        self.save_chunks_and_embeddings(all_chunks, embeddings, all_metadata)
        
        return all_chunks, embeddings, all_metadata

def process_texts_from_dict(text_dict: Dict[str, str]) -> None:
    """Convenience function to process texts from a dictionary (e.g., scraped content)."""
    processor = TextProcessor()
    
    texts = list(text_dict.values())
    metadata = [{'source': url} for url in text_dict.keys()]
    
    processor.process_texts(texts, metadata)

if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "This is a sample text for testing the text processing pipeline. " * 50,
        "Another sample text to demonstrate chunking and embedding creation. " * 40
    ]
    
    processor = TextProcessor()
    chunks, embeddings, metadata = processor.process_texts(sample_texts)
    
    print(f"Created {len(chunks)} chunks")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"First chunk preview: {chunks[0][:100]}...")
