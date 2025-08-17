import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from groq import Groq
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage
from config import (
    GROQ_API_KEY, GROQ_MODEL, TOP_K_RESULTS, SIMILARITY_THRESHOLD,
    DATA_DIR, EMBEDDINGS_FILE, CHUNKS_FILE
)
from processing import TextProcessor
import faiss

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self):
        """Initialize the RAG pipeline with Groq client and text processor."""
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.groq_client = Groq(api_key=GROQ_API_KEY)
        self.langchain_groq = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL
        )
        self.text_processor = TextProcessor()
        
        # Load existing chunks and embeddings
        try:
            self.chunks, self.index, self.metadata = self.text_processor.load_chunks_and_embeddings()
            logger.info(f"Loaded {len(self.chunks)} chunks and embeddings")
        except FileNotFoundError:
            logger.warning("No existing chunks/embeddings found. Please run processing first.")
            self.chunks, self.index, self.metadata = [], None, []
    
    def retrieve_relevant_chunks(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """Retrieve the most relevant text chunks for a given query."""
        if top_k is None:
            top_k = TOP_K_RESULTS
            
        if not self.chunks or self.index is None:
            logger.error("No chunks or embeddings available for retrieval")
            return []
        
        # Create query embedding
        query_embedding = self.text_processor.embedding_model.encode([query])
        
        # Normalize query embedding for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search for similar vectors
        similarities, indices = self.index.search(
            query_embedding.astype('float32'), 
            min(top_k, len(self.chunks))
        )
        
        # Filter results by similarity threshold
        relevant_chunks = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if similarity >= SIMILARITY_THRESHOLD:
                chunk_info = {
                    'chunk': self.chunks[idx],
                    'similarity': float(similarity),
                    'index': int(idx),
                    'metadata': self.metadata[idx] if idx < len(self.metadata) else {}
                }
                relevant_chunks.append(chunk_info)
        
        # Sort by similarity score
        relevant_chunks.sort(key=lambda x: x['similarity'], reverse=True)
        
        logger.info(f"Retrieved {len(relevant_chunks)} relevant chunks for query")
        return relevant_chunks
    
    def generate_response(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate a response using Groq LLM with retrieved context."""
        if not context_chunks:
            return "I couldn't find relevant information to answer your question."
        
        # Prepare context from retrieved chunks
        context_text = "\n\n".join([
            f"Context {i+1}: {chunk['chunk']}" 
            for i, chunk in enumerate(context_chunks)
        ])
        
        # Create system message
        system_message = SystemMessage(content=f"""You are a helpful AI assistant. Use the following context to answer the user's question. 
        If the context doesn't contain enough information to answer the question, say so.
        Always cite the context you use to support your answer.
        
        Context:
        {context_text}""")
        
        # Create user message
        user_message = HumanMessage(content=query)
        
        try:
            # Generate response using LangChain Groq
            response = self.langchain_groq.invoke([system_message, user_message])
            return response.content
            
        except Exception as e:
            logger.error(f"Error generating response with Groq: {e}")
            return f"Sorry, I encountered an error while generating the response: {str(e)}"
    
    def query(self, question: str, top_k: int = None) -> Dict[str, Any]:
        """Main query method that combines retrieval and generation."""
        logger.info(f"Processing query: {question}")
        
        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(question, top_k)
        
        # Generate response
        response = self.generate_response(question, relevant_chunks)
        
        # Prepare result
        result = {
            'question': question,
            'response': response,
            'relevant_chunks': relevant_chunks,
            'num_chunks_retrieved': len(relevant_chunks)
        }
        
        return result
    
    def add_new_content(self, texts: List[str], metadata: List[Dict[str, Any]] = None) -> None:
        """Add new content to the existing knowledge base."""
        logger.info(f"Adding {len(texts)} new texts to knowledge base")
        
        # Process new texts
        new_chunks, new_embeddings, new_metadata = self.text_processor.process_texts(texts, metadata)
        
        # Combine with existing data
        if self.chunks:
            # Load existing data
            existing_chunks, existing_index, existing_metadata = self.text_processor.load_chunks_and_embeddings()
            
            # Combine chunks and metadata
            all_chunks = existing_chunks + new_chunks
            all_metadata = existing_metadata + new_metadata
            
            # Recreate embeddings for all chunks
            all_embeddings = self.text_processor.embedding_model.encode(all_chunks)
            
            # Save combined data
            self.text_processor.save_chunks_and_embeddings(all_chunks, all_embeddings, all_metadata)
            
            # Update instance variables
            self.chunks = all_chunks
            self.metadata = all_metadata
            self.index = faiss.read_index(os.path.join(DATA_DIR, EMBEDDINGS_FILE))
        else:
            # First time adding content
            self.chunks = new_chunks
            self.metadata = new_metadata
            self.index = faiss.read_index(os.path.join(DATA_DIR, EMBEDDINGS_FILE))
        
        logger.info(f"Knowledge base updated. Total chunks: {len(self.chunks)}")
    
    def get_knowledge_base_stats(self) -> Dict[str, Any]:
        """Get statistics about the current knowledge base."""
        if not self.chunks:
            return {"status": "empty", "message": "No content in knowledge base"}
        
        total_chunks = len(self.chunks)
        total_characters = sum(len(chunk) for chunk in self.chunks)
        avg_chunk_length = total_characters / total_chunks if total_chunks > 0 else 0
        
        # Count sources if metadata contains source information
        sources = set()
        for meta in self.metadata:
            if 'source' in meta:
                sources.add(meta['source'])
        
        return {
            "status": "loaded",
            "total_chunks": total_chunks,
            "total_characters": total_characters,
            "average_chunk_length": round(avg_chunk_length, 2),
            "unique_sources": len(sources),
            "sources": list(sources) if sources else []
        }

def create_rag_pipeline() -> RAGPipeline:
    """Convenience function to create a RAG pipeline instance."""
    return RAGPipeline()

if __name__ == "__main__":
    # Example usage
    try:
        rag = create_rag_pipeline()
        
        # Get knowledge base stats
        stats = rag.get_knowledge_base_stats()
        print("Knowledge Base Stats:", stats)
        
        # Example query (if knowledge base has content)
        if stats["status"] != "empty":
            question = "What is the main topic discussed in the documents?"
            result = rag.query(question)
            
            print(f"\nQuestion: {result['question']}")
            print(f"Response: {result['response']}")
            print(f"Chunks retrieved: {result['num_chunks_retrieved']}")
        else:
            print("\nKnowledge base is empty. Add some content first.")
            
    except Exception as e:
        print(f"Error creating RAG pipeline: {e}")
        print("Make sure GROQ_API_KEY is set in your environment variables.")
