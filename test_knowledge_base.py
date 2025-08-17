#!/usr/bin/env python3
"""
Test script to verify your knowledge base is working
Run this to check what content is available and test queries
"""

from rag_pipeline import create_rag_pipeline
import json
import os

def test_knowledge_base():
    """Test the knowledge base and show available content"""
    
    print("🤖 Testing RAG Pipeline Knowledge Base...")
    print("=" * 50)
    
    try:
        # Create RAG pipeline
        rag = create_rag_pipeline()
        
        # Get knowledge base stats
        stats = rag.get_knowledge_base_stats()
        print(f"📊 Knowledge Base Status: {stats['status']}")
        
        if stats["status"] == "empty":
            print("❌ Knowledge base is empty!")
            print("💡 Complete web scraping and text processing first.")
            return
        
        print(f"✅ Knowledge base loaded successfully!")
        print(f"📚 Total chunks: {stats['total_chunks']}")
        print(f"📝 Total characters: {stats['total_characters']:,}")
        print(f"🌐 Unique sources: {stats['unique_sources']}")
        
        if stats["sources"]:
            print(f"\n🌐 Content Sources:")
            for source in stats["sources"]:
                print(f"   • {source}")
        
        # Show sample chunks
        print(f"\n📄 Sample Chunks (first 3):")
        for i, chunk in enumerate(rag.chunks[:3]):
            print(f"   Chunk {i+1}: {chunk[:100]}...")
        
        # Test queries
        print(f"\n🧪 Testing Sample Queries...")
        test_questions = [
            "What is artificial intelligence?",
            "What are the main topics discussed?",
            "Explain machine learning",
            "What technologies are mentioned?"
        ]
        
        for question in test_questions:
            print(f"\n❓ Question: {question}")
            try:
                result = rag.query(question)
                print(f"🤖 Response: {result['response'][:200]}...")
                print(f"📚 Chunks retrieved: {result['num_chunks_retrieved']}")
                
                if result['relevant_chunks']:
                    print(f"   Top chunk similarity: {result['relevant_chunks'][0]['similarity']:.3f}")
                else:
                    print("   ⚠️ No relevant chunks found")
                    
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
        
        print(f"\n🎉 Knowledge base test completed!")
        print(f"💡 Your RAG pipeline is working! Try asking questions in the Streamlit UI.")
        
    except Exception as e:
        print(f"❌ Error testing knowledge base: {str(e)}")
        print("💡 Make sure GROQ_API_KEY is set in your .env file")

if __name__ == "__main__":
    test_knowledge_base()
