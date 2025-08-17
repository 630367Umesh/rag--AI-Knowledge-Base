import streamlit as st
import os
import logging
from typing import List, Dict, Any
import time
import json
from scraping import scrape_and_clean_text
from processing import process_texts_from_dict
from rag_pipeline import create_rag_pipeline, RAGPipeline
from config import GROQ_API_KEY

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration with modern design
st.set_page_config(
    page_title="🤖 AI Knowledge Base | RAG Pipeline",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo/issues',
        'Report a bug': "https://github.com/your-repo/issues",
        'About': "# AI-Powered Knowledge Base\nBuilt with Groq LLM and advanced RAG technology"
    }
)

# Custom CSS for completely transparent/neutral design
st.markdown("""
<style>
    /* Completely transparent/neutral design */
    .main-header {
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        border: 2px solid #e9ecef;
        background: transparent;
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        color: #333;
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin: 0.5rem 0 0 0;
        color: #666;
    }
    
    /* Card styling - completely transparent */
    .stCard {
        background: transparent;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #f0f0f0;
        transition: all 0.3s ease;
    }
    
    .stCard:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    /* Button styling - clean gradients */
    .stButton > button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    /* Metric cards - completely transparent */
    .metric-card {
        background: transparent;
        color: #333;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin: 0.5rem;
        border: 2px solid #e9ecef;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
        color: #667eea;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }
    
    /* Success/Error messages - completely transparent */
    .success-box {
        background: transparent;
        color: #28a745;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 600;
        border: 2px solid #28a745;
    }
    
    .error-box {
        background: transparent;
        color: #dc3545;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: 600;
        border: 2px solid #dc3545;
    }
    
    /* URL input styling - completely transparent */
    .url-input {
        background: transparent;
        border: 2px solid #e9ecef;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    /* Response styling - completely transparent */
    .ai-response {
        background: transparent;
        border-left: 4px solid #667eea;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #e9ecef;
    }
    
    /* Chunk display - completely transparent */
    .chunk-card {
        background: transparent;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }
    
    .chunk-card:hover {
        border-color: #667eea;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.1);
    }
    
    /* Remove all background colors from Streamlit elements */
    .stApp {
        background: transparent;
    }
    
    .main .block-container {
        background: transparent;
    }
    
    .sidebar .sidebar-content {
        background: transparent;
    }
    
    /* Make all Streamlit elements transparent */
    .stTextInput > div > div > input {
        background: transparent;
    }
    
    .stTextArea > div > div > textarea {
        background: transparent;
    }
    
    .stSelectbox > div > div > div {
        background: transparent;
    }
    
    .stSlider > div > div > div {
        background: transparent;
    }
    
    .stExpander > div > div > div {
        background: transparent;
    }
    
    .stMetric > div > div > div {
        background: transparent;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Main header with transparent design
    st.markdown("""
    <div class="main-header">
        <h1>🚀 AI Knowledge Base</h1>
        <p>Transform any website into an intelligent knowledge base with Groq-powered AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with transparent design
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <h2>🎯 Pipeline Steps</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Check API key with better styling
        if not GROQ_API_KEY:
            st.error("❌ GROQ_API_KEY not found")
            st.info("Please set your GROq_API_KEY in a .env file")
            st.markdown("---")
            st.markdown("### 🔑 Get Your API Key")
            st.markdown("1. Visit [Groq Console](https://console.groq.com/)")
            st.markdown("2. Sign up and create an API key")
            st.markdown("3. Add it to your .env file")
            return
        else:
            st.success("✅ GROQ_API_KEY configured")
        
        st.markdown("---")
        
        # Pipeline steps with icons
        pipeline_step = st.selectbox(
            "Choose your next step:",
            [
                "🌐 1. Web Scraping",
                "🔧 2. Text Processing", 
                "❓ 3. AI Query",
                "📊 4. Analytics"
            ]
        )
        
        # Quick stats in sidebar
        st.markdown("---")
        st.markdown("### 📈 Quick Stats")
        try:
            rag = create_rag_pipeline()
            stats = rag.get_knowledge_base_stats()
            if stats["status"] != "empty":
                st.metric("📚 Total Chunks", stats["total_chunks"])
                st.metric("🌐 Sources", stats["unique_sources"])
                st.metric("📝 Characters", f"{stats['total_characters']:,}")
            else:
                st.info("📭 No content yet")
        except:
            st.info("📭 Initialize pipeline first")
    
    # Main content area with transparent cards
    if "🌐 1. Web Scraping" in pipeline_step:
        show_web_scraping()
    elif "🔧 2. Text Processing" in pipeline_step:
        show_text_processing()
    elif "❓ 3. AI Query" in pipeline_step:
        show_ai_query()
    elif "📊 4. Analytics" in pipeline_step:
        show_analytics()

def show_web_scraping():
    st.markdown("""
    <div class="stCard">
        <h2>🌐 Web Scraping & Content Extraction</h2>
        <p>Transform any website into searchable content for your AI knowledge base</p>
    </div>
    """, unsafe_allow_html=True)
    
    # URL input with transparent styling
    st.markdown("""
    <div class="url-input">
        <h3>📝 Enter Website URLs</h3>
        <p>Add one URL per line. We'll extract and clean the content automatically.</p>
    </div>
    """, unsafe_allow_html=True)
    
    urls_input = st.text_area(
        "Website URLs:",
        placeholder="https://example.com\nhttps://another-site.com\nhttps://tech-blog.com",
        height=120,
        help="Enter the URLs of websites you want to add to your knowledge base"
    )
    
    # Example URLs for quick start
    with st.expander("💡 Quick Start Examples"):
        st.markdown("""
        **Try these example URLs to test the system:**
        - `https://en.wikipedia.org/wiki/Artificial_intelligence`
        - `https://www.tensorflow.org/learn`
        - `https://pytorch.org/docs/stable/index.html`
        """)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("🚀 Start Scraping", use_container_width=True):
            if not urls_input.strip():
                st.error("Please enter at least one URL")
                return
            
            urls = [url.strip() for url in urls_input.split('\n') if url.strip()]
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                with st.spinner("🌐 Scraping websites..."):
                    # Simulate progress for better UX
                    for i, progress in enumerate(range(0, 101, 20)):
                        time.sleep(0.1)
                        progress_bar.progress(progress)
                        status_text.text(f"Processing... {progress}%")
                    
                    scraped_content = scrape_and_clean_text(urls)
                    
                    if scraped_content:
                        # Success message with transparent design
                        st.markdown(f"""
                        <div class="success-box">
                            🎉 Successfully scraped {len(scraped_content)} websites!
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Display results in transparent cards
                        for url, content in scraped_content.items():
                            with st.expander(f"📄 {url} ({len(content):,} characters)", expanded=False):
                                st.markdown(f"""
                                <div class="chunk-card">
                                    <strong>Content Preview:</strong><br>
                                    {content[:300]}...
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Content statistics
                                col_a, col_b, col_c = st.columns(3)
                                with col_a:
                                    st.metric("Characters", f"{len(content):,}")
                                with col_b:
                                    st.metric("Words", f"{len(content.split()):,}")
                                with col_c:
                                    st.metric("Sentences", f"{len(content.split('.')) - 1:,}")
                        
                        # Store in session state
                        st.session_state.scraped_content = scraped_content
                        st.session_state.urls = urls
                        
                        # Next step suggestion
                        st.success("✅ Ready for text processing! Move to step 2.")
                        
                    else:
                        st.error("❌ Failed to scrape any content")
                        
            except Exception as e:
                st.error(f"❌ Error during scraping: {str(e)}")
            finally:
                progress_bar.empty()
                status_text.empty()

def show_text_processing():
    st.markdown("""
    <div class="stCard">
        <h2>🔧 AI-Powered Text Processing</h2>
        <p>Transform raw text into intelligent, searchable knowledge chunks</p>
    </div>
    """, unsafe_allow_html=True)
    
    if 'scraped_content' not in st.session_state:
        st.warning("⚠️ No scraped content available. Please complete web scraping first.")
        return
    
    scraped_content = st.session_state.scraped_content
    urls = st.session_state.urls
    
    # Content summary with transparent metrics
    st.markdown("### 📊 Content Summary")
    col1, col2, col3 = st.columns(3)
    
    total_chars = sum(len(content) for content in scraped_content.values())
    total_words = sum(len(content.split()) for content in scraped_content.values())
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(scraped_content)}</div>
            <div class="metric-label">Websites</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_chars:,}</div>
            <div class="metric-label">Characters</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_words:,}</div>
            <div class="metric-label">Words</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Processing button
    if st.button("⚙️ Process & Create Knowledge Base", use_container_width=True):
        with st.spinner("🔧 Processing texts..."):
            try:
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Simulate processing steps
                steps = ["Splitting text into chunks", "Creating embeddings", "Building FAISS index", "Saving to knowledge base"]
                
                for i, step in enumerate(steps):
                    time.sleep(0.5)
                    progress = int((i + 1) * 100 / len(steps))
                    progress_bar.progress(progress)
                    status_text.text(f"🔄 {step}... {progress}%")
                
                # Process the texts
                process_texts_from_dict(scraped_content)
                
                # Success message
                st.markdown("""
                <div class="success-box">
                    🎉 Knowledge base created successfully!
                </div>
                """, unsafe_allow_html=True)
                
                # Update session state
                st.session_state.processing_completed = True
                
                # Next step suggestion
                st.success("✅ Ready for AI queries! Move to step 3.")
                
            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
            finally:
                progress_bar.empty()
                status_text.empty()

def show_ai_query():
    st.markdown("""
    <div class="stCard">
        <h2>❓ AI-Powered Knowledge Query</h2>
        <p>Ask questions and get intelligent answers based on your knowledge base</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check if processing is completed
    if 'processing_completed' not in st.session_state:
        st.warning("⚠️ Please complete text processing first.")
        return
    
    try:
        # Initialize RAG pipeline
        rag = create_rag_pipeline()
        
        # Query input with transparent styling
        st.markdown("### 🤖 Ask Your AI Assistant")
        
        # Query examples
        with st.expander("💡 Example Questions"):
            st.markdown("""
            **Try asking:**
            - "What is artificial intelligence?"
            - "What are the main concepts discussed in the documents?"
            - "Can you explain the key technologies mentioned?"
            - "What are the benefits described in the content?"
            - "Summarize the main topics covered"
            """)
        
        question = st.text_input(
            "Your question:",
            placeholder="Ask anything about the content in your knowledge base...",
            help="Ask natural language questions about your scraped content"
        )
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            if st.button("🔍 Search & Generate Answer", use_container_width=True):
                if not question.strip():
                    st.warning("Please enter a question")
                    return
                
                with st.spinner("🤖 AI is thinking..."):
                    try:
                        # Get the current query settings from the sidebar
                        top_k = st.session_state.get('top_k', 5)
                        similarity_threshold = st.session_state.get('similarity_threshold', 0.3)
                        
                        # Temporarily override the global similarity threshold for this query
                        import config
                        original_threshold = config.SIMILARITY_THRESHOLD
                        config.SIMILARITY_THRESHOLD = similarity_threshold
                        
                        try:
                            # Query with custom settings
                            result = rag.query(question, top_k=top_k)
                        finally:
                            # Restore original threshold
                            config.SIMILARITY_THRESHOLD = original_threshold
                        
                        # AI Response with transparent styling
                        st.markdown("### 🤖 AI Response")
                        st.markdown(f"""
                        <div class="ai-response">
                            {result['response']}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Retrieved context with similarity scores
                        st.markdown(f"### 📚 Supporting Evidence ({result['num_chunks_retrieved']} chunks)")
                        
                        if result['relevant_chunks']:
                            for i, chunk_info in enumerate(result['relevant_chunks']):
                                similarity_color = "#28a745" if chunk_info['similarity'] > 0.8 else "#ffc107" if chunk_info['similarity'] > 0.6 else "#dc3545"
                                
                                with st.expander(f"📄 Chunk {i+1} (Relevance: {chunk_info['similarity']:.1%})", expanded=False):
                                    st.markdown(f"""
                                    <div class="chunk-card">
                                        <div style="border-left: 4px solid {similarity_color}; padding-left: 1rem;">
                                            {chunk_info['chunk']}
                                        </div>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                                    if chunk_info['metadata']:
                                        st.caption(f"📊 Source: {chunk_info['metadata'].get('source', 'Unknown')}")
                        else:
                            st.warning("⚠️ No relevant chunks found. Try lowering the similarity threshold or asking a different question.")
                        
                    except Exception as e:
                        st.error(f"❌ Error processing query: {str(e)}")
        
        with col2:
            st.markdown("### ⚙️ Query Settings")
            
            # Store settings in session state so they persist
            if 'top_k' not in st.session_state:
                st.session_state.top_k = 5
            if 'similarity_threshold' not in st.session_state:
                st.session_state.similarity_threshold = 0.3
            
            top_k = st.slider(
                "Max chunks to retrieve", 
                1, 20, 
                st.session_state.top_k,
                help="Number of most relevant chunks to retrieve"
            )
            st.session_state.top_k = top_k
            
            similarity_threshold = st.slider(
                "Similarity threshold", 
                0.0, 1.0, 
                st.session_state.similarity_threshold,
                0.05,
                help="Lower values = more results, Higher values = more precise matches"
            )
            st.session_state.similarity_threshold = similarity_threshold
            
            # Show current settings
            st.markdown(f"""
            **Current Settings:**
            - **Top K:** {top_k}
            - **Threshold:** {similarity_threshold:.2f}
            """)
            
            # Quick tips
            with st.expander("💡 Tips"):
                st.markdown("""
                **Similarity Threshold Guide:**
                - **0.0-0.3:** Very broad search (recommended for testing)
                - **0.3-0.6:** Balanced search
                - **0.6-0.8:** Precise search
                - **0.8-1.0:** Very precise (may return few results)
                
                **Start with 0.3 for best results!**
                """)
            
    except Exception as e:
        st.error(f"❌ Error initializing RAG pipeline: {str(e)}")

def show_analytics():
    st.markdown("""
    <div class="stCard">
        <h2>📊 Knowledge Base Analytics</h2>
        <p>Monitor and analyze your AI knowledge base performance</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        rag = create_rag_pipeline()
        stats = rag.get_knowledge_base_stats()
        
        if stats["status"] == "empty":
            st.warning("📭 Knowledge base is empty")
            st.info("Complete web scraping and text processing to build your knowledge base.")
        else:
            st.success("📚 Knowledge base loaded successfully!")
            
            # Main metrics in transparent cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{stats["total_chunks"]}</div>
                    <div class="metric-label">Total Chunks</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{stats["total_characters"]:,}</div>
                    <div class="metric-label">Characters</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{stats["average_chunk_length"]:,}</div>
                    <div class="metric-label">Avg Chunk Size</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{stats["unique_sources"]}</div>
                    <div class="metric-label">Sources</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Sources breakdown
            if stats["sources"]:
                st.markdown("### 🌐 Content Sources")
                for source in stats["sources"]:
                    st.markdown(f"• 🔗 {source}")
            
            # Chunk distribution analysis
            if stats["total_chunks"] > 0:
                st.markdown("### 📈 Chunk Distribution Analysis")
                
                chunk_lengths = [len(chunk) for chunk in rag.chunks]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Size Distribution:**")
                    st.write(f"• **Shortest:** {min(chunk_lengths)} characters")
                    st.write(f"• **Longest:** {max(chunk_lengths)} characters")
                    st.write(f"• **Average:** {sum(chunk_lengths) / len(chunk_lengths):.0f} characters")
                
                with col2:
                    st.markdown("**Count by Size:**")
                    small_chunks = sum(1 for l in chunk_lengths if l < 500)
                    medium_chunks = sum(1 for l in chunk_lengths if 500 <= l <= 1000)
                    large_chunks = sum(1 for l in chunk_lengths if l > 1000)
                    
                    st.write(f"• **Small (<500):** {small_chunks}")
                    st.write(f"• **Medium (500-1000):** {medium_chunks}")
                    st.write(f"• **Large (>1000):** {large_chunks}")
                
                # Performance insights
                st.markdown("### 💡 Performance Insights")
                if stats["total_chunks"] > 100:
                    st.success("🚀 Large knowledge base - Excellent for complex queries!")
                elif stats["total_chunks"] > 50:
                    st.info("📚 Good knowledge base size - Balanced performance")
                else:
                    st.warning("📖 Small knowledge base - Consider adding more content")
                
    except Exception as e:
        st.error(f"❌ Error loading analytics: {str(e)}")

# Footer with transparent design
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 2rem; color: #666;">
    <p>🚀 Built with Streamlit, Groq LLM, and advanced RAG technology</p>
    <p>💡 Transform any content into intelligent knowledge</p>
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
