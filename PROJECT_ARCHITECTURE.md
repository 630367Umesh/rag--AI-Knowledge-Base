# 🏗️ RAG Pipeline - Project Architecture

## 🎯 **System Overview**

The RAG (Retrieval-Augmented Generation) Pipeline is a comprehensive information processing and retrieval system that combines web scraping, natural language processing, and AI-powered question answering to create an intelligent knowledge base.

```
┌─────────────────────────────────────────────────────────────────┐
│                    RAG Pipeline System                         │
├─────────────────────────────────────────────────────────────────┤
│  🌐 Web Scraping → 🔧 Text Processing → 🤖 AI Query → 📊 Analytics  │
└─────────────────────────────────────────────────────────────────┘
```

## 🏗️ **Architecture Components**

### **1. 🌐 Data Ingestion Layer**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Scraper   │───▶│  Content Clean  │───▶│  Text Storage   │
│   (scraping.py) │    │   & Normalize   │    │   (Raw Text)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

**Components:**
- **`scraping.py`**: Web content extraction and cleaning
- **URL Management**: Handle multiple sources and retry logic
- **Content Extraction**: Parse HTML and extract relevant text
- **Data Validation**: Ensure content quality and completeness

### **2. 🔧 Processing & Embedding Layer**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Text Chunker   │───▶│  Embedding Gen  │───▶│  Vector Storage │
│(processing.py)  │    │  (sentence-     │    │   (FAISS DB)    │
│                 │    │   transformers) │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

**Components:**
- **`processing.py`**: Text chunking and embedding generation
- **Chunking Strategy**: Token-based splitting with overlap
- **Embedding Model**: `all-MiniLM-L6-v2` for semantic understanding
- **Vector Database**: FAISS for efficient similarity search

### **3. 🤖 AI Query & Retrieval Layer**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   User Query    │───▶│  Similarity     │───▶│  Context        │
│   (Natural Lang)│    │   Search        │    │   Retrieval     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │  Groq LLM       │
                       │  (llama3-8b)    │
                       └─────────────────┘
```

**Components:**
- **`rag_pipeline.py`**: Core RAG logic and query processing
- **Similarity Search**: FAISS-based retrieval with configurable thresholds
- **Context Assembly**: Combine relevant chunks for LLM input
- **Response Generation**: Groq-powered answer generation

### **4. 📱 User Interface Layer**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Streamlit UI  │───▶│  User Input     │───▶│  Results        │
│   (main.py)     │    │   Processing    │    │   Display       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

**Components:**
- **`main.py`**: Streamlit web application
- **Interactive Components**: Forms, sliders, progress bars
- **Real-time Updates**: Live scraping and processing status
- **Analytics Dashboard**: Knowledge base statistics and metrics

## 🔄 **Data Flow Architecture**

### **Phase 1: Data Ingestion**
```
URLs → Web Scraper → Raw Content → Content Cleaner → Processed Text
  │         │            │              │              │
  │         │            │              │              ▼
  │         │            │              │      ┌───────────────┐
  │         │            │              │      │  Text Storage │
  │         │            │              │      │  (Session)    │
  │         │            │              │      └───────────────┘
  │         │            │              │
  ▼         ▼            ▼              ▼
┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
│ URL List│ │ Scraped │ │ Cleaned │ │ Process │
│ Input   │ │ Content │ │ Text    │ │ Status  │
└─────────┘ └─────────┘ └─────────┘ └─────────┘
```

### **Phase 2: Text Processing**
```
Processed Text → Text Chunker → Text Chunks → Embedding Generator → Vector Embeddings
      │              │              │              │                    │
      │              │              │              │                    ▼
      ▼              ▼              ▼              ▼              ┌───────────────┐
┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ │  FAISS Vector │
│ Text Input  │ │ Chunk Size  │ │ Overlap     │ │ Model:      │ │  Database     │
│ (Raw)       │ │ (Config)    │ │ (Config)    │ │ all-MiniLM  │ │  (Persistent) │
└─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘ └───────────────┘
```

### **Phase 3: Query Processing**
```
User Query → Query Embedding → Similarity Search → Top-K Results → Context Assembly
     │             │               │                │                │
     │             │               │                │                ▼
     ▼             ▼               ▼                ▼         ┌───────────────┐
┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ │  Combined    │
│ Natural     │ │ Same        │ │ FAISS       │ │ Filter by   │ │  Context     │
│ Language    │ │ Embedding   │ │ Similarity  │ │ Threshold   │ │  for LLM     │
│ Question    │ │ Model       │ │ Search      │ │ (Config)    │ │              │
└─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘
```

### **Phase 4: Response Generation**
```
Context + Query → LLM Prompt → Groq API → AI Response → User Display
      │              │            │          │            │
      │              │            │          │            ▼
      ▼              ▼            ▼          ▼      ┌───────────────┐
┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ │  Streamlit   │
│ Retrieved   │ │ Formatted   │ │ API Call    │ │ Generated   │ │  UI Output   │
│ Chunks      │ │ Prompt      │ │ (llama3-8b) │ │ Answer      │ │  (Formatted) │
└─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘
```

## 🏛️ **File Structure Architecture**

```
rag_groq_pipeline/
├── 📁 Core Components
│   ├── 🐍 main.py              # Streamlit UI & Application Entry Point
│   ├── 🐍 config.py            # Configuration & Constants
│   ├── 🐍 scraping.py          # Web Scraping & Content Extraction
│   ├── 🐍 processing.py        # Text Processing & Embedding Generation
│   └── 🐍 rag_pipeline.py      # RAG Logic & Query Processing
│
├── 📁 Configuration
│   ├── 📄 requirements.txt     # Python Dependencies
│   ├── 📄 .env                 # Environment Variables (Git Ignored)
│   └── 📄 env_example.txt     # Environment Template
│
├── 📁 Documentation
│   ├── 📄 README.md            # Project Overview & Setup
│   ├── 📄 PROJECT_ARCHITECTURE.md # This File
│   ├── 📄 PROBLEM_STATEMENT.md # Problem Analysis & Use Cases
│   └── 📄 QUICK_SUMMARY.md    # Quick Reference Guide
│
├── 📁 Data Storage (Git Ignored)
│   ├── 📁 knowledge_base/     # Processed Knowledge Base
│   ├── 📁 embeddings/         # Vector Embeddings
│   ├── 📁 chunks/             # Text Chunks
│   └── 📁 scraped_content/    # Raw Scraped Content
│
├── 📁 Testing & Utilities
│   └── 🐍 test_knowledge_base.py # Knowledge Base Testing Script
│
└── 📄 .gitignore              # Git Ignore Rules
```

## 🔧 **Technical Architecture Details**

### **Technology Stack**

#### **Backend (Python)**
- **Core Framework**: Python 3.11+ (recommended for stability)
- **Web Scraping**: `requests`, `BeautifulSoup4`
- **Text Processing**: `tiktoken`, `sentence-transformers`
- **Vector Database**: `FAISS`
- **AI Integration**: `langchain-groq`

#### **Frontend (Streamlit)**
- **UI Framework**: Streamlit
- **Styling**: Custom CSS with modern design
- **Components**: Forms, sliders, progress bars, metrics
- **Real-time Updates**: Session state management

#### **AI & ML**
- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Language Model**: Groq `llama3-8b-8192`
- **Vector Search**: FAISS similarity search
- **Text Chunking**: Token-based with configurable overlap

### **Configuration Architecture**

#### **`config.py` Structure**
```python
# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama3-8b-8192"

# Web Scraping Configuration
MAX_RETRIES = 3
REQUEST_TIMEOUT = 30
USER_AGENT = "RAG Pipeline Bot"

# Text Processing Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# RAG Configuration
TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.3

# File Paths
KNOWLEDGE_BASE_DIR = "knowledge_base"
EMBEDDINGS_FILE = "embeddings.faiss"
CHUNKS_FILE = "chunks.pkl"
```

### **Data Flow Architecture**

#### **1. Input Processing Flow**
```
User Input (URLs) → Validation → Scraping Queue → Parallel Processing → Content Storage
```

#### **2. Content Processing Flow**
```
Raw Content → Text Extraction → Cleaning → Chunking → Embedding → Vector Storage
```

#### **3. Query Processing Flow**
```
User Question → Query Embedding → Similarity Search → Context Retrieval → LLM Generation → Response
```

## 🔄 **State Management Architecture**

### **Streamlit Session State**
```python
# Core Application State
st.session_state.scraped_content = []      # Scraped content storage
st.session_state.urls = []                 # URL list management
st.session_state.processing_status = ""     # Current processing status
st.session_state.knowledge_base_stats = {} # Knowledge base metrics

# User Configuration State
st.session_state.top_k = 5                 # Top-K results setting
st.session_state.similarity_threshold = 0.3 # Similarity threshold
st.session_state.auto_process = True       # Auto-processing toggle
```

### **Persistent Storage Architecture**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Session State  │───▶│  File System    │───▶│  Knowledge Base │
│  (Temporary)    │    │  (Persistent)   │    │  (FAISS + PKL)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 **Performance Architecture**

### **Scalability Features**
- **Parallel Processing**: Multiple URLs processed simultaneously
- **Efficient Search**: FAISS vector database for fast similarity search
- **Configurable Chunking**: Adjustable text chunk sizes for optimization
- **Memory Management**: Efficient handling of large text corpora

### **Performance Metrics**
- **Scraping Speed**: Configurable timeouts and retry logic
- **Processing Speed**: Token-based chunking for optimal embedding
- **Search Speed**: FAISS similarity search (sub-second response)
- **Response Time**: Groq API integration for fast LLM responses

## 🔒 **Security Architecture**

### **Data Protection**
- **API Key Security**: Environment variable storage
- **Content Validation**: Input sanitization and validation
- **Error Handling**: Graceful failure without data exposure
- **Access Control**: Local deployment for data privacy

### **Privacy Features**
- **Local Processing**: No data sent to external services (except Groq API)
- **Configurable Storage**: Local file system storage
- **Session Isolation**: Streamlit session state management
- **Data Retention**: User-controlled data persistence

## 🔧 **Deployment Architecture**

### **Local Development**
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Development    │───▶│  Local Python   │───▶│  Streamlit      │
│  Environment    │    │  Environment    │    │  Local Server   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### **Production Considerations**
- **Environment Variables**: Secure API key management
- **Error Logging**: Comprehensive error tracking and reporting
- **Performance Monitoring**: Knowledge base statistics and metrics
- **Backup Strategy**: Knowledge base persistence and recovery

## 🎯 **Architecture Benefits**

### **Modular Design**
- **Separation of Concerns**: Each component has a specific responsibility
- **Easy Maintenance**: Independent component updates and testing
- **Scalability**: Components can be enhanced independently
- **Reusability**: Components can be used in other projects

### **Flexible Configuration**
- **Environment-Based**: Easy configuration for different environments
- **User Customizable**: Adjustable parameters for different use cases
- **Performance Tuning**: Configurable thresholds and parameters
- **Model Selection**: Easy switching between different embedding models

### **Extensible Architecture**
- **Plugin System**: Easy addition of new data sources
- **Model Integration**: Support for different LLM providers
- **Storage Options**: Flexible storage backends
- **UI Customization**: Customizable Streamlit interface

## 🚀 **Future Architecture Enhancements**

### **Planned Improvements**
- **Database Integration**: PostgreSQL/MySQL for structured data
- **Cloud Deployment**: AWS/Azure deployment options
- **API Endpoints**: RESTful API for external integrations
- **Real-time Updates**: WebSocket-based live updates
- **Multi-language Support**: Internationalization features

### **Advanced Features**
- **Semantic Search**: Advanced NLP-based search capabilities
- **Knowledge Graph**: Graph-based knowledge representation
- **Automated Learning**: Self-improving knowledge base
- **Collaborative Features**: Multi-user knowledge sharing

## 🎯 **Conclusion**

The RAG Pipeline architecture provides a robust, scalable, and maintainable foundation for intelligent information processing and retrieval. The modular design ensures easy maintenance and future enhancements while delivering high-performance AI-powered knowledge access.

**Key Architecture Principles:**
- **Modularity**: Clear separation of concerns
- **Scalability**: Efficient processing of large datasets
- **Flexibility**: Configurable parameters and components
- **Security**: Secure handling of sensitive data
- **Performance**: Fast and responsive user experience

This architecture transforms complex information processing into a streamlined, intelligent system that makes knowledge accessible and actionable. 🚀
