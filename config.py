import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Groq API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

# Web Scraping Configuration
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# Text Processing Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_CHUNKS = 1000

# Embedding Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# RAG Configuration - Lowered threshold for better results
TOP_K_RESULTS = 5
SIMILARITY_THRESHOLD = 0.3  # Changed from 0.7 to 0.3 for more lenient search

# File Paths
DATA_DIR = "data"
EMBEDDINGS_FILE = "embeddings.faiss"
CHUNKS_FILE = "text_chunks.json"

# Ensure data directory exists
os.makedirs(DATA_DIR, exist_ok=True)
