# RAG Pipeline with Groq

A complete Retrieval-Augmented Generation (RAG) pipeline that combines web scraping, text processing, and AI-powered question answering using Groq's LLM services.

## 🚀 Features

- **Web Scraping**: Automatically scrape and clean content from websites
- **Text Processing**: Intelligent text chunking with overlapping for better context
- **Embeddings**: Create and store vector embeddings using FAISS for fast similarity search
- **RAG Pipeline**: Query your knowledge base with natural language questions
- **Streamlit UI**: Beautiful web interface for easy interaction
- **Groq Integration**: Powered by Groq's fast LLM inference

## 📁 Project Structure

```
rag_groq_pipeline/
│── main.py                # Entry point with Streamlit interface
│── config.py              # Configuration settings and constants
│── scraping.py            # Web scraping and text cleaning
│── processing.py          # Text chunking and embedding creation
│── rag_pipeline.py        # Core RAG functionality
│── requirements.txt       # Python dependencies
│── env_example.txt        # Environment variables template
│── README.md             # This file
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd rag_groq_pipeline
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   - Copy `env_example.txt` to `.env`
   - Add your Groq API key:
     ```
     GROQ_API_KEY=your_actual_api_key_here
     ```

## 🔑 Getting a Groq API Key

1. Visit [Groq Console](https://console.groq.com/)
2. Sign up or log in
3. Navigate to API Keys section
4. Create a new API key
5. Copy the key to your `.env` file

## 🚀 Usage

### Running the Application

```bash
streamlit run main.py
```

The application will open in your browser with a step-by-step interface:

### Step 1: Web Scraping
- Enter URLs (one per line) of websites you want to scrape
- Click "Start Scraping" to extract content
- View scraped content in expandable sections

### Step 2: Text Processing
- Process scraped texts into chunks
- Create embeddings and store in FAISS index
- Build your knowledge base

### Step 3: RAG Query
- Ask questions in natural language
- Get AI-generated answers based on your knowledge base
- View retrieved context chunks with similarity scores

### Step 4: Knowledge Base Stats
- Monitor your knowledge base statistics
- View chunk distribution and source information

## 🔧 Configuration

Key configuration options in `config.py`:

- **Text Processing**: Adjust chunk size, overlap, and maximum chunks
- **Embeddings**: Choose embedding model and dimensions
- **RAG**: Configure similarity thresholds and result limits
- **Scraping**: Set timeouts and retry limits

## 📊 Example Workflow

1. **Scrape websites** about machine learning:
   ```
   https://en.wikipedia.org/wiki/Machine_learning
   https://www.tensorflow.org/learn
   ```

2. **Process texts** to create knowledge base

3. **Ask questions**:
   - "What is supervised learning?"
   - "How does neural network training work?"
   - "What are the main types of machine learning?"

4. **Get AI answers** with relevant context from your scraped content

## 🧪 Testing Individual Components

### Test Web Scraping
```bash
python scraping.py
```

### Test Text Processing
```bash
python processing.py
```

### Test RAG Pipeline
```bash
python rag_pipeline.py
```

## 🔍 Advanced Usage

### Adding New Content
```python
from rag_pipeline import create_rag_pipeline

rag = create_rag_pipeline()
rag.add_new_content(["New text content"], [{"source": "manual_input"}])
```

### Custom Chunking
```python
from processing import TextProcessor

processor = TextProcessor()
chunks = processor.split_text(text, chunk_size=500, chunk_overlap=100)
```

### Direct API Usage
```python
from groq import Groq

client = Groq(api_key="your_key")
completion = client.chat.completions.create(
    messages=[{"role": "user", "content": "Hello!"}],
    model="llama3-8b-8192"
)
```

## 🚨 Troubleshooting

### Common Issues

1. **API Key Error**: Ensure `GROQ_API_KEY` is set in `.env`
2. **Import Errors**: Check all dependencies are installed
3. **Memory Issues**: Reduce `MAX_CHUNKS` in config for large documents
4. **Scraping Failures**: Some websites may block automated access

### Performance Tips

- Use smaller chunk sizes for faster processing
- Limit the number of URLs scraped simultaneously
- Consider using GPU for embedding generation (if available)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Groq](https://groq.com/) for fast LLM inference
- [LangChain](https://langchain.com/) for LLM integration
- [FAISS](https://github.com/facebookresearch/faiss) for vector similarity search
- [Streamlit](https://streamlit.io/) for the web interface

## 📞 Support

If you encounter any issues or have questions:
- Check the troubleshooting section
- Review the configuration options
- Open an issue on GitHub
