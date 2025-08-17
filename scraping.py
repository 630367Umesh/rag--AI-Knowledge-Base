import requests
from bs4 import BeautifulSoup
import time
import re
from typing import List, Dict, Optional
import logging
from config import USER_AGENT, REQUEST_TIMEOUT, MAX_RETRIES

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WebScraper:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': USER_AGENT,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        })
    
    def scrape_url(self, url: str) -> Optional[str]:
        """Scrape content from a single URL with retry logic."""
        for attempt in range(MAX_RETRIES):
            try:
                logger.info(f"Scraping {url} (attempt {attempt + 1})")
                response = self.session.get(url, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                
                # Parse HTML content
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract text content
                text_content = self._extract_text(soup)
                
                if text_content:
                    logger.info(f"Successfully scraped {url}")
                    return text_content
                else:
                    logger.warning(f"No text content found in {url}")
                    
            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed for {url}: {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                    
            except Exception as e:
                logger.error(f"Unexpected error scraping {url}: {e}")
                
        return None
    
    def scrape_multiple_urls(self, urls: List[str]) -> Dict[str, str]:
        """Scrape multiple URLs and return a dictionary of URL to content."""
        results = {}
        
        for url in urls:
            content = self.scrape_url(url)
            if content:
                results[url] = content
            time.sleep(1)  # Be respectful to servers
            
        return results
    
    def _extract_text(self, soup: BeautifulSoup) -> str:
        """Extract clean text content from BeautifulSoup object."""
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text()
        
        # Clean the text
        cleaned_text = self._clean_text(text)
        
        return cleaned_text
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        
        # Remove multiple periods, commas, etc.
        text = re.sub(r'\.{2,}', '.', text)
        text = re.sub(r'\,{2,}', ',', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def close(self):
        """Close the session."""
        self.session.close()

def scrape_and_clean_text(urls: List[str]) -> Dict[str, str]:
    """Convenience function to scrape and clean text from multiple URLs."""
    scraper = WebScraper()
    try:
        return scraper.scrape_multiple_urls(urls)
    finally:
        scraper.close()

if __name__ == "__main__":
    # Example usage
    test_urls = [
        "https://example.com",
        "https://httpbin.org/html"
    ]
    
    results = scrape_and_clean_text(test_urls)
    for url, content in results.items():
        print(f"\nURL: {url}")
        print(f"Content length: {len(content)} characters")
        print(f"Preview: {content[:200]}...")
