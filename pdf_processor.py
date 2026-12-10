import os
import re
from typing import List, Dict, Optional
import fitz  # PyMuPDF
from config import Config
from text_splitter import RecursiveCharacterTextSplitter

class PDFProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF with options to remove images, tables, and formatting.
        """
        try:
            doc = fitz.open(pdf_path)
            text = ""
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Method 1: Extract text (removes most images by default)
                page_text = page.get_text()
                
                # Method 2: If you want to extract text with more control
                # page_text = self._extract_text_with_control(page)
                
                text += page_text + "\n\n"
            
            doc.close()
            
            # Clean the extracted text
            text = self._clean_text(text)
            
            return text.strip()
            
        except Exception as e:
            print(f"Error processing {pdf_path}: {e}")
            return ""
    
    def _extract_text_with_control(self, page) -> str:
        """
        More controlled text extraction with options to skip images and tables.
        """
        # Get text blocks
        blocks = page.get_text("dict")
        text_blocks = []
        
        for block in blocks.get("blocks", []):
            # Skip image blocks
            if block.get("type") == 1:  # Image block
                continue
            
            # Process text blocks
            if block.get("type") == 0:  # Text block
                lines = block.get("lines", [])
                for line in lines:
                    spans = line.get("spans", [])
                    for span in spans:
                        # Skip if it looks like table data (custom logic)
                        text = span.get("text", "")
                        if not self._is_table_data(text):
                            text_blocks.append(text)
        
        return " ".join(text_blocks)
    
    def _is_table_data(self, text: str) -> bool:
        """
        Heuristic to detect if text might be table data.
        """
        # Skip if text is too short or contains typical table patterns
        if len(text) < 3:
            return False
        
        # Check for table-like patterns (multiple numbers, pipes, etc.)
        table_patterns = [
            r'\|\s*[^\|]+\s*\|',  # Pipe separated
            r'\d+\.\s+\w+',  # Numbered lists
            r'\s+\d+\s+\d+\s+\d+',  # Multiple numbers
        ]
        
        for pattern in table_patterns:
            if re.search(pattern, text):
                return True
        
        return False
    
    def _clean_text(self, text: str) -> str:
        """
        Clean extracted text by removing unwanted characters and formatting.
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        # Remove page numbers
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Remove headers/footers (common patterns)
        text = re.sub(r'Page \d+ of \d+', '', text)
        
        return text.strip()
    
    def process_pdf_folder(self, folder_path: str) -> List[Dict[str, str]]:
        """
        Process all PDFs in a folder and split into chunks.
        """
        all_chunks = []
        
        if not os.path.exists(folder_path):
            print(f"Folder {folder_path} does not exist!")
            return all_chunks
        
        pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
        
        if not pdf_files:
            print(f"No PDF files found in {folder_path}")
            return all_chunks
        
        for pdf_file in pdf_files:
            pdf_path = os.path.join(folder_path, pdf_file)
            print(f"Processing: {pdf_file}")
            
            # Extract text
            full_text = self.extract_text_from_pdf(pdf_path)
            
            if full_text:
                # Split into chunks
                chunks = self.text_splitter.split_text(full_text)
                
                for i, chunk in enumerate(chunks):
                    all_chunks.append({
                        "id": f"{pdf_file}_{i}",
                        "text": chunk,
                        "metadata": {
                            "source": pdf_file,
                            "chunk_index": i,
                            "total_chunks": len(chunks)
                        }
                    })
        
        print(f"Created {len(all_chunks)} chunks from {len(pdf_files)} PDFs")
        return all_chunks

# Example usage
if __name__ == "__main__":
    processor = PDFProcessor()
    chunks = processor.process_pdf_folder(Config.PDF_FOLDER)
    print(f"Processed {len(chunks)} chunks")