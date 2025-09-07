"""
Document Reader Module
Extracts text from PDF, Word, and text documents.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional

import PyPDF2
from docx import Document
import pandas as pd

class DocumentReader:
    """Handles reading and text extraction from various document formats."""
    
    def __init__(self):
        self.supported_extensions = {'.pdf', '.docx', '.doc', '.txt'}
        self.logger = logging.getLogger(__name__)
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            self.logger.error(f"Error reading PDF {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from Word document."""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            self.logger.error(f"Error reading DOCX {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from plain text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read().strip()
            except Exception as e:
                self.logger.error(f"Error reading TXT {file_path}: {str(e)}")
                return ""
        except Exception as e:
            self.logger.error(f"Error reading TXT {file_path}: {str(e)}")
            return ""
    
    def extract_text(self, file_path: str) -> str:
        """Extract text from supported document formats."""
        path = Path(file_path)
        extension = path.suffix.lower()
        
        if extension == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif extension in ['.docx', '.doc']:
            return self.extract_text_from_docx(file_path)
        elif extension == '.txt':
            return self.extract_text_from_txt(file_path)
        else:
            self.logger.warning(f"Unsupported file format: {extension}")
            return ""
    
    def get_documents_from_directory(self, directory_path: str) -> List[Dict[str, str]]:
        """
        Get all supported documents from a directory and extract their text.
        
        Returns:
            List of dictionaries with 'file_path' and 'text' keys
        """
        documents = []
        
        if not os.path.exists(directory_path):
            self.logger.error(f"Directory does not exist: {directory_path}")
            return documents
        
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                if Path(file_path).suffix.lower() in self.supported_extensions:
                    self.logger.info(f"Processing: {file_path}")
                    text = self.extract_text(file_path)
                    if text:  # Only include documents with extracted text
                        documents.append({
                            'file_path': file_path,
                            'text': text
                        })
                    else:
                        self.logger.warning(f"No text extracted from: {file_path}")
        
        self.logger.info(f"Found {len(documents)} documents with extractable text")
        return documents
    
    def is_supported_format(self, file_path: str) -> bool:
        """Check if the file format is supported."""
        return Path(file_path).suffix.lower() in self.supported_extensions