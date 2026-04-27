"""
Chunker module for splitting documents into smaller chunks and assembling them.

Module contains:
- Splitter: abstract base class for text splitting strategies
- TxtSplitter: class for splitting plain text documents
- MdSplitter: class for splitting markdown documents by headers
- DocumentAssembler: class for assembling chunks into Document objects
"""

from typing import List, Dict, Any
from abc import ABC, abstractmethod
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

class Splitter(ABC):
    """
    Abstract base class for text splitting strategies.
    
    Defines the interface for different document splitting approaches.
    Subclasses implement specific splitting strategies for various file types.
    """
    
    @abstractmethod
    def split(self, text: str) -> List[str]:
        """
        Splits text into chunks.
        
        Abstract method to be implemented by subclasses.
        Returns list of text chunks.
        """
        pass

class TxtSplitter(Splitter):
    """
    Class for splitting plain text documents.
    
    Uses recursive character-based splitting to break text into chunks
    while maintaining overlap for context preservation.
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initializes text splitter with chunk size and overlap settings.
        
        Configures the recursive character text splitter for text segmentation.
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def split(self, text: str) -> List[str]:
        """
        Splits plain text into chunks.
        
        Uses recursive character splitting with specified size and overlap.
        Returns list of text chunks.
        """
        return self.splitter.split_text(text)


class MdSplitter(Splitter):
    """
    Class for splitting markdown documents by headers.
    
    Splits markdown documents preserving header hierarchy and structure.
    Useful for maintaining document organization in chunks.
    """
    
    def __init__(self, headers_to_split_on: List[str] = None):
        """
        Initializes markdown splitter with header split configuration.
        
        Sets up the splitter to recognize specific markdown header levels.
        """
        self.splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
        )

    def split(self, text: str) -> List[str]:
        """
        Splits markdown document by headers.
        
        Breaks down markdown preserving header hierarchy and metadata.
        Returns list of text chunks with header context.
        """
        doc_cunks: Document = self.splitter.split_text(text)
        return [ " > ".join(doc.metadata.values()) +' || '+ doc.page_content for doc in doc_cunks]
        



class DocumentAssembler:
    """
    Class for assembling text chunks into Document objects.
    
    Converts split text chunks into Document objects with preserved metadata
    and chunk tracking information for later retrieval and processing.
    """

    def assemble(
        self,
        chunks: List[str],
        doc: Document
    ) -> List[Document]:
        """
        Assembles chunks into Document objects with metadata.
        
        Converts text chunks into Document objects preserving original document
        metadata and adding chunk-specific tracking information including
        chunk ID, total chunks count, and document reference.
        """

        total_chunks = len(chunks)
        document_id = doc.id

        base_meta = {
            "source": doc.metadata.get("source"),
            "file_name": doc.metadata.get("file_name"),
            "file_type": doc.metadata.get("file_type"),
            
        }

        return [
            Document(
                id=f"{document_id}_{i}",
                page_content=chunk,
                metadata={
                    **base_meta,
                    "document_id": document_id,
                    "chunk_id": i,
                    "total_chunks": total_chunks
                }
            )
            for i, chunk in enumerate(chunks)
        ]   






    