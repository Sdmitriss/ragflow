"""
Loader module for document loading and ingestion state management.

Module contains:
- FileDiscovery: class for discovering new files in a directory
- IngestionStateStore: class for tracking ingested files
- Loader: class for loading documents from various file formats
"""

import hashlib
import uuid
from datetime import datetime
import json
from typing import Set,Dict, Any
from pathlib import Path

from langchain_core.documents import Document

class FileDiscovery:
    """
    Class for discovering new files in a directory.
    
    Compares current files against previously ingested files to identify
    which files are new and haven't been processed yet.
    """
    
    def __init__(self, directory: Path, ingestion_file: Path):
        """
        Initializes FileDiscovery with directory path and ingestion file location.
        
        Sets up the discovery mechanism for tracking file changes.
        """
        self.directory = directory
        self.ingestion_file = ingestion_file
        

    def get_new_files(self) -> Set[str]:
        """
        Returns set of new files not previously ingested.
        
        Compares files in directory against stored ingestion history.
        Identifies files that are new since last ingestion.
        """
        if self.ingestion_file.exists():
            old_files = set(json.loads(self.ingestion_file.read_text()))
        else:
             old_files = set()
        new_files = {str(f.resolve()) for f in Path(self.directory).glob("*.*") if f.is_file() and str(f.resolve()) not in old_files}
        return new_files

class IngestionStateStore:
    """
    Class for managing ingestion state persistence.
    
    Tracks which files have been ingested and provides methods to
    load and save the ingestion history to persistent storage.
    """
    
    def __init__(self, ingestion_file: Path):
        """
        Initializes state store with path to ingestion history file.
        
        Prepares the state management system for tracking processed files.
        """
        self.ingestion_file = ingestion_file
        self.ingestion_file.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> Set[str]:
        """
        Loads previously ingested files from storage.
        
        Retrieves the set of already processed files. Returns empty set
        if ingestion file doesn't exist.
        """
        if not self.ingestion_file.exists():
            return set()
        return set(json.loads(self.ingestion_file.read_text()))

    def save(self, files: Set[str]) -> None:
        """
        Saves ingestion state to persistent storage.
        
        Stores the set of ingested files for future reference and comparison.
        """
        self.ingestion_file.write_text(
            json.dumps(list(files), indent=2)
        )


class Loader:
    """
    Class for loading documents from files in various formats.
    
    Supports loading from text and markdown files, generates document IDs
    and content hashes, and builds rich metadata for each loaded document.
    """
    
    def load(self, file_path: str) -> Document:
        """
        Loads a document from file and returns it as a Document object.
        
        Reads file content based on extension type, generates unique ID and
        content hash, and constructs metadata including source information,
        file type, and ingestion timestamp.
        """
        path = Path(file_path)

        if not path.is_file():
            raise ValueError(f"Not a file: {file_path}")

        suffix = path.suffix.lower()

        # выбор стратегии загрузки ----------------------------------
        if suffix == ".txt":
            content = self._load_txt(path)
        elif suffix == ".md":
            content = self._load_md(path)
        else:
            return None
        #------------------------------------------------------------

        doc_id = str(uuid.uuid4())
        content_hash = self._hash(content)

        metadata = self._build_metadata(path, content, content_hash)

        return Document(
            id=doc_id,
            page_content=content,
            metadata=metadata
        )

    

    def _load_txt(self, path: Path) -> str:
        """
        Loads content from a text file.
        
        Reads UTF-8 encoded text with error handling for encoding issues.
        """
        return path.read_text(encoding="utf-8", errors="ignore")

    def _load_md(self, path: Path) -> str:
        """
        Loads content from a markdown file.
        
        Reads UTF-8 encoded markdown with error handling for encoding issues.
        """
        return path.read_text(encoding="utf-8", errors="ignore")

    

    def _hash(self, content: str) -> str:
        """
        Generates SHA256 hash of content.
        
        Creates a unique fingerprint of file content for duplicate detection
        and change tracking.
        """
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _build_metadata(
        self,
        path: Path,
        content: str,
        content_hash: str
    ) -> Dict[str, Any]:
        """
        Builds metadata dictionary for a document.
        
        Constructs metadata including file source path, name, type, content hash,
        and ingestion timestamp for document tracking and debugging.
        """
        return {
            "source": str(path.resolve()),
            "file_name": path.name,
            "file_type": path.suffix.lower(),
            "content_hash": content_hash,
            "ingested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           }

   
        