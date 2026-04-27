"""
Indexflow module for managing the complete document ingestion pipeline.

Orchestrates the workflow of:
1. Discovering new files in the data directory
2. Loading documents from files
3. Splitting documents into chunks
4. Indexing chunks into Weaviate vector database
5. Tracking ingestion state for incremental processing
"""

import json
import os
import sys
import logging
from typing import List, Dict
from pathlib import Path
from langchain_core.documents import Document
from dataclasses import asdict
# Internal project modules
from src.core.loader import FileDiscovery, IngestionStateStore, Loader
from src.core.chunker import Splitter, TxtSplitter, MdSplitter, DocumentAssembler
from src.core.indexer import WeaviateIndexer, EmbeddingModel
from src.core.core import WeaviateManager
from src.core.config import AppConfig


logger =logging.getLogger("indexflow")
def run_indexer(BASE_DIR: Path, conf:AppConfig ):
   
    path_data = BASE_DIR / Path(*conf.paths.path_data)
    path_ingestion_file = BASE_DIR / Path(*conf.paths.path_ingestion_file)

    logger.debug(f"Paths resolved | data={path_data}, ingestion={path_ingestion_file}")
    # ============================================================================
    #  MODUL LOADER   
    # ============================================================================

    file_discovery = FileDiscovery(path_data, path_ingestion_file )
    loader = Loader()
    saver_Ingestion_files = IngestionStateStore(path_ingestion_file)
    logger.debug("FileDiscovery, Loader, IngestionStateStore initialized")
    # ============================================================================
    # TEXT SPLITTING STRATEGIES
    # ============================================================================

    # Load splitter configurations from config file
    params_txt_splitter = asdict(conf.txt_splitter)
    params_md_splitter = asdict(conf.md_splitter)   

    # Initialize splitters for different file types
    txt_splitter = TxtSplitter(**params_txt_splitter)
    md_splitter = MdSplitter(**params_md_splitter)
    doc_assembler =  DocumentAssembler()

    # Map file extensions to appropriate splitter strategies
    strategy = {
        '.txt': txt_splitter,
        '.md': md_splitter,         
    }
    logger.debug("Text splitting block completed")
    # ============================================================================
    # WEAVIATE VECTOR DATABASE CONFIGURATION
    # ============================================================================

    # Initialize Weaviate connection with environment variables or defaults
    weaviate_url = os.environ.get("WEAVIATE_URL", "localhost")
    weaviate_api_key = os.environ.get("WEAVIATE_API_KEY", None)
    client = WeaviateManager(weaviate_url, weaviate_api_key)

    logger.info(f"WeaviateManager initialized | url={weaviate_url}")
    # ============================================================================
    # EMBEDDING MODEL CONFIGURATION
    # ============================================================================

    # Set cache directory for embedding model (from env or default)
    cache_dir_model = os.environ.get("PATH_CACHE_DIR", BASE_DIR / ".cache")
    cache_dir_model.mkdir(parents=True, exist_ok=True)
    

    # Get model name from configuration
    if not (model_name := asdict(conf.model).get("model_name")):
        logger.error("model_name is missing in configuration")
        raise ValueError("model_name is not set in configuration!")
        # TODO: Add logging here
    logger.info(f"Embedding model configured | model_name={model_name}")
    # ============================================================================
    # VECTOR INDEX CONFIGURATION
    # ============================================================================

    # Extract collection name from configuration (must start with uppercase)
    index_name = asdict(conf.vector_db).get('index_name')
    if not index_name:
        logger.error("vector_db.index_name is missing in config")
        raise ValueError("Config error: 'vector_db.index_name' is missing in config.json")
    # Weaviate requires collection names to start with uppercase letter
    index_name = index_name.capitalize()
    logger.info(f"Index name resolved | index_name={index_name}")


    # Initialize embedding model for text encoding
    model = EmbeddingModel(model_name,cache_dir_model)
    logger.info(f"Embedding model initialized | model_name={model_name}")

    # Initialize indexer with Weaviate client and embedding model
    indexer = WeaviateIndexer(client, model)
    logger.info(f"WeaviateIndexer initialized | index_name={index_name}")

    # ============================================================================
    # PIPELINE STATE VARIABLES
    # ============================================================================

    # Store documents loaded from files
    list_documents = []

    # Track successfully processed files
    success_files = list(saver_Ingestion_files.load())
    logger.info(f"Ingestion state loaded | files={len(success_files)}")
    
    # Store document chunks ready for indexing
    list_doc_chunks = []

    def load_files(new_files: List[str], loader: Loader):
        """
        Loads files from disk and converts them to Document objects.
        
        Processes each file path and creates Document objects using the loader.
        Populates list_documents with successfully loaded documents.
        Skips documents that fail to load (e.g., unsupported file types).
        """
        for i in new_files:
            doc = loader.load(i)
            if doc:
                list_documents.append(doc)
            


    def chunk_documents(list_documents: List[Document], strategy: Dict[str, Splitter], doc_assembler: DocumentAssembler):
        """
        Splits documents into chunks and assembles them into structured Document objects.
        
        For each document, selects appropriate splitter based on file type,
        splits content into chunks, and reassembles them as Document objects.
        Populates list_doc_chunks with chunked documents and tracks successfully
        processed file sources in success_files.
        """
        if not list_documents:
            return 
        for doc in list_documents:
            # Extract file type from document metadata
            meta_dict = doc.metadata
            file_type = meta_dict.get("file_type")
            
            # Select appropriate splitter for file type
            splitter = strategy.get(file_type)
            if splitter:
                # Split document content into chunks
                list_chunks = splitter.split(doc.page_content)
                
                # Assemble chunks into Document objects with metadata
                doc_chunk = doc_assembler.assemble(list_chunks, doc)
                list_doc_chunks.extend(doc_chunk)
                
                # Track successfully processed file
                success_files.append(meta_dict['source'])



    def indexer_load_chunks(indexer: WeaviateIndexer, index_name: str):
        """
        Uploads document chunks into a Weaviate collection.
        
        Verifies connection to Weaviate server, creates collection if needed,
        and uploads chunked documents. Returns the number of chunks successfully
        added to the index. Raises ConnectionError if connection cannot be established.
        """
        # Check and restore connection if needed
        if not indexer.client.check_connection():
            indexer.client.reconnect()
        if not indexer.client.check_connection():
            raise ConnectionError("WeaviateIndexer not connected. Check client or server.")
        
        # Create collection if it doesn't exist
        if index_name not in indexer.list_collections():
            indexer.create_collection(index_name)

        # Upload chunks to collection and return count of added documents
        if index_name in indexer.list_collections() and len(list_doc_chunks) > 0 :
            len_before = indexer.len_collection(index_name)
            indexer.add_documents(index_name, list_doc_chunks) 
            len_after = indexer.len_collection(index_name)  

            return (len_after - len_before)
        else:
            pass
        
    # ============================================================================
    # MAIN INDEXING PIPELINE
    # ============================================================================

    # Step 1: Discover new files that haven't been processed yet
    # Variable type: Set[str] - file paths not yet processed
    new_files = file_discovery.get_new_files()
    logger.info(f"Step 1 completed | new_files={len(new_files)}")

    # Step 2: Load the discovered files into Document objects
    # Variable type: List[Document] - loaded documents (list_documents)
    load_files(new_files, loader)
    logger.info(f"Step 2 completed | loaded_documents={len(list_documents)}")

    # Step 3: Split documents into chunks and assemble them for indexing
    # Variable type: List[Document] - document chunks with metadata (list_doc_chunks)
    chunk_documents(list_documents, strategy, doc_assembler) 
    logger.info(f"Step 3 completed | chunks={len(list_doc_chunks)}")

    # Step 4: Upload chunked documents to the Weaviate index
    # Variable type: int - count of successfully added chunks (len_load_chunks)
    len_load_chunks = indexer_load_chunks(indexer, index_name)  

    
    success_rate = len_load_chunks / len(list_doc_chunks) if list_doc_chunks else None
    if success_rate is None:
        logger.info("Step 4: No document chunks to load, skipping success rate check")
    else:
        collection_size = indexer.len_collection(index_name)
        
        logger.info(
            f"Step 4 completed | "
            f"index_name={index_name} | "
            f"uploaded_chunks={len_load_chunks} | "
            f"total_chunks={len(list_doc_chunks)} | "
            f"success_rate={success_rate:.4f}|"
            f"collection_size={collection_size} | "
        )
    # Step 5: Save the updated ingestion state to skip processed files next time
    # Variable type: Set[str] - successfully processed file paths (success_files)


    saver_Ingestion_files.save(set(success_files))
    logger.info(f"Step 5 completed | saved_files={len(success_files)}")

    # Step 6:  Close client
    client.close()
    logger.info("Step 6 completed | Weaviate client closed")



    