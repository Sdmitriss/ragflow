# RAG for DTicket

A RAG (Retrieval-Augmented Generation) system for document processing, vector index creation, and knowledge base search using LangChain, Mistral AI, and Weaviate.

## 📦 Project Structure

### `src/core/` — Core System Modules

| Module | Description |
|--------|-------------|
| **loader.py** | Document loading and ingestion state management. Classes: `FileDiscovery`, `IngestionStateStore`, `Loader` |
| **chunker.py** | Document splitting into chunks for processing. Classes: `Splitter`, `TxtSplitter`, `MdSplitter`, `DocumentAssembler` |
| **indexer.py** | Document indexing management in Weaviate. Class: `WeaviateIndexer` |
| **core.py** | Embeddings and database connection handling. Classes: `EmbeddingModel`, `WeaviateManager` |
| **logging.py** | System operation logging |

### Project Folders

| Folder | Purpose |
|--------|---------|
| **data/** | Source documents for indexing (text files, markdown) |
| **config/** | Project configuration files (config.json with chunker parameters, paths, and settings) |
| **state/** | System state: ingestion_file.json tracks which documents have been processed |

## 🔄 Architecture

```
Source Documents (data/)
         ↓
    Loader (file loading)
         ↓
   FileDiscovery (identify new files)
         ↓
    Chunker (split into chunks)
         ↓
   EmbeddingModel (create embeddings)
         ↓
   WeaviateIndexer (index in database)
         ↓
  Weaviate Vector DB (search and retrieval)
```

## 🚀 Dependencies

- **LangChain** — framework for working with LLMs
- **LangChain Mistral AI** — Mistral AI integration
- **Sentence Transformers** — embedding creation
- **Weaviate** — vector database
- **FastAPI & Uvicorn** — REST API

## 📝 Main Scripts

- **indexflow.py** — main script for running the document processing pipeline
- **script_proba.ipynb** — processing test scenarios
- **save_config.ipynb** — configuration saving utility
