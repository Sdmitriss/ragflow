"""
Indexer module for managing document collections in Weaviate vector database.

Module contains:
- WeaviateIndexer: class for creating collections, indexing documents, and managing them in Weaviate
"""
import uuid
import hashlib
import numpy as np
from typing import List, Dict, Any
from src.core.core import EmbeddingModel, WeaviateManager
from langchain_core.documents import Document
from weaviate.classes.config import Configure, Property, DataType


config ={'name_embedding': 'all-MiniLM-L6-v2',
         'cache_folder': './cache'}


from typing import List, Dict, Any
import numpy as np


class WeaviateIndexer:
    """
    Class for managing document indexing in Weaviate vector database.
    
    Provides functionality to create collections, add documents with embeddings,
    retrieve collection information, and manage document storage in Weaviate.
    """
    
    def __init__(
        self,
        client: WeaviateManager,
        embedding_model: EmbeddingModel
    ) -> None:
        """
        Initializes the WeaviateIndexer with Weaviate client and embedding model.
        
        Sets up necessary components for document indexing and storage.
        """
        self.client = client
        self.embedding = embedding_model

    def create_collection(self, collection_name: str) -> Any:
        """
        Creates a new collection in Weaviate if it does not exist.
        
        Initializes a collection with self-provided vector configuration for storing
        document embeddings. Returns existing collection if already present.
        """
        if collection_name not in self.client.client.collections.list_all().keys():
            return self.client.client.collections.create(
                name=collection_name,
                vector_config=Configure.Vectors.self_provided()
            )    
        else:
            pass        
       

    

    def add_documents(
        self,
        collection_name: str,
        documents: List[Document],
        size: int = 100
    ) -> None:
        """
        Adds documents with their embeddings to a Weaviate collection.
        
        Encodes document texts into embeddings and stores them batch-wise.
        Includes document content and metadata for each indexed document.
        Uses batch processing for efficient storage.
        """
        
        if not documents:
            return
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding.encode(texts)

        collection = self.client.client.collections.get(collection_name)
        with collection.batch.fixed_size(batch_size=size) as batch:
            for doc, vector in zip(documents, embeddings):
                batch.add_object(
                    properties={
                    "document": doc.page_content,       
                    **doc.metadata,
                    "doc_id": doc.id              
                },
                    vector=vector,
                    uuid = uuid.uuid5(uuid.NAMESPACE_URL, doc.page_content)
                )


    def list_collections(self) -> List[str]:
        """
        Returns list of all available collections in Weaviate.
        
        Retrieves names of all indexed collections for overview and verification.
        """
        
        return list(self.client.client.collections.list_all(simple=True).keys())

    def len_collection(self, collection_name: str) -> int:
        """
        Returns the number of documents in a collection.
        
        Gets the total count of indexed documents for a specific collection.
        """
        collection = self.client.client.collections.get(collection_name)
        
        # collection.aggregate.over_all(total_count=True).total_count
        if collection.exists():
            return len(collection)      
        else:  
            return None 

    def delete_collection(self, collection_name: str) -> None:
        """
        Deletes a collection from Weaviate.
        
        Removes the collection and all its indexed documents if it exists.
        Safe to call for non-existent collections.
        """
        
        if collection_name in self.list_collections():
            self.client.client.collections.delete(collection_name)
            





