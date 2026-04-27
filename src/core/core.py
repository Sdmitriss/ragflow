"""
Core module for working with embeddings and Weaviate vector database.

Module contains:
- device(): function to determine available computing device (GPU/CPU)
- EmbeddingModel: class for encoding text into embeddings using SentenceTransformer
- WeaviateManager: class for managing connections to Weaviate vector database
"""

import weaviate
import os
import torch
import numpy as np
from typing import List

from sentence_transformers import SentenceTransformer
from weaviate.classes.init import Auth




def device() -> str:
    """
    Determines and returns the available computing device.
    
    Checks for GPU availability and selects CUDA if available, otherwise uses CPU.
    """
    return  "cuda" if torch.cuda.is_available() else "cpu"

    
class EmbeddingModel:
    """
    Class for transforming texts into embeddings (vector representations).
    
    Uses a pre-trained SentenceTransformer model to encode texts into dense
    vector representations with normalization. Automatically selects GPU or CPU
    based on availability.
    """
    
    def __init__(self, model_name: str,
                  cache_folder: str):
        self.device = device()
        self.model = SentenceTransformer(model_name, device=self.device, cache_folder=cache_folder)
   
    def encode(self, texts: str | List[str]) -> np.ndarray :
        """
        Encodes text or list of texts into embeddings.
        
        Transforms input text(s) into normalized vector representations.
        Automatically converts single text to list for uniform processing.
        """
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode(texts,normalize_embeddings=True, convert_to_numpy=True)
    
#weaviate_url = os.environ.get("WEAVIATE_URL", "localhost")
#weaviate_api_key = os.environ.get("WEAVIATE_API_KEY", None)
 

class WeaviateManager:
    """
    Class for managing connections to Weaviate vector database.
    
    Provides connection creation, verification, and reconnection to Weaviate server.
    Supports authentication via API keys and works with a local Weaviate instance
    on port 8080.
    """
    
    def __init__(self, url: str , api_key: str | None = None):
        self.url = url          
        self.api_key = api_key
        self.client = None
        self._connect()           

    def _connect(self):
        """
        Creates and initializes connection to Weaviate server.
        
        Internal method called automatically during initialization and reconnection.
        Sets up authentication if an API key is provided.
        """
        auth_credentials = Auth.api_key(self.api_key) if self.api_key else None

        self.client = weaviate.connect_to_local(
            host=self.url,
            port=8080,
            grpc_port=50051,
            auth_credentials=auth_credentials,
            skip_init_checks=False
        )

    def close(self):
        """
        Closes active connection to Weaviate server.
        
        Properly terminates the connection and nullifies the client reference.
        Safe to call even if connection is already closed.
        """

        if self.client is not None:
            self.client.close()
            self.client = None   

    def reconnect(self):
        """
        Reconnects to Weaviate server.
        
        Closes current connection and creates a new one. Useful for recovering
        connection in case of disconnect or configuration updates.
        """
        self.close()
        self._connect()      
        return self.client 
            
    def check_connection(self) -> bool:
        """
        Checks the status of connection to Weaviate server.
        
        Returns the server readiness status. Helps ensure the connection is
        active before performing operations.
        """
        if self.client:
            return self.client.is_ready()
        else:
            return False