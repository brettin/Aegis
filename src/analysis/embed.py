"""
Hypothesis embedding using sentence transformers.

Embeds hypothesis text into dense vectors for clustering and similarity analysis.
"""

import numpy as np
from typing import List, Optional, Dict, Any
from sentence_transformers import SentenceTransformer

from ..config import get_config, AegisConfig


class HypothesisEmbedder:
    """
    Embeds hypothesis text using sentence transformers.
    """
    
    def __init__(self, config: Optional[AegisConfig] = None, model_name: Optional[str] = None):
        """
        Initialize embedder.
        
        Args:
            config: Optional config. If None, uses global config.
            model_name: Optional model name override.
        """
        self.config = config or get_config()
        
        if model_name is None:
            model_name = self.config.analysis.embedding_model
        
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def embed(self, text: str) -> np.ndarray:
        """
        Embed a single text.
        
        Args:
            text: Text to embed
        
        Returns:
            Embedding vector as numpy array
        """
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed multiple texts.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for encoding
        
        Returns:
            Array of shape (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        return self.model.encode(
            texts, 
            batch_size=batch_size, 
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100
        )
    
    def embed_responses(self, responses: List[Any]) -> np.ndarray:
        """
        Embed Response objects from the database.
        
        Args:
            responses: List of Response objects (must have .hypothesis attribute)
        
        Returns:
            Array of embeddings
        """
        texts = [r.hypothesis or "" for r in responses]
        return self.embed_batch(texts)
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
        
        Returns:
            Cosine similarity (0 to 1)
        """
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))
    
    def find_most_similar(
        self,
        query_embedding: np.ndarray,
        embeddings: np.ndarray,
        top_k: int = 5
    ) -> List[int]:
        """
        Find indices of most similar embeddings to a query.
        
        Args:
            query_embedding: Query embedding
            embeddings: Array of embeddings to search
            top_k: Number of results to return
        
        Returns:
            List of indices sorted by similarity (most similar first)
        """
        if len(embeddings) == 0:
            return []
        
        # Compute cosine similarities
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        embed_norms = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        similarities = np.dot(embed_norms, query_norm)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return top_indices.tolist()
    
    def embedding_dim(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()
