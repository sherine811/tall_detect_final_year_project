"""
TALL-Detect Normalization Module
Generate semantic embeddings using sentence transformers
"""

import numpy as np
from typing import List, Dict, Tuple, Union
from dataclasses import dataclass
import warnings

import os
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    warnings.warn("sentence-transformers not installed. Using fallback embeddings.")


@dataclass
class EmbeddingResult:
    """Result of embedding operation"""
    embeddings: np.ndarray  # (n_logs, embedding_dim)
    normalized: np.ndarray  # L2 normalized embeddings
    dimension: int
    model_name: str = None
    temporal_embeddings: np.ndarray = None
    cross_system_embeddings: np.ndarray = None


class SemanticEmbedder:
    """Generate semantic embeddings for logs using sentence transformers"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
                 cache_dir: str = None):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        
        if HAS_TRANSFORMERS:
            # Optimize: load model ONLY on demand to save memory if cache hits
            self.model = None
            self.dimension = 384 # Default for this model
        else:
            self.model = None
            self.dimension = 384
            
    def _get_model(self):
        if self.model is None and HAS_TRANSFORMERS:
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
        return self.model

    def embed(self, logs: List[str], batch_size: int = 128) -> np.ndarray:
        """Generate embeddings with local caching"""
        if not logs:
            return np.array([])
            
        # Clean logs
        logs = [str(log).strip() for log in logs]
        
        # Check cache
        cache_file = None
        if self.cache_dir:
            import hashlib
            os.makedirs(self.cache_dir, exist_ok=True)
            # Create a hash of the first and last logs + total count + model name
            # This is a fast but somewhat fragile cache key
            content_key = f"{self.model_name}_{len(logs)}_{logs[0]}_{logs[-1]}"
            cache_hash = hashlib.md5(content_key.encode()).hexdigest()
            cache_file = self.cache_dir / f"emb_{cache_hash}.npy"
            
            if cache_file.exists():
                try:
                    return np.load(cache_file)
                except:
                    pass
        
        if not HAS_TRANSFORMERS:
            return self._fallback_embed(logs)
        
        # Load model and encode
        model = self._get_model()
        embeddings = model.encode(logs, batch_size=batch_size, show_progress_bar=True)
        
        # Save cache
        if cache_file:
            np.save(cache_file, embeddings)
            
        return embeddings
    
    def _fallback_embed(self, logs: List[str]) -> np.ndarray:
        """Fallback embedding using TF-IDF-like approach"""
        # Build vocabulary
        vocab = {}
        for log in logs:
            for token in log.split():
                if token not in vocab:
                    vocab[token] = len(vocab)
        
        # Create embeddings (sparse-like dense)
        embeddings = []
        for log in logs:
            vec = np.zeros(len(vocab))
            for token in log.split():
                vec[vocab[token]] += 1
            # Normalize
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            embeddings.append(vec)
        
        embeddings = np.array(embeddings)
        # Resize to standard dimension
        if embeddings.shape[1] < self.dimension:
            pad = np.zeros((embeddings.shape[0], self.dimension - embeddings.shape[1]))
            embeddings = np.hstack([embeddings, pad])
        else:
            embeddings = embeddings[:, :self.dimension]
        
        return embeddings


class TemporalEmbedder:
    """Generate temporal embeddings for log sequences"""
    
    def __init__(self, embedding_dim: int = 32):
        self.embedding_dim = embedding_dim
    
    def embed(self, logs: List) -> np.ndarray:
        """Generate temporal position embeddings"""
        n = len(logs)
        
        # Positional encoding (sine/cosine)
        position = np.arange(n).reshape(-1, 1)
        dims = np.arange(0, self.embedding_dim, 2)
        
        embeddings = np.zeros((n, self.embedding_dim))
        embeddings[:, 0::2] = np.sin(position / (10000 ** (dims / self.embedding_dim)))
        embeddings[:, 1::2] = np.cos(position / (10000 ** (dims / self.embedding_dim)))
        
        return embeddings


class CrossSystemEmbedder:
    """Generate cross-system context embeddings"""
    
    def __init__(self, embedding_dim: int = 16):
        self.embedding_dim = embedding_dim
        self.source_to_id = {}
        self.source_embeddings = {}
    
    def embed(self, logs: List) -> np.ndarray:
        """Generate cross-system embeddings based on log source"""
        # Map sources to IDs
        sources = []
        for log in logs:
            source = getattr(log, 'source', 'unknown')
            if source not in self.source_to_id:
                self.source_to_id[source] = len(self.source_to_id)
            sources.append(self.source_to_id[source])
        
        # Create one-hot encoded embeddings
        n_sources = len(self.source_to_id)
        embeddings = np.zeros((len(logs), self.embedding_dim))
        
        for i, source_id in enumerate(sources):
            # Fill with normalized source indicator
            embeddings[i, min(source_id, self.embedding_dim - 1)] = 1.0
        
        return embeddings


class NormalizationEngine:
    """Complete normalization pipeline"""
    
    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        
        # Initialize embedders
        self.semantic_embedder = SemanticEmbedder(
            model_name=self.config.get("embedding", {}).get("model_name", 
                                                               "sentence-transformers/all-MiniLM-L6-v2"),
            cache_dir=self.config.get("embedding", {}).get("cache_dir", "models/embeddings_cache")
        )
        
        if self.config.get("embedding", {}).get("include_temporal", True):
            self.temporal_embedder = TemporalEmbedder(
                embedding_dim=self.config.get("embedding", {}).get("temporal_embedding_dim", 32)
            )
        else:
            self.temporal_embedder = None
        
        if self.config.get("embedding", {}).get("include_cross_system", True):
            self.cross_system_embedder = CrossSystemEmbedder(
                embedding_dim=self.config.get("embedding", {}).get("cross_system_embedding_dim", 16)
            )
        else:
            self.cross_system_embedder = None
    
    def _default_config(self) -> Dict:
        return {
            "embedding": {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                "model_dimension": 384,
                "include_temporal": True,
                "temporal_embedding_dim": 32,
                "include_cross_system": True,
                "cross_system_embedding_dim": 16,
            }
        }
    
    def normalize(self, logs: List, parsed_logs: List = None) -> EmbeddingResult:
        """Generate complete embeddings (semantic + temporal + cross-system)"""
        # Extract text from logs (Prioritize LLM-SRC canonical JSON representation)
        texts = []
        for log in parsed_logs if parsed_logs else logs:
            # Paper: LLM-SRC transforms logs to canonical JSON
            if hasattr(log, 'structured') and log.structured:
                import json
                # Create a canonical string from JSON fields
                try:
                    # Sort keys for deterministic representation
                    s = json.dumps(log.structured, sort_keys=True)
                    texts.append(s)
                except:
                    texts.append(str(log.structured))
            elif hasattr(log, 'masked'):
                texts.append(log.masked)
            elif hasattr(log, 'normalized'):
                texts.append(log.normalized)
            elif isinstance(log, dict):
                texts.append(str(log.get('message', log.get('content', ''))))
            else:
                texts.append(str(log))
        
        # Semantic embeddings
        semantic_emb = self.semantic_embedder.embed(texts)
        
        # Normalize
        semantic_norm = semantic_emb / (np.linalg.norm(semantic_emb, axis=1, keepdims=True) + 1e-8)
        
        result = EmbeddingResult(
            embeddings=semantic_emb,
            normalized=semantic_norm,
            dimension=semantic_emb.shape[1],
            model_name=self.semantic_embedder.model_name,
        )
        
        # Temporal embeddings
        if self.temporal_embedder:
            result.temporal_embeddings = self.temporal_embedder.embed(logs)
        
        # Cross-system embeddings
        if self.cross_system_embedder:
            result.cross_system_embeddings = self.cross_system_embedder.embed(logs)
        
        return result


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> Union[float, np.ndarray]:
    """Compute cosine similarity between vectors or matrices"""
    a_norm = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    
    return np.dot(a_norm, b_norm.T)


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> Union[float, np.ndarray]:
    """Compute Euclidean distance"""
    return np.linalg.norm(a - b, axis=-1)


if __name__ == "__main__":
    # Demo: generate embeddings
    sample_logs = [
        "INFO nova.compute SPAWN instance-12345",
        "ERROR hdfs.DataNode Failed read block",
        "INFO nova.compute SPAWN instance-12346",
    ]
    
    embedder = SemanticEmbedder()
    emb = embedder.embed(sample_logs)
    print(f"✓ Generated {emb.shape[0]} embeddings of dimension {emb.shape[1]}")
    
    # Compute similarity
    sim = cosine_similarity(emb[0:1], emb[1:2])
    print(f"Similarity between log 0 and 1: {sim[0, 0]:.4f}")
