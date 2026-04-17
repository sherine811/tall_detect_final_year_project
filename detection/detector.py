"""
TALL-Detect Detection Module
Detect deletion, reordering, injection, and semantic tampering
"""

import numpy as np
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
import re
from datetime import datetime


@dataclass
class TamperingFlag:
    """Represents a detected tampering instance"""
    log_index: int
    tampering_type: str  # "deletion", "reordering", "injection", "semantic"
    confidence: float  # 0.0 to 1.0
    reason: str = ""
    affected_indices: List[int] = field(default_factory=list)


class DeletionDetector:
    """Detect deleted logs via temporal gaps (Eq 3)"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        # threshold in seconds
        self.gap_threshold = self.config.get("deletion", {}).get("timestamp_gap_threshold", 60)
    
    def detect(self, logs: List, max_timestamp: float = None) -> List[TamperingFlag]:
        """Detect deletion tampering (Eq 3: |t_i - t_hat_i| / max(t))"""
        flags = []
        timestamps = [self._extract_timestamp(log) for log in logs]
        # Filter out None timestamps
        valid_ts = [t for t in timestamps if t is not None]
        if not valid_ts: return flags
        
        if max_timestamp is None:
            max_ts = max(valid_ts)
        else:
            max_ts = max_timestamp

        for i in range(1, len(timestamps)):
            if timestamps[i] and timestamps[i-1]:
                gap = timestamps[i] - timestamps[i-1]
                # Normalized gap as per Eq 3 (simplified: t_hat_i is expected gap)
                # If gap is significantly larger than threshold, it's a disruption
                if gap > self.gap_threshold:
                    s_temp = min(gap / max_ts, 1.0)
                    flags.append(TamperingFlag(
                        log_index=i,
                        tampering_type="deletion",
                        confidence=s_temp,
                        reason=f"Temporal gap: {gap}s (normalized: {s_temp:.4f})"
                    ))
        
        return flags
    
    def _extract_timestamp(self, log) -> float:
        if hasattr(log, 'timestamp'):
            ts = log.timestamp
            if isinstance(ts, datetime): return ts.timestamp()
            if isinstance(ts, (int, float)): return float(ts)
        return None


class ReorderingDetector:
    """Detect reordered logs (Eq 3)"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
    
    def detect(self, logs: List, max_timestamp: float = None) -> List[TamperingFlag]:
        """Detect reordering (Eq 3)"""
        flags = []
        timestamps = [self._extract_timestamp(log) for log in logs]
        valid_ts = [t for t in timestamps if t is not None]
        if not valid_ts: return flags
        
        max_ts = max_timestamp or max(valid_ts)
        
        for i in range(1, len(timestamps)):
            if timestamps[i] and timestamps[i-1]:
                if timestamps[i] < timestamps[i-1]:
                    # Reordering detected
                    gap = timestamps[i-1] - timestamps[i]
                    s_temp = min(gap / max_ts, 1.0)
                    flags.append(TamperingFlag(
                        log_index=i,
                        tampering_type="reordering",
                        confidence=max(0.5, s_temp), # Min 50% confidence stage
                        reason=f"Temporal reordering: {timestamps[i-1]} followed by {timestamps[i]}"
                    ))
        
        return flags
    
    def _extract_timestamp(self, log) -> float:
        if hasattr(log, 'timestamp'):
            ts = log.timestamp
            if isinstance(ts, datetime): return ts.timestamp()
            if isinstance(ts, (int, float)): return float(ts)
        return None


class InjectionDetector:
    """Detect injected logs via structural deviation (Eq 2)"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.anomaly_threshold = self.config.get("injection", {}).get("anomaly_threshold", 0.6)
        self.similarity_window = self.config.get("injection", {}).get("similarity_window", 10)
    
    def detect(self, logs: List, embeddings: np.ndarray) -> List[TamperingFlag]:
        """Detect injection tampering using anomaly scores (S_struct Eq 2 proxy)"""
        flags = []
        
        if embeddings is None or embeddings.shape[0] == 0:
            return flags
        
        # Compute anomaly scores
        anomaly_scores = self._compute_anomaly_scores(embeddings)
        
        for i, score in enumerate(anomaly_scores):
            # Eq 2 says structural deviation is binary. Here we use threshold.
            if score > self.anomaly_threshold:
                flags.append(TamperingFlag(
                    log_index=i,
                    tampering_type="injection",
                    confidence=1.0, # Binary 1.0 if over threshold as per Eq 2
                    reason=f"Structural mismatch: Anomaly score {score:.3f} > {self.anomaly_threshold}"
                ))
        
        return flags
    
    def _compute_anomaly_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute anomaly scores using vectorized local density"""
        n = embeddings.shape[0]
        if n == 0:
            return np.array([])
            
        scores = np.zeros(n)
        
        # L2 Normalize for cosine similarity via dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        emb_norm = embeddings / norms
        
        # Use a sliding window view for efficiency if possible, 
        # or just a vectorized loop over small blocks
        half_win = self.similarity_window // 2
        
        for i in range(n):
            window_start = max(0, i - half_win)
            window_end = min(n, i + half_win + 1)
            
            # Current embedding normalized
            curr = emb_norm[i]
            # Window embeddings normalized
            window = emb_norm[window_start:window_end]
            
            # Vectorized dot product (cosine similarity since already normalized)
            similarities = np.dot(window, curr)
            mean_sim = np.mean(similarities)
            
            scores[i] = 1.0 - mean_sim
            
        return scores
    
    def _batch_cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Batch cosine similarity"""
        a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return np.dot(a_norm, b_norm.T).flatten()


class SemanticTamperingDetector:
    """Detect semantic tampering via centroid deviation (Eq 1)"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.semantic_threshold = self.config.get("semantic", {}).get("embedding_distance_threshold", 0.5)
    
    def detect(self, logs: List, embeddings: np.ndarray = None, centroid: np.ndarray = None) -> List[TamperingFlag]:
        """Detect semantic tampering (Eq 1: S_sem = 1 - cos(e_i, mu))"""
        flags = []
        if embeddings is None or embeddings.shape[0] == 0:
            return flags
            
        # Use provided centroid or compute batch centroid as proxy for mu
        if centroid is None:
            mu = np.mean(embeddings, axis=0)
        else:
            mu = centroid
            
        # Normalize centroid
        mu_norm = mu / (np.linalg.norm(mu) + 1e-8)
        
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        emb_norm = embeddings / norms
        
        # Cosine similarity between each embedding and centroid
        cos_sim = np.dot(emb_norm, mu_norm)
        
        # Eq 1: S_sem = 1 - cos_sim
        s_sem = 1.0 - cos_sim
        
        for i, score in enumerate(s_sem):
            if score > self.semantic_threshold:
                flags.append(TamperingFlag(
                    log_index=i,
                    tampering_type="semantic",
                    confidence=float(score),
                    reason=f"Semantic inconsistency (Eq 1): S_sem={score:.3f}"
                ))
        
        return flags


class CrossSystemDetector:
    """Detect cross-system behavioral anomalies using co-occurrence set logic (Eq 4)"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.tau = self.config.get("cross_system", {}).get("tau", 60)  # Time window τ
        self.alpha = self.config.get("cross_system", {}).get("alpha", 0.3)  # Co-occurrence threshold
        
        # M[a][b] = likelihood event b occurs within tau of event a
        self.co_occurrence_matrix = defaultdict(lambda: defaultdict(float))
        self.is_trained = False
    
    def train(self, logs: List):
        """Train the co-occurrence model from normal logs (Section 4.7.3)"""
        n = len(logs)
        if n < 2:
            return
            
        counts = defaultdict(int)
        pairing_counts = defaultdict(lambda: defaultdict(int))
        
        for i in range(n):
            curr_log = logs[i]
            curr_type = self._get_event_type(curr_log)
            curr_ts = self._extract_timestamp(curr_log)
            
            if curr_ts is None: continue
            counts[curr_type] += 1
            
            # Look ahead for correlated events within tau
            for j in range(i + 1, n):
                next_log = logs[j]
                # Only correlate DIFFERENT systems
                if getattr(next_log, 'source', '') == getattr(curr_log, 'source', ''):
                    continue
                    
                next_ts = self._extract_timestamp(next_log)
                if next_ts is None: continue
                
                if next_ts - curr_ts > self.tau:
                    break
                    
                next_type = self._get_event_type(next_log)
                pairing_counts[curr_type][next_type] += 1
        
        # Normalize to get probabilities M[a][b]
        for a, b_set in pairing_counts.items():
            for b, count in b_set.items():
                self.co_occurrence_matrix[a][b] = count / counts[a]
        
        self.is_trained = True

    def detect(self, logs: List) -> List[TamperingFlag]:
        """Detect invalid cross-system transitions (Eq 4)"""
        if not self.is_trained:
            # Self-train if not trained
            self.train(logs)
            
        flags = []
        n = len(logs)
        
        for i in range(n):
            curr_log = logs[i]
            curr_type = self._get_event_type(curr_log)
            curr_source = getattr(curr_log, 'source', 'unknown')
            curr_ts = self._extract_timestamp(curr_log)
            
            if curr_ts is None: continue
            
            # c_ref = {b : M[e_i][b] > alpha}
            c_ref = {b for b, prob in self.co_occurrence_matrix[curr_type].items() if prob > self.alpha}
            
            if not c_ref:
                continue
                
            # c_i = observed correlated events within tau
            c_i = set()
            # Look in a window around the current log
            window_start = max(0, i - 20)
            window_end = min(n, i + 21)
            
            for j in range(window_start, window_end):
                if i == j: continue
                other_log = logs[j]
                if getattr(other_log, 'source', '') == curr_source:
                    continue
                    
                other_ts = self._extract_timestamp(other_log)
                if other_ts and abs(other_ts - curr_ts) <= self.tau:
                    c_i.add(self._get_event_type(other_log))
            
            # Eq 4: S_csb = 1 - (|c_i ∩ c_ref| / |c_ref|)
            intersection = len(c_i & c_ref)
            s_csb = 1.0 - (intersection / len(c_ref))
            
            if s_csb > 0.5: # Anomaly threshold
                flags.append(TamperingFlag(
                    log_index=i,
                    tampering_type="cross_system",
                    confidence=s_csb,
                    reason=f"Cross-system inconsistency: observed {intersection}/{len(c_ref)} expected correlations"
                ))
                
        return flags

    def _get_event_type(self, log) -> str:
        """Extract event type (template ID or masked content hash)"""
        if hasattr(log, 'template') and log.template:
            return log.template
        content = getattr(log, 'content', str(log))
        # Use first 20 chars of masked content as a proxy for event type
        return content[:20]

    def _extract_timestamp(self, log) -> float:
        if hasattr(log, 'timestamp'):
            ts = log.timestamp
            if isinstance(ts, datetime): return ts.timestamp()
            if isinstance(ts, (int, float)): return float(ts)
        return None


class TamperingDetector:
    """Unified tampering detector combining all detection methods"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        
        self.deletion_detector = DeletionDetector(config)
        self.reordering_detector = ReorderingDetector(config)
        self.injection_detector = InjectionDetector(config)
        self.semantic_detector = SemanticTamperingDetector(config)
        self.cross_system_detector = CrossSystemDetector(config)
    def detect_all(self, logs: List, parsed_logs: List = None, 
                   embeddings: np.ndarray = None, centroid: np.ndarray = None) -> List[TamperingFlag]:
        """Detect all types of tampering using Paper Eq 1-4"""
        all_flags = []
        
        # Calculate max_timestamp for normalization in Eq 3
        timestamps = [self._extract_timestamp(log) for log in logs]
        valid_ts = [t for t in timestamps if t is not None]
        max_ts = max(valid_ts) if valid_ts else None
        
        if self.config.get("detection", {}).get("deletion", {}).get("enabled", True):
            all_flags.extend(self.deletion_detector.detect(logs, max_ts))
        
        if self.config.get("detection", {}).get("reordering", {}).get("enabled", True):
            all_flags.extend(self.reordering_detector.detect(logs, max_ts))
        
        if self.config.get("detection", {}).get("injection", {}).get("enabled", True):
            all_flags.extend(self.injection_detector.detect(logs, embeddings))
        
        if self.config.get("detection", {}).get("semantic", {}).get("enabled", True):
            all_flags.extend(self.semantic_detector.detect(logs, embeddings, centroid))
 
        if self.config.get("detection", {}).get("cross_system", {}).get("enabled", True):
            all_flags.extend(self.cross_system_detector.detect(logs))
        
        return all_flags

    def _extract_timestamp(self, log) -> float:
        if hasattr(log, 'timestamp'):
            ts = log.timestamp
            if isinstance(ts, datetime): return ts.timestamp()
            if isinstance(ts, (int, float)): return float(ts)
        return None


if __name__ == "__main__":
    # Demo detection
    print("✓ Tampering detection module ready")
