"""
TALL-Detect Fusion Module
Combine semantic, temporal, cross-system scores into TamperScore
"""

import numpy as np
from typing import List, Dict
from dataclasses import dataclass


@dataclass
class FusionScore:
    """Represents fused tampering score matching paper dimensions (Equation 5)"""
    log_index: int
    semantic_score: float      # S_sem
    structural_score: float    # S_struct
    temporal_score: float      # S_temp
    cross_system_score: float  # S_csb
    tamper_score: float        # Final unified TamperScore
    is_tampered: bool          # Binary decision based on threshold theta
    
    def __repr__(self):
        return (f"TamperScore({self.tamper_score:.3f}) | "
                f"Sem:{self.semantic_score:.3f} Struct:{self.structural_score:.3f} "
                f"Temp:{self.temporal_score:.3f} Cross:{self.cross_system_score:.3f}")


class ScoreFusion:
    """Fuse multiple detection scores into single TamperScore"""
    
    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        
        # Weights (Section 4.6.1, Eq 5)
        # w1: semantic, w2: structural, w3: temporal, w4: cross_system
        self.w1 = self.config.get("fusion", {}).get("weight_semantic", 0.34)
        self.w2 = self.config.get("fusion", {}).get("weight_structural", 0.22)
        self.w3 = self.config.get("fusion", {}).get("weight_temporal", 0.28)
        self.w4 = self.config.get("fusion", {}).get("weight_cross_system", 0.16)
        
        # Normalize weights to ensure sum = 1
        total = self.w1 + self.w2 + self.w3 + self.w4
        self.w1 /= total
        self.w2 /= total
        self.w3 /= total
        self.w4 /= total
        
        self.threshold = self.config.get("fusion", {}).get("tamper_score_threshold", 0.48)
        self.aggregation_method = self.config.get("fusion", {}).get("aggregation_method", "weighted_sum")
    
    def _default_config(self) -> Dict:
        return {
            "fusion": {
                "weight_semantic": 0.4,
                "weight_temporal": 0.3,
                "weight_cross_system": 0.2,
                "weight_injection": 0.1,
                "aggregation_method": "weighted_sum",
                "tamper_score_threshold": 0.6,
            }
        }
    
    def fuse(self, semantic_scores: np.ndarray, 
             structural_scores: np.ndarray = None,
             temporal_scores: np.ndarray = None,
             cross_system_scores: np.ndarray = None) -> List[FusionScore]:
        """Fuse multiple score streams"""
        n = len(semantic_scores)
        
        # Default to zeros if not provided
        if structural_scores is None:
            structural_scores = np.zeros(n)
        if temporal_scores is None:
            temporal_scores = np.zeros(n)
        if cross_system_scores is None:
            cross_system_scores = np.zeros(n)
        
        # Ensure all have same length
        assert len(structural_scores) == n, "Structural scores length mismatch"
        assert len(temporal_scores) == n, "Temporal scores length mismatch"
        assert len(cross_system_scores) == n, "Cross-system scores length mismatch"
        
        # Combine scores
        fusion_scores = []
        
        for i in range(n):
            # Aggregate (Equation 5)
            if self.aggregation_method == "weighted_sum":
                tamper_score = (
                    self.w1 * semantic_scores[i] +
                    self.w2 * structural_scores[i] +
                    self.w3 * temporal_scores[i] +
                    self.w4 * cross_system_scores[i]
                )
            elif self.aggregation_method == "harmonic_mean":
                scores = np.array([semantic_scores[i], structural_scores[i], 
                                 temporal_scores[i], cross_system_scores[i]])
                weights = np.array([self.w1, self.w2, self.w3, self.w4])
                
                # Weighted harmonic mean
                with np.errstate(divide='ignore'):
                    inv_scores = 1.0 / (scores + 1e-8)
                    weighted_inv = weights * inv_scores
                    tamper_score = 1.0 / (np.sum(weighted_inv) + 1e-8)
            else:  # weighted_average (default Eq 5)
                tamper_score = (
                    self.w1 * semantic_scores[i] +
                    self.w2 * structural_scores[i] +
                    self.w3 * temporal_scores[i] +
                    self.w4 * cross_system_scores[i]
                )
            
            # Binary decision
            is_tampered = tamper_score >= self.threshold
            
            fusion_scores.append(FusionScore(
                log_index=i,
                semantic_score=float(semantic_scores[i]),
                structural_score=float(structural_scores[i]),
                temporal_score=float(temporal_scores[i]),
                cross_system_score=float(cross_system_scores[i]),
                tamper_score=float(tamper_score),
                is_tampered=is_tampered
            ))
        
        return fusion_scores
    
    def adaptive_fuse(self, scores_dict: Dict[str, np.ndarray], 
                      confidence_weights: Dict[str, float] = None) -> List[FusionScore]:
        """Adaptive fusion based on detection confidence"""
        n = len(next(iter(scores_dict.values())))
        
        if confidence_weights is None:
            confidence_weights = {k: 1.0 for k in scores_dict}
        
        fusion_scores = []
        
        for i in range(n):
            weighted_score = 0.0
            total_weight = 0.0
            
            score_dict = {}
            for score_name, scores in scores_dict.items():
                score = scores[i]
                weight = confidence_weights.get(score_name, 1.0)
                weighted_score += score * weight
                total_weight += weight
                score_dict[score_name] = float(score)
            
            tamper_score = weighted_score / (total_weight + 1e-8)
            is_tampered = tamper_score >= self.threshold
            
            # Create fusion score with all available component scores
            fs = FusionScore(
                log_index=i,
                semantic_score=score_dict.get("semantic", 0.0),
                structural_score=score_dict.get("structural", 0.0) or score_dict.get("injection", 0.0),
                temporal_score=score_dict.get("temporal", 0.0),
                cross_system_score=score_dict.get("cross_system", 0.0),
                tamper_score=tamper_score,
                is_tampered=is_tampered
            )
            fusion_scores.append(fs)
        
        return fusion_scores

    def system_aware_fuse(self, scores_dict: Dict[str, np.ndarray], 
                          log_sources: List[str]) -> List[FusionScore]:
        """
        Ensemble Robustness: Perform fusion with weights adapted to the log source type.
        Different systems have different 'critical' features.
        """
        n = len(log_sources)
        
        # Define system profiles
        profiles = {
            "database": {"semantic": 0.34, "structural": 0.22, "temporal": 0.28, "cross_system": 0.16},
            "auth": {"semantic": 0.40, "structural": 0.20, "temporal": 0.20, "cross_system": 0.20},
            "system": {"semantic": 0.31, "structural": 0.25, "temporal": 0.30, "cross_system": 0.14},
            "cloud": {"semantic": 0.25, "structural": 0.25, "temporal": 0.25, "cross_system": 0.25},
            "default": {"semantic": 0.34, "structural": 0.22, "temporal": 0.28, "cross_system": 0.16}
        }
        
        fusion_scores = []
        
        for i in range(n):
            source = log_sources[i].lower()
            
            # Map source to profile
            profile_name = "default"
            if "db" in source or "sql" in source or "hdfs" in source:
                profile_name = "database"
            elif "auth" in source or "login" in source or "iam" in source:
                profile_name = "auth"
            elif "cloud" in source or "aws" in source or "openstack" in source:
                profile_name = "cloud"
            elif "sys" in source or "kernel" in source:
                profile_name = "system"
                
            weights = profiles[profile_name]
            
            # Calculate weighted sum
            tamper_score = (
                weights.get("semantic", 0) * scores_dict.get("semantic", np.zeros(n))[i] +
                weights.get("structural", 0) * scores_dict.get("structural", np.zeros(n))[i] +
                weights.get("temporal", 0) * scores_dict.get("temporal", np.zeros(n))[i] +
                weights.get("cross_system", 0) * scores_dict.get("cross_system", np.zeros(n))[i]
            )
            
            is_tampered = tamper_score >= self.threshold
            
            fusion_scores.append(FusionScore(
                log_index=i,
                semantic_score=float(scores_dict.get("semantic", np.zeros(n))[i]),
                structural_score=float(scores_dict.get("structural", np.zeros(n))[i] or scores_dict.get("injection", np.zeros(n))[i]),
                temporal_score=float(scores_dict.get("temporal", np.zeros(n))[i]),
                cross_system_score=float(scores_dict.get("cross_system", np.zeros(n))[i]),
                tamper_score=float(tamper_score),
                is_tampered=is_tampered
            ))
            
        return fusion_scores


class ScoreAggregation:
    """Aggregate multiple detection results into score arrays"""
    
    @staticmethod
    def from_tampering_flags(flags: List, n_logs: int) -> Dict[str, np.ndarray]:
        """Convert TamperingFlag list to score arrays"""
        scores = {
            "semantic": np.zeros(n_logs),
            "structural": np.zeros(n_logs),
            "temporal": np.zeros(n_logs),
            "cross_system": np.zeros(n_logs),
        }
        
        for flag in flags:
            tampering_type = flag.tampering_type
            
            # Map flag type to score type (aligned with paper Section 4.6.1)
            if tampering_type == "deletion":
                scores["temporal"][flag.log_index] = max(scores["temporal"][flag.log_index], 
                                                         flag.confidence)
            elif tampering_type == "reordering":
                scores["temporal"][flag.log_index] = max(scores["temporal"][flag.log_index], 
                                                         flag.confidence)
            elif tampering_type == "injection":
                # Injection is treated as a structural deviation in Eq 2
                scores["structural"][flag.log_index] = max(scores["structural"][flag.log_index], 
                                                           flag.confidence)
            elif tampering_type == "semantic":
                scores["semantic"][flag.log_index] = max(scores["semantic"][flag.log_index], 
                                                         flag.confidence)
            elif tampering_type == "cross_system":
                scores["cross_system"][flag.log_index] = max(scores["cross_system"][flag.log_index], 
                                                             flag.confidence)
        
        return scores


if __name__ == "__main__":
    # Demo fusion
    n = 100
    
    # Sample scores
    semantic = np.random.rand(n) * 0.5
    structural = np.random.rand(n) * 0.4
    temporal = np.random.rand(n) * 0.5
    cross_system = np.random.rand(n) * 0.3
    
    # Fuse
    fusion = ScoreFusion()
    results = fusion.fuse(semantic, structural, temporal, cross_system)
    
    # Tampering detection rate
    tampered_count = sum(1 for r in results if r.is_tampered)
    print(f"✓ Fused {len(results)} logs")
    print(f"  Detected {tampered_count} as tampered ({100*tampered_count/len(results):.1f}%)")
    print(f"  Example: {results[0]}")
