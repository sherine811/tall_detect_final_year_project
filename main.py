"""
TALL-Detect Main Orchestrator
Complete pipeline: Ingest -> Parse -> Embed -> Detect -> Fuse -> Explain
"""

import os
import sys
import yaml
import logging
import importlib.util
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Import TALL-Detect modules
import importlib.util

# Load modules by path since folder names start with numbers
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base_path = os.path.dirname(os.path.abspath(__file__))

# Load ingestion module
reader_module = load_module_from_path("reader", os.path.join(base_path, "ingestion/reader.py"))
LogReader = reader_module.LogReader
LogEntry = reader_module.LogEntry

# Load preprocessing module  
parser_module = load_module_from_path("parser", os.path.join(base_path, "preprocessing/parser.py"))
LogParser = parser_module.LogParser
ParsedLog = parser_module.ParsedLog

# Load normalization module
normalize_module = load_module_from_path("normalize", os.path.join(base_path, "normalization/normalize.py"))
NormalizationEngine = normalize_module.NormalizationEngine
cosine_similarity = normalize_module.cosine_similarity

# Load detection module
detector_module = load_module_from_path("detector", os.path.join(base_path, "detection/detector.py"))
TamperingDetector = detector_module.TamperingDetector

# Load fusion module
fusion_module = load_module_from_path("fusion", os.path.join(base_path, "fusion/fusion.py"))
ScoreFusion = fusion_module.ScoreFusion
ScoreAggregation = fusion_module.ScoreAggregation

# Load explanation module
explainer_module = load_module_from_path("explainer", os.path.join(base_path, "explanation/explainer.py"))
TamperingExplainer = explainer_module.TamperingExplainer
ExplanationBatch = explainer_module.ExplanationBatch

# Load semi-supervised module
semi_module = load_module_from_path("semi_supervised", os.path.join(base_path, "semi_supervised/semi_supervised.py"))
SemiSupervisedLearner = semi_module.SemiSupervisedLearner


class TALLDetect:
    """Main TALL-Detect system orchestrator"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.reader = LogReader(self.config["paths"]["raw_data"], self.config)
        self.parser = LogParser(self.config)
        self.normalizer = NormalizationEngine(self.config)
        self.detector = TamperingDetector(self.config)
        self.fusion = ScoreFusion(self.config)
        self.explainer = TamperingExplainer(self.config)
        self.semi_learner = SemiSupervisedLearner(self.config)
        
        self.logger.info("[OK] TALL-Detect initialized")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _setup_logging(self):
        """Setup logging"""
        log_config = self.config.get("logging", {})
        level = getattr(logging, log_config.get("level", "INFO"))
        
        format_str = log_config.get("format", "[%(levelname)s] %(asctime)s - %(name)s - %(message)s")
        logging.basicConfig(
            level=level,
            format=format_str
        )
        
        if log_config.get("save_logs", False):
            log_file = log_config.get("log_file", "output/tall_detect.log")
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(logging.Formatter(format_str))
            logging.getLogger().addHandler(file_handler)
    
    def run(self) -> Dict:
        """Run complete TALL-Detect pipeline"""
        self.logger.info("Starting TALL-Detect pipeline...")
        
        # Phase 1: Ingest
        self.logger.info("Phase 1: Ingesting logs from raw/...")
        logs = self.reader.read_all()
        self.logger.info(f"[OK] Loaded {len(logs)} logs")
        self.logger.debug(f"  {self.reader.summary()}")
        
        # Phase 2: Parse
        self.logger.info("Phase 2: Parsing and normalizing logs...")
        parsed_logs = self.parser.parse(logs)
        self.logger.info(f"[OK] Parsed {len(parsed_logs)} logs")
        
        templates = self.parser.get_templates()
        self.logger.info(f"[OK] Extracted {len(templates)} templates")
        
        # Phase 3: Normalize (Embeddings)
        self.logger.info("Phase 3: Generating embeddings...")
        embedding_result = self.normalizer.normalize(logs, parsed_logs)
        self.logger.info(f"[OK] Generated embeddings: shape {embedding_result.embeddings.shape}")
        
        # Phase 4: Detection (Equations 1-4)
        # Compute centroid mu for Eq 1
        centroid = np.mean(embedding_result.embeddings, axis=0)
        
        flags = self.detector.detect_all(
            logs, parsed_logs, embedding_result.embeddings, centroid=centroid
        )
        self.logger.info(f"Phase 4: Detected {len(flags)} tampering signals across all dimensions")

        # Phase 5: Score Fusion (Equation 5)
        # Aggregate detections into dimensional score arrays
        score_dict = ScoreAggregation.from_tampering_flags(flags, len(logs))
        log_sources = [log.source for log in logs]
        
        # Ensemble Robustness: Adapt weights to log source type (DB, Auth, Cloud, Sys)
        fusion_scores = self.fusion.system_aware_fuse(score_dict, log_sources)
        self.logger.info(f"Phase 5: Completed multi-dimensional score fusion (Eq 5)")
        
        # Count tampered
        tampered_count = sum(1 for fs in fusion_scores if fs.is_tampered)
        self.logger.info(f"  Detected {tampered_count} tampered logs ({100*tampered_count/len(logs):.2f}%)")
        
        # Phase 7: Semi-RALD Adaptive Learning (Section 4.10.2)
        if self.config.get("semi_supervised", {}).get("enabled", True):
            self.logger.info("Phase 7: Running Semi-RALD iterative pseudo-labeling (K=5)...")
            
            # Paper mentions K=5 iterations for pseudo-labeling
            for iteration in range(5):
                # Identify high-confidence benign samples (pseudo-labels)
                # TamperScore < threshold theta (e.g., 0.3 here for high confidence benign)
                benign_indices = [i for i, fs in enumerate(fusion_scores) if fs.tamper_score < 0.3]
                
                if not benign_indices:
                    self.logger.info(f"Semi-RALD: No high-confidence benign samples found in iteration {iteration}")
                    break
                    
                benign_embeddings = embedding_result.embeddings[benign_indices]
                self.logger.debug(f"  Iteration {iteration}: Training on {len(benign_embeddings)} benign samples")
                
                # Train the autoencoder to "forget" anomalous patterns and "memorize" normal ones
                self.semi_learner.train(benign_embeddings)
                
                # In full Semi-RALD, we would re-run detection here to refine scores
                # For efficiency in this pipeline, we perform models updates sequentially
            
            self.logger.info(f"Phase 7: Semi-RALD updates complete")

        # Prepare baseline results (save early to ensure persistence)
        results = {
            "logs": logs,
            "parsed_logs": parsed_logs,
            "embeddings": embedding_result,
            "detection_flags": flags,
            "fusion_scores": fusion_scores,
            "summary": {
                "total_logs": len(logs),
                "tampered_logs": tampered_count,
                "tamper_rate": tampered_count / len(logs) if logs else 0,
                "detection_breakdown": self._summarize_detections(flags),
            }
        }
        
        # Save baseline to disk immediately
        self.save_results(results)
        self.logger.info("[OK] Intermediate results (embeddings, scores) saved to output/")

        # Phase 6: Explanation
        self.logger.info("Phase 6: Generating forensic explanations for detected tampering (Optimized Batch)...")
        explanation_batch = ExplanationBatch(self.explainer)
        
        # Only explain logs where Fusion confirmed tampering
        tampered_indices = {fs.log_index for fs in fusion_scores if fs.is_tampered}
        primary_flags = [f for f in flags if f.log_index in tampered_indices]
        
        if primary_flags:
            # OPTIMIZED: Use batch processing
            explanation_batch.process_all_batch(primary_flags, logs)
            self.logger.info(f"[OK] Generated {len(explanation_batch.explanations)} explanations")
        else:
            self.logger.info("  No tampered logs requiring explanation.")
            
        # Update results with explanations
        results["explanations"] = explanation_batch
        
        # Final save (updates reports with explanations)
        self.save_results(results)
        self.logger.info("[OK] TALL-Detect pipeline complete!")
        return results
    
    def _summarize_detections(self, flags: List) -> Dict:
        """Summarize detections by type"""
        summary = {}
        for flag in flags:
            ttype = flag.tampering_type
            summary[ttype] = summary.get(ttype, 0) + 1
        return summary
    
    def save_results(self, results: Dict, output_dir: str = "output"):
        """Save results to disk"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save summary
        if "summary" in results:
            summary_file = os.path.join(output_dir, "summary.txt")
            with open(summary_file, 'w') as f:
                summary = results["summary"]
                f.write("TALL-DETECT RESULTS SUMMARY\n")
                f.write("="*50 + "\n\n")
                f.write(f"Total Logs: {summary['total_logs']}\n")
                f.write(f"Tampered Logs: {summary['tampered_logs']}\n")
                f.write(f"Tamper Rate: {summary['tamper_rate']:.2%}\n\n")
                f.write("Detection Breakdown:\n")
                for dtype, count in summary['detection_breakdown'].items():
                    f.write(f"  {dtype}: {count}\n")
        
        # Save detailed report
        if "explanations" in results:
            report_file = os.path.join(output_dir, "detailed_report.txt")
            with open(report_file, 'w') as f:
                f.write(results["explanations"].summary_report())
        
        # Save fusion scores as CSV (Unified TamperScore)
        if "fusion_scores" in results:
            scores_file = os.path.join(output_dir, "fusion_scores.csv")
            with open(scores_file, 'w') as f:
                f.write("log_index,semantic,structural,temporal,cross_system,tamper_score,is_tampered\n")
                for fs in results["fusion_scores"]:
                    f.write(f"{fs.log_index},{fs.semantic_score:.4f},{fs.structural_score:.4f},"
                           f"{fs.temporal_score:.4f},{fs.cross_system_score:.4f},"
                           f"{fs.tamper_score:.4f},{int(fs.is_tampered)}\n")
        
        # Save embeddings
        if "embeddings" in results and hasattr(results["embeddings"], "embeddings"):
            emb_file = os.path.join(output_dir, "embeddings.npy")
            np.save(emb_file, results["embeddings"].embeddings)
            self.logger.info(f"  Saved embeddings to {emb_file}")
            
            # Save a snippet of embeddings for manual check
            emb_csv = os.path.join(output_dir, "embeddings_sample.csv")
            with open(emb_csv, 'w') as f:
                # Save first 5 dimensions for a few logs
                f.write("log_index,dim0,dim1,dim2,dim3,dim4\n")
                for i in range(min(10, len(results["embeddings"].embeddings))):
                    row = results["embeddings"].embeddings[i][:5]
                    f.write(f"{i}," + ",".join([f"{val:.4f}" for val in row]) + "\n")

        self.logger.info(f"[OK] Results saved to {output_dir}/")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="TALL-Detect: Log Tampering Detection System")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Set verbose logging
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    
    # Run TALL-Detect
    tall_detect = TALLDetect(args.config)
    results = tall_detect.run()
    
    # Save results
    tall_detect.save_results(results, args.output)
    
    # Print summary
    print("\n" + "="*60)
    print("TALL-DETECT EXECUTION COMPLETE")
    print("="*60)
    print(f"Total Logs Analyzed: {results['summary']['total_logs']}")
    print(f"Tampered Logs Detected: {results['summary']['tampered_logs']}")
    print(f"Tamper Rate: {results['summary']['tamper_rate']:.2%}")
    print(f"\nResults saved to: {args.output}/")
    print("="*60 + "\n")
    
    return results


if __name__ == "__main__":
    results = main()
