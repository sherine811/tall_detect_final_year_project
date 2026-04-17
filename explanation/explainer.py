import warnings
from typing import List, Dict
from dataclasses import dataclass

try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@dataclass
class Explanation:
    """Human-readable explanation for tampering detection"""
    log_index: int
    tampering_type: str
    confidence: float
    short_explanation: str
    detailed_explanation: str
    recommendation: str
    evidence: List[str]


class LLMExplainer:
    """Uses LLMs to generate natural language forensic explanations"""
    
    def __init__(self, config: Dict):
        self.config = config.get("explanation", {})
        self.provider = self.config.get("provider", "local")
        self.model_name = self.config.get("model_name", "google/flan-t5-small")
        self.max_length = self.config.get("max_length", 150)
        self.prompt_template = self.config.get("prompt_template", "Explain: {log_content}")
        
        self.pipeline = None
        self._setup_model()
        
    def _setup_model(self):
        """Initialize LLM pipeline"""
        if HAS_TRANSFORMERS and self.provider == "local":
            try:
                self.pipeline = pipeline("text2text-generation", model=self.model_name)
            except Exception as e:
                warnings.warn(f"Failed to load LLM for explanation: {e}")
                
    def generate(self, log_content: str, tampering_type: str, reason: str) -> str:
        """Generate explanation text using LLM"""
        return self.generate_batch([(log_content, tampering_type, reason)])[0]
        
    def generate_batch(self, batch_data: List[tuple]) -> List[str]:
        """Generate explanations for a batch of detections"""
        if not self.pipeline:
            return ["" for _ in batch_data]
            
        prompts = [
            self.prompt_template.format(
                log_content=item[0],
                tampering_type=item[1],
                reason=item[2]
            ) for item in batch_data
        ]
        
        try:
            # transformers pipeline handles batching automatically when passed a list
            results = self.pipeline(prompts, max_length=self.max_length, do_sample=False)
            return [res['generated_text'] for res in results]
        except Exception as e:
            return [f"LLM error: {str(e)}" for _ in batch_data]


class TamperingExplainer:
    """Generate explanations for tampering detections"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.verbosity = self.config.get("explanation", {}).get("verbosity", "medium")
        self.use_llm = self.config.get("explanation", {}).get("use_llm", False)
        
        self.llm_explainer = None
        if self.use_llm:
            self.llm_explainer = LLMExplainer(self.config)
    
    def explain(self, log_index: int, tampering_type: str, confidence: float,
                reason: str = "", log_content: str = "", skip_llm: bool = False) -> Explanation:
        """Generate explanation for a detection"""
        
        # Base explanation from templates
        if tampering_type == "deletion":
            exp = self._explain_deletion(log_index, confidence, reason)
        elif tampering_type == "reordering":
            exp = self._explain_reordering(log_index, confidence, reason)
        elif tampering_type == "injection":
            exp = self._explain_injection(log_index, confidence, reason, log_content)
        elif tampering_type == "semantic":
            exp = self._explain_semantic(log_index, confidence, reason, log_content)
        elif tampering_type == "cross_system":
            exp = self._explain_cross_system(log_index, confidence, reason)
        else:
            exp = self._explain_unknown(log_index, tampering_type, confidence)
            
        # Enhance with LLM if enabled, available, and NOT skipped
        if self.llm_explainer and not skip_llm:
            llm_text = self.llm_explainer.generate(log_content, tampering_type, reason)
            if llm_text:
                exp.detailed_explanation = f"{llm_text}\n\n(Template context: {exp.detailed_explanation})"
                
        return exp

    def _explain_cross_system(self, log_index: int, confidence: float, reason: str) -> Explanation:
        """Explain cross-system behavior anomalies"""
        short = f"Log entry {log_index} shows invalid inter-system behavior"
        detailed = (
            f"The transition to this log entry from the previous system state is highly improbable. "
            f"TALL-Detect identifies this as a potential collusive tampering attempt where logs "
            f"across correlated systems do not align with expected behavior.\n"
            f"Details: {reason}"
        )
        evidence = [
            "Cross-system transition probability below threshold",
            f"Confidence level: {confidence:.1%}",
            reason
        ]
        recommendation = "Review logs from correlated systems to identify missing context or deleted logs in the sequence."
        
        return Explanation(log_index, "cross_system", confidence, short, detailed, recommendation, evidence)

    
    def _explain_deletion(self, log_index: int, confidence: float, reason: str) -> Explanation:
        """Explain deletion tampering"""
        short = f"Log entry {log_index} shows signs of deletion tampering"
        
        detailed = (
            f"Log entry at index {log_index} exhibits characteristics consistent with "
            f"log deletion. Analysis of surrounding log entries reveals a temporal gap that "
            f"suggests one or more logs were deleted from the sequence.\n"
            f"Details: {reason}"
        )
        
        evidence = [
            f"Temporal gap detected between consecutive logs",
            f"Confidence level: {confidence:.1%}",
            reason if reason else "Sequence discontinuity detected"
        ]
        
        recommendation = (
            "Investigate the source system for missing log entries. "
            "Check system logs for deletion operations or service interruptions."
        )
        
        return Explanation(
            log_index=log_index,
            tampering_type="deletion",
            confidence=confidence,
            short_explanation=short,
            detailed_explanation=detailed,
            recommendation=recommendation,
            evidence=evidence
        )
    
    def _explain_reordering(self, log_index: int, confidence: float, reason: str) -> Explanation:
        """Explain reordering tampering"""
        short = f"Log entry {log_index} appears to be reordered"
        
        detailed = (
            f"Log entry at index {log_index} violates the expected temporal or causal sequence. "
            f"The log's timestamp or semantic content suggests it should appear at a different "
            f"position in the sequence.\n"
            f"Details: {reason}"
        )
        
        evidence = [
            f"Temporal ordering violation",
            f"Confidence level: {confidence:.1%}",
            reason if reason else "Sequence order inconsistency"
        ]
        
        recommendation = (
            "Verify the original log timestamp and sequence. "
            "Check for out-of-order processing or buffer flush operations."
        )
        
        return Explanation(
            log_index=log_index,
            tampering_type="reordering",
            confidence=confidence,
            short_explanation=short,
            detailed_explanation=detailed,
            recommendation=recommendation,
            evidence=evidence
        )
    
    def _explain_injection(self, log_index: int, confidence: float, reason: str,
                          log_content: str = "") -> Explanation:
        """Explain injection tampering"""
        short = f"Log entry {log_index} appears to be injected"
        
        detailed = (
            f"Log entry at index {log_index} is statistically anomalous compared to surrounding "
            f"entries. Its semantic content and characteristics differ significantly from the "
            f"expected pattern, suggesting it may be an injected (false) log.\n"
            f"Details: {reason}"
        )
        
        evidence = [
            f"Anomaly score indicates outlier status",
            f"Confidence level: {confidence:.1%}",
            reason if reason else "Semantic anomaly detected",
            f"Content: {log_content[:100]}..." if log_content else ""
        ]
        
        recommendation = (
            "Investigate the source of this log entry. "
            "Check for unauthorized modifications, injection attacks, or malicious log creation."
        )
        
        return Explanation(
            log_index=log_index,
            tampering_type="injection",
            confidence=confidence,
            short_explanation=short,
            detailed_explanation=detailed,
            recommendation=recommendation,
            evidence=[e for e in evidence if e]  # Remove empty strings
        )
    
    def _explain_semantic(self, log_index: int, confidence: float, reason: str,
                         log_content: str = "") -> Explanation:
        """Explain semantic tampering"""
        short = f"Log entry {log_index} content appears to be semantically altered"
        
        detailed = (
            f"Log entry at index {log_index} shows evidence of semantic alteration. "
            f"The log's content has been modified while maintaining structural similarity "
            f"to valid logs, making this a subtle form of tampering.\n"
            f"Details: {reason}"
        )
        
        evidence = [
            f"Semantic content deviation from template",
            f"Confidence level: {confidence:.1%}",
            reason if reason else "Template mismatch detected",
            f"Content: {log_content[:100]}..." if log_content else ""
        ]
        
        recommendation = (
            "Compare the modified log with the original if available. "
            "Audit for changes to error messages, values, or event descriptions."
        )
        
        return Explanation(
            log_index=log_index,
            tampering_type="semantic",
            confidence=confidence,
            short_explanation=short,
            detailed_explanation=detailed,
            recommendation=recommendation,
            evidence=[e for e in evidence if e]
        )
    
    def _explain_unknown(self, log_index: int, tampering_type: str, 
                        confidence: float) -> Explanation:
        """Explain unknown tampering type"""
        return Explanation(
            log_index=log_index,
            tampering_type=tampering_type,
            confidence=confidence,
            short_explanation=f"Unknown tampering type: {tampering_type}",
            detailed_explanation=f"Unable to explain tampering type '{tampering_type}'",
            recommendation="Review detection logs for more information",
            evidence=[]
        )
    
    def format_explanation(self, explanation: Explanation, verbosity: str = None) -> str:
        """Format explanation as human-readable string"""
        v = verbosity or self.verbosity
        
        lines = []
        lines.append(f"\n{'='*60}")
        lines.append(f"TAMPERING DETECTION REPORT - Log Entry {explanation.log_index}")
        lines.append(f"{'='*60}\n")
        
        lines.append(f"Type: {explanation.tampering_type.upper()}")
        lines.append(f"Confidence: {explanation.confidence:.1%}\n")
        
        if v in ["medium", "high"]:
            lines.append(f"Summary: {explanation.short_explanation}\n")
            lines.append(f"Explanation:\n{explanation.detailed_explanation}\n")
        
        if v == "high":
            lines.append("Evidence:")
            for i, evidence in enumerate(explanation.evidence, 1):
                lines.append(f"  {i}. {evidence}")
            lines.append("")
        
        lines.append(f"Recommendation:\n{explanation.recommendation}")
        lines.append(f"{'='*60}\n")
        
        return "\n".join(lines)


class ExplanationBatch:
    """Batch process multiple explanations"""
    
    def __init__(self, explainer: TamperingExplainer):
        self.explainer = explainer
        self.explanations = []
    
    def add_explanation(self, log_index: int, tampering_type: str, confidence: float,
                       reason: str = "", log_content: str = ""):
        """Add explanation to batch"""
        explanation = self.explainer.explain(
            log_index, tampering_type, confidence, reason, log_content
        )
        self.explanations.append(explanation)

    def process_all_batch(self, detected_flags: List, logs: List):
        """NEW: Process all flags in optimized batches"""
        # First, generate template-based explanations (fast)
        temp_explanations = []
        llm_batch_data = []
        
        for flag in detected_flags:
            log = logs[flag.log_index]
            log_content = log.content if hasattr(log, 'content') else str(log)
            
            # Use a fast version of explain that skips LLM for now
            explanation = self.explainer.explain(
                flag.log_index, flag.tampering_type, flag.confidence, 
                flag.reason, log_content, skip_llm=True
            )
            
            # If LLM is enabled, keep track of it for batch processing
            if self.explainer.llm_explainer:
                llm_batch_data.append((log_content, flag.tampering_type, flag.reason))
                
            temp_explanations.append(explanation)
            
        # Batch process LLM if needed
        if llm_batch_data and self.explainer.llm_explainer:
            # Use the new batch generator
            # Large batches might OOM, so chunk it
            batch_size = 32
            llm_results = []
            for i in range(0, len(llm_batch_data), batch_size):
                chunk = llm_batch_data[i:i+batch_size]
                llm_results.extend(self.explainer.llm_explainer.generate_batch(chunk))
            
            # Apply LLM results back to explanations
            for i, llm_text in enumerate(llm_results):
                if llm_text:
                    temp_explanations[i].detailed_explanation = (
                        f"{llm_text}\n\n(Context: {temp_explanations[i].detailed_explanation})"
                    )
        
        self.explanations.extend(temp_explanations)
    
    def summary_report(self) -> str:
        """Generate summary report of all explanations"""
        lines = []
        lines.append(f"\n{'='*60}")
        lines.append("TAMPERING DETECTION SUMMARY REPORT")
        lines.append(f"{'='*60}\n")
        
        if not self.explanations:
            lines.append("No tampering detected.")
            return "\n".join(lines)
        
        # Count by type
        by_type = {}
        for exp in self.explanations:
            by_type[exp.tampering_type] = by_type.get(exp.tampering_type, 0) + 1
        
        lines.append(f"Total Detections: {len(self.explanations)}\n")
        lines.append("Breakdown by Type:")
        for ttype, count in by_type.items():
            lines.append(f"  - {ttype}: {count}")
        
        # Average confidence
        avg_conf = sum(e.confidence for e in self.explanations) / len(self.explanations)
        lines.append(f"\nAverage Confidence: {avg_conf:.1%}")
        
        # Highest confidence detections
        top_detections = sorted(self.explanations, key=lambda x: x.confidence, reverse=True)[:5]
        lines.append("\nTop 5 Most Confident Detections:")
        for i, exp in enumerate(top_detections, 1):
            lines.append(f"  {i}. Log {exp.log_index}: {exp.tampering_type} ({exp.confidence:.1%})")
        
        lines.append(f"\n{'='*60}\n")
        return "\n".join(lines)


if __name__ == "__main__":
    # Demo explanation
    explainer = TamperingExplainer()
    
    exp = explainer.explain(
        log_index=42,
        tampering_type="injection",
        confidence=0.85,
        reason="Anomaly score: 0.842",
        log_content="<IP> ERROR Database connection failed"
    )
    
    print(explainer.format_explanation(exp, "high"))
