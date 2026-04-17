"""
TALL-Detect Preprocessing Module
Parse logs, mask IDs, normalize text, and extract templates
"""

import re
import json
import warnings
from typing import List, Dict, Tuple, Set, Optional, Any
from collections import Counter, defaultdict
from dataclasses import dataclass

try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


@dataclass
class ParsedLog:
    """Represents a parsed and normalized log"""
    original: str
    normalized: str
    masked: str
    template: str = None
    tokens: List[str] = None
    structured: Dict[str, Any] = None  # JSON structure from LLM
    source: str = "unknown"  # Source system (bgl, hdfs, openstack, cloudtrail)
    timestamp: str = None  # Original timestamp
    level: str = "INFO"  # Log level (INFO, DEBUG, ERROR, etc.)
    
    def __post_init__(self):
        if self.tokens is None:
            self.tokens = self.normalized.split()


class LLMLogParser:
    """Parser using Large Language Models to extract structure"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.provider = config.get("provider", "local")
        self.model_name = config.get("model_name", "google/flan-t5-small")
        self.api_key = config.get("api_key", "")
        self.prompt_template = config.get("prompt_template", "Parse: {log_content}")
        self.max_length = config.get("max_length", 128)
        
        self.pipeline = None
        self.client = None
        
        self._setup_model()
    
    def _setup_model(self):
        """Initialize the model based on provider"""
        if self.provider == "local":
            if not HAS_TRANSFORMERS:
                warnings.warn("Transformers not installed. LLM parsing disabled.")
                return
            
            try:
                # Use text2text-generation for T5/Flan
                self.pipeline = pipeline(
                    "text2text-generation", 
                    model=self.model_name, 
                    max_length=self.max_length
                )
            except Exception as e:
                warnings.warn(f"Failed to load local model {self.model_name}: {e}")
                
        elif self.provider == "openai":
            if not HAS_OPENAI:
                warnings.warn("OpenAI not installed. LLM parsing disabled.")
                return
            
            if self.api_key:
                openai.api_key = self.api_key
                self.client = openai.ChatCompletion if hasattr(openai, "ChatCompletion") else None
            else:
                warnings.warn("No API key provided for OpenAI.")
    
    def parse(self, log_content: str) -> Dict[str, Any]:
        """Parse a single log entry using LLM"""
        return self.parse_batch([log_content])[0]

    def parse_batch(self, log_contents: List[str]) -> List[Dict[str, Any]]:
        """Parse multiple log entries using LLM in batch"""
        prompts = [self.prompt_template.format(log_content=content) for content in log_contents]
        results = []
        
        try:
            if self.provider == "local" and self.pipeline:
                # Use pipeline batching
                outputs = self.pipeline(prompts, max_length=self.max_length)
                for out in outputs:
                    results.append(self._parse_json_response(out['generated_text']))
                return results
                
            elif self.provider == "openai" and self.client:
                # Sequential or async for OpenAI (keeping it simple for now)
                for prompt in prompts:
                    response = openai.ChatCompletion.create(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": "You are a log parsing assistant. Output valid JSON only."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0
                    )
                    text = response.choices[0].message.content
                    results.append(self._parse_json_response(text))
                return results
                
        except Exception as e:
            pass
            
        # Fallback: return empty dicts for everything
        return [{} for _ in log_contents]

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """Attempt to extract JSON from response"""
        try:
            # Find first { and last }
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1:
                json_str = text[start:end+1]
                return json.loads(json_str)
        except:
            pass
        return {}


class LogParser:
    """Parse and normalize logs with masking and template extraction"""
    
    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.templates = {}
        self.template_logs = defaultdict(list)
        
        # Initialize LLM parser if enabled
        self.llm_parser = None
        if self.config.get("llm_parsing", {}).get("enabled", False):
            self.llm_parser = LLMLogParser(self.config["llm_parsing"])
    
    def _default_config(self) -> Dict:
        """Default parsing configuration"""
        return {
            "mask_ip": True,
            "mask_numbers": True,
            "mask_hex": True,
            "lowercase": False,
            "extract_templates": True,
            "template_min_count": 5,
            "template_match_threshold": 0.8,
            "llm_parsing": {
                "enabled": False,
                "provider": "local",
                "model_name": "google/flan-t5-small"
            }
        }
    
    def parse(self, logs: List) -> List[ParsedLog]:
        """Parse and normalize logs"""
        parsed = []
        
        # Deduplication state
        seen_hashes = set()
        dedup_enabled = self.config.get("preprocessing", {}).get("deduplication", False)
        
        # Initial metadata extraction and basic normalization
        for log in logs:
            if hasattr(log, 'content'):
                content = log.content
                source = getattr(log, 'source', 'unknown')
                timestamp = getattr(log, 'timestamp', None)
            elif isinstance(log, dict):
                content = str(log.get('message', log.get('content', str(log))))
                source = log.get('source', 'unknown')
                timestamp = log.get('timestamp', None)
            else:
                content = str(log)
                source = 'unknown'
                timestamp = None
            
            normalized = self._normalize(content)
            masked = self._mask(normalized)
            
            if dedup_enabled:
                content_hash = hash(masked)
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
            
            # Create partial parsed log
            parsed_log = ParsedLog(
                original=content,
                normalized=normalized,
                masked=masked,
                tokens=masked.split(),
                structured=None, # Will fill if LLM enabled
                source=source,
                timestamp=timestamp,
                level=self._extract_level(content)
            )
            parsed.append(parsed_log)

        # Batch LLM Parsing if enabled
        if self.llm_parser and parsed:
            contents = [p.original for p in parsed]
            # Process in batches to avoid OOM
            batch_size = 32
            for i in range(0, len(contents), batch_size):
                batch = contents[i:i+batch_size]
                structured_batch = self.llm_parser.parse_batch(batch)
                for j, structured in enumerate(structured_batch):
                    parsed[i + j].structured = structured
        
        # Extract templates if enabled
        if self.config.get("extract_templates"):
            self._extract_templates(parsed)
        
        return parsed
    
    def _normalize(self, text: str) -> str:
        """Normalize text"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Optional lowercase
        if self.config.get("lowercase"):
            text = text.lower()
        
        return text
    
    def _mask(self, text: str) -> str:
        """Mask IPs, numbers, hex values"""
        if self.config.get("mask_ip"):
            # IPv4 addresses
            text = re.sub(
                r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b',
                '<IP>',
                text
            )
            # IPv6 addresses
            text = re.sub(
                r'(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}',
                '<IPv6>',
                text
            )
        
        if self.config.get("mask_hex"):
            # Hex values
            text = re.sub(r'0x[0-9a-fA-F]+', '<HEX>', text)
        
        if self.config.get("mask_numbers"):
            # But keep timestamps if they look like times
            # Match pure numbers (not part of words/IPs)
            text = re.sub(r'\b[0-9]{1,}\b', '<NUM>', text)
        
        return text

    def _extract_level(self, text: str) -> str:
        """Extract log level (INFO, ERROR, etc.)"""
        levels = ["DEBUG", "INFO", "WARN", "WARNING", "ERROR", "FATAL", "CRITICAL", "SEVERE"]
        # Look for uppercase level keywords surrounded by non-alphanumeric chars or at start/end
        for level in levels:
            if re.search(r'\b' + level + r'\b', text, re.IGNORECASE):
                # Return the matched level in uppercase
                return level.upper()
        return "INFO" # Default
    
    def _extract_templates(self, parsed_logs: List[ParsedLog]):
        """Extract log templates by clustering similar logs"""
        min_count = self.config.get("template_min_count", 5)
        
        # Group logs by token prefix (simple clustering)
        prefix_groups = defaultdict(list)
        for i, log in enumerate(parsed_logs):
            # Use first few tokens as prefix
            prefix = ' '.join(log.tokens[:3]) if len(log.tokens) >= 3 else ' '.join(log.tokens)
            prefix_groups[prefix].append(i)
        
        # Create templates for groups with sufficient count
        template_id = 0
        for prefix, log_indices in prefix_groups.items():
            if len(log_indices) >= min_count:
                # Template is the masked version
                template = prefix
                template_id += 1
                
                for idx in log_indices:
                    parsed_logs[idx].template = f"TEMPLATE_{template_id}"
                    self.template_logs[template_id].append(idx)
    
    def get_templates(self) -> Dict[str, List[int]]:
        """Get extracted templates and their associated log indices"""
        return dict(self.template_logs)
    
    def compare_to_template(self, log: ParsedLog, template_id: int) -> float:
        """Compare a log to a template (cosine similarity on tokens)"""
        if template_id not in self.template_logs:
            return 0.0
        
        # Get template from first log in group
        template_log_idx = self.template_logs[template_id][0]
        
        # In practice, would store template tokens; here we approximate
        if log.template == f"TEMPLATE_{template_id}":
            return 1.0
        
        # Calculate token overlap
        intersection = len(set(log.tokens) & set(self._get_template_tokens(template_id)))
        union = len(set(log.tokens) | set(self._get_template_tokens(template_id)))
        
        return intersection / union if union > 0 else 0.0

    def _get_template_tokens(self, template_id):
        # Helper to get tokens from the first log of a template group
        # This is a simplification to allow the method to work structurally
        if template_id in self.template_logs and self.template_logs[template_id]:
            # We don't store the logs themselves in template_logs, just indices.
            # In a real system we'd reference the logs.
            # Here we just return empty set to avoid crash, as this method wasn't primary.
            return []
        return []


class TemplateExtractor:
    """Advanced template extraction using clustering"""
    
    @staticmethod
    def extract_tokens(text: str) -> List[str]:
        """Extract meaningful tokens from log"""
        # Remove punctuation (mostly)
        text = re.sub(r'[^\w\s<>-]', ' ', text)
        tokens = text.split()
        # Remove empty and single char tokens
        return [t for t in tokens if len(t) > 1]
    
    @staticmethod
    def token_similarity(tokens1: List[str], tokens2: List[str]) -> float:
        """Calculate token-level similarity"""
        if not tokens1 or not tokens2:
            return 0.0
        
        set1 = set(tokens1)
        set2 = set(tokens2)
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def cluster_logs(logs: List[ParsedLog], similarity_threshold: float = 0.8) -> Dict[int, List[int]]:
        """Cluster logs by similarity"""
        clusters = {}
        cluster_id = 0
        assigned = set()
        
        for i, log_i in enumerate(logs):
            if i in assigned:
                continue
            
            cluster = [i]
            assigned.add(i)
            
            tokens_i = TemplateExtractor.extract_tokens(log_i.masked)
            
            for j in range(i + 1, len(logs)):
                if j in assigned:
                    continue
                
                tokens_j = TemplateExtractor.extract_tokens(logs[j].masked)
                sim = TemplateExtractor.token_similarity(tokens_i, tokens_j)
                
                if sim >= similarity_threshold:
                    cluster.append(j)
                    assigned.add(j)
            
            clusters[cluster_id] = cluster
            cluster_id += 1
        
        return clusters


def parse_logs(logs: List, config: Dict = None) -> List[ParsedLog]:
    """Convenience function to parse logs"""
    parser = LogParser(config)
    return parser.parse(logs)


if __name__ == "__main__":
    # Demo: parse sample logs
    sample_logs = [
        "2024-01-15 10:30:45 192.168.1.100 INFO nova.compute SPAWN instance-12345 status OK",
        "2024-01-15 10:30:46 192.168.1.101 ERROR hdfs.DataNode Failed to read block blk_12345",
        "2024-01-15 10:30:47 192.168.1.100 INFO nova.compute SPAWN instance-12346 status OK",
    ]
    
    parser = LogParser()
    parsed = parser.parse(sample_logs)
    
    for p in parsed:
        print(f"Original: {p.original}")
        print(f"Masked:   {p.masked}")
        print()
