"""
Tampering Generator: Create synthetic tampered logs for evaluation
Supports: deletion, reordering, injection, semantic tampering
"""

import os
import json
import random
import copy
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict


@dataclass
class TamperingStrategy:
    """Configuration for tampering strategy"""
    type: str  # deletion, reordering, injection, semantic
    target_rate: float  # Fraction of logs to tamper (0-1)
    seed: int = 42


class TamperingGenerator:
    """Generate tampered log versions for evaluation"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.tampering_config = config.get("tampering", {})
        random.seed(config.get("random_seed", 42))
    
    def generate_deletion_tampering(self, logs: List[str], target_rate: float = 0.05) -> Tuple[List[str], List[int]]:
        """
        Generate deletion tampering by randomly removing logs.
        
        Args:
            logs: Original log lines
            target_rate: Fraction of logs to delete
        
        Returns:
            (tampered_logs, deleted_indices)
        """
        n_delete = max(1, int(len(logs) * target_rate))
        deleted_indices = sorted(random.sample(range(len(logs)), n_delete))
        
        tampered = [logs[i] for i in range(len(logs)) if i not in deleted_indices]
        return tampered, deleted_indices
    
    def generate_reordering_tampering(self, logs: List[str], target_rate: float = 0.05) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Generate reordering tampering by swapping log positions.
        
        Args:
            logs: Original log lines
            target_rate: Fraction of logs to reorder
        
        Returns:
            (tampered_logs, swap_operations)
        """
        n_swaps = max(1, int(len(logs) * target_rate))
        swaps = []
        tampered = logs.copy()
        
        for _ in range(n_swaps):
            i, j = random.sample(range(len(tampered)), 2)
            tampered[i], tampered[j] = tampered[j], tampered[i]
            swaps.append((i, j))
        
        return tampered, swaps
    
    def generate_injection_tampering(self, logs: List[str], target_rate: float = 0.05) -> Tuple[List[str], List[Tuple[int, str]]]:
        """
        Generate injection tampering by inserting synthetic logs.
        
        Args:
            logs: Original log lines
            target_rate: Fraction to inject (relative to original size)
        
        Returns:
            (tampered_logs, injected_logs)
        """
        n_inject = max(1, int(len(logs) * target_rate))
        injected = []
        tampered = logs.copy()
        
        for _ in range(n_inject):
            # Create synthetic log by modifying existing one
            source_idx = random.randint(0, len(logs) - 1)
            source_log = logs[source_idx]
            
            # Simple mutation: add random suffix
            synthetic = source_log.rstrip() + f" [INJECTED_{random.randint(1000, 9999)}]"
            
            # Insert at random position
            insert_pos = random.randint(0, len(tampered))
            tampered.insert(insert_pos, synthetic)
            injected.append((insert_pos, synthetic))
        
        return tampered, injected
    
    def generate_semantic_tampering(self, logs: List[str], target_rate: float = 0.05) -> Tuple[List[str], List[Tuple[int, str, str]]]:
        """
        Generate semantic tampering by mutating log content while preserving structure.
        
        Args:
            logs: Original log lines
            target_rate: Fraction to mutate
        
        Returns:
            (tampered_logs, mutations)
        """
        n_mutate = max(1, int(len(logs) * target_rate))
        mutations = []
        tampered = [l for l in logs]  # Copy
        
        indices_to_mutate = random.sample(range(len(logs)), n_mutate)
        
        for idx in indices_to_mutate:
            original = tampered[idx]
            mutated = self._mutate_log_semantically(original)
            mutations.append((idx, original, mutated))
            tampered[idx] = mutated
        
        return tampered, mutations
    
    def _mutate_log_semantically(self, log: str) -> str:
        """Mutate a log semantically (change meaning without breaking structure)"""
        # Simple mutation strategies
        strategies = [
            lambda l: l.replace("SUCCESS", "FAILURE") if "SUCCESS" in l else l.replace("FAILURE", "SUCCESS"),
            lambda l: l.replace("ERROR", "WARNING") if "ERROR" in l else l.replace("WARNING", "ERROR"),
            lambda l: l.replace("[INFO]", "[DEBUG]") if "[INFO]" in l else l,
            lambda l: l.replace("200", "500") if "200" in l else l,
        ]
        
        mutator = random.choice(strategies)
        return mutator(log)
    
    def save_tampered_logs(self, logs: List[str], tampering_type: str, output_dir: str = "1_data/tampered"):
        """
        Save tampered logs to appropriate directory
        
        Args:
            logs: Tampered log lines
            tampering_type: Type of tampering (deletion, reordering, injection, semantic)
            output_dir: Base output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Determine output file
        type_dir = os.path.join(output_dir, tampering_type)
        os.makedirs(type_dir, exist_ok=True)
        
        output_file = os.path.join(type_dir, f"tampered_{tampering_type}.log")
        
        with open(output_file, 'w') as f:
            for log in logs:
                f.write(log + '\n')
        
        return output_file
    
    def generate_all(self, logs: List[str], output_dir: str = "1_data/tampered") -> Dict:
        """
        Generate all 4 types of tampering
        
        Args:
            logs: Original log lines
            output_dir: Base output directory
        
        Returns:
            Dictionary with tampering metadata
        """
        results = {}
        
        # Deletion
        del_logs, del_indices = self.generate_deletion_tampering(logs)
        del_file = self.save_tampered_logs(del_logs, "deletion", output_dir)
        results["deletion"] = {
            "file": del_file,
            "tampered_count": len(del_indices),
            "deleted_indices": del_indices[:10]  # Sample
        }
        
        # Reordering
        reord_logs, swaps = self.generate_reordering_tampering(logs)
        reord_file = self.save_tampered_logs(reord_logs, "reordering", output_dir)
        results["reordering"] = {
            "file": reord_file,
            "swaps_count": len(swaps),
            "sample_swaps": swaps[:5]
        }
        
        # Injection
        inj_logs, injected = self.generate_injection_tampering(logs)
        inj_file = self.save_tampered_logs(inj_logs, "injection", output_dir)
        results["injection"] = {
            "file": inj_file,
            "injected_count": len(injected),
            "sample_injected": str(injected[0]) if injected else None
        }
        
        # Semantic
        sem_logs, mutations = self.generate_semantic_tampering(logs)
        sem_file = self.save_tampered_logs(sem_logs, "semantic", output_dir)
        results["semantic"] = {
            "file": sem_file,
            "mutated_count": len(mutations),
            "sample_mutation": f"Original: {mutations[0][1] if mutations else ''}\nMutated: {mutations[0][2] if mutations else ''}"
        }
        
        return results


def demo():
    """Demo tampering generation"""
    config = {"random_seed": 42, "tampering": {}}
    
    # Sample logs
    sample_logs = [
        "[2024-01-10 10:00:00] User alice logged in from 192.168.1.100",
        "[2024-01-10 10:00:05] File /home/alice/data.txt accessed",
        "[2024-01-10 10:00:10] Database connection established",
        "[2024-01-10 10:00:15] Query executed: SELECT * FROM users",
        "[2024-01-10 10:00:20] 200 records returned",
    ] * 20  # 100 logs
    
    generator = TamperingGenerator(config)
    
    print("Tampering Generation Demo")
    print("="*60)
    
    # Test each type
    for tampering_type in ["deletion", "reordering", "injection", "semantic"]:
        if tampering_type == "deletion":
            tampered, metadata = generator.generate_deletion_tampering(sample_logs)
            print(f"\n✓ {tampering_type.upper()}: Deleted {len(metadata)} logs")
            print(f"  Sample deleted indices: {metadata[:5]}")
        
        elif tampering_type == "reordering":
            tampered, metadata = generator.generate_reordering_tampering(sample_logs)
            print(f"\n✓ {tampering_type.upper()}: Performed {len(metadata)} swaps")
            print(f"  Sample swaps: {metadata[:3]}")
        
        elif tampering_type == "injection":
            tampered, metadata = generator.generate_injection_tampering(sample_logs)
            print(f"\n✓ {tampering_type.upper()}: Injected {len(metadata)} synthetic logs")
            if metadata:
                print(f"  Sample injection: {metadata[0][1][:70]}...")
        
        elif tampering_type == "semantic":
            tampered, metadata = generator.generate_semantic_tampering(sample_logs)
            print(f"\n✓ {tampering_type.upper()}: Mutated {len(metadata)} logs")
            if metadata:
                print(f"  Original:  {metadata[0][1][:60]}...")
                print(f"  Mutated:   {metadata[0][2][:60]}...")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    demo()
