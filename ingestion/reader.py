"""
TALL-Detect Ingestion Module
Reads logs from raw/ folder and structures them into Python objects
"""

import json
import os
from typing import List, Dict, Union
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime


@dataclass
class LogEntry:
    """Represents a single log entry with metadata"""
    content: str
    source: str  # "bgl", "hdfs", "openstack", "cloudtrail"
    timestamp: Union[str, datetime] = None
    original_order: int = None
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class LogReader:
    """Read logs from raw/ folder while preserving order and structure"""
    
    def __init__(self, raw_data_path: str, config: Dict = None):
        self.raw_data_path = Path(raw_data_path)
        self.config = config or {}
        self.logs: List[LogEntry] = []
        self.log_count = 0
    
    def read_all(self) -> List[LogEntry]:
        """Read all logs from raw/ folder"""
        self._read_system_logs()
        self._read_application_logs()
        self._read_cloud_logs()
        
        # Global Time Alignment (Sorting)
        if self.config.get("ingestion", {}).get("global_sort", False):
            # Sort by timestamp, putting None timestamps last
            self.logs.sort(key=lambda x: (x.timestamp.timestamp() if isinstance(x.timestamp, datetime) else float('inf')))
            
        return self.logs
    
    def _read_system_logs(self):
        """Read BGL and HDFS logs from system/"""
        system_path = self.raw_data_path / "system"
        
        # Read BGL logs
        bgl_file = system_path / "bgl.log"
        if bgl_file.exists():
            with open(bgl_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ts = self._extract_timestamp(line)
                        log_entry = LogEntry(
                            content=line,
                            source="bgl",
                            timestamp=ts,
                            original_order=self.log_count,
                            metadata={"system_type": "hpc", "file": "bgl.log"}
                        )
                        self.logs.append(log_entry)
                        self.log_count += 1
        
        # Read HDFS logs
        hdfs_file = system_path / "hdfs.log"
        if hdfs_file.exists():
            with open(hdfs_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ts = self._extract_timestamp(line)
                        log_entry = LogEntry(
                            content=line,
                            source="hdfs",
                            timestamp=ts,
                            original_order=self.log_count,
                            metadata={"system_type": "distributed_fs", "file": "hdfs.log"}
                        )
                        self.logs.append(log_entry)
                        self.log_count += 1
    
    def _read_application_logs(self):
        """Read OpenStack logs from application/"""
        app_path = self.raw_data_path / "application"
        
        openstack_file = app_path / "openstack.log"
        if openstack_file.exists():
            with open(openstack_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ts = self._extract_timestamp(line)
                        log_entry = LogEntry(
                            content=line,
                            source="openstack",
                            timestamp=ts,
                            original_order=self.log_count,
                            metadata={"system_type": "cloud_platform", "file": "openstack.log"}
                        )
                        self.logs.append(log_entry)
                        self.log_count += 1
    
    def _read_cloud_logs(self):
        """Read CloudTrail JSON logs from cloud/"""
        cloud_path = self.raw_data_path / "cloud"
        
        cloudtrail_file = cloud_path / "cloudtrail.jsonl"
        if cloudtrail_file.exists():
            with open(cloudtrail_file, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            json_obj = json.loads(line)
                            # Extract timestamp from JSON
                            event_time = json_obj.get("eventTime", "")
                            ts = None
                            if event_time:
                                try:
                                    ts = datetime.fromisoformat(event_time.replace('Z', '+00:00'))
                                except:
                                    pass
                                    
                            log_entry = LogEntry(
                                content=line,  # Keep raw JSON
                                source="cloudtrail",
                                timestamp=ts,
                                original_order=self.log_count,
                                metadata={
                                    "system_type": "cloud_audit",
                                    "file": "cloudtrail.jsonl",
                                    "event_name": json_obj.get("eventName", ""),
                                    "event_source": json_obj.get("eventSource", ""),
                                    "user": json_obj.get("userIdentity", {}).get("userName", ""),
                                }
                            )
                            self.logs.append(log_entry)
                            self.log_count += 1
                        except json.JSONDecodeError:
                            # Skip malformed JSON lines
                            continue
    
    def _extract_timestamp(self, content: str) -> Union[datetime, None]:
        """Extract timestamp from common log formats"""
        import re
        
        # ISO format: 2024-01-15 10:30:45 or 2024-01-15T10:30:45
        iso_pattern = r'(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})'
        match = re.search(iso_pattern, content)
        if match:
            try:
                return datetime.fromisoformat(match.group(1).replace(' ', 'T'))
            except:
                pass
        
        # BGL format: 2005-06-03-15.42.50.363779
        bgl_pattern = r'(\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2})'
        match = re.search(bgl_pattern, content)
        if match:
            try:
                return datetime.strptime(match.group(1), "%Y-%m-%d-%H.%M.%S")
            except:
                pass
                
        # Unix timestamp (start of line for BGL sometimes)
        unix_pattern = r'^(\d{10})' 
        match = re.search(unix_pattern, content)
        if match:
            try:
                return datetime.fromtimestamp(int(match.group(1)))
            except:
                pass
                
        return None

    def get_logs_by_source(self, source: str) -> List[LogEntry]:
        """Get logs filtered by source"""
        return [log for log in self.logs if log.source == source]
    
    def get_batch(self, batch_size: int):
        """Generator for batches of logs"""
        for i in range(0, len(self.logs), batch_size):
            yield self.logs[i:i + batch_size]
    
    def summary(self) -> Dict:
        """Return summary statistics"""
        sources = {}
        for log in self.logs:
            sources[log.source] = sources.get(log.source, 0) + 1
        
        return {
            "total_logs": len(self.logs),
            "by_source": sources,
            "files_read": {
                "bgl": "system/bgl.log",
                "hdfs": "system/hdfs.log",
                "openstack": "application/openstack.log",
                "cloudtrail": "cloud/cloudtrail.jsonl"
            }
        }


def read_raw_logs(raw_data_path: str, config: Dict = None) -> List[LogEntry]:
    """Convenience function to read all raw logs"""
    reader = LogReader(raw_data_path, config)
    return reader.read_all()


if __name__ == "__main__":
    # Demo: read logs
    reader = LogReader("1_data/raw", {"ingestion": {"global_sort": True}})
    logs = reader.read_all()
    print(f"✓ Loaded {len(logs)} logs")
    print(f"Summary: {reader.summary()}")
    
    if logs:
        print(f"First log time: {logs[0].timestamp}")
        print(f"Last log time: {logs[-1].timestamp}")
