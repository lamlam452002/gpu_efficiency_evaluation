"""
Metrics Collector
=================

Collects raw GPU metrics from DCGM Exporter (HTTP).
Returns structured RawMetrics dataclass — no efficiency computation here.
"""

import time
import logging
import urllib.request
import urllib.error
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple

from gpu_specs import GPUSpecDatabase

logger = logging.getLogger(__name__)


class DataSource(Enum):
    DCGM_PROFILING = "dcgm_exporter_profiling"
    ESTIMATED = "estimated"


@dataclass
class ComputeMetrics:
    """Raw compute pipe activity ratios (0.0-1.0)."""
    sm_active: float = 0.0
    pipe_tensor_active: float = 0.0
    pipe_fp16: float = 0.0
    pipe_fp32: float = 0.0
    pipe_fp64: float = 0.0
    gpu_utilization: float = 0.0


@dataclass
class MemoryMetrics:
    """Raw memory metrics."""
    dram_active: float = 0.0
    fb_used_bytes: int = 0
    fb_total_bytes: int = 0
    mem_copy_util: float = 0.0


@dataclass
class HardwareMetrics:
    """Instantaneous hardware telemetry."""
    temperature_c: int = 0
    power_draw_w: float = 0.0


@dataclass
class RawMetrics:
    """Complete raw sample from a single GPU."""
    timestamp: float = 0.0
    gpu_index: int = 0
    data_source: DataSource = DataSource.ESTIMATED
    compute: ComputeMetrics = field(default_factory=ComputeMetrics)
    memory: MemoryMetrics = field(default_factory=MemoryMetrics)
    hardware: HardwareMetrics = field(default_factory=HardwareMetrics)


class MetricsCollector:
    """Collects raw GPU metrics. Must use DCGM Profiling Exporter."""

    import os
    DCGM_URL = os.getenv("DCGM_EXPORTER_URL", "http://10.105.61.250:9400/metrics")

    def __init__(self, gpu_index: int = 0):
        self.gpu_index = gpu_index
        self.gpu_name: str = ""
        self.fb_total_bytes: int = 0
        self._data_source = DataSource.ESTIMATED

    def initialize(self) -> bool:
        """Detect and verify DCGM Profiling Exporter data source."""
        try:
            metrics, labels = self._fetch_dcgm_with_labels()
            if not metrics:
                logger.error(f"Cannot initialize: DCGM Exporter at {self.DCGM_URL} is not responding.")
                return False

            # Extract GPU name from labels (try modelName first for the actual GPU model)
            if "modelName" in labels:
                self.gpu_name = labels["modelName"]
            elif "model_name" in labels:
                self.gpu_name = labels["model_name"]
            elif "device" in labels:
                self.gpu_name = labels["device"]
            else:
                self.gpu_name = "Unknown GPU"
                logger.warning(f"Could not find 'device' or 'modelName' label in DCGM metrics for GPU {self.gpu_index}.")

            # Set fb_total_bytes from DCGM metrics or fallback to spec database
            if "DCGM_FI_DEV_FB_USED" in metrics and "DCGM_FI_DEV_FB_FREE" in metrics:
                self.fb_total_bytes = (int(metrics["DCGM_FI_DEV_FB_USED"]) + int(metrics["DCGM_FI_DEV_FB_FREE"])) * 1024 * 1024
            else:
                spec = GPUSpecDatabase.lookup(self.gpu_name)
                if spec:
                    self.fb_total_bytes = spec.vram_gb * 1024 * 1024 * 1024
                else:
                    self.fb_total_bytes = 0

            # Verify that this is indeed DCGM Profiling Exporter
            if not any(k.startswith("DCGM_FI_PROF_PIPE_") for k in metrics):
                logger.error(
                    f"GPU {self.gpu_index}: DCGM Exporter is running but does not expose profiling metrics. "
                    "Ensure DCGM Profiling Exporter is active."
                )
                return False

            self._data_source = DataSource.DCGM_PROFILING
            logger.info(f"GPU {self.gpu_index}: {self.gpu_name} | source={self._data_source.value} | VRAM={self.fb_total_bytes / (1024**3):.2f} GB")
            return True
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    @property
    def data_source(self) -> DataSource:
        return self._data_source

    def _fetch_dcgm_with_labels(self) -> Tuple[Dict[str, float], Dict[str, str]]:
        """Scrape DCGM exporter and return metrics and labels for the configured gpu_index."""
        try:
            with urllib.request.urlopen(
                urllib.request.Request(self.DCGM_URL), timeout=2.0
            ) as resp:
                content = resp.read().decode('utf-8')
        except Exception:
            return {}, {}

        metrics: Dict[str, float] = {}
        labels: Dict[str, str] = {}
        gpu_tag = f'gpu="{self.gpu_index}"'
        label_pattern = re.compile(r'(\w+)="([^"]*)"')

        for line in content.splitlines():
            if not line or line[0] == '#' or gpu_tag not in line:
                continue
            b1, b2 = line.find('{'), line.rfind('}')
            if b1 == -1 or b2 == -1 or b2 >= len(line) - 1:
                continue
            try:
                metric_name = line[:b1]
                value = float(line[b2 + 1:].split()[0])
                metrics[metric_name] = value

                # Parse labels from the first matching line
                if not labels:
                    label_str = line[b1 + 1:b2]
                    for match in label_pattern.finditer(label_str):
                        labels[match.group(1)] = match.group(2)
            except (ValueError, IndexError):
                pass
        return metrics, labels

    def _fetch_dcgm(self) -> Dict[str, float]:
        """Scrape DCGM exporter, filtered by gpu_index."""
        metrics, _ = self._fetch_dcgm_with_labels()
        return metrics

    def collect(self) -> RawMetrics:
        """Collect a single raw sample from the DCGM Profiling Exporter."""
        return self._collect_dcgm()

    def _collect_dcgm(self) -> RawMetrics:
        data = self._fetch_dcgm()
        if not data:
            raise RuntimeError(f"Failed to fetch metrics from DCGM Exporter at {self.DCGM_URL}")

        raw = RawMetrics(timestamp=time.time(), gpu_index=self.gpu_index,
                         data_source=self._data_source)
        c = raw.compute
        c.sm_active = data.get("DCGM_FI_PROF_SM_ACTIVE", 0.0)
        c.pipe_tensor_active = data.get("DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", 0.0)
        c.pipe_fp16 = data.get("DCGM_FI_PROF_PIPE_FP16_ACTIVE", 0.0)
        c.pipe_fp32 = data.get("DCGM_FI_PROF_PIPE_FP32_ACTIVE", 0.0)
        c.pipe_fp64 = data.get("DCGM_FI_PROF_PIPE_FP64_ACTIVE", 0.0)
        if c.sm_active == 0.0 and "DCGM_FI_DEV_GPU_UTIL" in data:
            c.gpu_utilization = data["DCGM_FI_DEV_GPU_UTIL"] / 100.0

        m = raw.memory
        m.dram_active = data.get("DCGM_FI_PROF_DRAM_ACTIVE", 0.0)
        if m.dram_active == 0.0 and "DCGM_FI_DEV_MEM_COPY_UTIL" in data:
            m.mem_copy_util = data["DCGM_FI_DEV_MEM_COPY_UTIL"] / 100.0

        if "DCGM_FI_DEV_FB_USED" in data:
            m.fb_used_bytes = int(data["DCGM_FI_DEV_FB_USED"]) * 1024 * 1024
        
        if "DCGM_FI_DEV_FB_FREE" in data and "DCGM_FI_DEV_FB_USED" in data:
            m.fb_total_bytes = (int(data["DCGM_FI_DEV_FB_USED"]) + int(data["DCGM_FI_DEV_FB_FREE"])) * 1024 * 1024
        else:
            m.fb_total_bytes = self.fb_total_bytes



        if "DCGM_FI_DEV_GPU_TEMP" in data:
            raw.hardware.temperature_c = int(data["DCGM_FI_DEV_GPU_TEMP"])
        if "DCGM_FI_DEV_POWER_USAGE" in data:
            raw.hardware.power_draw_w = float(data["DCGM_FI_DEV_POWER_USAGE"])

        return raw
