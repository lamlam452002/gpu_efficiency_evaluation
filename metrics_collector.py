"""
Metrics Collector
=================

Collects raw GPU metrics from DCGM Exporter (HTTP) or PyNVML (local).
Returns structured RawMetrics dataclass — no efficiency computation here.
"""

import time
import logging
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict

logger = logging.getLogger(__name__)


class DataSource(Enum):
    DCGM_PROFILING = "dcgm_exporter_profiling"
    DCGM_BASIC = "dcgm_exporter_basic"
    PYNVML = "pynvml"
    ESTIMATED = "estimated"


@dataclass
class ComputeMetrics:
    """Raw compute pipe activity ratios (0.0-1.0)."""
    sm_active: float = 0.0
    sm_occupancy: float = 0.0
    pipe_tensor_imma: float = 0.0
    pipe_tensor_hmma: float = 0.0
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
    pcie_tx_bytes: int = 0
    pcie_rx_bytes: int = 0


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
    """Collects raw GPU metrics. Priority: DCGM profiling > DCGM basic > PyNVML."""

    DCGM_URL = "http://localhost:9400/metrics"

    def __init__(self, gpu_index: int = 0):
        self.gpu_index = gpu_index
        self.gpu_name: str = ""
        self.fb_total_bytes: int = 0
        self._nvml_handle = None
        self._data_source = DataSource.ESTIMATED

    def initialize(self) -> bool:
        """Initialize NVML handle and detect best data source."""
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            name_raw = pynvml.nvmlDeviceGetName(self._nvml_handle)
            self.gpu_name = name_raw.decode('utf-8') if isinstance(name_raw, bytes) else name_raw
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            self.fb_total_bytes = mem.total
            self._detect_data_source()
            logger.info(f"GPU {self.gpu_index}: {self.gpu_name} | source={self._data_source.value}")
            return True
        except ImportError:
            logger.error("pynvml not installed. pip install nvidia-ml-py")
            return False
        except Exception as e:
            logger.error(f"NVML init failed: {e}")
            return False

    @property
    def data_source(self) -> DataSource:
        return self._data_source

    def _detect_data_source(self) -> None:
        metrics = self._fetch_dcgm()
        if not metrics:
            self._data_source = DataSource.PYNVML
        elif any(k.startswith("DCGM_FI_PROF_PIPE_") for k in metrics):
            self._data_source = DataSource.DCGM_PROFILING
        else:
            self._data_source = DataSource.DCGM_BASIC

    def _fetch_dcgm(self) -> Dict[str, float]:
        """Scrape DCGM exporter, filtered by gpu_index."""
        try:
            with urllib.request.urlopen(
                urllib.request.Request(self.DCGM_URL), timeout=1.0
            ) as resp:
                content = resp.read().decode('utf-8')
        except Exception:
            return {}

        metrics: Dict[str, float] = {}
        gpu_tag = f'gpu="{self.gpu_index}"'
        for line in content.splitlines():
            if not line or line[0] == '#' or gpu_tag not in line:
                continue
            b1, b2 = line.find('{'), line.rfind('}')
            if b1 == -1 or b2 == -1 or b2 >= len(line) - 1:
                continue
            try:
                metrics[line[:b1]] = float(line[b2 + 1:].split()[0])
            except (ValueError, IndexError):
                pass
        return metrics

    def collect(self) -> RawMetrics:
        """Collect a single raw sample from the best available source."""
        if self._data_source in (DataSource.DCGM_PROFILING, DataSource.DCGM_BASIC):
            return self._collect_dcgm()
        return self._collect_pynvml()

    def _collect_dcgm(self) -> RawMetrics:
        data = self._fetch_dcgm()
        if not data:
            return self._collect_pynvml()

        raw = RawMetrics(timestamp=time.time(), gpu_index=self.gpu_index,
                         data_source=self._data_source)
        c = raw.compute
        c.sm_active = data.get("DCGM_FI_PROF_SM_ACTIVE", 0.0)
        c.sm_occupancy = data.get("DCGM_FI_PROF_SM_OCCUPANCY", 0.0)
        c.pipe_tensor_imma = data.get("DCGM_FI_PROF_PIPE_TENSOR_IMMA_ACTIVE", 0.0)
        c.pipe_tensor_hmma = data.get("DCGM_FI_PROF_PIPE_TENSOR_HMMA_ACTIVE",
                                      data.get("DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", 0.0))
        c.pipe_fp16 = data.get("DCGM_FI_PROF_PIPE_FP16_ACTIVE", 0.0)
        c.pipe_fp32 = data.get("DCGM_FI_PROF_PIPE_FP32_ACTIVE", 0.0)
        c.pipe_fp64 = data.get("DCGM_FI_PROF_PIPE_FP64_ACTIVE", 0.0)
        if c.sm_active == 0.0 and "DCGM_FI_DEV_GPU_UTIL" in data:
            c.gpu_utilization = data["DCGM_FI_DEV_GPU_UTIL"] / 100.0

        m = raw.memory
        m.dram_active = data.get("DCGM_FI_PROF_DRAM_ACTIVE", 0.0)
        if m.dram_active == 0.0 and "DCGM_FI_DEV_MEM_COPY_UTIL" in data:
            m.mem_copy_util = data["DCGM_FI_DEV_MEM_COPY_UTIL"] / 100.0

        raw.hardware.pcie_tx_bytes = int(data.get("DCGM_FI_PROF_PCIE_TX_BYTES", 0))
        raw.hardware.pcie_rx_bytes = int(data.get("DCGM_FI_PROF_PCIE_RX_BYTES", 0))

        self._fill_nvml(raw, data)
        return raw

    def _collect_pynvml(self) -> RawMetrics:
        import pynvml
        raw = RawMetrics(timestamp=time.time(), gpu_index=self.gpu_index,
                         data_source=DataSource.PYNVML)
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
            raw.compute.gpu_utilization = util.gpu / 100.0
            raw.memory.mem_copy_util = util.memory / 100.0
        except Exception as e:
            logger.error(f"NVML utilization read failed: {e}")
        self._fill_nvml(raw, {})
        return raw

    def _fill_nvml(self, raw: RawMetrics, dcgm: Dict[str, float]) -> None:
        """Fill VRAM, temperature, power from NVML with DCGM fallback."""
        try:
            import pynvml
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            raw.memory.fb_used_bytes = mem.used
            raw.memory.fb_total_bytes = mem.total
            raw.hardware.temperature_c = pynvml.nvmlDeviceGetTemperature(
                self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
            raw.hardware.power_draw_w = pynvml.nvmlDeviceGetPowerUsage(
                self._nvml_handle) / 1000.0
        except Exception:
            if "DCGM_FI_DEV_FB_USED" in dcgm:
                raw.memory.fb_used_bytes = int(dcgm["DCGM_FI_DEV_FB_USED"]) * 1024 * 1024
            raw.memory.fb_total_bytes = raw.memory.fb_total_bytes or self.fb_total_bytes
            if "DCGM_FI_DEV_GPU_TEMP" in dcgm:
                raw.hardware.temperature_c = int(dcgm["DCGM_FI_DEV_GPU_TEMP"])
            if "DCGM_FI_DEV_POWER_USAGE" in dcgm:
                raw.hardware.power_draw_w = float(dcgm["DCGM_FI_DEV_POWER_USAGE"])
