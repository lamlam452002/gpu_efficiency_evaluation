"""
Efficiency Engine
=================

Core computation engine for GPU efficiency indices (CEI, MEI).
Wraps MetricsCollector with async sampling and produces EfficiencyResult.

Formulas:
    CEI = (Performance × Utilization) / GPU_cost
    MEI = (Memory_Throughput × BW_Utilization × VRAM_Utilization) / GPU_cost
"""

import time
import logging
import threading
from dataclasses import dataclass
from typing import Optional

from gpu_specs import GPUSpec, GPUSpecDatabase
from metrics_collector import MetricsCollector, RawMetrics, DataSource

logger = logging.getLogger(__name__)


@dataclass
class EfficiencyResult:
    """Computed efficiency metrics for a single sample."""
    timestamp: float = 0.0
    gpu_index: int = 0
    gpu_name: str = ""
    data_source: DataSource = DataSource.ESTIMATED

    # Compute pipe activities (percentage 0-100)
    sm_active_pct: float = 0.0
    tensor_active_pct: float = 0.0
    fp16_pct: float = 0.0
    fp32_pct: float = 0.0
    fp64_pct: float = 0.0

    # CEI
    performance_tflops: float = 0.0
    cei: float = 0.0

    # MEI
    dram_active_pct: float = 0.0
    memory_throughput_gbs: float = 0.0
    bw_utilization: float = 0.0
    vram_utilization: float = 0.0
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    mei: float = 0.0

    @property
    def oge(self) -> float:
        """Overall GPU Efficiency (CEI * MEI)"""
        return self.cei * self.mei

    # Cost & hardware
    cost_per_hour: float = 0.0
    temperature_c: int = 0
    power_draw_w: float = 0.0



class EfficiencyEngine:
    """
    Async GPU efficiency engine.

    Lifecycle: initialize() → start() → get_latest() → stop()
    """

    def __init__(self, gpu_index: int = 0, cost_per_hour: Optional[float] = None,
                 sampling_interval: int = 1):
        self.gpu_index = gpu_index
        self.sampling_interval = max(1, sampling_interval)
        self._custom_cost = cost_per_hour

        # Populated on initialize()
        self.gpu_name: str = ""
        self.gpu_spec: Optional[GPUSpec] = None
        self._collector = MetricsCollector(gpu_index)

        # Peak specs
        self.peak_tensor_int8_tops: float = 0.0
        self.peak_tensor_tflops: float = 0.0
        self.peak_fp16_tflops: float = 0.0
        self.peak_fp32_tflops: float = 0.0
        self.peak_fp64_tflops: float = 0.0
        self.peak_hbm_bw_gbs: float = 0.0

        # Cost model
        self.cost_per_hour: float = 0.0
        self.depreciation_per_hour: float = 0.0
        self.electricity_cost_per_kwh: float = 0.12

        # Async state
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest: Optional[EfficiencyResult] = None
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize collector and load GPU specs."""
        if not self._collector.initialize():
            return False

        self.gpu_name = self._collector.gpu_name
        self.gpu_spec = GPUSpecDatabase.lookup(self.gpu_name)

        if self.gpu_spec:
            s = self.gpu_spec
            self.peak_tensor_int8_tops = s.peak_tensor_int8_tops
            self.peak_tensor_tflops = s.peak_tensor_tflops
            self.peak_fp16_tflops = s.peak_fp16_tflops
            self.peak_fp32_tflops = s.peak_fp32_tflops
            self.peak_fp64_tflops = s.peak_fp64_tflops
            self.peak_hbm_bw_gbs = s.peak_hbm_bw_gbs
            self.depreciation_per_hour = s.depreciation_per_hour
            self.electricity_cost_per_kwh = s.electricity_cost_per_kwh
            self.cost_per_hour = self._custom_cost or s.default_cost_per_hour

        # Prefetch one sample
        self._latest = self._sample_once()
        self._initialized = True
        return True

    # ── CEI / MEI Computation ────────────────────────────────────────────

    def _compute(self, raw: RawMetrics) -> EfficiencyResult:
        """
        CEI = (Performance × Utilization) / GPU_cost
        MEI = (Memory_Throughput × BW_Util × VRAM_Util) / GPU_cost
        """
        r = EfficiencyResult(
            timestamp=raw.timestamp,
            gpu_index=raw.gpu_index,
            gpu_name=self.gpu_name,
            data_source=raw.data_source,
            temperature_c=raw.hardware.temperature_c,
            power_draw_w=raw.hardware.power_draw_w,
        )

        # ── Cost model ──────────────────────────────────────────────────
        if self._custom_cost is not None:
            r.cost_per_hour = self._custom_cost
        elif self.depreciation_per_hour > 0:
            r.cost_per_hour = (self.depreciation_per_hour
                               + (raw.hardware.power_draw_w / 1000.0)
                               * self.electricity_cost_per_kwh)
        else:
            r.cost_per_hour = self.cost_per_hour

        # ── Pipe activities (convert ratio→pct for display) ──────────
        c = raw.compute
        r.sm_active_pct = (c.sm_active if c.sm_active > 0 else c.gpu_utilization) * 100.0
        r.tensor_active_pct = c.pipe_tensor_active * 100.0
        r.fp16_pct = c.pipe_fp16 * 100.0
        r.fp32_pct = c.pipe_fp32 * 100.0
        r.fp64_pct = c.pipe_fp64 * 100.0

        # ── CEI ──────────────────────────────────────────────────────
        # Performance = Σ (pipe_activity_ratio × Peak_capability)
        performance = (
            c.pipe_tensor_active * self.peak_tensor_tflops
            + c.pipe_fp16 * self.peak_fp16_tflops
            + c.pipe_fp32 * self.peak_fp32_tflops
            + c.pipe_fp64 * self.peak_fp64_tflops
        )
        # Fallback if no pipe data
        if performance == 0.0 and c.gpu_utilization > 0:
            performance = c.gpu_utilization * (
                self.peak_tensor_tflops
                + self.peak_fp16_tflops
                + self.peak_fp32_tflops
                + self.peak_fp64_tflops
            )

        utilization = c.sm_active if c.sm_active > 0 else c.gpu_utilization
        r.performance_tflops = performance

        if r.cost_per_hour > 0:
            r.cei = (performance * utilization) / r.cost_per_hour

        # ── MEI ──────────────────────────────────────────────────────
        bw_util = raw.memory.dram_active or raw.memory.mem_copy_util
        r.bw_utilization = bw_util
        r.dram_active_pct = bw_util * 100.0
        r.memory_throughput_gbs = bw_util * self.peak_hbm_bw_gbs

        fb_total = raw.memory.fb_total_bytes or self._collector.fb_total_bytes
        r.vram_total_gb = fb_total / (1024 ** 3) if fb_total else 0.0
        r.vram_used_gb = raw.memory.fb_used_bytes / (1024 ** 3)
        r.vram_utilization = (raw.memory.fb_used_bytes / fb_total) if fb_total else 0.0

        if r.cost_per_hour > 0:
            r.mei = (r.memory_throughput_gbs * r.vram_utilization) / r.cost_per_hour

        return r

    # ── Async Sampling ───────────────────────────────────────────────────

    def _sample_once(self) -> EfficiencyResult:
        return self._compute(self._collector.collect())

    def _loop(self):
        while self._running:
            t0 = time.time()
            result = self._sample_once()
            with self._lock:
                self._latest = result
            sleep = max(0, self.sampling_interval - (time.time() - t0))
            if sleep > 0 and self._running:
                time.sleep(sleep)

    def start(self):
        """Start async sampling thread."""
        if self._running:
            return
        if not self._initialized and not self.initialize():
            logger.error("Cannot start: initialization failed")
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"Engine started for GPU {self.gpu_index}")

    def get_latest(self) -> Optional[EfficiencyResult]:
        """Get the most recent EfficiencyResult (non-blocking)."""
        with self._lock:
            return self._latest

    def stop(self):
        """Stop async sampling."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def cleanup(self):
        self.stop()
