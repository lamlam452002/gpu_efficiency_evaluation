"""
GPU Profiling Exporter — Prometheus Metrics Server
====================================================

Exposes GPU efficiency metrics (CEI, MEI, pipe utilization, memory, cost)
as Prometheus Gauges via HTTP endpoint at /metrics.

Architecture:
    MetricsCollector → EfficiencyEngine → GPUProfilingExporter → Prometheus
"""

import time
import signal
import logging
import threading
from typing import List, Optional, Dict

from prometheus_client import Gauge, start_http_server

from efficiency_engine import EfficiencyEngine, EfficiencyResult

logger = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# Prometheus Gauge Definitions
# ═════════════════════════════════════════════════════════════════════════════

_LBL = ["gpu_index", "gpu_name"]

# CEI
GPU_CEI = Gauge("gpu_cei", "Compute Efficiency Index", _LBL)
GPU_CEI_MAX = Gauge("gpu_cei_max", "Theoretical max CEI", _LBL)
GPU_CEI_NORM = Gauge("gpu_cei_normalized", "CEI / CEI_max (0-1)", _LBL)
GPU_PERF_TFLOPS = Gauge("gpu_performance_tflops", "Weighted Performance TFLOPS", _LBL)
GPU_PEAK_TFLOPS = Gauge("gpu_peak_tflops", "Peak theoretical TFLOPS", _LBL)

# Compute pipes
GPU_SM_ACTIVE = Gauge("gpu_sm_active_pct", "SM Active %", _LBL)
GPU_SM_OCCUPANCY = Gauge("gpu_sm_occupancy_pct", "SM Occupancy %", _LBL)
GPU_PIPE_IMMA = Gauge("gpu_pipe_tensor_imma_pct", "Tensor INT8 pipe %", _LBL)
GPU_PIPE_HMMA = Gauge("gpu_pipe_tensor_hmma_pct", "Tensor FP16 pipe %", _LBL)
GPU_PIPE_FP16 = Gauge("gpu_pipe_fp16_pct", "CUDA FP16 pipe %", _LBL)
GPU_PIPE_FP32 = Gauge("gpu_pipe_fp32_pct", "CUDA FP32 pipe %", _LBL)
GPU_PIPE_FP64 = Gauge("gpu_pipe_fp64_pct", "CUDA FP64 pipe %", _LBL)

# MEI
GPU_MEI = Gauge("gpu_mei", "Memory Efficiency Index", _LBL)
GPU_MEI_MAX = Gauge("gpu_mei_max", "Theoretical max MEI", _LBL)
GPU_MEI_NORM = Gauge("gpu_mei_normalized", "MEI / MEI_max (0-1)", _LBL)
GPU_MEM_THRU = Gauge("gpu_memory_throughput_gbs", "Memory throughput GB/s", _LBL)
GPU_PEAK_BW = Gauge("gpu_peak_hbm_bw_gbs", "Peak HBM bandwidth GB/s", _LBL)
GPU_BW_UTIL = Gauge("gpu_bandwidth_utilization", "BW utilization (0-1)", _LBL)
GPU_VRAM_UTIL = Gauge("gpu_vram_utilization", "VRAM utilization (0-1)", _LBL)
GPU_VRAM_USED = Gauge("gpu_vram_used_gb", "VRAM used GB", _LBL)
GPU_VRAM_TOTAL = Gauge("gpu_vram_total_gb", "VRAM total GB", _LBL)
GPU_DRAM_ACT = Gauge("gpu_dram_active_pct", "DRAM active %", _LBL)

# Hardware
GPU_COST = Gauge("gpu_cost_per_hour", "GPU cost $/hr", _LBL)
GPU_TEMP = Gauge("gpu_temperature_celsius", "GPU temp °C", _LBL)
GPU_POWER = Gauge("gpu_power_draw_watts", "GPU power W", _LBL)
GPU_PCIE_TX = Gauge("gpu_pcie_tx_gbs", "PCIe TX GB/s", _LBL)
GPU_PCIE_RX = Gauge("gpu_pcie_rx_gbs", "PCIe RX GB/s", _LBL)


# ═════════════════════════════════════════════════════════════════════════════
# Exporter
# ═════════════════════════════════════════════════════════════════════════════

class GPUProfilingExporter:
    """
    Wraps EfficiencyEngine instances and maps results to Prometheus Gauges.
    """

    def __init__(self, gpu_indices: List[int], port: int = 9401,
                 sampling_interval: int = 1, cost_per_hour: Optional[float] = None):
        self.port = port
        self.sampling_interval = sampling_interval
        self._engines: List[EfficiencyEngine] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None

        for idx in gpu_indices:
            eng = EfficiencyEngine(idx, cost_per_hour, sampling_interval)
            if eng.initialize():
                self._engines.append(eng)
                logger.info(f"Engine ready: GPU {idx} ({eng.gpu_name})")
            else:
                logger.error(f"Failed to init GPU {idx}")

        if not self._engines:
            raise RuntimeError("No GPUs could be initialized.")

        # Set static gauges
        for e in self._engines:
            lbl = self._lbl(e)
            GPU_PEAK_TFLOPS.labels(**lbl).set(e.peak_tensor_fp16_tflops or e.peak_fp16_tflops)
            GPU_PEAK_BW.labels(**lbl).set(e.peak_hbm_bw_gbs)
            GPU_VRAM_TOTAL.labels(**lbl).set(e._collector.fb_total_bytes / (1024 ** 3))

    @staticmethod
    def _lbl(engine: EfficiencyEngine) -> Dict[str, str]:
        return {"gpu_index": str(engine.gpu_index), "gpu_name": engine.gpu_name}

    def _update(self, eng: EfficiencyEngine, r: EfficiencyResult):
        """Map EfficiencyResult → Prometheus Gauges."""
        lbl = self._lbl(eng)

        # CEI
        GPU_CEI.labels(**lbl).set(r.cei)
        GPU_CEI_MAX.labels(**lbl).set(r.cei_max)
        GPU_CEI_NORM.labels(**lbl).set(r.cei_normalized)
        GPU_PERF_TFLOPS.labels(**lbl).set(r.performance_tflops)
        GPU_SM_ACTIVE.labels(**lbl).set(r.sm_active_pct)
        GPU_SM_OCCUPANCY.labels(**lbl).set(r.sm_occupancy_pct)
        GPU_PIPE_IMMA.labels(**lbl).set(r.tensor_imma_pct)
        GPU_PIPE_HMMA.labels(**lbl).set(r.tensor_hmma_pct)
        GPU_PIPE_FP16.labels(**lbl).set(r.fp16_pct)
        GPU_PIPE_FP32.labels(**lbl).set(r.fp32_pct)
        GPU_PIPE_FP64.labels(**lbl).set(r.fp64_pct)

        # MEI
        GPU_MEI.labels(**lbl).set(r.mei)
        GPU_MEI_MAX.labels(**lbl).set(r.mei_max)
        GPU_MEI_NORM.labels(**lbl).set(r.mei_normalized)
        GPU_MEM_THRU.labels(**lbl).set(r.memory_throughput_gbs)
        GPU_BW_UTIL.labels(**lbl).set(r.bw_utilization)
        GPU_VRAM_UTIL.labels(**lbl).set(r.vram_utilization)
        GPU_VRAM_USED.labels(**lbl).set(r.vram_used_gb)
        GPU_VRAM_TOTAL.labels(**lbl).set(r.vram_total_gb)
        GPU_DRAM_ACT.labels(**lbl).set(r.dram_active_pct)

        # Hardware
        GPU_COST.labels(**lbl).set(r.cost_per_hour)
        GPU_TEMP.labels(**lbl).set(r.temperature_c)
        GPU_POWER.labels(**lbl).set(r.power_draw_w)
        GPU_PCIE_TX.labels(**lbl).set(r.pcie_tx_gbs)
        GPU_PCIE_RX.labels(**lbl).set(r.pcie_rx_gbs)

    def _update_loop(self):
        while self._running:
            for eng in self._engines:
                r = eng.get_latest()
                if r:
                    self._update(eng, r)
            time.sleep(self.sampling_interval)

    def serve(self):
        """Start HTTP server and block until SIGINT/SIGTERM."""
        for e in self._engines:
            e.start()

        start_http_server(self.port)

        gpu_list = ", ".join(f"GPU {e.gpu_index} ({e.gpu_name})" for e in self._engines)
        src = self._engines[0]._collector.data_source.value
        print(f"""
\033[1m\033[96m╔══════════════════════════════════════════════════════════════╗
║           GPU PROFILING EXPORTER (Prometheus)                ║
╚══════════════════════════════════════════════════════════════╝\033[0m

  \033[1mEndpoint:\033[0m     http://0.0.0.0:{self.port}/metrics
  \033[1mGPU(s):\033[0m       {gpu_list}
  \033[1mSampling:\033[0m     every {self.sampling_interval}s
  \033[1mData Source:\033[0m  {src}

  \033[92m✓ Exporter is running. Press Ctrl+C to stop.\033[0m
""")

        self._running = True
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()

        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        stop.wait()
        self.shutdown()

    def shutdown(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        for e in self._engines:
            e.cleanup()
        print("\033[92m✓ Exporter stopped.\033[0m")
