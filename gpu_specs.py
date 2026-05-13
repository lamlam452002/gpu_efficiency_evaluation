"""
GPU Specifications Database
===========================

Static lookup table mapping GPU model names (as reported by NVML) to their
theoretical peak hardware specifications for CEI/MEI calculations.
"""

from dataclasses import dataclass
from typing import Optional, Dict, List
import re
import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GPUSpec:
    """Immutable specification for a single GPU model."""
    name: str
    # Compute peaks
    peak_tensor_int8_tops: float = 0.0
    peak_tensor_fp16_tflops: float = 0.0
    peak_fp16_tflops: float = 0.0
    peak_fp32_tflops: float = 0.0
    peak_fp64_tflops: float = 0.0
    # Memory
    peak_hbm_bw_gbs: float = 0.0
    vram_gb: int = 0
    # Cost model
    default_cost_per_hour: float = 0.0
    depreciation_per_hour: float = 0.0
    electricity_cost_per_kwh: float = 0.12


class GPUSpecDatabase:
    """Database for looking up static GPU specifications by NVML device name."""

    _TABLE: Dict[str, GPUSpec] = {
        # --- Hopper ---
        "h100 sxm": GPUSpec(
            name="NVIDIA H100 SXM",
            peak_tensor_int8_tops=3958.0, peak_tensor_fp16_tflops=1979.0,
            peak_fp16_tflops=1979.0, peak_fp32_tflops=66.9, peak_fp64_tflops=33.5,
            peak_hbm_bw_gbs=3350.0, vram_gb=80, default_cost_per_hour=5.00,
        ),
        "h100 pcie": GPUSpec(
            name="NVIDIA H100 PCIe",
            peak_tensor_int8_tops=3026.0, peak_tensor_fp16_tflops=1513.0,
            peak_fp16_tflops=1513.0, peak_fp32_tflops=51.2, peak_fp64_tflops=25.6,
            peak_hbm_bw_gbs=2039.0, vram_gb=80, default_cost_per_hour=4.00,
        ),
        "h100 nvl": GPUSpec(
            name="NVIDIA H100 NVL",
            peak_tensor_int8_tops=3958.0, peak_tensor_fp16_tflops=1979.0,
            peak_fp16_tflops=1979.0, peak_fp32_tflops=66.9, peak_fp64_tflops=33.5,
            peak_hbm_bw_gbs=3350.0, vram_gb=94, default_cost_per_hour=5.50,
        ),
        "h200": GPUSpec(
            name="NVIDIA H200",
            peak_tensor_int8_tops=3958.0, peak_tensor_fp16_tflops=1979.0,
            peak_fp16_tflops=1979.0, peak_fp32_tflops=66.9, peak_fp64_tflops=33.5,
            peak_hbm_bw_gbs=4800.0, vram_gb=141, default_cost_per_hour=6.00,
        ),
        # --- Ada Lovelace ---
        "l40s": GPUSpec(
            name="NVIDIA L40S",
            peak_tensor_int8_tops=1466.0, peak_tensor_fp16_tflops=733.0,
            peak_fp16_tflops=91.6, peak_fp32_tflops=91.6, peak_fp64_tflops=1.4,
            peak_hbm_bw_gbs=864.0, vram_gb=48, default_cost_per_hour=2.00,
        ),
        "l40": GPUSpec(
            name="NVIDIA L40",
            peak_tensor_int8_tops=1448.0, peak_tensor_fp16_tflops=724.0,
            peak_fp16_tflops=90.5, peak_fp32_tflops=90.5, peak_fp64_tflops=1.4,
            peak_hbm_bw_gbs=864.0, vram_gb=48, default_cost_per_hour=1.80,
        ),
        "l4": GPUSpec(
            name="NVIDIA L4",
            peak_tensor_int8_tops=485.0, peak_tensor_fp16_tflops=242.0,
            peak_fp16_tflops=30.3, peak_fp32_tflops=30.3, peak_fp64_tflops=0.4,
            peak_hbm_bw_gbs=300.0, vram_gb=24, default_cost_per_hour=0.70,
        ),
        # --- Ampere Professional ---
        "rtx a6000": GPUSpec(
            name="NVIDIA RTX A6000",
            peak_tensor_int8_tops=1238.8, peak_tensor_fp16_tflops=309.7,
            peak_fp16_tflops=38.7, peak_fp32_tflops=38.7, peak_fp64_tflops=1.2,
            peak_hbm_bw_gbs=768.0, vram_gb=48, default_cost_per_hour=2.00,
            depreciation_per_hour=1.20, electricity_cost_per_kwh=0.15,
        ),
        "rtx a5000": GPUSpec(
            name="NVIDIA RTX A5000",
            peak_tensor_int8_tops=1108.0, peak_tensor_fp16_tflops=277.0,
            peak_fp16_tflops=27.8, peak_fp32_tflops=27.8, peak_fp64_tflops=0.8,
            peak_hbm_bw_gbs=768.0, vram_gb=24, default_cost_per_hour=1.50,
        ),
        "rtx a4000": GPUSpec(
            name="NVIDIA RTX A4000",
            peak_tensor_int8_tops=614.0, peak_tensor_fp16_tflops=153.4,
            peak_fp16_tflops=19.2, peak_fp32_tflops=19.2, peak_fp64_tflops=0.6,
            peak_hbm_bw_gbs=448.0, vram_gb=16, default_cost_per_hour=1.00,
        ),
        # --- Ampere Data Center ---
        "a100 sxm4 80gb": GPUSpec(
            name="NVIDIA A100 SXM4 80GB",
            peak_tensor_int8_tops=624.0, peak_tensor_fp16_tflops=312.0,
            peak_fp16_tflops=78.0, peak_fp32_tflops=19.5, peak_fp64_tflops=9.7,
            peak_hbm_bw_gbs=2039.0, vram_gb=80, default_cost_per_hour=3.50,
        ),
        "a100-sxm4-80gb": GPUSpec(
            name="NVIDIA A100 SXM4 80GB",
            peak_tensor_int8_tops=624.0, peak_tensor_fp16_tflops=312.0,
            peak_fp16_tflops=78.0, peak_fp32_tflops=19.5, peak_fp64_tflops=9.7,
            peak_hbm_bw_gbs=2039.0, vram_gb=80, default_cost_per_hour=3.50,
        ),
        "a100 sxm4 40gb": GPUSpec(
            name="NVIDIA A100 SXM4 40GB",
            peak_tensor_int8_tops=624.0, peak_tensor_fp16_tflops=312.0,
            peak_fp16_tflops=78.0, peak_fp32_tflops=19.5, peak_fp64_tflops=9.7,
            peak_hbm_bw_gbs=1555.0, vram_gb=40, default_cost_per_hour=3.00,
        ),
        "a100-sxm4-40gb": GPUSpec(
            name="NVIDIA A100 SXM4 40GB",
            peak_tensor_int8_tops=624.0, peak_tensor_fp16_tflops=312.0,
            peak_fp16_tflops=78.0, peak_fp32_tflops=19.5, peak_fp64_tflops=9.7,
            peak_hbm_bw_gbs=1555.0, vram_gb=40, default_cost_per_hour=3.00,
        ),
        "a100 pcie": GPUSpec(
            name="NVIDIA A100 PCIe",
            peak_tensor_int8_tops=624.0, peak_tensor_fp16_tflops=312.0,
            peak_fp16_tflops=78.0, peak_fp32_tflops=19.5, peak_fp64_tflops=9.7,
            peak_hbm_bw_gbs=1935.0, vram_gb=80, default_cost_per_hour=3.00,
        ),
        "a100-pcie": GPUSpec(
            name="NVIDIA A100 PCIe",
            peak_tensor_int8_tops=624.0, peak_tensor_fp16_tflops=312.0,
            peak_fp16_tflops=78.0, peak_fp32_tflops=19.5, peak_fp64_tflops=9.7,
            peak_hbm_bw_gbs=1935.0, vram_gb=80, default_cost_per_hour=3.00,
        ),
        "a10g": GPUSpec(
            name="NVIDIA A10G",
            peak_tensor_int8_tops=250.0, peak_tensor_fp16_tflops=125.0,
            peak_fp16_tflops=31.2, peak_fp32_tflops=31.2, peak_fp64_tflops=0.9,
            peak_hbm_bw_gbs=600.0, vram_gb=24, default_cost_per_hour=1.00,
        ),
        "a10": GPUSpec(
            name="NVIDIA A10",
            peak_tensor_int8_tops=250.0, peak_tensor_fp16_tflops=125.0,
            peak_fp16_tflops=31.2, peak_fp32_tflops=31.2, peak_fp64_tflops=0.9,
            peak_hbm_bw_gbs=600.0, vram_gb=24, default_cost_per_hour=1.00,
        ),
        "a30": GPUSpec(
            name="NVIDIA A30",
            peak_tensor_int8_tops=330.0, peak_tensor_fp16_tflops=165.0,
            peak_fp16_tflops=10.3, peak_fp32_tflops=10.3, peak_fp64_tflops=5.2,
            peak_hbm_bw_gbs=933.0, vram_gb=24, default_cost_per_hour=1.20,
        ),
        # --- Turing ---
        "t4": GPUSpec(
            name="NVIDIA T4",
            peak_tensor_int8_tops=130.0, peak_tensor_fp16_tflops=65.0,
            peak_fp16_tflops=8.1, peak_fp32_tflops=8.1, peak_fp64_tflops=0.25,
            peak_hbm_bw_gbs=320.0, vram_gb=16, default_cost_per_hour=0.50,
        ),
        # --- Volta ---
        "v100 sxm2": GPUSpec(
            name="NVIDIA V100 SXM2",
            peak_tensor_int8_tops=0.0, peak_tensor_fp16_tflops=125.0,
            peak_fp16_tflops=31.4, peak_fp32_tflops=15.7, peak_fp64_tflops=7.8,
            peak_hbm_bw_gbs=900.0, vram_gb=32, default_cost_per_hour=2.00,
        ),
        "v100-sxm2": GPUSpec(
            name="NVIDIA V100 SXM2",
            peak_tensor_int8_tops=0.0, peak_tensor_fp16_tflops=125.0,
            peak_fp16_tflops=31.4, peak_fp32_tflops=15.7, peak_fp64_tflops=7.8,
            peak_hbm_bw_gbs=900.0, vram_gb=32, default_cost_per_hour=2.00,
        ),
        "v100 pcie": GPUSpec(
            name="NVIDIA V100 PCIe",
            peak_tensor_int8_tops=0.0, peak_tensor_fp16_tflops=112.0,
            peak_fp16_tflops=28.0, peak_fp32_tflops=14.0, peak_fp64_tflops=7.0,
            peak_hbm_bw_gbs=900.0, vram_gb=16, default_cost_per_hour=1.80,
        ),
        "v100s pcie": GPUSpec(
            name="NVIDIA V100S PCIe",
            peak_tensor_int8_tops=0.0, peak_tensor_fp16_tflops=130.0,
            peak_fp16_tflops=32.8, peak_fp32_tflops=16.4, peak_fp64_tflops=8.2,
            peak_hbm_bw_gbs=1134.0, vram_gb=32, default_cost_per_hour=2.00,
        ),
    }

    @staticmethod
    def _normalize_name(raw_name: str) -> str:
        """Normalize an NVML GPU name string for lookup."""
        name = raw_name.strip().lower()
        name = re.sub(r'^nvidia\s+', '', name)
        return re.sub(r'\s+', ' ', name)

    @classmethod
    def lookup(cls, nvml_device_name: str) -> Optional[GPUSpec]:
        """Look up GPU specifications by NVML device name (exact then fuzzy)."""
        normalized = cls._normalize_name(nvml_device_name)

        if normalized in cls._TABLE:
            return cls._TABLE[normalized]

        # Fuzzy: longest-key-first substring match
        for key in sorted(cls._TABLE, key=len, reverse=True):
            if key in normalized:
                logger.info(f"Fuzzy matched '{nvml_device_name}' -> '{cls._TABLE[key].name}'")
                return cls._TABLE[key]

        logger.warning(f"GPU '{nvml_device_name}' not in specs table.")
        return None

    @classmethod
    def list_supported(cls) -> List[str]:
        """Returns deduplicated list of supported GPU display names."""
        seen, names = set(), []
        for spec in cls._TABLE.values():
            if spec.name not in seen:
                seen.add(spec.name)
                names.append(spec.name)
        return names


def estimate_peak_from_clocks(max_sm_clock_mhz: int, num_sms: int,
                              flops_per_clock_per_sm: int = 128) -> float:
    """Fallback peak TFLOPS estimation for unknown GPUs."""
    return (max_sm_clock_mhz * 1e6 * num_sms * flops_per_clock_per_sm) / 1e12
