#!/usr/bin/env python3
"""
GPU Profiling Exporter — CLI Entry Point
==========================================

Usage:
    python main.py                              # GPU 0, port 9401
    python main.py -g 0,1 -p 9401              # Multi-GPU
    python main.py -g 0 -s 5 --cost 2.0        # Custom interval & cost
"""

import argparse
import logging

from exporter import GPUProfilingExporter

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="GPU Profiling Exporter — Prometheus Metrics Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gpu-index", "-g", type=str, default="0",
                        help='GPU index(es), comma-separated (default: "0")')
    parser.add_argument("--port", "-p", type=int, default=9401,
                        help="HTTP port for /metrics (default: 9401)")
    parser.add_argument("--sampling-interval", "-s", type=int, default=1,
                        help="Sampling interval in seconds (default: 1)")
    parser.add_argument("--cost-per-hour", "--cost", "-c", type=float, default=None,
                        help="Override GPU hourly cost in USD")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose logging to exporter.log")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG, filename="exporter.log",
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    else:
        logging.getLogger().setLevel(logging.CRITICAL + 1)

    try:
        gpu_indices = [int(i.strip()) for i in args.gpu_index.split(",")]
    except ValueError:
        print(f"\033[91mError: Invalid GPU index '{args.gpu_index}'\033[0m")
        return

    try:
        exporter = GPUProfilingExporter(
            gpu_indices=gpu_indices,
            port=args.port,
            sampling_interval=max(1, args.sampling_interval),
            cost_per_hour=args.cost_per_hour,
        )
        exporter.serve()
    except RuntimeError as e:
        print(f"\033[91mError: {e}\033[0m")
    except Exception as e:
        print(f"\033[91mFatal: {e}\033[0m")
        logger.exception("Fatal error")


if __name__ == "__main__":
    main()
