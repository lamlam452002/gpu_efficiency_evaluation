#!/usr/bin/env python3
"""
GPU Efficiency Monitor (TUI)
==========================================

Usage:
    python main.py                             # GPU 0
    python main.py -g 0,1                      # Multi-GPU
    python main.py -g 0 -s 5 --cost 2.0        # Custom interval & cost
"""

import argparse
import logging

from exporter import GPUEfficiencyMonitor

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="GPU Efficiency Monitor (TUI)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gpu-index", "-g", type=str, default="0",
                        help='GPU index(es), comma-separated (default: "0")')
    parser.add_argument("--sampling-interval", "-s", type=int, default=1,
                        help="Sampling interval in seconds (default: 1)")
    parser.add_argument("--cost-per-hour", "--cost", "-c", type=float, default=None,
                         help="Override GPU hourly cost in USD")
    parser.add_argument("--workload", "-w", type=str, default="workload",
                        help="Workload name for jsonl log filename (default: 'workload')")
    parser.add_argument("--log-file", "-l", type=str, nargs='?', const='DEFAULT', default=None,
                        help="Custom path/name for the JSONLines log file. Defaults to current time in 'logs/' if passed without a name.")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.ERROR,
        filename="exporter.log",
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        gpu_indices = [int(i.strip()) for i in args.gpu_index.split(",")]
    except ValueError:
        print(f"\033[91mError: Invalid GPU index '{args.gpu_index}'\033[0m")
        return

    try:
        monitor = GPUEfficiencyMonitor(
            gpu_indices=gpu_indices,
            sampling_interval=max(1, args.sampling_interval),
            cost_per_hour=args.cost_per_hour,
            workload=args.workload,
            log_file=args.log_file,
        )
        monitor.start_monitoring()
    except RuntimeError as e:
        print(f"\033[91mError: {e}\033[0m")
        if "No GPUs could be initialized" in str(e):
            from metrics_collector import MetricsCollector
            print(f"\n\033[93m💡 Hint: Check if DCGM Exporter is running at: {MetricsCollector.DCGM_URL}\033[0m")
            print("\033[93mYou can configure this address using the DCGM_EXPORTER_URL environment variable.\033[0m")
    except Exception as e:
        print(f"\033[91mFatal: {e}\033[0m")
        logger.exception("Fatal error")


if __name__ == "__main__":
    main()
