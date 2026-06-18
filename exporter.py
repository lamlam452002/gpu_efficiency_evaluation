"""
GPU Efficiency Monitor (TUI)
====================================================

Monitors GPU efficiency metrics (CEI, MEI, pipe utilization, memory, cost)
and displays them on a terminal UI with tabbed GPU selection.

Architecture:
    MetricsCollector → EfficiencyEngine → GPUEfficiencyMonitor → Terminal
"""

import os
import sys
import json
import datetime
import re
import time
import signal
import logging
import threading
import tty
import termios
import select
from typing import List, Optional, Dict

from efficiency_engine import EfficiencyEngine, EfficiencyResult

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# TUI Renderer
# ═════════════════════════════════════════════════════════════════════════════

class TUIRenderer:
    """Terminal UI renderer with tabbed GPU selection."""

    # ── ANSI escape codes ────────────────────────────────────────────────
    RST   = "\033[0m"
    BOLD  = "\033[1m"
    DIM   = "\033[2m"
    CYAN  = "\033[36m"
    BCYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED   = "\033[91m"
    WHITE = "\033[97m"
    MAGENTA = "\033[95m"
    GRAY  = "\033[90m"
    BLUE  = "\033[94m"

    W = 76  # Chiều rộng hiển thị cố định (visible chars)

    @staticmethod
    def _vlen(s: str) -> int:
        """Chiều dài hiển thị, bỏ qua ANSI escape sequences."""
        return len(re.sub(r'\033\[[0-9;]*m', '', s))

    @staticmethod
    def render(engines: List[EfficiencyEngine], workload: str,
               terminal_size: tuple, active_tab: int = 0):
        # Di chuyển con trỏ về góc trái trên
        sys.stdout.write("\033[H")

        cols, rows = terminal_size

        # Detailed: header(3) + tab_bar(2) + GPU_detail(24) = 29
        lines_needed = 29

        if rows >= lines_needed and cols >= TUIRenderer.W:
            lines = TUIRenderer._render_detailed(engines, workload, active_tab)
        else:
            lines = TUIRenderer._render_compact(engines, workload, cols)

        cleared = []
        for line in lines:
            cleared.append(line + "\033[K")

        sys.stdout.write("\n".join(cleared) + "\n")
        sys.stdout.write("\033[J")
        sys.stdout.flush()

    # ═════════════════════════════════════════════════════════════════════
    # Detailed View (with tabs)
    # ═════════════════════════════════════════════════════════════════════

    @staticmethod
    def _render_detailed(engines: List[EfficiencyEngine], workload: str,
                         active_tab: int = 0) -> List[str]:
        C = TUIRenderer
        W = C.W

        lines = []

        # ── Header ──────────────────────────────────────────────────────
        lines.append(f"{C.BCYAN}╔{'═' * (W - 2)}╗{C.RST}")

        tl = "  GPU EFFICIENCY MONITOR"
        tr_label = "Workload: "
        tr_end = "  "
        gap = max(1, W - 2 - len(tl) - len(tr_label) - len(workload) - len(tr_end))

        lines.append(
            f"{C.BCYAN}║{C.RST}"
            f"{C.BOLD}{C.WHITE}{tl}{C.RST}"
            f"{' ' * gap}"
            f"{C.GRAY}{tr_label}{C.MAGENTA}{workload}{C.RST}{tr_end}"
            f"{C.BCYAN}║{C.RST}"
        )
        lines.append(f"{C.BCYAN}╚{'═' * (W - 2)}╝{C.RST}")

        # ── Tab bar ─────────────────────────────────────────────────────
        lines.append(C._render_tab_bar(engines, active_tab))
        lines.append(f"  {C.GRAY}{'─' * (W - 2)}{C.RST}")

        # ── Active GPU detail ───────────────────────────────────────────
        if 0 <= active_tab < len(engines):
            eng = engines[active_tab]
            r = eng.get_latest()
            if r:
                lines.extend(C._render_gpu_detail(r))

        return lines

    @staticmethod
    def _render_tab_bar(engines: List[EfficiencyEngine], active_idx: int) -> str:
        C = TUIRenderer
        W = C.W

        parts = []
        tab_vlen = 0
        for i, eng in enumerate(engines):
            gpu_idx = eng.gpu_index
            label = f"GPU {gpu_idx}"
            if i == active_idx:
                tab = f"[ {label} ]"
                parts.append(f"{C.BOLD}{C.WHITE}{tab}{C.RST}")
            else:
                tab = f"  {label}  "
                parts.append(f"{C.GRAY}{tab}{C.RST}")
            tab_vlen += len(tab)

        sep = " "
        tab_str = sep.join(parts)
        tab_vlen += len(engines) - 1  # khoảng cách giữa các tab

        # Hint điều hướng
        indices = [str(eng.gpu_index) for eng in engines]
        if len(engines) > 1:
            hint_text = f"← → | q quit"
            hint = f"{C.GRAY}{hint_text}{C.RST}"
        else:
            hint_text = "q quit"
            hint = f"{C.GRAY}{hint_text}{C.RST}"

        remaining = max(2, W - 2 - tab_vlen - len(hint_text))
        return f"  {tab_str}{' ' * remaining}{hint}"

    @staticmethod
    def _render_gpu_detail(r) -> List[str]:
        """Render chi tiết cho một GPU."""
        C = TUIRenderer
        W = C.W
        lines = []

        lines.append("")

        # GPU info banner
        ts_str = datetime.datetime.fromtimestamp(r.timestamp).strftime("%H:%M:%S")
        gpu_name = r.gpu_name if len(r.gpu_name) <= 24 else r.gpu_name[:22] + ".."
        lines.append(
            f"  {C.BOLD}{C.BCYAN}GPU {r.gpu_index}{C.RST}"
            f" {C.GRAY}│{C.RST} {C.WHITE}{gpu_name}{C.RST}"
            f" {C.GRAY}│{C.RST} {r.temperature_c}°C"
            f" {C.GRAY}│{C.RST} {r.power_draw_w:.1f}W"
            f" {C.GRAY}│{C.RST} {C.YELLOW}${r.cost_per_hour:.2f}/hr{C.RST}"
            f" {C.GRAY}│{C.RST} {C.GRAY}{ts_str}{C.RST}"
        )
        lines.append(f"  {C.GRAY}{'─' * (W - 2)}{C.RST}")

        # ── COMPUTE PIPES ───────────────────────────────────────────
        lines.append(C._section_top("COMPUTE"))
        for label, pct in [
            ("SM Active",    r.sm_active_pct),
            ("Tensor Active",  r.tensor_active_pct),
            ("FP16 Active",  r.fp16_pct),
            ("FP32 Active",  r.fp32_pct),
            ("FP64 Active",  r.fp64_pct),
        ]:
            lines.append(C._bar_line(label, pct))
        lines.append(C._section_bot())

        lines.append("")

        # ── MEMORY ──────────────────────────────────────────────────
        lines.append(C._section_top("MEMORY"))
        lines.append(C._bar_line("DRAM Active", r.dram_active_pct))
        lines.append(C._bar_line("VRAM Usage",  r.vram_utilization * 100.0))

        vram_txt = f"({r.vram_used_gb:5.2f} GB / {r.vram_total_gb:5.2f} GB used)"
        vram_content = f"{'':22s}{C.GRAY}{vram_txt}{C.RST}"
        lines.append(C._box_line(vram_content, 22 + len(vram_txt)))

        lines.append(C._section_bot())

        lines.append("")

        # ── EFFICIENCY INDICES ──────────────────────────────────────
        lines.append(C._section_top("EFFICIENCY INDICES"))
        lines.append(C._box_line("", 0))
        lines.append(C._index_line("CEI (Compute Efficiency Index)", r.cei))
        lines.append(C._index_line("MEI (Memory Efficiency Index) ", r.mei))
        lines.append(C._index_line("OGE (Overall GPU Efficiency)  ", r.oge))
        lines.append(C._box_line("", 0))
        lines.append(C._section_bot())

        lines.append(f"  {C.GRAY}{'═' * (W - 2)}{C.RST}")

        return lines

    # ── Section box helpers ──────────────────────────────────────────────

    @staticmethod
    def _section_top(title: str) -> str:
        C = TUIRenderer
        fill = C.W - 7 - len(title)
        return (
            f"  {C.CYAN}┌─ {C.BOLD}{C.WHITE}{title}{C.RST}"
            f"{C.CYAN} {'─' * fill}┐{C.RST}"
        )

    @staticmethod
    def _section_bot() -> str:
        C = TUIRenderer
        return f"  {C.CYAN}└{'─' * (C.W - 4)}┘{C.RST}"

    @staticmethod
    def _box_line(content: str, vlen: int) -> str:
        """Tạo dòng trong box, tự padding để chiều rộng = W."""
        C = TUIRenderer
        IW = C.W - 4
        pad = max(0, IW - vlen)
        return f"  {C.CYAN}│{C.RST}{content}{' ' * pad}{C.CYAN}│{C.RST}"

    # ── Metric bar line ──────────────────────────────────────────────────

    @staticmethod
    def _bar_line(label: str, pct: float) -> str:
        """Dòng thanh tiến trình: label + %value + bar."""
        C = TUIRenderer
        IW = C.W - 4            # 72
        bar_w = IW - 28         # 44
        bar = C._color_bar(pct, bar_w)
        content = f"  {label:<14s}  {pct:5.1f}%  {bar}  "
        vlen = 28 + bar_w
        return C._box_line(content, vlen)

    @staticmethod
    def _color_bar(pct: float, width: int = 44) -> str:
        """Thanh tiến trình."""
        C = TUIRenderer
        pct = max(0.0, min(100.0, pct))
        filled = int(pct / 100.0 * width)
        empty = width - filled

        return f"{C.WHITE}{'█' * filled}{C.GRAY}{'░' * empty}{C.RST}"

    # ── Index value line ─────────────────────────────────────────────────

    @staticmethod
    def _index_line(label: str, value: float) -> str:
        """Dòng hiển thị chỉ số CEI/MEI với dotted leader."""
        C = TUIRenderer
        IW = C.W - 4            # 72
        lbl_w = 34
        dots = IW - 4 - lbl_w - 2 - 2 - 8 - 2   # = 20

        vc = C.WHITE

        content = (
            f"    {C.BOLD}{C.BCYAN}{label:<{lbl_w}s}{C.RST}"
            f"  {C.GRAY}{'·' * dots}{C.RST}"
            f"  {C.BOLD}{vc}{value:>8.2f}{C.RST}  "
        )
        vlen = 4 + lbl_w + 2 + dots + 2 + 8 + 2
        return C._box_line(content, vlen)

    # ═════════════════════════════════════════════════════════════════════
    # Compact View (khi terminal quá nhỏ)
    # ═════════════════════════════════════════════════════════════════════

    @staticmethod
    def _render_compact(engines: List[EfficiencyEngine], workload: str, cols: int) -> List[str]:
        C = TUIRenderer
        table_width = min(69, cols)
        lines = []

        lines.append(f"{C.CYAN}{'═' * table_width}{C.RST}")
        title = f"  {C.BOLD}{C.WHITE}GPU MONITOR (COMPACT){C.RST} {C.GRAY}│ Workload: {C.MAGENTA}{workload}{C.RST}"
        lines.append(title)
        lines.append(f"{C.CYAN}{'═' * table_width}{C.RST}")

        lines.append(f"{C.CYAN}┌───┬────────────┬─────┬───────┬──────────────────┬─────┬─────┬─────┐{C.RST}")
        lines.append(
            f"{C.CYAN}│{C.WHITE}GPU{C.CYAN}│{C.WHITE} Name       "
            f"{C.CYAN}│{C.WHITE}Temp {C.CYAN}│{C.WHITE} Power "
            f"{C.CYAN}│{C.WHITE} CEI {C.CYAN}│{C.WHITE} MEI {C.CYAN}│{C.WHITE} OGE {C.CYAN}│{C.RST}"
        )
        lines.append(f"{C.CYAN}├───┼────────────┼─────┼───────┼──────────────────┼─────┼─────┼─────┤{C.RST}")

        for eng in engines:
            r = eng.get_latest()
            if not r:
                continue

            name = r.gpu_name
            if len(name) > 10:
                name = name[:8] + ".."

            temp_str = f"{r.temperature_c}°C"
            power_str = f"{r.power_draw_w:.1f}W"
            vram_str = f"{r.vram_used_gb:.1f}/{r.vram_total_gb:.1f}G({r.vram_utilization*100.0:.0f}%)"
            cei_str = f"{r.cei:.2f}"
            mei_str = f"{r.mei:.2f}"
            oge_str = f"{r.oge:.2f}"

            row = (
                f"{C.CYAN}│{C.RST}{r.gpu_index:^3d}{C.CYAN}│{C.RST}"
                f" {name:<10} {C.CYAN}│{C.RST}"
                f"{temp_str:^5}{C.CYAN}│{C.RST}"
                f"{power_str:^7}{C.CYAN}│{C.RST}"
                f" {vram_str:<16} {C.CYAN}│{C.RST}"
                f"{cei_str:^5}{C.CYAN}│{C.RST}"
                f"{mei_str:^5}{C.CYAN}│{C.RST}"
                f"{oge_str:^5}{C.CYAN}│{C.RST}"
            )
            lines.append(row)

        lines.append(f"{C.CYAN}└───┴────────────┴─────┴───────┴──────────────────┴─────┴─────┴─────┘{C.RST}")
        return lines

    @staticmethod
    def _make_bar(pct: float, width: int = 40) -> str:
        """Fallback bar không màu."""
        pct = max(0.0, min(100.0, pct))
        filled = int(pct / 100.0 * width)
        return "█" * filled + "░" * (width - filled)


# ═════════════════════════════════════════════════════════════════════════════
# Monitor
# ═════════════════════════════════════════════════════════════════════════════

class GPUEfficiencyMonitor:
    """
    Wraps EfficiencyEngine instances and drives the TUI display.
    Supports tabbed GPU selection via keyboard input.
    """

    def __init__(self, gpu_indices: List[int],
                 sampling_interval: int = 1, cost_per_hour: Optional[float] = None,
                 workload: str = "workload", log_file: Optional[str] = None):
        self.sampling_interval = sampling_interval
        self.workload = workload
        if log_file:
            if log_file == 'DEFAULT':
                # Default log file name format: "DD_MM_YYYY_HH_MM_SS.jsonl"
                now = datetime.datetime.now()
                self.log_file = os.path.join("logs", now.strftime("%d_%m_%Y_%H_%M_%S.jsonl"))
            else:
                self.log_file = os.path.join("logs", log_file)
            
            # Make sure the directory exists
            os.makedirs(os.path.dirname(self.log_file) or "logs", exist_ok=True)
        else:
            self.log_file = None

        self._engines: List[EfficiencyEngine] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_logged_timestamp: Dict[int, float] = {}

        # Tab navigation state
        self._active_tab = 0
        self._stop_event = threading.Event()
        self._old_termios = None
        self._has_input = False

        for idx in gpu_indices:
            eng = EfficiencyEngine(idx, cost_per_hour, sampling_interval)
            if eng.initialize():
                self._engines.append(eng)
                logger.info(f"Engine ready: GPU {idx} ({eng.gpu_name})")
            else:
                logger.error(f"Failed to init GPU {idx}")

        if not self._engines:
            raise RuntimeError("No GPUs could be initialized.")

        # Check for duplicate GPU names and build a map for logging only
        names = [eng.gpu_name for eng in self._engines]
        duplicate_names = {name for name in names if names.count(name) > 1}
        self._log_gpu_names: Dict[int, str] = {}
        for eng in self._engines:
            if eng.gpu_name in duplicate_names:
                self._log_gpu_names[eng.gpu_index] = f"{eng.gpu_name} ({eng.gpu_index})"
            else:
                self._log_gpu_names[eng.gpu_index] = eng.gpu_name

    # ── Terminal raw input ───────────────────────────────────────────────

    def _setup_input(self):
        """Bật chế độ cbreak cho stdin (đọc phím từng ký tự, không cần Enter)."""
        try:
            self._old_termios = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            self._has_input = True
        except Exception:
            self._has_input = False

    def _restore_input(self):
        """Khôi phục cài đặt terminal gốc."""
        if self._old_termios:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_termios)
            except Exception:
                pass

    def _input_loop(self):
        """Vòng lặp đọc phím trên main thread.
        Hỗ trợ: ← → (chuyển tab), số 0-9 (chọn GPU), Tab (chuyển tiếp), q (thoát).
        """
        if not self._has_input:
            # Không có terminal thực → chỉ đợi stop event
            self._stop_event.wait()
            return

        fd = sys.stdin.fileno()
        while not self._stop_event.is_set():
            try:
                if select.select([fd], [], [], 0.1)[0]:
                    # Đọc raw bytes để tránh lỗi buffering của sys.stdin.read
                    data = os.read(fd, 3)
                    if not data:
                        break

                    try:
                        ch = data.decode('utf-8', errors='ignore')
                    except Exception:
                        ch = ""

                    if ch == 'q' or ch == 'Q':
                        self._stop_event.set()
                        return

                    elif ch == '\x09':  # Tab key → chuyển tiếp
                        self._active_tab = (self._active_tab + 1) % len(self._engines)

                    elif ch == '\x1b[C':  # → Right arrow
                        self._active_tab = (self._active_tab + 1) % len(self._engines)

                    elif ch == '\x1b[D':  # ← Left arrow
                        self._active_tab = (self._active_tab - 1) % len(self._engines)

                    elif len(ch) == 1 and ch.isdigit():
                        # Ấn số = chọn GPU có gpu_index tương ứng
                        idx = int(ch)
                        for i, eng in enumerate(self._engines):
                            if eng.gpu_index == idx:
                                self._active_tab = i
                                break

            except (OSError, ValueError):
                break

    # ── Background logging ───────────────────────────────────────────────

    def _update(self, eng: EfficiencyEngine, r: EfficiencyResult):
        """Update background logging."""
        self._write_jsonl(eng, r)

    def _write_jsonl(self, eng: EfficiencyEngine, r: EfficiencyResult):
        if not self.log_file:
            return

        # Prevent writing duplicate records for the same sample's timestamp
        last_ts = self._last_logged_timestamp.get(eng.gpu_index, 0.0)
        if r.timestamp == last_ts:
            return
        self._last_logged_timestamp[eng.gpu_index] = r.timestamp

        filename = self.log_file

        now = datetime.datetime.now()
        # 2. Timestamp default format: "Ngày/Tháng/Năm Giờ:Phút:Giây" -> "%d/%m/%Y %H:%M:%S"
        timestamp_str = now.strftime("%d/%m/%Y %H:%M:%S")

        # Get the unique GPU name for logging (appended index if duplicate)
        gpu_name_log = self._log_gpu_names.get(eng.gpu_index, eng.gpu_name)

        # 3. Log entry with raw metrics
        log_entry = {
            "gpu": gpu_name_log,
            "timestamp": timestamp_str,
            "temperature": r.temperature_c,
            "watt": r.power_draw_w,
            "per_cost_hour": r.cost_per_hour,
            "oge": r.oge,
            "compute": {
                "cei": r.cei,
                "sm_active": r.sm_active_pct / 100.0,
                "tensor_core": r.tensor_active_pct / 100.0,
                "fp16_active": r.fp16_pct / 100.0,
                "fp32_active": r.fp32_pct / 100.0,
                "fp64_active": r.fp64_pct / 100.0
            },
            "memory": {
                "mei": r.mei,
                "dram_active": r.bw_utilization,
                "vram_usage": r.vram_utilization,
                "vram_total_gb": r.vram_total_gb,
                "vram_used_gb": r.vram_used_gb
            }
        }

        try:
            with open(filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"Failed to write log to {filename}: {e}")

    # ── Update loop ──────────────────────────────────────────────────────

    def _update_loop(self):
        last_size = (0, 0)

        while self._running:
            # Thu thập dữ liệu TẤT CẢ GPU (không chỉ tab đang chọn)
            for eng in self._engines:
                r = eng.get_latest()
                if r:
                    self._update(eng, r)

            # Lấy kích thước terminal động
            try:
                ts = os.get_terminal_size()
                current_size = (ts.columns, ts.lines)
            except OSError:
                current_size = (80, 24)

            # Nếu đổi kích thước terminal, xóa toàn bộ màn hình
            if current_size != last_size:
                sys.stdout.write("\033[2J")
                last_size = current_size

            TUIRenderer.render(
                self._engines, self.workload, current_size,
                active_tab=self._active_tab
            )
            time.sleep(self.sampling_interval)

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start_monitoring(self):
        """Start monitoring loop and block until q/Ctrl+C/SIGTERM."""
        for e in self._engines:
            e.start()

        # Bật raw input trước khi chuyển alternate screen
        self._setup_input()

        # Alternate Screen Buffer & Ẩn Cursor
        sys.stdout.write("\033[?1049h\033[?25l\033[2J\033[H")
        sys.stdout.flush()

        self._running = True
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()

        # Xử lý SIGTERM/SIGINT gracefully
        signal.signal(signal.SIGTERM, lambda *_: self._stop_event.set())
        signal.signal(signal.SIGINT, lambda *_: self._stop_event.set())

        # Main thread xử lý keyboard input (blocking)
        self._input_loop()
        self.shutdown()

    def shutdown(self):
        self._running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        for e in self._engines:
            e.cleanup()

        # Khôi phục terminal
        self._restore_input()
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()
        print("\033[92m✓ Monitor stopped.\033[0m")
