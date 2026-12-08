#!/usr/bin/env python3
"""Live auto-refreshing scoreboard viewer for GPU-Resident BEAGLE Feynman-100 runs."""

import glob
import os
import re
import shutil
import subprocess
import sys
import time

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AppOutput", "results.txt")

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
RED = "\033[91m"
WHITE = "\033[97m"

TIER_STYLE = {
    "SuperEasy": (CYAN, "SE"),
    "Easy": (GREEN, "EZ"),
    "Medium": (YELLOW, "MD"),
    "Hard": (MAGENTA, "HD"),
    "VeryHard": (RED, "VH"),
}

EQ_RE = re.compile(r"^Equation\s+(\d+):\s+(\d+)/(\d+)(?:\s+-\s+as\s+(\w+)\s+problem)?(.*)$")


def gpu_banner():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode().strip().splitlines()
        if not out:
            return ""
        parts = [p.strip() for p in out[0].split(",")]
        return f"{parts[0]} | util {parts[1]} | VRAM {parts[2]}/{parts[3]} | {parts[4]}°C | {parts[5]}"
    except Exception:
        return ""


def find_results_path(explicit):
    if explicit:
        return explicit
    if os.path.exists(DEFAULT_PATH):
        return DEFAULT_PATH
    base = os.path.dirname(os.path.abspath(__file__))
    archived = sorted(glob.glob(os.path.join(base, "FeynmanAppOutput_*", "results.txt")), reverse=True)
    return archived[0] if archived else DEFAULT_PATH


def render(path):
    cols_term = shutil.get_terminal_size((120, 40)).columns
    ncols = 4 if cols_term >= 104 else (3 if cols_term >= 78 else (2 if cols_term >= 52 else 1))

    if not os.path.exists(path):
        return f"{BOLD}{CYAN}Waiting for {path} ...{RESET}\n"

    with open(path, "r", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f]

    eqs = []
    footer = []
    in_footer = False
    for ln in lines:
        if ln.startswith("----"):
            in_footer = True
            continue
        if in_footer:
            if ln.strip():
                footer.append(ln)
            continue
        m = EQ_RE.match(ln)
        if m:
            eq_num = int(m.group(1))
            v = int(m.group(2))
            r = int(m.group(3))
            tier = m.group(4) or ""
            tail = m.group(5) or ""
            eqs.append((eq_num, v, r, tier, "NOT SOLVED" in tail))

    # Find currently running equation (last with r > 0 and not yet done, or first 0/0 after last ran)
    active_eq = None
    for eq_num, v, r, tier, not_solved in eqs:
        if r > 0 and v < 5 and not not_solved:
            active_eq = eq_num
    if active_eq is None:
        for eq_num, v, r, tier, _ in eqs:
            if r == 0:
                active_eq = eq_num
                break

    out = []
    ts = time.strftime("%H:%M:%S")
    gpu = gpu_banner()
    out.append(f"{BOLD}{CYAN}=== GPU-Resident BEAGLE — Feynman-100 Live Scoreboard ==={RESET}  {DIM}[{ts}]{RESET}")
    if gpu:
        out.append(f"{DIM}{gpu}{RESET}")
    out.append(
        f"{DIM}Legend:{RESET} {CYAN}SE=SuperEasy(10s){RESET}  {GREEN}EZ=Easy(1m){RESET}  "
        f"{YELLOW}MD=Medium(4m){RESET}  {MAGENTA}HD=Hard(10m){RESET}  {RED}VH=VeryHard(30m){RESET}  "
        f"{BOLD}{WHITE}*=active{RESET}"
    )
    out.append("")

    n = len(eqs)
    nrows = (n + ncols - 1) // ncols if n else 0
    cell_w = 24
    for r_i in range(nrows):
        row_cells = []
        for c_i in range(ncols):
            idx = c_i * nrows + r_i
            if idx >= n:
                continue
            eq_num, v, r, tier, not_solved = eqs[idx]
            mark = "*" if eq_num == active_eq else " "
            if not_solved:
                color, tag = RED + BOLD, "FAIL"
            elif tier in TIER_STYLE:
                color, tag = TIER_STYLE[tier]
                if v >= 5:
                    color = BOLD + color
            elif r > 0:
                color, tag = WHITE, ".."
            else:
                color, tag = DIM, "--"
            score_s = f"{v}/{r}"
            plain = f"{mark}Eq{eq_num:<3d} {score_s:>4s} [{tag:<4s}]"
            pad = " " * max(1, cell_w - len(plain))
            row_cells.append(f"{color}{plain}{RESET}{pad}")
        out.append("".join(row_cells).rstrip())

    out.append("")
    out.append(f"{DIM}{'-' * min(cols_term, 96)}{RESET}")
    for fl in footer:
        if fl.startswith("Typical") or fl.startswith("Best") or fl.startswith("Tiers"):
            out.append(f"{BOLD}{WHITE}{fl}{RESET}")
        else:
            out.append(f"{CYAN}{fl}{RESET}")
    out.append(f"{DIM}Watching: {path} (Ctrl+C to quit){RESET}")
    return "\n".join(out) + "\n"


def main():
    once = "--once" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--once"]
    explicit = args[0] if args else None

    if once:
        sys.stdout.write(render(find_results_path(explicit)))
        return

    last_mtime = -1.0
    last_gpu_refresh = 0.0
    try:
        sys.stdout.write("\033[?25l")  # hide cursor
        while True:
            path = find_results_path(explicit)
            mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
            now = time.time()
            if mtime != last_mtime or (now - last_gpu_refresh) >= 2.0:
                last_mtime = mtime
                last_gpu_refresh = now
                sys.stdout.write("\033[H\033[J" + render(path))
                sys.stdout.flush()
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
