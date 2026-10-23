#!/usr/bin/env python3
"""Multi-node GPU snapshot from /etc/mpi/hostfile (KML MPI jobs).

Native nvitop talks to local NVML only. This tool SSHes each hostfile peer
(and queries local without SSH) and prints a unified table of all GPUs,
including resolved process names (via nvitop_cluster_probe + pid map).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

HOSTFILE_CANDIDATES = (
    "/etc/mpi/hostfile",
    "/etc/mpi/mpi-hostfile",
    os.environ.get("NVITOP_HOSTFILE", ""),
    os.environ.get("PBS_NODEFILE", ""),
)

# Prefer package dir / env; fall back to common KML share path.
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL = os.environ.get("NVITOP_CLUSTER_HOME", _PKG_DIR)
SSH_CFG = os.environ.get("NVITOP_CLUSTER_SSH_CONFIG", "/etc/kml/ssh/ssh_config")
PROBE = os.path.join(TOOL, "nvitop_cluster_probe.py")


def _probe_shell_cmd(args: str = "", replace_shell: bool = False) -> str:
    """Portable shell snippet: run probe via installed module or script path.

    On multi-node jobs, peers need either:
      - the same package installed (``pip install nvitop-cluster`` in the image), or
      - the probe script at ``NVITOP_CLUSTER_HOME`` / package path (e.g. shared FS).
    """
    # Quote path for remote shells; keep ASCII-safe.
    probe_q = PROBE.replace("'", "'\"'\"'")
    run = "exec $PY" if replace_shell else "$PY"
    tail = f" {args}" if args else ""
    return (
        "if [ -x /opt/conda/envs/py312/bin/python3 ]; then "
        "PY=/opt/conda/envs/py312/bin/python3; "
        "elif command -v python3 >/dev/null 2>&1; then PY=python3; "
        "else PY=python; fi; "
        "if $PY -c 'import nvitop_cluster.nvitop_cluster_probe' >/dev/null 2>&1; then "
        f"{run} -m nvitop_cluster.nvitop_cluster_probe{tail}; "
        f"elif [ -f '{probe_q}' ]; then {run} '{probe_q}'{tail}; "
        "else echo 'nvitop-cluster: probe not found "
        "(pip install nvitop-cluster on each node, or set NVITOP_CLUSTER_HOME)' >&2; "
        "exit 127; fi"
    )


PROBE_CMD = _probe_shell_cmd()


def _local_ips() -> set:
    ips = {"127.0.0.1", "localhost"}
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL)
        ips.update(out.split())
    except Exception:
        pass
    try:
        ips.add(socket.gethostname())
        ips.add(socket.getfqdn())
    except Exception:
        pass
    return ips


def parse_hostfile(path: str) -> List[str]:
    hosts: List[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = line.split()[0].split(":")[0]
            if tok and tok not in hosts:
                hosts.append(tok)
    return hosts


def find_hostfile(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.isfile(explicit):
        return explicit
    for p in HOSTFILE_CANDIDATES:
        if p and os.path.isfile(p):
            return p
    return None


def is_local(host: str, local_ips: set) -> bool:
    h = host.strip().lower()
    if h in {x.lower() for x in local_ips}:
        return True
    short = socket.gethostname().split(".")[0].lower()
    if h == short or h.startswith(short + "."):
        return True
    return False


def _control_dir() -> Optional[str]:
    """Private directory for ssh ControlMaster sockets (None when disabled)."""
    if os.environ.get("NVITOP_CLUSTER_SSH_REUSE", "1").strip().lower() in ("0", "false", "no"):
        return None
    path = os.path.join(tempfile.gettempdir(), f"nvitop-cluster-ssh-{os.getuid()}")
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
    except OSError:
        return None
    return path


def _ssh_base(reuse: bool = True) -> List[str]:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=3",
    ]
    control = _control_dir() if reuse else None
    if control:
        # One connection per host, reused by every refresh: no new handshake
        # or login (about 2.5 s and one sshd session) per probe.
        cmd.extend([
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={control}/%C",
            "-o", "ControlPersist=120",
        ])
    if os.path.isfile(SSH_CFG):
        cmd.extend(["-F", SSH_CFG])
    return cmd


def close_connections(hosts: Sequence[str]) -> None:
    """Ask each reused ssh master to exit (they also expire on their own)."""
    if not _control_dir():
        return
    procs = [
        subprocess.Popen(
            _ssh_base() + ["-O", "exit", f"root@{host}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for host in hosts
    ]
    for proc in procs:
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


def run_probe(host: str, local: bool) -> Tuple[str, Optional[dict], Optional[str]]:
    """Return (host, payload_dict|None, error|None)."""
    try:
        if local:
            out = subprocess.check_output(
                ["bash", "-lc", PROBE_CMD],
                text=True,
                stderr=subprocess.STDOUT,
                timeout=30,
            )
        else:
            ssh = _ssh_base() + [f"root@{host}", PROBE_CMD]
            out = subprocess.check_output(ssh, text=True, stderr=subprocess.STDOUT, timeout=40)
        # last non-empty line should be JSON
        line = ""
        for ln in out.splitlines():
            s = ln.strip()
            if s.startswith("{"):
                line = s
        if not line:
            return host, None, f"empty probe output: {out[:180]!r}"
        return host, json.loads(line), None
    except subprocess.CalledProcessError as e:
        return host, None, f"exit {e.returncode}: {(e.output or '')[:200]}"
    except Exception as e:
        return host, None, str(e)[:200]


def bar(pct: float, width: int = 10, *, partial: bool = False) -> str:
    """Fixed-width bar using only full cells (█/░).

    Partial block glyphs (▏–▉) are intentionally disabled: many terminal fonts
    give them non-cell widths, which leaves uneven gaps between used/free.
    """
    pct = max(0.0, min(100.0, float(pct)))
    width = max(1, int(width))
    filled = int(round(pct / 100.0 * width))
    filled = min(width, max(0, filled))
    return "█" * filled + "░" * (width - filled)


def color(s: str, code: str, enable: bool) -> str:
    if not enable:
        return s
    return f"[{code}m{s}[0m"


def level_code(pct: float) -> str:
    if pct >= 75:
        return "91"  # red
    if pct >= 40:
        return "93"  # yellow
    if pct >= 10:
        return "92"  # green
    return "90"  # dim


def util_color(u: float, enable: bool) -> str:
    return color(f"{u:5.1f}%", level_code(u), enable)


def bar_color(pct: float, width: int, enable: bool, used_code: Optional[str] = None) -> str:
    """Color used (█) by level; free (░) always dim — clean used|free boundary."""
    pct = max(0.0, min(100.0, float(pct)))
    width = max(1, int(width))
    filled = int(round(pct / 100.0 * width))
    filled = min(width, max(0, filled))
    used = "█" * filled
    free = "░" * (width - filled)
    if not enable:
        return used + free
    return color(used, used_code or level_code(pct), True) + color(free, "90", True)


def util_level_code(pct: float) -> str:
    """Load colors: idle is green, saturated is red (same scale as VRAM)."""
    if pct >= 75:
        return "91"  # red
    if pct >= 40:
        return "93"  # yellow
    return "92"  # green


def memory_level_code(pct: float) -> str:
    if pct >= 90:
        return "91"
    if pct >= 75:
        return "93"
    return "96"  # cyan for normal allocated memory


def short_gpu_name(name: str) -> str:
    n = (name or "").replace("NVIDIA ", "")
    for key in ("H100", "H800", "A100", "A800", "L40", "V100", "T4", "A10", "A30", "A40"):
        if key in n:
            return key
    return (n.split()[0] if n else "?")[:5]


def term_size(cols_fallback: int = 200, rows_fallback: int = 40) -> Tuple[int, int]:
    try:
        size = shutil.get_terminal_size((cols_fallback, rows_fallback))
        return max(60, size.columns), max(12, size.lines)
    except Exception:
        return cols_fallback, rows_fallback


def term_cols(fallback: int = 200) -> int:
    return term_size(fallback, 40)[0]


def wrap_cmd(cmd: str, width: int) -> List[str]:
    """Full cmdline, wrapped to width (width<=0 => single uncut line)."""
    cmd = " ".join((cmd or "?").split())
    if width <= 0 or len(cmd) <= width:
        return [cmd]
    out: List[str] = []
    while len(cmd) > width:
        window = cmd[:width]
        sp = window.rfind(" ")
        sl = window.rfind("/")
        if sp >= width // 4:
            br = sp
            out.append(cmd[:br])
            cmd = cmd[br + 1 :]
        elif sl >= width // 4:
            br = sl + 1
            out.append(cmd[:br])
            cmd = cmd[br:]
        else:
            out.append(cmd[:width])
            cmd = cmd[width:]
    if cmd:
        out.append(cmd)
    return out


_PATH_PREFIXES = (
    "/share_l3/wuqingliu/envs/flash_gdn/bin/",
    "/share_l3/wuqingliu/",
    "/share_l3/",
    "/opt/conda/envs/py312/bin/",
    "/opt/conda/envs/",
    "/usr/bin/",
    "/usr/local/bin/",
)


def normalize_cmd(cmd: str) -> str:
    """Collapse whitespace and compress common long path prefixes."""
    cmd = " ".join((cmd or "?").split())
    if cmd in ("?", "[No Such Process]"):
        return cmd
    for pref in _PATH_PREFIXES:
        cmd = cmd.replace(pref, "")
    # drop leading bare python -u for density (path already stripped)
    toks = cmd.split()
    if toks and os.path.basename(toks[0]).startswith("python"):
        i = 1
        while i < len(toks) and toks[i] in ("-u", "-O", "-B"):
            i += 1
        cmd = " ".join(toks[i:]) if i < len(toks) else cmd
    return cmd


def fit_cmd(cmd: str, width: int, align: str = "left") -> str:
    """Fit cmdline to width like nvitop: left=head (C-a), right=tail (C-e)."""
    cmd = normalize_cmd(cmd)
    if width <= 0 or len(cmd) <= width:
        return cmd
    if width <= 2:
        return cmd[:width]
    if align == "right":
        # show end of command (config, fname, etc.)
        return "…" + cmd[-(width - 1) :]
    # left / head: show beginning (script path, rank)
    return cmd[: width - 1] + "…"


def _format_running_time(seconds: object) -> str:
    """Format elapsed seconds with the same thresholds as nvitop 1.6.x."""
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError, OverflowError):
        return "N/A"
    days, day_seconds = divmod(total, 86400)
    if days >= 4:
        return f"{days + day_seconds / 86400:.1f} days"
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


class ProbeStreams:
    """One long-lived probe per host; the UI only ever reads the latest sample.

    Each host gets a reader thread that keeps ``probe --stream N`` running
    (over one reused ssh connection for remote hosts) and stores the newest
    JSON line.  A host that stops answering is shown as an error after
    ``stale_after`` seconds and restarted with a short back-off.  Probes
    that cannot stream (older installs print once and exit) are re-run every
    ``interval`` seconds instead.
    """

    def __init__(self, hosts: Sequence[str], interval: float, argv_for=None, stale_after: float = 0.0):
        self.interval = max(0.5, float(interval))
        self.stale_after = stale_after or max(10.0, 4 * self.interval)
        local_ips = _local_ips()
        self._argv_for = argv_for or self._default_argv
        self._hosts = [
            {
                "host": h,
                "label": f"{h} (local)" if is_local(h, local_ips) else h,
                "local": is_local(h, local_ips),
                "payload": None,
                "stamp": 0.0,
                "seq": 0,
                "seen": 0,
                "error": "connecting…",
                "proc": None,
            }
            for h in hosts
        ]
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads: List[threading.Thread] = []
        self.version = 0

    def _default_argv(self, host: str, local: bool) -> List[str]:
        cmd = _probe_shell_cmd(f"--stream {self.interval:g}", replace_shell=True)
        if local:
            return ["bash", "-lc", cmd]
        return _ssh_base() + [f"root@{host}", cmd]

    def start(self) -> None:
        for entry in self._hosts:
            thread = threading.Thread(target=self._run, args=(entry,), daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for entry in self._hosts:
            proc = entry["proc"]
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

    def _set(self, entry: dict, **fields) -> None:
        with self._lock:
            entry.update(fields)
            self.version += 1

    def _run(self, entry: dict) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            started = time.monotonic()
            samples = 0
            noise = ""
            try:
                proc = subprocess.Popen(
                    self._argv_for(entry["host"], entry["local"]),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self._set(entry, error=str(exc)[:200])
                self._stop.wait(backoff)
                backoff = min(10.0, backoff * 2)
                continue
            entry["proc"] = proc
            for line in proc.stdout:
                text = line.strip()
                if not text.startswith("{"):
                    noise = text[:200] or noise
                    continue
                try:
                    payload = json.loads(text)
                except ValueError:
                    continue
                samples += 1
                backoff = 1.0
                with self._lock:
                    entry.update(payload=payload, stamp=time.monotonic(), error=None)
                    entry["seq"] += 1
                    self.version += 1
            proc.stdout.close()
            proc.wait()
            if self._stop.is_set():
                return
            if samples == 0:
                self._set(entry, error=noise or f"probe exited ({proc.returncode})")
                self._stop.wait(backoff)
                backoff = min(10.0, backoff * 2)
            else:
                # Ended after good samples: reconnect, but never faster than
                # ``interval`` (this also covers probes that cannot stream).
                self._stop.wait(max(0.2, self.interval - (time.monotonic() - started)))

    def snapshot(self) -> List[Tuple[str, Optional[dict], Optional[str]]]:
        now = time.monotonic()
        out = []
        with self._lock:
            for entry in self._hosts:
                payload, error = entry["payload"], entry["error"]
                if payload is not None and now - entry["stamp"] > self.stale_after:
                    payload, error = None, f"no data for {now - entry['stamp']:.0f}s (reconnecting)"
                elif payload is not None:
                    error = None
                out.append((entry["label"], payload, error))
        return out

    def drain(self) -> List[Tuple[str, Optional[dict], Optional[str]]]:
        """Hosts with a sample the caller has not seen yet (for history)."""
        fresh = []
        with self._lock:
            for entry in self._hosts:
                if entry["seq"] != entry["seen"]:
                    entry["seen"] = entry["seq"]
                    fresh.append((entry["label"], entry["payload"], None))
        return fresh

    def has_data(self) -> bool:
        with self._lock:
            return any(entry["payload"] is not None for entry in self._hosts)


def collect(hosts: Sequence[str]) -> List[Tuple[str, Optional[dict], Optional[str]]]:
    local_ips = _local_ips()

    def one(h: str):
        loc = is_local(h, local_ips)
        host, payload, err = run_probe(h, loc)
        label = f"{h} (local)" if loc else h
        return label, payload, err

    results: List[Tuple[str, Optional[dict], Optional[str]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(1, len(hosts)))) as ex:
        futs = [ex.submit(one, h) for h in hosts]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    order = {h: i for i, h in enumerate(hosts)}

    def key(item):
        label = item[0].replace(" (local)", "")
        return order.get(label, 999)

    results.sort(key=key)
    return results


def _auto_bar_w(cols: int) -> int:
    """Widen bars on large terminals (nvitop-like)."""
    # aim: two bars share ~half the width after fixed columns (~50)
    room = max(20, cols - 55)
    # each bar gets roughly half of room, clamp 12..28
    return max(12, min(28, room // 2))


def render(
    results: List[Tuple[str, Optional[dict], Optional[str]]],
    color_on: bool,
    show_procs: bool,
    cmd_width: int,
    cols: int,
    verbose: bool,
    cmd_align: str = "left",
    bar_w: int = 0,
) -> str:
    """nvitop-inspired layout: wide bars, 2 lines/GPU (metrics + full-width CMD).

    cmd_align: 'left' (Ctrl-A head) or 'right' (Ctrl-E tail).
    """
    if bar_w <= 0:
        bar_w = _auto_bar_w(cols)

    lines: List[str] = []
    total_gpus = 0
    total_procs = 0
    sum_util = 0.0
    sum_mem = 0.0
    for _, payload, err in results:
        if err or not payload:
            continue
        gs = payload.get("gpus") or []
        total_gpus += len(gs)
        total_procs += len(payload.get("procs") or [])
        for g in gs:
            sum_util += g.get("util") or 0.0
            if g.get("mem_total"):
                sum_mem += (g["mem_used"] / g["mem_total"]) * 100.0

    avg_u = sum_util / total_gpus if total_gpus else 0.0
    avg_m = sum_mem / total_gpus if total_gpus else 0.0
    align_tag = "HEAD" if cmd_align == "left" else "TAIL"

    width = min(cols, 240)
    sep = "─" * width

    lines.append(
        color(
            f" nvitop-cluster │ hosts={len(results)}  gpus={total_gpus}  "
            f"procs={total_procs}  avg-util={avg_u:.0f}%  avg-mem={avg_m:.0f}%  "
            f"CMD[{align_tag}]  {time.strftime('%H:%M:%S')} ",
            "1;37;44",
            color_on,
        )
        if color_on
        else (
            f" nvitop-cluster │ hosts={len(results)}  gpus={total_gpus}  "
            f"procs={total_procs}  avg-util={avg_u:.0f}%  avg-mem={avg_m:.0f}%  "
            f"CMD[{align_tag}]  {time.strftime('%H:%M:%S')}"
        )
    )

    # Metric line layout (nvitop-like dual bars):
    # HOST GPU TYPE | GPU-Util [bar] pct | MEM [bar] used/tot | TEMP PWR
    host_w = 16
    # CMD on second line: indent + almost full width
    cmd_indent = "    │ "
    # Reserve the user column too.  The previous calculation only subtracted
    # cmd_indent, so long commands wrapped by a few cells on real terminals.
    cmd_prefix_w = len(cmd_indent) + 8 + 2
    if cmd_width < 0:
        cmd_budget = 10**9
    elif cmd_width > 0:
        cmd_budget = cmd_width
    else:
        cmd_budget = max(20, cols - cmd_prefix_w)

    elapsed_values = [
        _format_running_time(proc.get("elapsed"))
        for _, payload, err in results
        if not err and payload
        for proc in payload.get("procs") or []
    ]
    time_w = max(4, max((len(value) for value in elapsed_values), default=4))

    # header for metric row
    u_label = f"{'GPU-Util':^{bar_w + 7}}"
    m_label = f"{'Memory-Usage':^{bar_w + 10}}"
    lines.append(
        f"{'HOST':<{host_w}} {'GPU':>3} {'TYPE':<5} "
        f"{u_label}  {m_label}  {'TEMP':>5} {'PWR':>6}  {'TIME':>{time_w}} {'PID':>7}"
    )
    lines.append(sep)

    prev_host_key = None
    for label, payload, err in results:
        short_host = label.replace(" (local)", "*")
        host_key = short_host.rstrip("*")
        is_local = short_host.endswith("*")
        if len(short_host) > host_w:
            short_host = short_host[: host_w - 1] + "…"

        # host section banner when host changes
        if host_key != prev_host_key:
            prev_host_key = host_key
            tag = " local " if is_local else " remote "
            title = f"─ {short_host}{tag}"
            lines.append(color(title + "─" * max(0, width - len(title)), "36", color_on))

        if err:
            lines.append(color(f"  ERROR  {err}", "91", color_on))
            continue
        if not payload:
            lines.append("  (no data)")
            continue
        gpus = payload.get("gpus") or []
        procs = payload.get("procs") or []
        if not gpus:
            lines.append("  (no GPUs)")
            continue

        by_gpu: Dict[int, List[dict]] = {}
        for p in procs:
            by_gpu.setdefault(int(p.get("gpu_index", -1)), []).append(p)

        for g in gpus:
            mem_pct = (g["mem_used"] / g["mem_total"] * 100.0) if g["mem_total"] else 0.0
            mem_s = f"{g['mem_used']/1024:.1f}/{g['mem_total']/1024:.0f}Gi"
            gi = int(g["index"])
            gtype = short_gpu_name(g.get("name", ""))
            ub = bar_color(g["util"], bar_w, color_on)
            mb = bar_color(mem_pct, bar_w, color_on)
            util_s = util_color(g["util"], color_on)
            mem_pct_s = color(f"{mem_pct:4.0f}%", level_code(mem_pct), color_on)
            temp_pct = min(100.0, max(0.0, (g["temp"] - 30) / 50.0 * 100.0))
            temp_s = color(f"{g['temp']:3.0f}C", level_code(temp_pct), color_on)
            pwr_s = f"{g['power']:4.0f}W"

            # Line 1: metrics (nvitop-style dual gauges)
            metric = (
                f"{short_host:<{host_w}} {gi:>3} {gtype:<5} "
                f"{ub} {util_s}  "
                f"{mb} {mem_pct_s} {mem_s:<9}  "
                f"{temp_s} {pwr_s}"
            )

            plist = by_gpu.get(gi) or []
            if not show_procs:
                lines.append(metric)
                continue

            if not plist:
                lines.append(metric + f"  {'-':>{time_w}} {'-':>7}")
                lines.append(
                    cmd_indent + color("(no compute process)", "90", color_on)
                )
                continue

            for j, p in enumerate(plist):
                raw_cmd = p.get("cmdline") or "?"
                pid = p["pid"]
                user = (p.get("user") or "?")[:8]
                elapsed_s = _format_running_time(p.get("elapsed"))
                elapsed_s = color(f"{elapsed_s:>{time_w}}", "90", color_on)
                if p.get("resolved"):
                    pid_s = color(f"{pid:>7}", "96", color_on)
                else:
                    pid_s = color(f"{pid:>7}", "91", color_on)

                if j == 0:
                    lines.append(metric + f"  {elapsed_s} {pid_s}")
                else:
                    # extra process on same GPU
                    lines.append(
                        f"{'':<{host_w}} {'↳':>3} {'':<5} "
                        f"{'':<{bar_w}} {'':>6}  "
                        f"{'':<{bar_w}} {'':>5} {'':<9}  "
                        f"{'':>4} {'':>5}  {elapsed_s} {pid_s}"
                    )

                if verbose:
                    for chunk in wrap_cmd(normalize_cmd(raw_cmd), max(20, cols - len(cmd_indent))):
                        piece = chunk if p.get("resolved") else color(chunk, "91", color_on)
                        lines.append(cmd_indent + piece)
                else:
                    cmd_s = fit_cmd(raw_cmd, cmd_budget, align=cmd_align)
                    if not p.get("resolved"):
                        cmd_s = color(cmd_s, "91", color_on)
                    lines.append(
                        f"{cmd_indent}{color(user, '90', color_on)}  {cmd_s}"
                    )

    lines.append(sep)
    lines.append(
        color(" GPU-Util / Memory-Usage bars  │  ", "90", color_on)
        + color(f"C-a head  C-e tail  [{align_tag}]", "96", color_on)
        + color("  │  g overview  j/k host  p procs  v verbose  q quit", "90", color_on)
    )
    return "\n".join(lines)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _pad_visible(text: str, width: int) -> str:
    if _visible_len(text) > width:
        # Narrow fallback: preserve cell correctness even if it means dropping
        # inline colors from this one clipped row.
        text = _fit_plain(_ANSI_RE.sub("", text), width)
    return text + " " * max(0, width - _visible_len(text))


def _fit_plain(text: str, width: int, align: str = "left") -> str:
    text = " ".join((text or "?").split())
    if len(text) <= width:
        return text
    if width <= 1:
        return text[:width]
    if align == "right":
        return "…" + text[-(width - 1) :]
    return text[: width - 1] + "…"


def _by_gpu(payload: Optional[dict]) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = {}
    for proc in (payload or {}).get("procs") or []:
        grouped.setdefault(int(proc.get("gpu_index", -1)), []).append(proc)
    return grouped


def _attention_reasons(gpu: dict, procs: Sequence[dict]) -> List[str]:
    """Return compact reasons why a GPU deserves operator attention."""
    reasons: List[str] = []
    total = float(gpu.get("mem_total") or 0.0)
    used = float(gpu.get("mem_used") or 0.0)
    mem_pct = used / total * 100.0 if total else 0.0
    util = float(gpu.get("util") or 0.0)
    temp = float(gpu.get("temp") or 0.0)
    if temp >= 80:
        reasons.append("hot")
    if mem_pct >= 95:
        reasons.append("mem")
    if procs and mem_pct >= 10 and util < 5:
        reasons.append("idle")
    if not procs and mem_pct >= 5:
        reasons.append("no-proc")
    if any(not p.get("resolved", False) for p in procs):
        reasons.append("pid")
    return reasons


def _cluster_stats(
    results: Sequence[Tuple[str, Optional[dict], Optional[str]]],
) -> Tuple[int, int, float, float]:
    total_gpus = 0
    total_procs = 0
    util_sum = 0.0
    mem_sum = 0.0
    for _, payload, err in results:
        if err or not payload:
            continue
        gpus = payload.get("gpus") or []
        total_gpus += len(gpus)
        total_procs += len(payload.get("procs") or [])
        for gpu in gpus:
            util_sum += float(gpu.get("util") or 0.0)
            total = float(gpu.get("mem_total") or 0.0)
            if total:
                mem_sum += float(gpu.get("mem_used") or 0.0) / total * 100.0
    avg_util = util_sum / total_gpus if total_gpus else 0.0
    avg_mem = mem_sum / total_gpus if total_gpus else 0.0
    return total_gpus, total_procs, avg_util, avg_mem


def _overview_entries(
    results: Sequence[Tuple[str, Optional[dict], Optional[str]]],
    attention_only: bool,
) -> List[Tuple[int, str, Optional[dict], Optional[str]]]:
    entries: List[Tuple[int, str, Optional[dict], Optional[str]]] = []
    for index, (label, payload, err) in enumerate(results):
        if not attention_only or err or not payload:
            entries.append((index, label, payload, err))
            continue
        grouped = _by_gpu(payload)
        flagged = [
            gpu
            for gpu in payload.get("gpus") or []
            if _attention_reasons(gpu, grouped.get(int(gpu.get("index", -1)), []))
        ]
        if flagged:
            filtered = dict(payload)
            filtered["gpus"] = flagged
            entries.append((index, label, filtered, err))
    return entries


def _overview_geometry(
    entries: Sequence[Tuple[int, str, Optional[dict], Optional[str]]],
    cols: int,
    rows: int,
) -> Tuple[int, int, int, int, int]:
    # Pick a grid by usable detail, not width alone.  Cards stay readable down
    # to 72 columns.  Wide cards can fold 8 GPU rows into two table columns,
    # allowing common 8-host jobs to use a compact 2-column x 4-row grid.
    max_columns = min(max(1, len(entries)), max(1, min(8, cols // 72)))
    max_gpus = max(
        (len((payload or {}).get("gpus") or []) for _, _, payload, _ in entries),
        default=1,
    )

    # If every host fits, choose the grid with the tallest useful chart.  At a
    # tie prefer wider cards.  Graphs need at least five lines to be legible.
    # Design references (principles only; no GPL TUI code is copied):
    # - nvitop auto/full/compact: https://github.com/XuehaiPan/nvitop#monitor-mode
    # - btop resizable history graphs: https://github.com/aristocratos/btop#configurability
    choices = []
    for candidate in range(1, max_columns + 1):
        host_rows = max(1, (len(entries) + candidate - 1) // candidate)
        # title + separator + footer are the only fixed rows.  Any division
        # remainder is distributed by render_overview across host rows.
        usable = rows - 3 - (host_rows - 1)
        per_block = usable // host_rows
        gap_width = 3 if candidate > 1 else 0
        block_width = (cols - gap_width * (candidate - 1)) // candidate
        gpu_columns = _gpu_columns(block_width, max_gpus)
        gpu_rows = (max_gpus + gpu_columns - 1) // gpu_columns
        compact_height = max(4, gpu_rows + 4)
        if per_block < compact_height:
            continue
        surplus = per_block - compact_height
        graph_lines = min(7, surplus) if surplus >= 5 else 0
        exact_grid = int(len(entries) % candidate == 0)
        # Five rows already make a legible chart; past that prefer wider cards
        # (more room for BAR/COMMAND columns) over a slightly taller chart.
        graph_quality = min(graph_lines, 5) if graph_lines else -1
        choices.append(
            (
                graph_quality,
                exact_grid,
                block_width,
                -candidate,
                graph_lines,
                candidate,
                host_rows,
                per_block,
            )
        )

    if choices:
        _, _, _, _, history_lines, columns, block_rows, block_height = max(
            choices, key=lambda item: item[:4]
        )
        page_size = columns * block_rows
        return columns, block_height, block_rows, page_size, history_lines

    # Compact pagination fallback when even the full host set cannot fit.
    fallback = []
    for candidate in range(1, max_columns + 1):
        gap_width = 3 if candidate > 1 else 0
        block_width = (cols - gap_width * (candidate - 1)) // candidate
        gpu_columns = _gpu_columns(block_width, max_gpus)
        gpu_rows = (max_gpus + gpu_columns - 1) // gpu_columns
        compact_height = max(4, gpu_rows + 4)
        block_rows = max(1, (rows - 2) // (compact_height + 1))
        page_size = candidate * block_rows
        fallback.append((page_size, block_width, candidate, block_rows, compact_height))
    page_size, _, columns, block_rows, compact_height = max(
        fallback, key=lambda item: (item[0], item[1])
    )
    return columns, compact_height, block_rows, page_size, 0


def _history_key(label: str, gpu_index: int, metric: str) -> Tuple[str, int, str]:
    return label.replace(" (local)", ""), gpu_index, metric


def _update_history(
    history: dict,
    results: Sequence[Tuple[str, Optional[dict], Optional[str]]],
    maxlen: int = 512,
) -> None:
    """Append per-GPU and host-average samples to bounded history windows."""
    for label, payload, err in results:
        if err or not payload:
            continue
        gpus = payload.get("gpus") or []
        host_values = {"util": [], "mem": []}
        for gpu in gpus:
            gi = int(gpu.get("index", -1))
            total = float(gpu.get("mem_total") or 0.0)
            used = float(gpu.get("mem_used") or 0.0)
            values = {
                "util": float(gpu.get("util") or 0.0),
                "mem": used / total * 100.0 if total else 0.0,
            }
            for metric, value in values.items():
                host_values[metric].append(value)
                key = _history_key(label, gi, metric)
                if key not in history:
                    history[key] = deque(maxlen=maxlen)
                history[key].append(value)
        for metric, values in host_values.items():
            if not values:
                continue
            key = _history_key(label, -1, metric)
            if key not in history:
                history[key] = deque(maxlen=maxlen)
            history[key].append(sum(values) / len(values))


_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _set_braille_pixel(canvas: List[List[int]], x: int, y: int) -> None:
    if y < 0 or y >= len(canvas) * 4 or x < 0 or x >= len(canvas[0]) * 2:
        return
    canvas[y // 4][x // 2] |= _BRAILLE_BITS[y % 4][x % 2]


def _draw_braille_segment(
    canvas: List[List[int]], x0: int, y0: int, x1: int, y1: int
) -> None:
    """Draw a connected segment on a 2x4 subpixel-per-cell Braille canvas."""
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        _set_braille_pixel(canvas, x0, y0)
        if x0 == x1 and y0 == y1:
            break
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x0 += sx
        if doubled <= dx:
            error += dx
            y0 += sy


def _history_chart(
    values: Sequence[float],
    width: int,
    height: int,
    title: str,
    latest: float,
    code: str,
    color_on: bool,
) -> List[str]:
    """Render a connected 0–100 trace on a high-resolution Braille canvas."""
    width = max(12, width)
    height = max(5, height)
    plot_height = height - 2  # title + time axis
    plot_width = max(4, width - 4)
    canvas = [[0 for _ in range(plot_width)] for _ in range(plot_height)]
    pixel_width = plot_width * 2
    pixel_height = plot_height * 4
    recent = [max(0.0, min(100.0, float(value))) for value in list(values)[-pixel_width:]]
    offset = pixel_width - len(recent)
    points = [
        (offset + index, int(round((100.0 - value) / 100.0 * (pixel_height - 1))))
        for index, value in enumerate(recent)
    ]
    if len(points) == 1:
        _set_braille_pixel(canvas, *points[0])
    else:
        for first, second in zip(points, points[1:]):
            _draw_braille_segment(canvas, first[0], first[1], second[0], second[1])

    lines = [color(_fit_plain(f"{title}  now {latest:3.0f}%", width), code, color_on)]
    middle = (plot_height - 1) // 2
    for row, cells in enumerate(canvas):
        if row == 0:
            label = "100"
        elif row == plot_height - 1:
            label = "  0"
        elif row == middle:
            label = " 50"
        else:
            label = "   "
        trace = color(
            "".join(chr(0x2800 + bits) if bits else " " for bits in cells),
            code,
            color_on,
        )
        lines.append(f"{label}┤{trace}")
    lines.append("   └" + "─" * max(1, plot_width - 1) + "▶")
    return [_pad_visible(line, width) for line in lines[:height]]


def _host_history_lines(
    history: Optional[dict],
    label: str,
    width: int,
    history_lines: int,
    avg_util: float,
    avg_mem: float,
    color_on: bool,
) -> List[str]:
    if history_lines < 5:
        return []
    util_values = (history or {}).get(_history_key(label, -1, "util"), (avg_util,))
    mem_values = (history or {}).get(_history_key(label, -1, "mem"), (avg_mem,))
    inner_width = max(24, width - 2)
    gap = "   "
    chart_width = (inner_width - len(gap)) // 2
    util_chart = _history_chart(
        util_values, chart_width, history_lines, "UTIL HISTORY", avg_util,
        util_level_code(avg_util), color_on,
    )
    mem_chart = _history_chart(
        mem_values, chart_width, history_lines, "VRAM HISTORY", avg_mem,
        memory_level_code(avg_mem), color_on,
    )
    return [
        _pad_visible(left, chart_width) + gap + _pad_visible(right, chart_width)
        for left, right in zip(util_chart, mem_chart)
    ]


def _card_row(content: str, width: int) -> str:
    return "│" + _pad_visible(content, max(1, width - 2)) + "│"


def _card_top(left: str, right: str, width: int, code: str, color_on: bool) -> str:
    inner_width = max(1, width - 2)
    left = f"─{left} "
    right = f" {right}─"
    if len(left) + len(right) > inner_width:
        inside = _fit_plain(left + right, inner_width)
    else:
        inside = left + "─" * (inner_width - len(left) - len(right)) + right
    return color("╭" + inside + "╮", code, color_on)


def _card_bottom(width: int, color_on: bool) -> str:
    return color("╰" + "─" * max(1, width - 2) + "╯", "36", color_on)


def _gpu_columns(width: int, gpu_count: int) -> int:
    """Fold GPU rows into two table columns only when each cell can hold a COMMAND."""
    return 2 if width >= 210 and gpu_count >= 4 else 1


_COMMAND_MIN = 16
_BAR_MAX = 24
_BAR_MIN = 14
_SCROLL_CPS = 8.0  # characters per second while a long command scrolls
_SCROLL_HOLD = 2.0  # seconds to rest at each end
_animating = [False]  # set by render when some COMMAND text is scrolling


def _table_spec(
    cell_width: int, show_procs: bool, show_type: bool = True, command_need: int = 0
) -> dict:
    """Pick gauge width and optional columns for one GPU table cell.

    TEMP and PWR are always shown.  COMMAND is the full command: it gets
    ``command_need`` columns when the gauges can still keep ``_BAR_MIN``;
    otherwise it takes about 60% of the width and the command scrolls.
    Only the absolute USED/TOTAL column is shed, and only when the gauges
    would otherwise fall under ``_BAR_MIN``.
    """
    process_cols = 12 if show_procs else 0  # TIME (2+8) and COMMAND separator (2)
    prefix = 23 if show_type else 17
    keep_used = True
    while True:
        extra = 11 + 5 + 6 if keep_used else 5 + 6  # USED/TOTAL, TEMP, PWR
        remaining = cell_width - prefix - process_cols - extra
        if show_procs:
            if command_need and command_need <= remaining - 2 * _BAR_MIN:
                command_w = max(_COMMAND_MIN, command_need)  # the whole command fits
            else:
                command_w = max(_COMMAND_MIN, min(remaining * 6 // 10, remaining - 2 * _BAR_MIN))
        else:
            command_w = 0
        gauge = (remaining - command_w) // 2
        if gauge >= _BAR_MIN or not keep_used:
            break
        keep_used = False
    gauge = max(4, min(_BAR_MAX, gauge))
    command_w = max(0, remaining - 2 * gauge) if show_procs else 0
    return {
        "gauge": gauge,
        "command_w": command_w,
        "used": keep_used,
        "temp": True,
        "power": True,
        "type": show_type,
        "span": command_need,
    }


def _marquee(
    text: str, width: int, clock: float, align: str = "left", span: int = 0
) -> str:
    """``text`` cropped to ``width``; long text scrolls with the clock.

    It rests at the head, scrolls to the tail, rests there, then restarts.
    ``span`` is the longest text in the column: every row follows the same
    schedule (each clamped to its own length) so the column moves as one.
    ``…`` marks the side that still has hidden text.  ``align='right'``
    starts at the tail instead.
    """
    if len(text) <= width:
        return text
    if width <= 2:
        return text[:width]
    _animating[0] = True
    own_max = len(text) - width
    max_off = max(own_max, max(span, len(text)) - width)
    travel = max_off / _SCROLL_CPS
    phase = clock % (2 * _SCROLL_HOLD + travel)
    if phase < _SCROLL_HOLD:
        off = 0
    elif phase < _SCROLL_HOLD + travel:
        off = int((phase - _SCROLL_HOLD) * _SCROLL_CPS)
    else:
        off = max_off
    if align == "right":
        off = max_off - off
    off = max(0, min(off, own_max))
    window = list(text[off : off + width])
    if off > 0:
        window[0] = "…"
    if off < own_max:
        window[-1] = "…"
    return "".join(window)


def _elapsed_code(seconds: object) -> str:
    try:
        total = float(seconds)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "90"
    if total < 300:
        return "93"  # just (re)started
    if total >= 86400:
        return "96"  # long-running
    return "37"


def _table_header(spec: dict, show_procs: bool) -> str:
    metric = spec["gauge"] + 5
    text = f" {'#':>2} " + (f"{'TYPE':<5}  " if spec["type"] else " ")
    text += f"{'UTIL':<{metric}}  {'VRAM':<{metric}}"
    if spec["used"]:
        text += f"  {'USED/TOTAL':<9}"
    if spec["temp"]:
        text += f" {'TEMP':>4}"
    if spec["power"]:
        text += f" {'PWR':>5}"
    if show_procs:
        text += f"  {'TIME':>8}  COMMAND"
    return text


def _lead_proc(procs: Sequence[dict]) -> dict:
    """The process that represents a GPU: most memory, then lowest PID."""
    return max(procs, key=lambda p: (float(p.get("mem_mib") or 0.0), -int(p.get("pid") or 0)))


def _gpu_table_cell(
    gpu: dict,
    procs: Sequence[dict],
    width: int,
    spec: dict,
    show_procs: bool,
    color_on: bool,
    repeat: bool = False,
    cmd_align: str = "left",
    clock: float = 0.0,
) -> str:
    gi = int(gpu.get("index", -1))
    total = float(gpu.get("mem_total") or 0.0)
    used = float(gpu.get("mem_used") or 0.0)
    mem_pct = used / total * 100.0 if total else 0.0
    util = float(gpu.get("util") or 0.0)
    temp = float(gpu.get("temp") or 0.0)
    power = float(gpu.get("power") or 0.0)
    gauge = spec["gauge"]
    util_code = util_level_code(util)
    mem_code = memory_level_code(mem_pct)
    row = (
        f" {gi:>2} "
        + (f"{short_gpu_name(gpu.get('name', '')):<5}  " if spec["type"] else " ")
        + bar_color(util, gauge, color_on, util_code)
        + " "
        + color(f"{util:>3.0f}%", util_code, color_on)
        + "  "
        + bar_color(mem_pct, gauge, color_on, mem_code)
        + " "
        + color(f"{mem_pct:>3.0f}%", mem_code, color_on)
    )
    if spec["used"]:
        row += f"  {f'{used / 1024:.1f}/{total / 1024:.0f}G':<9}"
    if spec["temp"]:
        row += " " + color(
            f"{temp:>3.0f}C",
            level_code(min(100.0, max(0.0, (temp - 30) * 2))),
            color_on,
        )
    if spec["power"]:
        row += f" {power:>4.0f}W"
    if show_procs:
        reason = _attention_reasons(gpu, procs)
        reason_s = color(f"⚠ {'+'.join(reason)}", "91", color_on) + " " if reason else ""
        if procs:
            lead = _lead_proc(procs)
            cmds = {normalize_cmd(p.get("cmdline") or "?") for p in procs}
            lead_cmd = normalize_cmd(lead.get("cmdline") or "?")
            extra = f" +{len(cmds) - 1}" if len(cmds) > 1 else ""
            elapsed = lead.get("elapsed")
            if repeat:
                job = color('"', "90", color_on)  # same command as the row above
            else:
                reason_w = _visible_len(reason_s)
                text = _marquee(
                    lead_cmd,
                    max(1, spec["command_w"] - reason_w - len(extra)),
                    clock,
                    cmd_align,
                    spec["span"],
                )
                job = color(text, "96" if lead.get("resolved") else "91", color_on) + extra
            row += "  " + color(f"{_format_running_time(elapsed):>8}", _elapsed_code(elapsed), color_on)
            row += "  " + reason_s + job
        else:
            row += "  " + color(f"{'—':>8}", "90", color_on) + "  " + reason_s
    elif _attention_reasons(gpu, procs):
        row += " " + color(f"⚠ {'+'.join(_attention_reasons(gpu, procs))}", "91", color_on)
    return _pad_visible(row, width)


def _title_right(parts: Sequence[str], room: int) -> str:
    """Longest prefix of ``parts`` (joined by ·) that fits ``room``."""
    for count in range(len(parts), 0, -1):
        text = " · ".join(parts[:count])
        if len(text) <= room:
            return text
    return ""


def _overview_block(
    entry: Tuple[int, str, Optional[dict], Optional[str]],
    width: int,
    height: int,
    color_on: bool,
    show_procs: bool,
    cmd_align: str,
    selected_host: int,
    history_lines: int,
    history: Optional[dict],
    clock: float = 0.0,
) -> List[str]:
    index, label, payload, err = entry
    local = label.endswith(" (local)")
    host = label.replace(" (local)", "")
    selected = index == selected_host
    gpus = (payload or {}).get("gpus") or []
    grouped = _by_gpu(payload)
    tag = "local" if local else "remote"
    header_code = "1;96" if selected else "36"
    host_title = f"▸ {host} {tag}" if selected else f" {host} {tag}"
    left = f"─{host_title} "

    if gpus:
        utils = [float(g.get("util") or 0.0) for g in gpus]
        temps = [float(g.get("temp") or 0.0) for g in gpus]
        powers = [float(g.get("power") or 0.0) for g in gpus]
        avg_util = sum(utils) / len(utils)
        avg_mem = sum(
            float(g.get("mem_used") or 0.0) / float(g.get("mem_total") or 1.0) * 100.0
            for g in gpus
        ) / len(gpus)
        gpu_types = sorted({short_gpu_name(gpu.get("name", "")) for gpu in gpus})
        gpu_tag = f"{len(gpus)}×{gpu_types[0]}" if len(gpu_types) == 1 else f"{len(gpus)} GPUs"
        attention_count = sum(
            bool(_attention_reasons(gpu, grouped.get(int(gpu.get("index", -1)), [])))
            for gpu in gpus
        )
        parts = [
            gpu_tag,
            f"busy {sum(value >= 5 for value in utils)}/{len(gpus)}",
            f"{min(temps):.0f}–{max(temps):.0f}C",
            f"{sum(powers) / 1000.0:.1f}kW",
        ]
        if attention_count:
            parts.insert(2, f"ATTN {attention_count}")
        right = _title_right(parts, max(1, width - 2 - len(left) - 3))
    else:
        avg_util = avg_mem = 0.0
        right = ""
    lines = [_card_top(host_title, right, width, header_code, color_on)]

    if err:
        lines.append(_card_row(color(f" ERROR  {err}", "91", color_on), width))
    elif not payload:
        lines.append(_card_row(color(" (no data)", "91", color_on), width))
    elif not gpus:
        lines.append(_card_row(" (no GPUs)", width))
    else:
        gpu_columns = _gpu_columns(width, len(gpus))
        gpu_rows = (len(gpus) + gpu_columns - 1) // gpu_columns
        table_gap = " │ " if gpu_columns > 1 else ""
        table_inner_width = width - 2 - len(table_gap) * (gpu_columns - 1)
        cell_width, cell_remainder = divmod(table_inner_width, gpu_columns)
        cell_widths = [
            cell_width + (1 if column < cell_remainder else 0) for column in range(gpu_columns)
        ]

        cmd_of = {
            int(gpu.get("index", -1)): (
                normalize_cmd(_lead_proc(grouped[int(gpu.get("index", -1))]).get("cmdline") or "?"),
                len({normalize_cmd(p.get("cmdline") or "?") for p in grouped[int(gpu.get("index", -1))]}),
            )
            for gpu in gpus
            if grouped.get(int(gpu.get("index", -1)))
        }
        mixed_types = len({short_gpu_name(g.get("name", "")) for g in gpus}) > 1
        command_need = max((len(cmd) for cmd, _ in cmd_of.values()), default=0)
        spec = _table_spec(min(cell_widths), show_procs, mixed_types, command_need)
        # Vertical budget: the table is fixed; the chart gets what is left but
        # never more than the table is tall (a taller chart dwarfs the data),
        # followed by one breathing row when there is room for it.
        rest = (height - 2) - (1 + gpu_rows)
        graph = min(rest, gpu_rows + 2) if rest >= 5 else 0
        spacer = 1 if graph and rest > graph else 0

        lines.extend(
            _card_row(chart_line, width)
            for chart_line in _host_history_lines(
                history, label, width, graph, avg_util, avg_mem, color_on
            )
        )
        if spacer:
            lines.append(_card_row("", width))
        header_cell = color(_table_header(spec, show_procs), "2", color_on)
        lines.append(
            _card_row(
                table_gap.join(_pad_visible(header_cell, w) for w in cell_widths),
                width,
            )
        )
        for row_index in range(gpu_rows):
            cells = []
            for column in range(gpu_columns):
                gpu_index = row_index + column * gpu_rows
                if gpu_index >= len(gpus):
                    cells.append(" " * cell_widths[column])
                    continue
                gpu = gpus[gpu_index]
                gi = int(gpu.get("index", -1))
                above = int(gpus[gpu_index - 1].get("index", -1)) if row_index else None
                repeat = (
                    above is not None
                    and gi in cmd_of
                    and cmd_of.get(above) == cmd_of[gi]
                    and cmd_of[gi][1] == 1
                )
                cells.append(
                    _gpu_table_cell(
                        gpu,
                        grouped.get(gi) or [],
                        cell_widths[column],
                        spec,
                        show_procs,
                        color_on,
                        repeat,
                        cmd_align,
                        clock,
                    )
                )
            lines.append(_card_row(table_gap.join(cells), width))
    while len(lines) < height - 1:
        lines.append(_card_row("", width))
    lines.append(_card_bottom(width, color_on))
    return [_pad_visible(line, width) for line in lines[:height]]


def render_overview(
    results: List[Tuple[str, Optional[dict], Optional[str]]],
    color_on: bool,
    show_procs: bool,
    cols: int,
    rows: int,
    cmd_align: str = "left",
    selected_host: int = 0,
    attention_only: bool = False,
    history: Optional[dict] = None,
    clock: float = 0.0,
) -> str:
    """Render an all-host dashboard that adapts to terminal width and height."""
    width = cols
    entries = _overview_entries(results, attention_only)
    total_gpus, total_procs, avg_util, avg_mem = _cluster_stats(results)
    attention_tag = "  ATTENTION" if attention_only else ""
    if entries:
        columns, block_height, _block_rows, page_size, history_lines = _overview_geometry(
            entries, cols, rows
        )
    else:
        columns, block_height, _block_rows, page_size, history_lines = 1, 3, 1, 1, 0
    density = "COMPACT" if history_lines == 0 else ("RICH" if history_lines <= 7 else "FULL")
    title = (
        f" nvitop-cluster OVERVIEW/{density}{attention_tag} │ hosts={len(results)}  "
        f"gpus={total_gpus}  "
        f"procs={total_procs}  avg-util={avg_util:.0f}%  avg-mem={avg_mem:.0f}%  "
        f"{time.strftime('%H:%M:%S')}"
    )
    lines = [color(_fit_plain(title, width), "1;37;44", color_on)]
    if not entries:
        lines.extend(
            [
                "",
                color(" No GPUs currently require attention.", "92", color_on),
                "─" * width,
                color(
                    _fit_plain(
                        " x all GPUs  │  g overview  j/k host  Enter detail  p procs  q quit",
                        width,
                    ),
                    "90",
                    color_on,
                ),
            ]
        )
        return "\n".join(lines)

    selected_pos = next((i for i, item in enumerate(entries) if item[0] == selected_host), 0)
    page = selected_pos // page_size
    page_count = max(1, (len(entries) + page_size - 1) // page_size)
    visible = entries[page * page_size : (page + 1) * page_size]
    visible_rows = max(1, (len(visible) + columns - 1) // columns)
    available_card_height = rows - 3 - (visible_rows - 1)
    row_height, row_remainder = divmod(available_card_height, visible_rows)
    row_height = max(block_height, row_height)
    # A card never needs to be taller than table + chart + borders; any
    # further height is spread as gaps between host rows (at most two extra
    # blank lines each) instead of stretching the cards.
    block_width_hint = width if columns == 1 else (width - 3 * (columns - 1)) // columns
    max_gpus = max((len((e[2] or {}).get("gpus") or []) for e in visible), default=1)
    gpu_rows = -(-max_gpus // _gpu_columns(block_width_hint, max_gpus))
    card_cap = 2 * gpu_rows + 6
    heights = [
        min(card_cap, row_height + (1 if index < row_remainder else 0))
        for index in range(visible_rows)
    ]
    spare = available_card_height - sum(heights)
    gap_extra = min(2, spare // (visible_rows - 1)) if visible_rows > 1 else 0

    card_gap = 3
    block_width = width if columns == 1 else (width - card_gap * (columns - 1)) // columns
    for grid_row, offset in enumerate(range(0, len(visible), columns)):
        current_height = heights[grid_row]
        row_entries = visible[offset : offset + columns]
        row_columns = len(row_entries)
        blocks = [
            _overview_block(
                entry,
                block_width,
                current_height,
                color_on,
                show_procs,
                cmd_align,
                selected_host,
                history_lines,
                history,
                clock,
            )
            for entry in row_entries
        ]
        if row_columns == columns and row_columns > 1:
            gap_total = width - block_width * row_columns
            gap_width, gap_remainder = divmod(gap_total, row_columns - 1)
            gaps = [gap_width + (1 if index < gap_remainder else 0) for index in range(row_columns - 1)]
            left_margin = right_margin = 0
        else:
            gaps = [card_gap] * max(0, row_columns - 1)
            used = block_width * row_columns + sum(gaps)
            left_margin = max(0, (width - used) // 2)
            right_margin = max(0, width - used - left_margin)
        for row in range(current_height):
            pieces = [" " * left_margin, blocks[0][row]]
            for index, block in enumerate(blocks[1:]):
                pieces.extend((" " * gaps[index], block[row]))
            pieces.append(" " * right_margin)
            lines.append("".join(pieces))
        if offset + columns < len(visible):
            lines.extend([""] * (1 + gap_extra))

    lines.extend([""] * max(0, rows - 2 - len(lines)))  # keep the footer on the last row
    lines.append("─" * width)
    page_tag = f"page {page + 1}/{page_count}" if page_count > 1 else "all hosts"
    lines.append(
        color(
            _fit_plain(
                f" {page_tag}  density={density.lower()}  │  g overview  j/k host  Enter detail  p procs  "
                "x attention  [/] page  C-a/C-e CMD  q quit",
                width,
            ),
            "90",
            color_on,
        )
    )
    return "\n".join(lines)


def _detail_line_estimate(
    results: Sequence[Tuple[str, Optional[dict], Optional[str]]], show_procs: bool
) -> int:
    lines = 4  # title, table header, separators/footer
    for _, payload, err in results:
        lines += 1  # host banner
        if err or not payload:
            lines += 1
            continue
        grouped = _by_gpu(payload)
        for gpu in payload.get("gpus") or []:
            lines += 1
            if show_procs:
                lines += max(1, len(grouped.get(int(gpu.get("index", -1)), [])))
    return lines


def render_dashboard(
    results: List[Tuple[str, Optional[dict], Optional[str]]],
    color_on: bool,
    show_procs: bool,
    cmd_width: int,
    cols: int,
    rows: int,
    verbose: bool,
    cmd_align: str,
    layout: str,
    selected_host: int,
    attention_only: bool,
    history: Optional[dict] = None,
    clock: float = 0.0,
) -> str:
    _animating[0] = False
    effective = layout
    if effective == "auto":
        effective = "overview" if _detail_line_estimate(results, show_procs) > rows else "detail"
    if effective == "overview":
        return render_overview(
            results,
            color_on=color_on,
            show_procs=show_procs,
            cols=cols,
            rows=rows,
            cmd_align=cmd_align,
            selected_host=selected_host,
            attention_only=attention_only,
            history=history,
            clock=clock,
        )
    detail_results = results
    if layout == "detail" and results:
        detail_results = [results[selected_host % len(results)]]
    return render(
        detail_results,
        color_on=color_on,
        show_procs=show_procs,
        cmd_width=cmd_width,
        cols=cols,
        verbose=verbose,
        cmd_align=cmd_align,
    )


class _CbreakTTY:
    """cbreak stdin for single-key reads (Ctrl-A / Ctrl-E)."""

    def __init__(self):
        self.fd = None
        self.old = None

    def __enter__(self):
        if not sys.stdin.isatty():
            return self
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.fd is not None and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


def _read_keys(timeout: float, state: dict) -> bool:
    """Wait up to timeout; handle keys. Returns True if need immediate redraw.

    State includes layout, selected_host, show_procs, and attention_only.
    """
    if not sys.stdin.isatty():
        time.sleep(timeout)
        return False
    end = time.monotonic() + max(0.0, timeout)
    redraw = False
    while True:
        remain = end - time.monotonic()
        if remain <= 0:
            break
        r, _, _ = select.select([sys.stdin], [], [], min(0.2, remain))
        if not r:
            continue
        ch = os.read(sys.stdin.fileno(), 1)
        if not ch:
            break
        # bytes
        if ch == b"\x01":  # Ctrl-A — show command head (like nvitop)
            state["cmd_align"] = "left"
            redraw = True
            break
        if ch == b"\x05":  # Ctrl-E — show command tail
            state["cmd_align"] = "right"
            redraw = True
            break
        if ch in (b"q", b"Q"):
            state["quit"] = True
            break
        if ch == b"\x03":  # Ctrl-C
            state["quit"] = True
            break
        if ch in (b"v", b"V"):
            state["verbose"] = not state.get("verbose", False)
            redraw = True
            break
        if ch in (b"g", b"G", b"\x1b", b"\x7f"):
            state["layout"] = "overview"
            redraw = True
            break
        if ch in (b"d", b"D", b"\r", b"\n"):
            state["layout"] = "detail"
            redraw = True
            break
        if ch in (b"j", b"J"):
            state["host_move"] = 1
            redraw = True
            break
        if ch in (b"k", b"K"):
            state["host_move"] = -1
            redraw = True
            break
        if ch in (b"p", b"P"):
            state["show_procs"] = not state.get("show_procs", True)
            redraw = True
            break
        if ch in (b"x", b"X"):
            state["attention_only"] = not state.get("attention_only", False)
            state["layout"] = "overview"
            redraw = True
            break
        if ch == b"]":
            state["page_move"] = 1
            redraw = True
            break
        if ch == b"[":
            state["page_move"] = -1
            redraw = True
            break
        if ch == b"a":  # also accept plain a/e without ctrl for convenience
            state["cmd_align"] = "left"
            redraw = True
            break
        if ch == b"e":
            state["cmd_align"] = "right"
            redraw = True
            break
    return redraw



def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-node GPU view from MPI hostfile")
    ap.add_argument("-f", "--hostfile", default=None, help="hostfile path (default: /etc/mpi/hostfile)")
    ap.add_argument(
        "-w",
        "--watch",
        type=float,
        nargs="?",
        const=2.0,
        default=2.0,
        help="refresh interval seconds (default: 2). Use -1/--once for single shot.",
    )
    ap.add_argument(
        "-1",
        "--once",
        action="store_true",
        help="print once and exit (disable default watch)",
    )
    ap.add_argument(
        "-p",
        "--procs",
        action="store_true",
        default=True,
        help="show compute processes with resolved names (default: on)",
    )
    ap.add_argument(
        "--no-procs",
        action="store_true",
        help="hide process rows",
    )
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="multi-line full cmdline (default: one dense line per GPU)",
    )
    ap.add_argument(
        "--cmd-width",
        type=int,
        default=0,
        help="cmdline width: 0=fit terminal (default), -1=no truncate, >0=fixed",
    )
    ap.add_argument(
        "--cmd-align",
        choices=("left", "right", "head", "tail"),
        default="left",
        help="initial CMD truncate side: left/head=Ctrl-A, right/tail=Ctrl-E (default left)",
    )
    ap.add_argument(
        "--layout",
        choices=("auto", "overview", "detail"),
        default="auto",
        help="layout: auto fits all hosts to terminal height (default)",
    )
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--ascii", action="store_true", help="ASCII bars")
    args = ap.parse_args(argv)

    show_procs = args.procs and not args.no_procs
    watch = None if args.once else float(args.watch)
    align0 = args.cmd_align
    if align0 == "head":
        align0 = "left"
    if align0 == "tail":
        align0 = "right"

    hf = find_hostfile(args.hostfile)
    if not hf:
        print(
            "No hostfile found. Pass -f /path/to/hostfile or create /etc/mpi/hostfile",
            file=sys.stderr,
        )
        return 2
    hosts = parse_hostfile(hf)
    if not hosts:
        print(f"Empty hostfile: {hf}", file=sys.stderr)
        return 2

    probe_ok = os.path.isfile(PROBE)
    if not probe_ok:
        try:
            import importlib.util

            probe_ok = importlib.util.find_spec("nvitop_cluster.nvitop_cluster_probe") is not None
        except Exception:
            probe_ok = False
    if not probe_ok:
        print(
            f"Missing probe (script {PROBE} or package nvitop_cluster). "
            "Install with: pip install nvitop-cluster",
            file=sys.stderr,
        )
        return 2

    color_on = (not args.no_color) and sys.stdout.isatty() and os.environ.get("TERM", "") != "dumb"
    if args.ascii:
        global bar

        def bar(pct, width=10, partial=True):  # noqa: A001
            pct = max(0.0, min(100.0, pct))
            filled = int(round(pct / 100.0 * width))
            return "#" * filled + "-" * (width - filled)

    state = {
        "cmd_align": align0,
        "verbose": bool(args.verbose),
        "layout": args.layout,
        "selected_host": 0,
        "show_procs": show_procs,
        "attention_only": False,
        "host_move": 0,
        "page_move": 0,
        "quit": False,
    }
    # Probing every host over SSH takes seconds; it runs in a background
    # thread so scrolling, key handling and resizes never wait for it.
    cache: dict = {"res": None, "history": {}}
    painted: dict = {"lines": [], "size": None}

    def draw() -> None:
        cols, rows = term_size()
        if cache["res"] is None:
            text = "\n".join(
                [f" nvitop-cluster: probing {len(hosts)} host(s)…"] + [""] * (rows - 1)
            )
        else:
            text = _render_current(cols, rows)
        if watch is None:
            print(text)
            sys.stdout.flush()
            return
        lines = text.split("\n")
        out = []
        if painted["size"] != (cols, rows):
            out.append("\033[H\033[J")
            old: List[str] = []
        else:
            old = painted["lines"]
        for index, line in enumerate(lines):
            if index >= len(old) or old[index] != line:
                out.append(f"\033[{index + 1};1H{line}\033[K")
        if len(old) > len(lines):
            out.append(f"\033[{len(lines) + 1};1H\033[J")
        painted["lines"], painted["size"] = lines, (cols, rows)
        if out:
            sys.stdout.write("".join(out))
            sys.stdout.flush()

    def _render_current(cols: int, rows: int) -> str:
        results = cache["res"] or []

        # Apply navigation against the currently visible host set so attention
        # mode skips healthy hosts and page keys land on an actual card.
        entries = _overview_entries(results, state["attention_only"])
        visible_indices = [entry[0] for entry in entries]
        if not visible_indices:
            visible_indices = list(range(len(results)))
        if visible_indices:
            current = state["selected_host"]
            try:
                pos = visible_indices.index(current)
            except ValueError:
                pos = 0
            move = int(state.pop("host_move", 0) or 0)
            page_move = int(state.pop("page_move", 0) or 0)
            if page_move:
                _, _, _, page_size, _ = _overview_geometry(entries, cols, rows)
                move += page_move * page_size
            state["selected_host"] = visible_indices[(pos + move) % len(visible_indices)]
        else:
            state["host_move"] = 0
            state["page_move"] = 0

        return render_dashboard(
            results,
            color_on=color_on,
            show_procs=state["show_procs"],
            cmd_width=args.cmd_width,
            cols=cols,
            rows=rows,
            verbose=state["verbose"],
            cmd_align=state["cmd_align"],
            layout=state["layout"],
            selected_host=state["selected_host"],
            attention_only=state["attention_only"],
            history=cache["history"],
            clock=time.monotonic(),
        )

    def adopt(results) -> None:
        cache["res"] = results
        _update_history(cache["history"], results)

    if watch is None:
        adopt(collect(hosts))
        draw()
        return 0

    streams = ProbeStreams(hosts, watch)
    streams.start()
    last_sig = None
    try:
        with _CbreakTTY():
            sys.stdout.write("\033[?25l")
            while not state["quit"]:
                for entry in streams.drain():
                    _update_history(cache["history"], [entry])
                snap = streams.snapshot()
                sig = (streams.version, tuple(item[2] for item in snap))
                fresh = sig != last_sig
                last_sig = sig
                if streams.has_data():
                    cache["res"] = snap
                resized = painted["size"] != term_size()
                if fresh or resized or cache["res"] is None or state.get("dirty", True) or _animating[0]:
                    draw()
                    state["dirty"] = False
                # Frame pacing: one character per frame while text scrolls.
                if _read_keys(1.0 / _SCROLL_CPS if _animating[0] else 0.2, state):
                    state["dirty"] = True
    except KeyboardInterrupt:
        pass
    finally:
        streams.stop()
        sys.stdout.write("\033[?25h")
        close_connections([h for h in hosts if not is_local(h, _local_ips())])
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
