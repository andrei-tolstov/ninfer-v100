#!/usr/bin/env python3
"""Restarts a wedged NInfer server: work outstanding and no engine progress.

Polls GET /stats every --interval seconds. The server is wedged when its scheduler reports work
(running, prefilling, decode-ready, waiting, materializing, capture-pending or terminal-pending
requests) and none of its cumulative engine counters -- tokens, decode rounds, prefill and control
units, Host work, context transfers and pressure searches -- has advanced for --stall-seconds. An
unreachable server with work outstanding at the last poll counts as no progress: a frozen process
can stop answering entirely. The prefill counter advances per prefill chunk, so a long prefill is
progress, not a stall.

On a wedge it runs --restart-command once, then gives the server --grace-seconds to come back. A
server that restarted by itself (its uptime went down) or is still loading (503) resets the
detector and gets the same grace. After --max-restarts restarts within --restart-window-seconds it
stops restarting and only reports, since a wedge that keeps coming back needs a person.

Thermal protection is opt-in: --sensor-command prints one Celsius value and is read every poll. A
reading above --sensor-warn-c only warns; one above --sensor-critical-c held for --stop-after-s
seconds SIGKILLs the PID in --stop-server-pid-file, and every poll after that until the reading
cools, so hardware such as a power connector cools before the server draws power again. The PID
file is the launcher's to write; the watchdog never looks a process up by name.

Stdlib only; one status line per poll on stdout, plus a line whenever the sensor demands action.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

OUTSTANDING = ("running", "prefilling", "decode_ready", "waiting", "materializing",
               "capture_pending", "terminal_pending")

SENSOR_TIMEOUT_S = 15.0


@dataclass
class Poll:
    """One /stats poll: `loading` for a 503, `stats` on success, neither when unreachable."""
    stats: dict | None = None
    loading: bool = False
    error: str = ""


def poll(url: str, api_key: str | None, timeout: float) -> Poll:
    request = urllib.request.Request(url.rstrip("/") + "/stats")
    if api_key:
        request.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return Poll(stats=json.loads(response.read().decode("utf-8", "replace")))
    except urllib.error.HTTPError as error:
        return Poll(loading=error.code == 503, error=f"HTTP {error.code}")
    except (OSError, ValueError) as error:
        return Poll(error=type(error).__name__)


def outstanding_work(stats: dict) -> int:
    scheduler = stats.get("scheduler", {})
    return sum(int(scheduler.get(name, 0) or 0) for name in OUTSTANDING)


def progress_fingerprint(stats: dict) -> tuple:
    """Every cumulative counter that advances while the engine works."""
    tokens = stats.get("tokens", {})
    decode = stats.get("decode_batch", {})
    host = stats.get("host_work", {})
    cache = stats.get("context_cache", {})

    def moved(block: str) -> tuple:
        legs = cache.get(block, {})
        return tuple(legs.get(direction, {}).get("bytes", 0) for direction in ("d2h", "h2d", "d2d"))

    return (
        tokens.get("computed_prefill", 0),
        tokens.get("committed_decode", 0),
        decode.get("rounds", 0),
        host.get("units", {}).get("prefill", 0),
        host.get("units", {}).get("control", 0),
        host.get("elapsed_seconds", {}).get("total", 0.0),
        host.get("device_wait_seconds", 0.0),
        moved("main_kv_transfers"),
        moved("backend_kv_transfers"),
        moved("state_transfers"),
        cache.get("pressure", {}).get("searches", 0),
        cache.get("captures", {}).get("completed", 0),
        cache.get("captures", {}).get("aborted", 0),
    )


@dataclass
class Detector:
    stall_seconds: float
    grace_seconds: float
    max_restarts: int
    window_seconds: float
    fingerprint: tuple | None = None
    last_progress: float | None = None
    work_outstanding: bool = False
    last_uptime: float | None = None
    grace_until: float = 0.0
    restarts: list[float] = field(default_factory=list)
    stopped: bool = False

    def reset(self, now: float) -> None:
        self.fingerprint = None
        self.last_progress = None
        self.work_outstanding = False
        self.grace_until = now + self.grace_seconds

    def observe(self, result: Poll, now: float) -> str:
        """Updates the state from one poll and returns what it saw."""
        if result.loading:
            self.reset(now)
            self.last_uptime = None
            return "loading"
        if result.stats is None:
            # Silence keeps the last known work and lets its stall timer run.
            return f"unreachable ({result.error})"
        stats = result.stats
        uptime = float(stats.get("uptime_seconds", 0.0) or 0.0)
        if self.last_uptime is not None and uptime < self.last_uptime:
            self.reset(now)
        self.last_uptime = uptime
        work = outstanding_work(stats)
        self.work_outstanding = work > 0
        fingerprint = progress_fingerprint(stats)
        if fingerprint != self.fingerprint or not self.work_outstanding:
            self.fingerprint = fingerprint
            self.last_progress = now
        return f"work={work}"

    def stalled_for(self, now: float) -> float:
        if not self.work_outstanding or self.last_progress is None:
            return 0.0
        return now - self.last_progress

    def restart_due(self, now: float) -> bool:
        return (not self.stopped and now >= self.grace_until and
                self.stalled_for(now) >= self.stall_seconds)

    def record_restart(self, now: float) -> bool:
        """Counts a restart; False once the budget of the window is spent."""
        self.restarts = [t for t in self.restarts if now - t < self.window_seconds]
        if len(self.restarts) >= self.max_restarts:
            self.stopped = True
            return False
        self.restarts.append(now)
        self.reset(now)
        return True


def read_sensor(command: list[str]) -> float | None:
    """The Celsius value the operator's command prints; a failed reading is never a stall."""
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=SENSOR_TIMEOUT_S)
        found = re.search(r"-?\d+(?:\.\d+)?", out.stdout)
        return float(found.group(0)) if found else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def stop_server(pid_file: str) -> str:
    """SIGKILLs the exact server PID the launcher wrote; a process is never looked up by name."""
    try:
        with open(pid_file) as handle:
            pid = int(handle.read().strip())
        os.kill(pid, signal.SIGKILL)
        return f"SIGKILL sent to pid {pid}"
    except (OSError, ValueError) as error:
        return f"stop failed: {error}"


@dataclass
class Thermal:
    """Sensor reading and the stop that protects the hardware behind it."""

    label: str
    warn_c: float
    critical_c: float
    pid_file: str | None
    stop_after: float
    command: list[str] | None = None
    over_since: float | None = None
    last_stop_outcome: str | None = None
    warm_noted: bool = False

    @property
    def holding(self) -> bool:
        """Stopped the server, and the reading has not cooled back to critical yet."""
        return self.last_stop_outcome is not None

    def observe(self, now: float) -> tuple[str, list[str]]:
        """One reading: the fragment of this poll's status line, and the lines it forces."""
        if self.command is None:
            return "", []
        temp = read_sensor(self.command)
        if temp is None:
            return f"{self.label}=?", []
        note = f"{self.label}={temp:.1f}C"
        if temp <= self.critical_c:
            # Only a reading above critical runs the stop timer; cooling below it clears the guard.
            self.over_since = None
            self.last_stop_outcome = None
            if temp <= self.warn_c:
                self.warm_noted = False
                return note, []
            line = "" if self.warm_noted else (
                f"WARM: {self.label} {temp:.1f}C above {self.warn_c:.0f}C; above "
                f"{self.critical_c:.0f}C held for {self.stop_after:.0f}s stops the server")
            self.warm_noted = True
            return f"{note} warm", [line] if line else []
        if self.over_since is None:
            self.over_since = now
            if self.pid_file:
                line = (f"OVERHEAT: {self.label} {temp:.1f}C above {self.critical_c:.0f}C; the "
                        f"server stops in {self.stop_after:.0f}s unless the reading cools")
            else:
                line = (f"OVERHEAT: {self.label} {temp:.1f}C above {self.critical_c:.0f}C; no "
                        f"--stop-server-pid-file, so the server keeps running")
            return f"{note} critical", [line]
        if not self.pid_file or now - self.over_since < self.stop_after:
            return f"{note} critical", []
        # The signal is sent every poll while the reading stays high; only a new outcome repeats.
        outcome = stop_server(self.pid_file)
        if outcome == self.last_stop_outcome:
            return f"{note} stopped", []
        self.last_stop_outcome = outcome
        return f"{note} stopped", [f"SENSOR STOP: {self.label} {temp:.1f}C > "
                                   f"{self.critical_c:.0f}C - {outcome}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stats-url", default="http://127.0.0.1:8080",
                        help="base URL of the server's /stats, e.g. its --stats-port listener")
    parser.add_argument("--api-key-env", default="NINFER_API_KEY",
                        help="environment variable holding the server's --api-key, if it has one")
    parser.add_argument("--restart-command", required=True,
                        help="command that restarts the server, e.g. 'systemctl restart ninfer'")
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--stall-seconds", type=float, default=150.0,
                        help="work outstanding with no engine progress this long is a wedge")
    parser.add_argument("--grace-seconds", type=float, default=90.0,
                        help="no restart this long after a start, a restart or a load")
    parser.add_argument("--max-restarts", type=int, default=3)
    parser.add_argument("--restart-window-seconds", type=float, default=1800.0)
    parser.add_argument("--timeout", type=float, default=5.0, help="per-poll HTTP timeout")
    parser.add_argument("--sensor-command", default=None,
                        help="command that prints one temperature in Celsius, read every poll")
    parser.add_argument("--sensor-label", default="Sensor", help="name of that reading in the log")
    parser.add_argument("--sensor-warn-c", type=float, default=52.0,
                        help="a reading above this only warns")
    parser.add_argument("--sensor-critical-c", type=float, default=62.0,
                        help="a reading above this for --stop-after-s stops the server")
    parser.add_argument("--stop-server-pid-file", default=None,
                        help="file holding the server's PID, written by the launcher: SIGKILL it "
                             "while the sensor stays above critical, and every poll after until it "
                             "cools; the watchdog never looks a process up by name")
    parser.add_argument("--stop-after-s", type=float, default=60.0,
                        help="how long above --sensor-critical-c before the server is stopped")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    restart = shlex.split(args.restart_command)
    sensor_command = shlex.split(args.sensor_command) if args.sensor_command else None
    thermal = Thermal(args.sensor_label, args.sensor_warn_c, args.sensor_critical_c,
                      args.stop_server_pid_file, args.stop_after_s, sensor_command)
    detector = Detector(args.stall_seconds, args.grace_seconds, args.max_restarts,
                        args.restart_window_seconds)
    detector.reset(time.monotonic())
    while True:
        now = time.monotonic()
        seen = detector.observe(poll(args.stats_url, api_key, args.timeout), now)
        stalled = detector.stalled_for(now)
        state = "stopped" if detector.stopped else (
            "grace" if now < detector.grace_until else "watching")
        reading, alerts = thermal.observe(now)
        if reading:
            seen += " " + reading
        print(f"{time.strftime('%H:%M:%S')} {seen} stalled={stalled:.0f}s {state} "
              f"restarts={len(detector.restarts)}", flush=True)
        for alert in alerts:
            print(alert, flush=True)
        if detector.restart_due(now):
            if thermal.holding:
                print(f"WEDGE: work outstanding and no engine progress for {stalled:.0f}s; the "
                      f"restart waits for {args.sensor_label} to cool below "
                      f"{args.sensor_critical_c:.0f}C", flush=True)
            elif detector.record_restart(now):
                print(f"WEDGE: work outstanding and no engine progress for {stalled:.0f}s; "
                      f"running the restart command", flush=True)
                result = subprocess.run(restart, check=False)
                print(f"restart command exited {result.returncode}", flush=True)
            else:
                print(f"WEDGE REPEAT: {args.max_restarts} restarts within "
                      f"{args.restart_window_seconds:.0f}s; restarts stopped, needs a person",
                      flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
