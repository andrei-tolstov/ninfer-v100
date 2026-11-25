#!/usr/bin/env python3
"""Restarts a wedged NInfer server: work outstanding and no engine progress.

Polls GET /stats every --interval seconds. The server is wedged when its scheduler reports work
(running, prefilling, decode-ready, waiting, materializing, capture-pending or terminal-pending
requests) and none of its cumulative engine counters -- tokens, decode rounds, prefill and control
units, Host work, context transfers and pressure searches -- has advanced for --stall-seconds. An
unreachable server with work outstanding at the last poll counts as no progress: a frozen process
can stop answering entirely. The prefill counter advances per prefill chunk, so a long prefill is
progress, not a stall.

On a wedge it runs --restart-command once, then gives the server --grace-seconds to come back. The
restart command gets --restart-timeout-s seconds and is killed when it runs longer, since a restart
that hangs would silence the polls and the sensor with it. The --max-restarts budget is spent when
that command starts, before anyone knows whether it worked. A server that restarted by itself (its
uptime went down) or is still loading (503) resets the detector and gets the same grace. After
--max-restarts restarts within --restart-window-seconds it stops restarting and only reports, since
a wedge that keeps coming back needs a person.

Thermal protection is opt-in: --sensor-command prints one Celsius value and is read every poll. A
reading above --sensor-warn-c only warns; one above --sensor-critical-c held for --stop-after-s
seconds SIGKILLs the PID in --stop-server-pid-file, and every poll after that while the reading stays
high and the process is still there to kill, so hardware such as a power connector cools before the
server draws power again. The PID file is the launcher's to write; the watchdog never looks a process
up by name.

A carried-out stop leaves two guards on the wedge restart, and each is a decision of its own. The
stop guard holds only after a stop that was carried out, and it lifts as soon as any one of three
things is known: the sensor reads --sensor-critical-c or below, the PID in the PID file is no longer
a live process (one the launcher has not reaped yet counts as gone: it draws no power), or the sensor
has answered nothing for --sensor-unknown-s seconds. The cooling guard says what that stop was for:
the device is still hot. It lifts on only two of those, a reading at or below --sensor-critical-c or
--sensor-unknown-s without a reading, because a PID going missing is a launcher that put the server
back onto the hot hardware, which is the one case that guard exists to catch. A sensor that exits
non-zero, prints no number, or prints a number no real sensor could report reads as SENSOR UNKNOWN
and never disturbs the wedge detector; without --sensor-command the watchdog does what it did before.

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

# What any real sensor reports as a die temperature. Anything outside it is the command printing
# something other than a temperature -- a log line, a Fahrenheit script, a bare zero on failure --
# and reads as unknown rather than as a cold device.
SENSOR_MIN_C = -50.0
SENSOR_MAX_C = 200.0

# One Celsius value as a sensor helper prints it: digits, and at most one decimal point.
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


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


def parse_reading(text: str) -> float | None:
    """The Celsius value in what the sensor command printed, or None when it printed no such value.

    The value is the last whitespace-separated token of the last non-empty line: a helper that says
    something on its way to the sensor puts that text first, and the value comes after it. That token
    has to be a number all by itself, because the last token is otherwise whatever the sentence ended
    with -- "sensor at 20:31:15" ends in a timestamp, "68,5" is a decimal comma another locale reads
    as 68.5, and "62.5 C" ends in a unit -- none of them describes the sensor now, and reading one as
    a temperature is how a guard stops a server that is not hot. A value outside the range any real
    sensor reports is that other text too.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    token = lines[-1].split()[-1]
    if not NUMBER.fullmatch(token):
        return None
    value = float(token)
    return value if SENSOR_MIN_C <= value <= SENSOR_MAX_C else None


def read_sensor(command: list[str], timeout: float) -> float | None:
    """Runs the operator's sensor command and returns the value it printed, or None for no value.

    A failed reading is never a stall: the wedge detector reads the engine's progress, not a
    temperature, so a broken helper must not look like a wedged server. A non-zero exit is a failed
    reading whatever it printed, and so is a command that overruns its timeout.
    """
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return parse_reading(out.stdout)


def server_pid(pid_file: str | None) -> int | None:
    """The PID the launcher wrote, or None when there is no file, no number in it, or no readable
    file. A process is never looked up by name, so this is the only answer to 'which server'."""
    if not pid_file:
        return None
    try:
        with open(pid_file) as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None


def zombie(pid: int) -> bool:
    """Whether /proc calls that PID a zombie, an exit status the launcher has not collected.

    The comm field of /proc/<pid>/stat is parenthesised and may hold spaces and parentheses of its
    own, so the state character is read after the last one rather than by counting fields. A PID with
    no /proc entry to read is not claimed to be a zombie here: signal 0 below has already answered
    whether the process is there.
    """
    try:
        with open(f"/proc/{pid}/stat") as handle:
            stat = handle.read()
    except OSError:
        return False
    return stat.rpartition(")")[2].split()[:1] == ["Z"]


def pid_alive(pid: int | None) -> bool:
    """Whether a live process carries that PID; signal 0 only asks the question.

    A PID the launcher has not reaped yet still answers signal 0 and is still not alive: a zombie has
    stopped running and draws no power, and reaping another launcher's child is not this tool's to
    do, so the state is asked of /proc rather than assumed from the signal.
    """
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Somebody else's process, but a live one: still something a stop has to reach.
        return True
    except OSError:
        return False
    return not zombie(pid)


def stop_server(pid: int) -> tuple[bool, str]:
    """SIGKILLs the exact server PID the launcher wrote, and says whether it was carried out.

    SIGKILL rather than SIGTERM on purpose: a process wedged in a driver call does not run a handler,
    and a thermal stop that waits on one is a stop that does not happen. Whether the signal was
    delivered matters to the caller: a stop that failed left the server running, so it cannot be the
    reason a restart is being held.
    """
    try:
        os.kill(pid, signal.SIGKILL)
        return True, f"SIGKILL sent to pid {pid}"
    except OSError as error:
        return False, f"stop failed: {error}"


@dataclass
class Thermal:
    """Sensor reading and the stop that protects the hardware behind it.

    `holding` is the stop guard: a stop was carried out, and the process it stopped is still there
    to keep down. It is set only by a stop that reached the process, and it is released by a reading
    at or below critical, by that process being gone, or by a sensor that stopped answering. A guard
    that could only be cleared by a reading would keep a restart from running the moment the sensor
    itself is what broke.

    `awaiting_cooling` is why that stop was made, and it outlives the stop guard: the device is still
    hot, so no restart may put power back on it. A stop that killed the server and then let the
    watchdog restart it because the process happened to go missing -- a launcher that brought it back,
    say -- would undo itself, which is what this guard is for. It is released only by a reading at or
    below critical, or by a sensor that has answered nothing for `unknown_after`: a dead sensor gets
    the same way out as it does for the stop guard.
    """

    label: str
    warn_c: float
    critical_c: float
    pid_file: str | None
    stop_after: float
    sensor_timeout: float = 5.0
    unknown_after: float = 60.0
    command: list[str] | None = None
    over_since: float | None = None
    holding: bool = False
    last_stop_outcome: str | None = None
    warm_noted: bool = False
    unknown_since: float | None = None
    unknown_noted: bool = False
    blind: bool = False
    awaiting_cooling: bool = False

    @property
    def blocks_restart(self) -> bool:
        """Whether a wedge restart has to wait: a process to keep down, or a device still cooling."""
        return self.holding or self.awaiting_cooling

    def unreadable(self, now: float) -> tuple[str, list[str]]:
        """The sensor answered nothing: the status fragment, and what that changes."""
        # A window with no reading proves nothing about the heat inside it, so the overheat timer
        # starts again with the next one rather than resuming where it was interrupted.
        self.blind = True
        if self.unknown_since is None:
            self.unknown_since = now
            return f"{self.label}=?", []
        unread = now - self.unknown_since
        if unread < self.unknown_after:
            return f"{self.label}=?", []
        fragment = f"SENSOR UNKNOWN ({self.label} unread {unread:.0f}s)"
        lines: list[str] = []
        if self.holding or self.awaiting_cooling:
            # Both guards wait for a reading that may never come back. Past --sensor-unknown-s a dead
            # sensor stops being a permanent veto on restarting a server that is doing no work.
            self.holding = False
            self.awaiting_cooling = False
            self.last_stop_outcome = None
            lines.append(f"SENSOR UNKNOWN: {self.label} answered nothing for {unread:.0f}s; the stop "
                         f"and cooling guards are released and a wedge restart may run again")
        if not self.unknown_noted:
            self.unknown_noted = True
            lines.append(f"SENSOR UNKNOWN: {self.label} has answered nothing for {unread:.0f}s; no "
                         f"reading means no stop is planned and none is held")
        return fragment, lines

    def observe(self, now: float) -> tuple[str, list[str]]:
        """One reading: the fragment of this poll's status line, and the lines it forces."""
        if self.command is None:
            return "", []
        temp = read_sensor(self.command, self.sensor_timeout)
        if temp is None:
            return self.unreadable(now)
        # The first reading after a blind window starts over rather than continuing the last hot one:
        # what happened to the temperature while the sensor answered nothing is not known, so neither
        # the stop timer nor the line that announces it can be carried across that gap.
        reanchored = self.blind
        self.blind = False
        self.unknown_since = None
        self.unknown_noted = False
        note = f"{self.label}={temp:.1f}C"
        if temp <= self.critical_c:
            # Only a reading above critical runs the stop timer; cooling back to critical is the
            # proof the hardware is safe, so it releases both guards.
            released = self.holding or self.awaiting_cooling
            self.over_since = None
            self.holding = False
            self.awaiting_cooling = False
            self.last_stop_outcome = None
            lines = [f"SENSOR CLEAR: {self.label} back to {temp:.1f}C; the stop and cooling guards "
                     f"are released"] if released else []
            if temp <= self.warn_c:
                self.warm_noted = False
                return note, lines
            if not self.warm_noted:
                self.warm_noted = True
                lines.append(f"WARM: {self.label} {temp:.1f}C above {self.warn_c:.0f}C; above "
                             f"{self.critical_c:.0f}C held for {self.stop_after:.0f}s stops the "
                             f"server")
            return f"{note} warm", lines
        if reanchored:
            self.over_since = None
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
        pid = server_pid(self.pid_file)
        if not pid_alive(pid):
            # The stop is done and there is nothing left to keep down, so the stop guard has nothing
            # to say. What the stop was for is a separate question: a PID that went missing while the
            # reading stays hot is a server back on hot hardware, which is what the cooling wait --
            # and not the stop guard -- is there to hold.
            released = self.holding
            self.holding = False
            self.last_stop_outcome = None
            line = (f"SENSOR STOP LIFTED: {self.label} still {temp:.1f}C but pid {pid} is gone; the "
                    f"stop guard is released, the cooling wait stays") if released else ""
            return f"{note} critical", [line] if line else []
        # The signal is sent every poll while the reading stays high and the process stays there;
        # only a new outcome repeats the line.
        stopped, outcome = stop_server(pid)
        # A stop that failed left the server running, so it is not a reason to hold a restart: the
        # next poll tries again and the wedge detector keeps its own rules. A stop that reached the
        # process starts both guards: something is down to stay down, and something has to cool.
        self.holding = stopped
        if stopped:
            self.awaiting_cooling = True
        if outcome == self.last_stop_outcome:
            return f"{note} stopped", []
        self.last_stop_outcome = outcome
        return f"{note} stopped", [f"SENSOR STOP: {self.label} {temp:.1f}C > "
                                   f"{self.critical_c:.0f}C - {outcome}"]


def reject(message: str) -> None:
    """One line a person can act on, and the usage exit code argparse uses for its own rejections."""
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def validate_options(args: argparse.Namespace) -> None:
    """Reject the option sets that would show up later as a guard that never acts, or acts wrongly.

    Bands the wrong way round can never reach critical, so the stop never runs; a negative delay
    stops the server on the first reading above critical, before anyone can see it; a poll that does
    not sleep never reads anything; a stall window of 0 calls every idle poll a wedge; a restart
    budget of 0 promises restarts it will never make; a window of 0 seconds forgets every restart the
    moment it is made, so the budget never runs out and the guard restarts forever; a restart command
    with no time limit is one whose hang silences the polling; and a sensor read that can outlast the
    poll makes the timings the flags describe a lie, because the next poll starts after the sensor
    answers -- which is only a question once there is a sensor to read.
    """
    if args.interval <= 0:
        reject("--interval must be greater than 0 seconds")
    if args.timeout <= 0:
        reject("--timeout must be greater than 0 seconds")
    if args.stall_seconds <= 0:
        reject("--stall-seconds must be greater than 0 seconds")
    if args.grace_seconds < 0:
        reject("--grace-seconds must be 0 seconds or more")
    if args.max_restarts <= 0:
        reject("--max-restarts must be 1 restart or more")
    if args.restart_window_seconds <= 0:
        reject("--restart-window-seconds must be greater than 0 seconds")
    if args.restart_timeout_s <= 0:
        reject("--restart-timeout-s must be greater than 0 seconds")
    if args.sensor_timeout_s <= 0:
        reject("--sensor-timeout-s must be greater than 0 seconds")
    if args.sensor_command and args.sensor_timeout_s > args.interval:
        reject(f"--sensor-timeout-s ({args.sensor_timeout_s:g}s) must be no longer than "
               f"--interval ({args.interval:g}s): the sensor is read once a poll")
    if args.sensor_unknown_s <= 0:
        reject("--sensor-unknown-s must be greater than 0 seconds")
    if args.sensor_warn_c >= args.sensor_critical_c:
        reject(f"--sensor-warn-c ({args.sensor_warn_c:g}C) must stay below --sensor-critical-c "
               f"({args.sensor_critical_c:g}C): what warns first is what stops later")
    if args.stop_after_s < 0:
        reject("--stop-after-s must be 0 seconds or more")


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
    parser.add_argument("--restart-timeout-s", type=float, default=120.0,
                        help="how long --restart-command may run before it is killed and reported "
                             "as RESTART TIMEOUT; a restart that hangs must not silence the polls")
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
                             "while the sensor stays above critical and the process is there to "
                             "kill; the watchdog never looks a process up by name")
    parser.add_argument("--stop-after-s", type=float, default=60.0,
                        help="how long above --sensor-critical-c before the server is stopped")
    parser.add_argument("--sensor-timeout-s", type=float, default=5.0,
                        help="how long a sensor command may take; it runs once a poll, so it may "
                             "not be longer than --interval")
    parser.add_argument("--sensor-unknown-s", type=float, default=60.0,
                        help="how long the sensor may answer nothing before the poll says SENSOR "
                             "UNKNOWN and a stop no longer holds a restart the sensor cannot judge")
    args = parser.parse_args()
    validate_options(args)

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    restart = shlex.split(args.restart_command)
    sensor_command = shlex.split(args.sensor_command) if args.sensor_command else None
    thermal = Thermal(args.sensor_label, args.sensor_warn_c, args.sensor_critical_c,
                      args.stop_server_pid_file, args.stop_after_s, args.sensor_timeout_s,
                      args.sensor_unknown_s, sensor_command)
    detector = Detector(args.stall_seconds, args.grace_seconds, args.max_restarts,
                        args.restart_window_seconds)
    detector.reset(time.monotonic())

    def tick() -> None:
        """One poll: what the server and the sensor say, and what either of them asks for."""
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
        if not detector.restart_due(now):
            return
        if thermal.blocks_restart:
            waits = (f"the restart waits for {args.sensor_label} back to "
                     f"{args.sensor_critical_c:.0f}C")
            if thermal.holding:
                waits += ", for the stopped process to go"
            waits += (f", or for {args.sensor_unknown_s:.0f}s without a reading, and a reading at "
                      f"or below {args.sensor_critical_c:.0f}C is required")
            print(f"WEDGE: work outstanding and no engine progress for {stalled:.0f}s; {waits}",
                  flush=True)
        elif detector.record_restart(now):
            print(f"WEDGE: work outstanding and no engine progress for {stalled:.0f}s; "
                  f"running the restart command", flush=True)
            # The budget above is spent before the command runs: a restart that fails or hangs has
            # still used one of the restarts the window allows, so it cannot be retried forever.
            try:
                result = subprocess.run(restart, check=False, timeout=args.restart_timeout_s)
                print(f"restart command exited {result.returncode}", flush=True)
            except subprocess.TimeoutExpired:
                print(f"RESTART TIMEOUT: the restart command ran {args.restart_timeout_s:g}s "
                      f"without finishing; it was killed and the polling goes on", flush=True)
        else:
            print(f"WEDGE REPEAT: {args.max_restarts} restarts within "
                  f"{args.restart_window_seconds:.0f}s; restarts stopped, needs a person",
                  flush=True)

    while True:
        try:
            tick()
            time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0
        except Exception as error:
            # One poll that made no sense -- a /stats block that is not a block, a PID file gone
            # strange -- is a reason to keep watching, not a reason for the guard to end.
            print(f"WATCHDOG: {type(error).__name__}: {error}; this poll is dropped and the next "
                  f"one runs", flush=True)


if __name__ == "__main__":
    sys.exit(main())
