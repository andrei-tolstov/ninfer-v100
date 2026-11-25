"""Behaviour tests for the watchdog sidecar in tools/monitor/watchdog.py.

No product server is involved: the only process a test lets the watchdog signal is a sleep the test
started itself, and the /stats it polls is a stub handler inside this test process. The tests that
run the script use one-second polls and stop the watchdog when they are done.
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "monitor" / "watchdog.py"
sys.path.insert(0, str(TOOL.parent))

import watchdog  # noqa: E402

# Work outstanding and every cumulative counter frozen: the wedge the detector is meant to see.
FROZEN_STATS = {
    "uptime_seconds": 500.0,
    "scheduler": {"running": 1},
    "tokens": {"computed_prefill": 10, "committed_decode": 20},
    "decode_batch": {"rounds": 3},
}


class StubSensor:
    """Stands in for the sensor command: one scripted value, changed between polls."""

    def __init__(self, value) -> None:
        self.value = value

    def __call__(self, command, timeout) -> float | None:
        return self.value


def make_thermal(pid_file, sensor: StubSensor, *, critical: float = 62.0,
                 stop_after: float = 0.0, unknown_after: float = 60.0) -> watchdog.Thermal:
    return watchdog.Thermal("Connector", critical - 10.0, critical, str(pid_file), stop_after,
                            1.0, unknown_after, ["stub-sensor"])


def started_server(tmp_path) -> subprocess.Popen:
    """A live process the watchdog may stop, named in a PID file the way a launcher writes one."""
    server = subprocess.Popen(["sleep", "30"])
    (tmp_path / "serve.pid").write_text(f"{server.pid}\n")
    return server


def settled(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.kill()
    server.wait(timeout=5)


def proc_state(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().rpartition(")")[2].split()[:1][0]
    except OSError:
        return ""


@pytest.mark.parametrize("printed,expected", [
    ("68,5", None),                  # a decimal comma is not this reading's decimal point
    ("sensor at 20:31:15", None),    # the line ends in a timestamp, not in a value
    ("-60", None),                   # outside what any real sensor reports
    ("62.5", 62.5),
    ("62.5 C", None),                # the value is not the last token of the line
    ("70.4", 70.4),
    ("probing\n  Connector: 61.5\n", 61.5),
    ("", None),
    ("no digits at all\n", None),
])
def test_a_reading_is_the_last_token_of_the_last_line(printed, expected) -> None:
    assert watchdog.parse_reading(printed) == expected


def test_an_unreaped_zombie_is_not_a_process_to_stop() -> None:
    child = subprocess.Popen(["sleep", "30"])
    try:
        child.kill()
        # A zombie is an exit status still waiting for its launcher; give the signal a moment to
        # leave one, and accept "gone" for a kernel that collected it first.
        deadline = time.monotonic() + 5.0
        state = ""
        while time.monotonic() < deadline:
            state = proc_state(child.pid)
            if state in ("Z", ""):
                break
            time.sleep(0.05)
        assert state in ("Z", "")
        assert not watchdog.pid_alive(child.pid)
        if state == "Z":
            os.kill(child.pid, 0)  # signal 0 answers: that is what called this zombie "alive"
    finally:
        child.wait(timeout=5)


def test_a_thermal_stop_holds_the_restart_after_the_process_is_gone(tmp_path, monkeypatch) -> None:
    server = started_server(tmp_path)
    sensor = StubSensor(70.0)
    monkeypatch.setattr(watchdog, "read_sensor", sensor)
    hot = make_thermal(tmp_path / "serve.pid", sensor)
    try:
        _, lines = hot.observe(100.0)
        assert lines and lines[0].startswith("OVERHEAT")
        _, lines = hot.observe(101.0)
        assert any(line.startswith("SENSOR STOP:") for line in lines)
        assert hot.holding and hot.awaiting_cooling and hot.blocks_restart
        server.wait(timeout=5)  # the launcher reaped it: the PID is gone, the heat is not
        _, lines = hot.observe(102.0)
        assert any(line.startswith("SENSOR STOP LIFTED") for line in lines)
        assert not hot.holding
        assert hot.awaiting_cooling and hot.blocks_restart
        sensor.value = 61.0
        _, lines = hot.observe(103.0)
        assert any(line.startswith("SENSOR CLEAR") for line in lines)
        assert not hot.blocks_restart
    finally:
        settled(server)


def test_a_dead_sensor_releases_the_cooling_wait(tmp_path, monkeypatch) -> None:
    server = started_server(tmp_path)
    sensor = StubSensor(70.0)
    monkeypatch.setattr(watchdog, "read_sensor", sensor)
    hot = make_thermal(tmp_path / "serve.pid", sensor, unknown_after=60.0)
    try:
        hot.observe(100.0)
        _, lines = hot.observe(101.0)
        assert any(line.startswith("SENSOR STOP:") for line in lines)
        sensor.value = None
        hot.observe(102.0)  # one unanswered poll is not yet --sensor-unknown-s
        assert hot.awaiting_cooling
        hot.observe(161.5)
        assert hot.awaiting_cooling
        _, lines = hot.observe(162.0)
        assert any(line.startswith("SENSOR UNKNOWN") for line in lines)
        assert not hot.awaiting_cooling and not hot.blocks_restart
    finally:
        settled(server)


def test_a_blind_window_restarts_the_overheat_timer(tmp_path, monkeypatch) -> None:
    server = started_server(tmp_path)
    sensor = StubSensor(70.0)
    monkeypatch.setattr(watchdog, "read_sensor", sensor)
    hot = make_thermal(tmp_path / "serve.pid", sensor, stop_after=10.0, unknown_after=600.0)
    try:
        _, lines = hot.observe(0.0)
        assert any(line.startswith("OVERHEAT") for line in lines)
        sensor.value = None
        hot.observe(5.0)
        sensor.value = 70.0
        # 100 s after the first hot reading, far past --stop-after-s, but the sensor said nothing for
        # most of that: the stop is not owed to a clock that ran blind, and the line is printed again.
        _, lines = hot.observe(100.0)
        assert any(line.startswith("OVERHEAT") for line in lines)
        assert not any(line.startswith("SENSOR STOP:") for line in lines)
        assert hot.over_since == 100.0
        _, lines = hot.observe(110.0)
        assert any(line.startswith("SENSOR STOP:") for line in lines)
    finally:
        settled(server)


class StatsStub:
    """Answers the watchdog's GET /stats from a payload the test controls."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.server = None
        self.thread = None

    def __enter__(self) -> "StatsStub":
        holder = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps(holder.payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"


class WatchdogRun:
    """The watchdog as a child process, keeping every line it prints as it prints them."""

    def __init__(self, *flags: str) -> None:
        self.process = subprocess.Popen([sys.executable, str(TOOL), *flags],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True)
        self.lines: list[str] = []
        threading.Thread(target=self._collect, daemon=True).start()

    def _collect(self) -> None:
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))

    def status_lines(self) -> list[str]:
        return [line for line in self.lines if " stalled=" in line]

    def wait_for(self, needle: str, timeout: float = 25.0) -> str:
        return self.wait_until(
            lambda: next((line for line in self.lines if needle in line), None), needle, timeout)

    def wait_until(self, probe, needle: str, timeout: float):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found = probe()
            if found:
                return found
            if self.process.poll() is not None:
                raise AssertionError(
                    f"the watchdog exited with {self.process.returncode} before {needle!r}:"
                    + "\n" + "\n".join(self.lines))
            time.sleep(0.05)
        raise AssertionError(f"never saw {needle!r} in:" + "\n" + "\n".join(self.lines))

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)

    def interrupt_exit(self) -> int:
        self.process.send_signal(signal.SIGINT)
        return self.process.wait(timeout=10)


@pytest.mark.parametrize("flags", [
    ["--interval=0"],
    ["--timeout=0"],
    ["--stall-seconds=0"],
    ["--grace-seconds=-1"],
    ["--max-restarts=0"],
    ["--restart-window-seconds=0"],
    ["--restart-timeout-s=0"],
    ["--sensor-warn-c=70", "--sensor-critical-c=60"],
    # The sensor read is once a poll, so it may not outlast one: only a question with a sensor.
    ["--interval=1", "--sensor-command=/bin/true", "--sensor-timeout-s=5"],
])
def test_startup_refuses_a_guard_that_could_never_act(flags, tmp_path) -> None:
    marker = tmp_path / "never"
    result = subprocess.run([sys.executable, str(TOOL), f"--restart-command=touch {marker}", *flags],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert result.stderr.startswith("error: --")
    assert not marker.exists()


def test_a_frequent_interval_without_a_sensor_is_not_refused() -> None:
    # The default --sensor-timeout-s (5 s) is longer than this --interval, but with no
    # --sensor-command nothing is read once a poll, so the startup check has nothing to compare and
    # the watchdog starts: surviving past its first poll is the whole assertion.
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([sys.executable, str(TOOL), "--restart-command=/bin/true", "--interval=1",
                        "--stall-seconds=5", "--stats-url=http://127.0.0.1:9"],
                       capture_output=True, text=True, timeout=2)


def test_help_names_the_restart_timeout() -> None:
    result = subprocess.run([sys.executable, str(TOOL), "--help"], capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0
    assert "--restart-timeout-s" in result.stdout


def test_the_cooling_wait_holds_a_real_restart_command(tmp_path) -> None:
    server = started_server(tmp_path)
    (tmp_path / "temp").write_text("70\n")
    marker = tmp_path / "restarted"
    with StatsStub(FROZEN_STATS) as stats:
        run = WatchdogRun(
            f"--stats-url={stats.url}", "--interval=1", "--stall-seconds=1", "--grace-seconds=0",
            f"--restart-command=touch {marker}", f"--sensor-command=cat {tmp_path / 'temp'}",
            "--sensor-warn-c=52", "--sensor-critical-c=62", "--sensor-timeout-s=1",
            "--stop-after-s=0", f"--stop-server-pid-file={tmp_path / 'serve.pid'}")
        try:
            run.wait_for("SENSOR STOP:")
            server.wait(timeout=5)  # a launcher that brought the server back: the PID is gone
            run.wait_for("SENSOR STOP LIFTED")
            for _ in range(3):
                run.wait_for("and a reading at or below 62C is required")
            assert not marker.exists(), "the restart ran while the sensor still read above critical"
            (tmp_path / "temp").write_text("40\n")
            run.wait_for("SENSOR CLEAR")
            run.wait_for("running the restart command")
            run.wait_until(lambda: marker.exists() or None, "the restart command to run", 10.0)
        finally:
            run.stop()
            settled(server)


def test_a_hung_restart_command_is_cut_off_and_the_guard_goes_on() -> None:
    with StatsStub(FROZEN_STATS) as stats:
        run = WatchdogRun(f"--stats-url={stats.url}", "--interval=1", "--sensor-timeout-s=1",
                          "--stall-seconds=1", "--grace-seconds=0", "--restart-command=sleep 5",
                          "--restart-timeout-s=0.2")
        try:
            line = run.wait_for("RESTART TIMEOUT")
            assert "0.2s" in line
            after = len(run.status_lines())
            # A restart command left to run its full 5 s would space the polls that far apart; two
            # more status lines have to arrive inside the restart's own timeout instead.
            run.wait_until(lambda: len(run.status_lines()) >= after + 2 or None, "the next polls",
                           3.0)
            assert run.process.poll() is None
        finally:
            run.stop()


def test_one_uninterpretable_stats_body_does_not_end_the_guard() -> None:
    with StatsStub(dict(FROZEN_STATS, scheduler=None)) as stats:
        run = WatchdogRun(f"--stats-url={stats.url}", "--interval=1", "--sensor-timeout-s=1",
                          "--stall-seconds=1", "--restart-command=/bin/true")
        try:
            line = run.wait_for("WATCHDOG: AttributeError")
            assert "this poll is dropped" in line
            assert run.process.poll() is None
            assert run.interrupt_exit() == 0  # Ctrl-C leaves quietly: no traceback, exit 0
        finally:
            run.stop()
    assert "Traceback" not in "\n".join(run.lines)
