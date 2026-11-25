# Watchdog

One stdlib-only Python sidecar for a resident `ninfer-serve`. It reads the server's `GET /stats`
(see [serving](../../docs/serving.md#stats)); start the server with `--stats-port` to give it a
listener of its own. When the server has an `--api-key`, export it in the environment variable
named by `--api-key-env` (default `NINFER_API_KEY`).

The dashboard is the server's own: `ninfer-serve` answers `GET /monitor` on its main `--port` and,
when `--stats-port` is set, on that listener too. There is no Python dashboard to start.

## Restart on a wedge

Restarts a wedged server: one whose scheduler reports work while none of its cumulative engine
counters -- tokens, decode rounds, prefill and control units, Host work, context transfers,
pressure searches, captures -- has advanced for `--stall-seconds` (default 150). A server that
stops answering with work outstanding counts as not progressing. Prefill advances its counters per
chunk, so a long prompt is progress, not a stall.

```bash
python3 tools/monitor/watchdog.py --stats-url http://127.0.0.1:8081 \
  --restart-command 'systemctl restart ninfer'
```

After a restart, a server start of its own (uptime going down) or a `503` while the model loads,
the watchdog waits `--grace-seconds` (default 90) before it can act again. After `--max-restarts`
restarts (default 3) within `--restart-window-seconds` (default 1800) it stops restarting and only
reports, since a wedge that keeps returning needs a person. It prints one status line per poll
(`--interval`, default 15 s).

## Thermal protection

`--sensor-command` names a command that prints one temperature in Celsius, run once per poll, and
the reading joins the status line under `--sensor-label` (default `Sensor`). Without
`--sensor-command` the watchdog does exactly what it did before.

A reading is the last number the command prints on standard output, taken only when the command
exited 0: a helper that says something on its way to the sensor puts that text first, and a failing
command's number describes nothing. A number outside -50..200 Celsius -- the range any real sensor
reports -- is that other text rather than a temperature, and a command that runs longer than
`--sensor-timeout-s` (default 5 s, and never longer than `--interval`, since the sensor is read once
a poll) is a command that did not answer. Any of these reads as `Sensor=?` and never disturbs the
wedge detector; a sensor that stays unread for `--sensor-unknown-s` (default 60 s) is reported as
`SENSOR UNKNOWN` in the status line.

- Above `--sensor-warn-c` (default 52) the reading is marked `warm` and one `WARM` line is printed
  when it first enters that band. That is a warning only, no action.
- Above `--sensor-critical-c` (default 62) the reading is marked `critical`, and one `OVERHEAT` line
  says what will happen. With `--stop-server-pid-file`, a reading that stays above critical for
  `--stop-after-s` (default 60) seconds sends SIGKILL to the PID in that file, and again every poll
  while the reading stays high and the process is there to kill, so hardware such as a power
  connector cools before the server draws power again. The mark becomes `stopped` and a
  `SENSOR STOP` line reports the outcome; a poll whose signal repeats the same outcome does not
  repeat the line. Without `--stop-server-pid-file` the reading only reports.
- While the guard holds, the wedge detector reports the wedge but does not run `--restart-command`,
  since that would undo the stop. Holding is not a latch: it starts with a stop that reached the
  process, and it lifts on the first poll that shows any one of these, each with a line of its own:
  the sensor back at `--sensor-critical-c` or below (`SENSOR CLEAR`); the PID in the PID file no
  longer a live process (`SENSOR STOP LIFTED`), which is what a launcher that restarted the server
  looks like; or the sensor unread for `--sensor-unknown-s` (`SENSOR UNKNOWN`), since a guard that
  only a reading can clear would hold a restart forever the moment the sensor itself is what broke.
- A stop that could not be carried out does not hold anything: the server is still running, so the
  wedge detector keeps its own rules and the next poll tries the stop again.

The PID file is the launcher's to write; the watchdog never looks a process up by name.

Options that would only show up later as a guard that never acts are rejected at startup, with one
line naming the flag and exit code 2: `--sensor-warn-c` at or above `--sensor-critical-c`, a negative
`--stop-after-s`, `--interval` of 0, and `--sensor-timeout-s` longer than `--interval`.

```bash
python3 tools/monitor/watchdog.py --stats-url http://127.0.0.1:8081 \
  --restart-command 'systemctl restart ninfer' \
  --sensor-command 'connector-temp --celsius' --sensor-label 'Connector' \
  --sensor-warn-c 52 --sensor-critical-c 62 \
  --stop-server-pid-file /run/ninfer/serve.pid --stop-after-s 60
```

## What this directory does not do

A Python dashboard (`monitor.py`) used to live here; it is gone, and four of its habits did not move
to this sidecar or to the server page that replaced it. They are listed so that nobody reads this
tool as a smaller version of that one:

- it kept six hours of its own samples, against the 300 the server holds, so a change read as a trend
  over hours rather than only in the last minutes;
- it served an HTTP surface of its own: `GET /api/samples` for anything else to scrape and `/healthz`
  for a supervisor, which is a second thing for someone to monitor;
- it computed p50 and p95 of the readings over its window, which the server does not compute;
- it tailed the server's JSONL request log to build its request table.

Nothing here replaces those: the page at `GET /monitor` draws the server's own history and no longer
window, percentiles and long windows belong to whatever scrapes `/metrics` (see
[serving](../../docs/serving.md#metrics)), and the finished-request list comes from `/stats`. No
route of the removed dashboard still answers.
