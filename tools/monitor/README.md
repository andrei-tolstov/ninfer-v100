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
the reading joins the status line under `--sensor-label` (default `Sensor`). A command that fails
or prints no number reads as `Sensor=?` and never disturbs the wedge detector. Without
`--sensor-command` the watchdog does exactly what it did before.

- Above `--sensor-warn-c` (default 52) the reading is marked `warm` and one `WARM` line is printed
  when it first enters that band. That is a warning only, no action.
- Above `--sensor-critical-c` (default 62) the reading is marked `critical`, and one `OVERHEAT` line
  says what will happen. With `--stop-server-pid-file`, a reading that stays above critical for
  `--stop-after-s` (default 60) seconds sends SIGKILL to the PID in that file, and again every poll
  until the reading falls back to critical or below, so hardware such as a power connector cools
  before the server draws power again. The mark becomes `stopped` and a `SENSOR STOP` line reports
  the outcome; a poll whose signal repeats the same outcome does not repeat the line. Without
  `--stop-server-pid-file` the reading only reports.
- Cooling to critical or below clears the guard, and the wedge detector may restart again. While the
  guard holds the server stopped, the wedge detector reports the wedge but does not run
  `--restart-command`, since that would undo the stop.

The PID file is the launcher's to write; the watchdog never looks a process up by name.

```bash
python3 tools/monitor/watchdog.py --stats-url http://127.0.0.1:8081 \
  --restart-command 'systemctl restart ninfer' \
  --sensor-command 'connector-temp --celsius' --sensor-label 'Connector' \
  --sensor-warn-c 52 --sensor-critical-c 62 \
  --stop-server-pid-file /run/ninfer/serve.pid --stop-after-s 60
```
