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
(`--interval`, default 15 s). Each poll's `GET /stats` gives up after `--timeout` seconds
(default 5), and `--restart-command` gets `--restart-timeout-s` seconds (default 120) before it is
killed and reported as `RESTART TIMEOUT`: a restart command that hangs would otherwise silence the
polling and the sensor with it, and the next poll runs on schedule either way.

The `--max-restarts` budget is spent when the restart command is started, not when it is known to have
worked. A restart that fails or is cut off by its timeout has still used one of the restarts the
window allows, so a restart command that does not work cannot be retried forever.

## Thermal protection

`--sensor-command` names a command that prints one temperature in Celsius, run once per poll, and
the reading joins the status line under `--sensor-label` (default `Sensor`). Without
`--sensor-command` the watchdog does exactly what it did before.

A reading is the last whitespace-separated token of the last non-empty line the command printed on
standard output, taken only when the command exited 0, and that token has to be a number all by
itself. A helper that says something on its way to the sensor puts that text first and the value after
it, while `sensor at 20:31:15` ends in a timestamp, `68,5` is a decimal comma and `62.5 C` ends in a
unit -- none of those is a reading, so the command should print the bare value. A number outside
-50..200 Celsius -- the range any real sensor reports -- is that other text rather than a temperature,
and a command that runs longer than `--sensor-timeout-s` (default 5 s, and never longer than
`--interval`, since the sensor is read once a poll) is a command that did not answer. Any of these
reads as `Sensor=?` and never disturbs the wedge detector; a sensor that stays unread for
`--sensor-unknown-s` (default 60 s) is reported as `SENSOR UNKNOWN` in the status line.

A window with no reading also restarts the overheat timer. When a reading comes back, the `OVERHEAT`
line is printed again and `--stop-after-s` counts from that reading rather than resuming where it was
interrupted: a gap in which nothing was measured proves nothing about the heat inside it, so the stop
is not owed to a clock that ran blind.

- Above `--sensor-warn-c` (default 52) the reading is marked `warm` and one `WARM` line is printed
  when it first enters that band. That is a warning only, no action.
- Above `--sensor-critical-c` (default 62) the reading is marked `critical`, and one `OVERHEAT` line
  says what will happen. With `--stop-server-pid-file`, a reading that stays above critical for
  `--stop-after-s` (default 60) seconds sends SIGKILL to the PID in that file, and again every poll
  while the reading stays high and the process is there to kill, so hardware such as a power
  connector cools before the server draws power again. The mark becomes `stopped` and a
  `SENSOR STOP` line reports the outcome; a poll whose signal repeats the same outcome does not
  repeat the line. Without `--stop-server-pid-file` the reading only reports.
- A stop that was carried out leaves two guards on the wedge restart, each with its own reason and
  its own release. While either holds, the wedge detector reports the wedge but does not run
  `--restart-command`, since that would undo the stop.
  - The stop guard says the stopped process is still there to keep down. It lifts on the first poll
    that shows any one of these, each with a line of its own: the sensor back at
    `--sensor-critical-c` or below (`SENSOR CLEAR`); the PID in the PID file no longer a live process
    (`SENSOR STOP LIFTED`), which is what a launcher that restarted the server looks like -- a
    process the launcher has not reaped yet counts as gone, since a zombie runs nothing and draws no
    power, and reaping another launcher's child is not this tool's to do; or the sensor unread for
    `--sensor-unknown-s` (`SENSOR UNKNOWN`), since a guard that only a reading can clear would hold a
    restart forever the moment the sensor itself is what broke.
  - The cooling guard says the device is still hot, and only two things lift it: a reading at or
    below `--sensor-critical-c`, or `--sensor-unknown-s` without a reading. A PID going missing does
    not lift it -- that is a server back on the hardware the stop was meant to protect -- so while it
    holds the wedge line says a reading at or below the critical mark is required and
    `--restart-command` stays unrun. After a thermal stop, the restart waits for the device to cool
    even once its own process is gone.
- A stop that could not be carried out does not hold anything: the server is still running, so the
  wedge detector keeps its own rules and the next poll tries the stop again.

The PID file is the launcher's to write; the watchdog never looks a process up by name.

Options that would only show up later as a guard that never acts are rejected at startup, with one
line naming the flag and exit code 2: `--interval`, `--timeout`, `--stall-seconds`,
`--max-restarts`, `--restart-window-seconds`, `--restart-timeout-s`, `--sensor-timeout-s` or
`--sensor-unknown-s` at or below 0; a negative `--grace-seconds` or `--stop-after-s`; and, only when
`--sensor-command` is given, `--sensor-timeout-s` longer than `--interval`. Without a sensor command
that last comparison is not made: nothing is read once a poll, so a frequent `--interval` needs no
extra flag. A `--restart-window-seconds` of 0 is refused because it forgets each restart as soon as it
is counted, which leaves the restart budget unreachable rather than exhausted.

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
