(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const DASH = "—";
  const KEY_STORAGE = "ninfer.monitor.key";
  // A fixed rate by design: the inFlight guard in poll() keeps one tick in the air, so no backoff.
  const POLL_MS = 1000;
  const FETCH_TIMEOUT_MS = 5000;
  const REACH_LIMIT = 3;
  const RECENT_LIMIT = 24;
  const SPARK_SAMPLES = 300;
  const SPARK_W = 200;
  const SPARK_H = 34;
  const CHART_W = 960;
  const CHART_H = 300;
  const DIRECTIONS = ["d2h", "h2d", "d2d"];

  const STATES = {
    online: ["up", "Online"],
    loading: ["stale", "Model loading"],
    unavailable: ["down", "Server unavailable"],
    degraded: ["stale", "Server degraded"],
    stale: ["stale", "Last good data"],
    auth: ["stale", "Needs API key"],
    offline: ["down", "Server not reachable"],
    broken: ["down", "Dashboard cannot draw"]
  };

  const found = new Map();
  function node(name) {
    let hit = found.get(name);
    if (hit === undefined) {
      hit = document.getElementById(name);
      found.set(name, hit);
    }
    return hit;
  }

  function isNum(value) { return typeof value === "number" && Number.isFinite(value); }

  function pick(source, trail) {
    let cursor = source;
    for (let i = 0; i < trail.length; i += 1) {
      if (cursor === null || typeof cursor !== "object") return null;
      cursor = cursor[trail[i]];
      if (cursor === undefined) return null;
    }
    return cursor === null ? null : cursor;
  }
  function at(source, ...trail) { return pick(source, trail); }
  function numberAt(source, ...trail) {
    const value = pick(source, trail);
    return isNum(value) ? value : null;
  }
  function textAt(source, ...trail) {
    const value = pick(source, trail);
    return typeof value === "string" && value.length > 0 ? value : null;
  }
  function listAt(source, ...trail) {
    const value = pick(source, trail);
    return Array.isArray(value) ? value : [];
  }

  function num(value, digits) {
    if (!isNum(value)) return DASH;
    const places = digits === undefined ? 0 : digits;
    return value.toLocaleString("en-US",
      {minimumFractionDigits: places, maximumFractionDigits: places});
  }
  function bytesText(value) {
    if (!isNum(value)) return DASH;
    const units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let size = Math.abs(value);
    let step = 0;
    while (size >= 1024 && step < units.length - 1) {
      size /= 1024;
      step += 1;
    }
    const places = step === 0 ? 0 : (size < 10 ? 2 : (size < 100 ? 1 : 0));
    return num(size, places) + " " + units[step];
  }
  function percentText(value, digits) {
    return isNum(value) ? num(value, digits === undefined ? 1 : digits) + " %" : DASH;
  }
  function millisText(value, digits) {
    return isNum(value) ? num(value, digits === undefined ? 1 : digits) + " ms" : DASH;
  }
  function secondsText(value, digits) {
    return isNum(value) ? num(value, digits === undefined ? 2 : digits) + " s" : DASH;
  }
  function rateText(value) {
    return isNum(value) ? num(value, 1) + " tok/s" : DASH;
  }
  function celsiusText(value) {
    return isNum(value) ? num(value, 1) + " °C" : DASH;
  }
  function clockText(mhz) {
    return isNum(mhz) ? num(mhz, 0) + " MHz" : DASH;
  }
  function bytesRateText(value) {
    return isNum(value) ? bytesText(value) + " /s" : DASH;
  }
  function joulesText(value) {
    if (!isNum(value)) return DASH;
    const units = ["J", "kJ", "MJ", "GJ", "TJ"];
    let amount = Math.abs(value);
    let step = 0;
    while (amount >= 1000 && step < units.length - 1) {
      amount /= 1000;
      step += 1;
    }
    const places = step === 0 ? 0 : (amount < 10 ? 2 : (amount < 100 ? 1 : 0));
    return num(amount, places) + " " + units[step];
  }
  function uptimeText(value) {
    if (!isNum(value)) return DASH;
    const total = Math.max(0, Math.floor(value));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    if (hours > 0) return hours + " h " + minutes + " m";
    if (minutes > 0) return minutes + " m " + (total % 60) + " s";
    return (total % 60) + " s";
  }
  // A bare clock time reads as "today" in a table of recent work, so anything older than the newest
  // sample by more than a day carries its date too. Both sides come from the server's clock: the
  // browser's is not in the snapshot and a laptop with a wrong clock would mislabel the row.
  function timeText(unixSeconds, newestSample) {
    if (!isNum(unixSeconds)) return DASH;
    const when = new Date(unixSeconds * 1000);
    if (isNum(newestSample) && newestSample - unixSeconds > 86400) {
      return when.toLocaleString("en-GB", {
        day: "2-digit", month: "short",
        hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false
      });
    }
    return when.toLocaleTimeString("en-GB", {hour12: false});
  }

  function el(tag, className, text) {
    const box = document.createElement(tag);
    if (className) box.className = className;
    if (text !== null && text !== undefined) box.textContent = String(text);
    return box;
  }
  function svgNode(name, attrs) {
    const shape = document.createElementNS(SVG_NS, name);
    const keys = Object.keys(attrs);
    for (let i = 0; i < keys.length; i += 1) {
      shape.setAttribute(keys[i], String(attrs[keys[i]]));
    }
    return shape;
  }
  function clear(box) { while (box.firstChild) box.removeChild(box.firstChild); }
  function put(name, value) { node(name).textContent = value === null ? "" : String(value); }

  function stat(container, label, value, note) {
    const row = el("div", "stat");
    row.appendChild(el("span", "stat-k", label));
    row.appendChild(el("span", "stat-v", value));
    if (note) row.appendChild(el("span", "stat-n", note));
    container.appendChild(row);
  }
  function cell(container, label, value) {
    const row = el("div", "gpu-cell");
    row.appendChild(el("span", null, label));
    row.appendChild(el("span", null, value));
    container.appendChild(row);
  }
  function bar(label, used, total, fillClass, format) {
    const block = el("div", "barblock");
    block.appendChild(el("div", "bar-label", label));
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill" + (fillClass ? " " + fillClass : ""));
    const share = isNum(used) && isNum(total) && total > 0 ? (used / total) * 100 : null;
    // The width is set on every branch. .bar-fill carries a height and a colour but no width, so a
    // fill nobody sized is a plain block div: it stretches to the whole track and reports a full bar
    // beside a caption that says 0 / 0.
    fill.style.width = share === null ? "0%" : Math.min(100, share).toFixed(1) + "%";
    track.appendChild(fill);
    block.appendChild(track);
    const meta = format(used) + " / " + format(total);
    block.appendChild(el("div", "bar-meta", share === null ? meta : meta + " · " + Math.round(share) + " %"));
    return block;
  }

  function finiteOnly(values) { return values.filter(isNum); }
  function lastNumber(values) {
    for (let i = values.length - 1; i >= 0; i -= 1) {
      if (isNum(values[i])) return values[i];
    }
    return null;
  }
  function peak(values) {
    const sample = finiteOnly(values);
    return sample.length > 0 ? Math.max.apply(null, sample) : 0;
  }
  function median(values) {
    const sample = finiteOnly(values).slice().sort((a, b) => a - b);
    if (sample.length === 0) return null;
    const middle = Math.floor(sample.length / 2);
    return sample.length % 2 === 1 ? sample[middle] : (sample[middle - 1] + sample[middle]) / 2;
  }

  function linePath(values, width, height, pad, low, high) {
    const total = values.length;
    const stepX = total > 1 ? width / (total - 1) : 0;
    const span = high - low;
    const usable = height - 2 * pad;
    let path = "";
    let open = false;
    for (let i = 0; i < total; i += 1) {
      const value = values[i];
      if (!isNum(value)) {
        open = false;
        continue;
      }
      const x = (total > 1 ? i * stepX : width / 2).toFixed(2);
      const y = (height - pad - (span > 0 ? ((value - low) / span) * usable : usable / 2)).toFixed(2);
      path += (open ? " L" : " M") + x + " " + y;
      open = true;
    }
    return path.trim();
  }

  function sparkNode(values, seriesClass) {
    const series = Array.isArray(values) ? values.slice(-SPARK_SAMPLES) : [];
    const svg = svgNode("svg", {
      viewBox: "0 0 " + SPARK_W + " " + SPARK_H,
      preserveAspectRatio: "none",
      class: "spark"
    });
    svg.appendChild(svgNode("line", {
      x1: 0, y1: SPARK_H - 0.5, x2: SPARK_W, y2: SPARK_H - 0.5, class: "spark-base"
    }));
    const sample = finiteOnly(series);
    if (sample.length > 1) {
      svg.appendChild(svgNode("path", {
        d: linePath(series, SPARK_W, SPARK_H, 3, Math.min.apply(null, sample),
          Math.max.apply(null, sample)),
        class: "spark-line " + seriesClass
      }));
    }
    return svg;
  }
  function spark(container, values, seriesClass) {
    clear(container);
    container.appendChild(sparkNode(values, seriesClass));
  }

  function niceCeil(value) {
    if (!isNum(value) || value <= 0) return 1;
    const base = Math.pow(10, Math.floor(Math.log10(value)));
    const steps = [1, 2, 2.5, 5, 10];
    for (let i = 0; i < steps.length; i += 1) {
      if (value <= steps[i] * base) return steps[i] * base;
    }
    return 10 * base;
  }
  function axisLabel(value) {
    return value >= 100 || value === 0 ? num(value, 0) : num(value, 1);
  }
  function tickStep(samples) {
    if (samples > 600) return 120;
    if (samples > 300) return 60;
    return 30;
  }
  function chartSeries(svg, values, samples, left, top, plotW, plotH, high, className) {
    let path = "";
    let open = false;
    for (let i = 0; i < samples; i += 1) {
      const value = values[i];
      if (!isNum(value)) {
        open = false;
        continue;
      }
      const x = (left + (samples > 1 ? plotW * (i / (samples - 1)) : plotW / 2)).toFixed(2);
      const y = (top + plotH - (Math.min(value, high) / high) * plotH).toFixed(2);
      path += (open ? " L" : " M") + x + " " + y;
      open = true;
    }
    if (path.length > 0) svg.appendChild(svgNode("path", {d: path, class: className}));
  }

  function drawChart(history) {
    const host = node("throughput-chart");
    clear(host);
    const times = listAt(history, "t");
    const decode = listAt(history, "decode_tokens_per_second");
    const prefill = listAt(history, "prefill_tokens_per_second");
    const samples = Math.max(times.length, decode.length, prefill.length);
    const left = 62;
    const right = 14;
    const top = 14;
    const bottom = 34;
    const plotW = CHART_W - left - right;
    const plotH = CHART_H - top - bottom;
    const high = niceCeil(Math.max(peak(decode), peak(prefill)));
    const svg = svgNode("svg", {viewBox: "0 0 " + CHART_W + " " + CHART_H, class: "chart-svg"});

    for (let i = 0; i <= 4; i += 1) {
      const y = top + plotH - (plotH * i) / 4;
      svg.appendChild(svgNode("line", {
        x1: left, y1: y, x2: left + plotW, y2: y, class: i === 0 ? "axis-line" : "grid-line"
      }));
      const label = svgNode("text", {
        x: left - 8, y: y + 4, "text-anchor": "end", class: "axis-text"
      });
      label.textContent = axisLabel((high * i) / 4);
      svg.appendChild(label);
    }
    // The sampler wakes once a second but is not a metronome: the gap between samples drifts past a
    // second, so 300 samples cover more than 300 s. Every label below says where a sample really is,
    // read from history's own timestamps, instead of counting points and calling each one a second.
    const newest = lastNumber(times);
    const step = tickStep(samples);
    for (let back = 0; back <= samples; back += step) {
      if (back > 0 && back >= samples) break;
      const x = samples > 1 ? left + plotW * (1 - back / (samples - 1)) : left + plotW;
      svg.appendChild(svgNode("line", {
        x1: x, y1: top, x2: x, y2: top + plotH, class: "grid-line"
      }));
      const label = svgNode("text", {
        x: x, y: top + plotH + 18,
        "text-anchor": back === 0 ? "end" : "middle", class: "axis-text"
      });
      const sample = numberAt(times, samples - 1 - back);
      label.textContent = back === 0 || newest === null || sample === null
        ? (back === 0 ? "now" : DASH)
        : Math.round(newest - sample) + " s";
      svg.appendChild(label);
    }
    svg.appendChild(svgNode("line", {x1: left, y1: top, x2: left, y2: top + plotH, class: "axis-line"}));

    if (samples > 1) {
      chartSeries(svg, decode, samples, left, top, plotW, plotH, high, "series series-decode");
      chartSeries(svg, prefill, samples, left, top, plotW, plotH, high, "series series-prefill");
    } else {
      const empty = svgNode("text", {
        x: left + plotW / 2, y: top + plotH / 2, "text-anchor": "middle", class: "axis-text"
      });
      empty.textContent = "No history samples yet";
      svg.appendChild(empty);
    }
    host.appendChild(svg);

    // The caption states the window the plot really covers. Someone comparing this chart with an
    // alert rule has to be reading the same window on both sides.
    const oldest = times.find(isNum);
    const covered = newest === null || !isNum(oldest) ? null : newest - oldest;
    put("chart-caption", covered === null
      ? "No timestamps in this history yet"
      : Math.round(covered) + " s of history, " + samples + " samples about " +
        (samples > 1 ? (covered / (samples - 1)).toFixed(2) : "0.00") + " s apart");
  }

  function tile(name, value, note, values, seriesClass) {
    put(name + "-value", value);
    put(name + "-note", note);
    spark(node(name + "-spark"), values, seriesClass);
  }
  function startupNote(stats, rateKey, counterKey) {
    const rate = rateText(numberAt(stats, "throughput_tokens_per_second", rateKey));
    const total = num(numberAt(stats, "counters", counterKey));
    return "since startup " + rate + " · " + total + " tokens";
  }

  function renderThroughput(stats) {
    const history = pick(stats, ["history"]) || {};
    const decode = listAt(history, "decode_tokens_per_second");
    const prefill = listAt(history, "prefill_tokens_per_second");
    const ttft = listAt(history, "first_token_milliseconds");
    const seen = finiteOnly(ttft);
    tile("decode", rateText(lastNumber(decode)), startupNote(stats, "decode", "committed_decode_tokens"),
      decode, "s1");
    tile("prefill", rateText(lastNumber(prefill)), startupNote(stats, "prefill", "computed_prefill_tokens"),
      prefill, "s2");
    tile("ttft", millisText(lastNumber(ttft)),
      seen.length > 0
        ? "median " + millisText(median(ttft), 0) + " · max " + millisText(peak(ttft), 0)
        : null,
      ttft, "s3");
    drawChart(history);
  }

  function renderScheduler(stats) {
    const history = pick(stats, ["history"]) || {};
    put("scheduler-running", num(numberAt(stats, "requests", "running")));
    put("scheduler-running-note", "of " + num(numberAt(stats, "capacity", "max_concurrency")) + " lanes");
    const depth = numberAt(stats, "queue", "depth");
    put("queue-depth", num(depth));
    put("queue-depth-note", "not admitted to a lane");
    spark(node("queue-depth-spark"), listAt(history, "queue_depth"), "s3");
    put("admitted-value",
      num(numberAt(stats, "requests", "admitted")) + " / " + num(numberAt(stats, "requests", "peak_admitted")));
    put("admitted-note", "ingress bound " + num(numberAt(stats, "capacity", "max_admitted_requests")));

    const rows = node("scheduler-stats");
    clear(rows);
    stat(rows, "Prefilling", num(numberAt(stats, "scheduler", "prefilling")));
    stat(rows, "Decode ready", num(numberAt(stats, "scheduler", "decode_ready")));
    stat(rows, "Materializing", num(numberAt(stats, "scheduler", "materializing")));
    stat(rows, "Capture pending", num(numberAt(stats, "scheduler", "capture_pending")));
    stat(rows, "Terminal pending", num(numberAt(stats, "scheduler", "terminal_pending")));
    stat(rows, "Average decode batch", num(numberAt(stats, "decode_batch", "average_size"), 2),
      num(numberAt(stats, "decode_batch", "rounds")) + " rounds");
    stat(rows, "Decode row-rounds", num(numberAt(stats, "counters", "decode_row_rounds")));
    stat(rows, "Context limit", num(numberAt(stats, "capacity", "max_context")));
    stat(rows, "KV page tokens", num(numberAt(stats, "capacity", "kv_page_tokens")));

    const entries = node("queue-entries");
    clear(entries);
    const queue = listAt(stats, "queue", "entries");
    if (queue.length === 0) {
      entries.appendChild(el("span", "chip", "Queue empty"));
    }
    for (let i = 0; i < queue.length; i += 1) {
      const entry = queue[i];
      if (!entry || typeof entry !== "object") continue;
      const chip = el("span", "chip");
      chip.appendChild(el("b", null, "req " + num(numberAt(entry, "request_id"))));
      chip.appendChild(document.createTextNode(
        " · position " + num(numberAt(entry, "position")) +
        " · " + secondsText(numberAt(entry, "wait_seconds"), 1)));
      entries.appendChild(chip);
    }
    // The producer publishes at most RuntimeStats::kQueueReportCap of the waiting requests, so the
    // chips are a window on the queue rather than the queue itself: counted by hand they understate
    // how much is waiting.
    put("queue-note", depth !== null && queue.length < depth
      ? "first " + queue.length + " of " + num(depth) + " waiting"
      : null);
  }

  function transferRows(rows, stats, block, label, unit) {
    for (let i = 0; i < DIRECTIONS.length; i += 1) {
      const direction = DIRECTIONS[i];
      stat(rows, label + " " + direction.toUpperCase(),
        num(numberAt(stats, "context_cache", block, direction, unit)),
        bytesText(numberAt(stats, "context_cache", block, direction, "bytes")) +
        " · " + secondsText(numberAt(stats, "context_cache", block, direction, "seconds"), 2));
    }
  }

  function renderKv(stats) {
    const bars = node("kv-bars");
    clear(bars);
    bars.appendChild(bar("Main KV pages", numberAt(stats, "occupancy", "device_main_kv_pages"),
      numberAt(stats, "capacity", "kv_capacity_pages"), "", num));
    bars.appendChild(bar("Main KV tokens", numberAt(stats, "occupancy", "device_main_kv_tokens"),
      numberAt(stats, "capacity", "kv_capacity_tokens"), "c1", num));
    bars.appendChild(bar("Host KV", numberAt(stats, "occupancy", "host_kv_bytes"),
      numberAt(stats, "capacity", "host_kv_bytes"), "c3", bytesText));
    bars.appendChild(bar("Device state slots", numberAt(stats, "occupancy", "device_state_slots"),
      numberAt(stats, "capacity", "device_state_slots"), "c2", num));
    bars.appendChild(bar("Host state slots", numberAt(stats, "occupancy", "host_state_slots"),
      numberAt(stats, "capacity", "host_state_slots"), "c4", num));

    const rows = node("kv-stats");
    clear(rows);
    stat(rows, "Main KV lease pages", num(numberAt(stats, "context_cache", "occupancy", "device_main_kv_lease_pages")));
    stat(rows, "Backend KV pages", num(numberAt(stats, "context_cache", "occupancy", "device_backend_kv_pages")),
      num(numberAt(stats, "context_cache", "occupancy", "device_backend_kv_lease_pages")) + " leased");
    stat(rows, "Shared active references", num(numberAt(stats, "context_cache", "occupancy", "shared_active_references")));
    stat(rows, "Last selected frontier", num(numberAt(stats, "context_cache", "last_selection", "frontier_tokens")), "tokens");
    transferRows(rows, stats, "main_kv_transfers", "Main KV", "pages");
    transferRows(rows, stats, "backend_kv_transfers", "Backend KV", "pages");
    transferRows(rows, stats, "state_transfers", "State", "count");
    stat(rows, "Context transfer time", secondsText(numberAt(stats, "context_cache", "actual_transfer_seconds"), 2));
  }

  function renderSpeculation(stats) {
    const recent = listAt(stats, "requests", "recent");
    let drafted = 0;
    let accepted = 0;
    let draftedWith = 0;
    let seen = 0;
    for (let i = 0; i < recent.length; i += 1) {
      const entry = recent[i];
      if (!entry || typeof entry !== "object") continue;
      const draft = numberAt(entry, "draft_tokens");
      const kept = numberAt(entry, "draft_accepted_tokens");
      // An unmeasured draft is null rather than zero, and it is not a request that drafted nothing:
      // the window counts only the records that carry a draft figure, so both denominators below say
      // how many requests this window actually measured.
      if (draft === null) continue;
      seen += 1;
      drafted += draft;
      accepted += kept === null ? 0 : kept;
      if (draft > 0) draftedWith += 1;
    }
    const rate = drafted > 0 ? (accepted / drafted) * 100 : null;
    put("spec-drafted", drafted > 0 ? num(drafted) : DASH);
    put("spec-drafted-note", draftedWith > 0 ? draftedWith + " of " + seen + " requests drafted" : "no drafting in the window");
    put("spec-accepted", accepted > 0 ? num(accepted) : DASH);
    put("spec-accepted-note", "committed from drafts");
    put("spec-rate", rate === null ? DASH : percentText(rate, 1));
    put("spec-rate-note", drafted > 0 ? num(accepted / drafted, 2) + " accepted per drafted token" : "no drafted tokens");

    const rows = node("spec-stats");
    clear(rows);
    stat(rows, "Committed decode tokens", num(numberAt(stats, "counters", "committed_decode_tokens")));
    stat(rows, "Decode rounds", num(numberAt(stats, "counters", "decode_rounds")));
    stat(rows, "Average decode batch", num(numberAt(stats, "decode_batch", "average_size"), 2));
    stat(rows, "Window", seen + " requests", "requests.recent");
  }

  function gpuCard(device, history) {
    const card = el("article", "gpu");
    const head = el("div", "gpu-head");
    head.appendChild(el("span", "gpu-index", "GPU " + num(numberAt(device, "index"))));
    head.appendChild(el("span", "gpu-name", textAt(device, "name") || "unnamed device"));
    card.appendChild(head);

    const big = el("div", "gpu-big");
    big.appendChild(el("span", "tile-v", percentText(numberAt(device, "utilization_percent"), 0)));
    big.appendChild(el("span", "tile-s", "utilization"));
    card.appendChild(big);
    card.appendChild(sparkNode(history ? listAt(history, "utilization_percent") : [], "s1"));

    // The bus the card hangs off, as a share of what that link carries in one direction. A transfer
    // rate on its own cannot say whether 2 GB/s is a saturated x8 slot or an idle x16 one, so the
    // big figure is the share and the two directions the driver counted stay underneath it.
    const rx = numberAt(device, "pcie_rx_bytes_per_second");
    const tx = numberAt(device, "pcie_tx_bytes_per_second");
    const pcie = el("div", "gpu-pcie");
    pcie.appendChild(el("h4", "tile-k", "PCIe utilization"));
    pcie.appendChild(el("p", "tile-v",
      percentText(numberAt(device, "pcie_utilization_percent"), 1)));
    pcie.appendChild(el("p", "tile-s", rx === null && tx === null
      ? "the driver reports no link traffic"
      : "rx " + bytesRateText(rx) + " \u00b7 tx " + bytesRateText(tx)));
    pcie.appendChild(sparkNode(history ? listAt(history, "pcie_utilization_percent") : [], "s2"));
    card.appendChild(pcie);

    const used = numberAt(device, "memory_used_bytes");
    const total = numberAt(device, "memory_total_bytes");
    const bars = el("div", "bars");
    bars.appendChild(bar("VRAM", used, total, "c4", bytesText));
    card.appendChild(bars);

    const cells = el("div", "gpu-cells");
    cell(cells, "Temperature", celsiusText(numberAt(device, "temperature_celsius")));
    const power = numberAt(device, "power_watts");
    const limit = numberAt(device, "power_limit_watts");
    cell(cells, "Power", (power === null && limit === null)
      ? DASH
      : num(power, 1) + " / " + num(limit, 1) + " W");
    cell(cells, "SM clock", clockText(numberAt(device, "sm_clock_mhz")));
    cell(cells, "Energy", joulesText(numberAt(device, "energy_joules")));
    const generation = numberAt(device, "pcie_link_generation");
    const width = numberAt(device, "pcie_link_width");
    cell(cells, "PCIe", (generation === null || width === null)
      ? DASH
      : "gen " + num(generation) + " × " + num(width));
    card.appendChild(cells);

    const sparks = el("div", "gpu-sparks");
    const mini = (caption, values, seriesClass) => {
      const box = el("div", "spark-mini");
      box.appendChild(sparkNode(values, seriesClass));
      box.appendChild(el("span", "spark-caption", caption));
      return box;
    };
    sparks.appendChild(mini("temp °C", history ? listAt(history, "temperature_celsius") : [], "s3"));
    sparks.appendChild(mini("power W", history ? listAt(history, "power_watts") : [], "s4"));
    sparks.appendChild(mini("VRAM", history ? listAt(history, "memory_used_bytes") : [], "s2"));
    card.appendChild(sparks);
    return card;
  }

  function renderDevices(stats) {
    const grid = node("gpu-grid");
    clear(grid);
    const devices = listAt(stats, "hardware", "gpu");
    const histories = listAt(stats, "history", "gpu");
    const byIndex = new Map();
    for (let i = 0; i < histories.length; i += 1) {
      const entry = histories[i];
      if (entry && isNum(entry.index)) byIndex.set(entry.index, entry);
    }
    if (devices.length === 0) {
      put("device-note", "No device telemetry in this snapshot");
      return;
    }
    for (let i = 0; i < devices.length; i += 1) {
      const device = devices[i];
      if (!device || typeof device !== "object") continue;
      grid.appendChild(gpuCard(device, byIndex.get(numberAt(device, "index")) || null));
    }
    // sample_age_seconds is always a number: the tick that publishes the devices knows how old their
    // readings are, so there is no snapshot here whose age the page would have to leave blank.
    put("device-note", devices.length + " device" + (devices.length === 1 ? "" : "s") +
      " · telemetry sampled " + secondsText(numberAt(stats, "hardware", "sample_age_seconds"), 1) +
      " ago");
  }

  function renderHost(stats) {
    const history = pick(stats, ["history"]) || {};
    tile("host-cpu", percentText(numberAt(stats, "hardware", "cpu", "utilization_percent"), 1),
      "all cores", listAt(history, "cpu_utilization_percent"), "s2");
    const used = numberAt(stats, "hardware", "ram", "used_bytes");
    const total = numberAt(stats, "hardware", "ram", "total_bytes");
    tile("host-ram", bytesText(used),
      total === null ? "host RAM" : "of " + bytesText(total) + " host RAM",
      listAt(history, "ram_used_bytes"), "s4");

    const bars = node("host-bars");
    clear(bars);
    bars.appendChild(bar("RAM", used, total, "c4", bytesText));
    bars.appendChild(bar("CPU", numberAt(stats, "hardware", "cpu", "utilization_percent"), 100,
      "c2", (value) => percentText(value, 0)));
  }

  const PRESSURE = [
    ["private_owners_evicted", "Private owners evicted"],
    ["shared_owners_evicted", "Shared owners evicted"],
    ["private_owners_demoted", "Private owners demoted"],
    ["private_owners_degraded", "Private owners degraded"],
    ["shared_owners_degraded", "Shared owners degraded"],
    ["checkpoints_dropped", "Checkpoints dropped"],
    ["spill_pages", "Spill pages"],
    ["partial_tail_cow_pages", "Tail copy-on-write pages"],
    ["searches", "Pressure searches"],
    ["search_budget_exhaustions", "Search budget exhaustions"],
    ["maximal_fallback_selections", "Maximal fallbacks"],
    ["historical_fork_hits", "Historical fork hits"]
  ];
  const PATHS = [
    ["root", "Root selection"],
    ["private_endpoint", "Private endpoint"],
    ["private_turn_closure", "Private turn closure"],
    ["private_response_replay", "Private response replay"],
    ["private_long_anchor", "Private long anchor"],
    ["shared_stable_prefix", "Shared stable prefix"]
  ];

  function renderPressure(stats) {
    const rows = node("pressure-stats");
    clear(rows);
    for (let i = 0; i < PRESSURE.length; i += 1) {
      stat(rows, PRESSURE[i][1], num(numberAt(stats, "context_cache", "pressure", PRESSURE[i][0])));
    }

    const selections = node("selection-stats");
    clear(selections);
    for (let i = 0; i < PATHS.length; i += 1) {
      stat(selections, PATHS[i][1], num(numberAt(stats, "context_cache", "selections", PATHS[i][0])));
    }
    stat(selections, "Reused prompt tokens", num(numberAt(stats, "context_cache", "selections", "reused_prompt_tokens")),
      "counters " + num(numberAt(stats, "counters", "reused_prompt_tokens")));
    const recent = listAt(stats, "requests", "recent");
    let hits = 0;
    let hitTokens = 0;
    let counted = 0;
    for (let i = 0; i < recent.length; i += 1) {
      const entry = recent[i];
      if (!entry || typeof entry !== "object") continue;
      const hit = numberAt(entry, "prefix_cache_hit_tokens");
      if (hit === null) continue;
      counted += 1;
      hitTokens += hit;
      if (hit > 0) hits += 1;
    }
    stat(selections, "Prefix-cache hits", counted > 0 ? hits + " / " + counted : DASH,
      num(hitTokens) + " tokens");

    const captures = node("capture-stats");
    clear(captures);
    stat(captures, "Captures completed", num(numberAt(stats, "context_cache", "captures", "completed")));
    stat(captures, "Captures aborted", num(numberAt(stats, "context_cache", "captures", "aborted")));
    stat(captures, "Captures skipped", num(numberAt(stats, "context_cache", "captures", "skipped")));
    stat(captures, "Salvaged continuations", num(numberAt(stats, "context_cache", "salvage", "published")));
    stat(captures, "State moves", num(numberAt(stats, "context_cache", "state_operations", "moves")),
      num(numberAt(stats, "context_cache", "state_operations", "forks")) + " forks · " +
      num(numberAt(stats, "context_cache", "state_operations", "restores")) + " restores");
  }

  function renderRequests(stats) {
    // The snapshot's own newest sample is the "now" this table is measured against, so a request the
    // server finished days ago is not shown as if it had finished this morning.
    const newest = lastNumber(listAt(pick(stats, ["history"]) || {}, "t"));
    const body = node("request-rows");
    clear(body);
    const recent = listAt(stats, "requests", "recent").filter(
      (entry) => entry !== null && typeof entry === "object");
    const shown = recent.slice(0, RECENT_LIMIT);
    if (shown.length === 0) {
      const row = document.createElement("tr");
      const empty = el("td", null, "No requests published yet");
      empty.colSpan = 13;
      row.appendChild(empty);
      body.appendChild(row);
    }
    for (let i = 0; i < shown.length; i += 1) {
      const entry = shown[i];
      const row = document.createElement("tr");
      if (textAt(entry, "outcome") !== "done") row.className = "idle";
      const add = (value, numeric) => {
        row.appendChild(el("td", numeric ? "num" : null, value));
      };
      add(num(numberAt(entry, "request_id")), true);
      add(textAt(entry, "protocol") || DASH);
      add(textAt(entry, "model") || DASH);
      add(textAt(entry, "outcome") || DASH);
      add(textAt(entry, "finish") || DASH);
      add(num(numberAt(entry, "prompt_tokens")), true);
      add(num(numberAt(entry, "completion_tokens")), true);
      add(num(numberAt(entry, "completion_tokens_per_second"), 1), true);
      add(millisText(numberAt(entry, "first_token_milliseconds"), 0), true);
      add(millisText(numberAt(entry, "total_milliseconds"), 0), true);
      add(num(numberAt(entry, "prefix_cache_hit_tokens")), true);
      const draft = numberAt(entry, "draft_tokens");
      const kept = numberAt(entry, "draft_accepted_tokens");
      add(draft === null || draft === 0 ? DASH : num(draft) + " → " + num(kept), true);
      add(timeText(numberAt(entry, "finished_at"), newest), true);
      body.appendChild(row);
    }
    put("requests-note", shown.length + " shown of " + recent.length + " in requests.recent");
  }

  function renderHeader(state, health, stats) {
    const pill = node("server-state");
    pill.className = "pill " + STATES[state][0];
    pill.textContent = STATES[state][1];
    node("server-model").textContent = textAt(stats, "model") || textAt(health, "model") || "";
    const parts = [];
    // /health is the only producer of the version; /stats never carried this key.
    const version = textAt(health, "version");
    if (version) parts.push(version);
    const up = numberAt(stats, "uptime_seconds");
    if (up !== null) parts.push("up " + uptimeText(up));
    const object = textAt(stats, "object");
    if (object) parts.push(object);
    node("server-meta").textContent = parts.join("   ·   ");
    node("offline-banner").hidden = state !== "offline";
    node("key-prompt").hidden = state !== "auth";
    if (state === "auth" && sessionStorage.getItem(KEY_STORAGE)) {
      node("api-key").placeholder = "saved key was rejected";
    }
  }

  function authHeaders() {
    const headers = {};
    const key = sessionStorage.getItem(KEY_STORAGE);
    if (key) headers.Authorization = "Bearer " + key;
    return headers;
  }

  // A wedged server answers nothing rather than answering slowly, and fetch has no timeout of its
  // own: without a deadline the poll below never settles, and the page stops drawing at all instead
  // of saying the server is gone. One deadline covers both the headers and the body, so it is armed
  // before the request and cancelled after the reading, not after the headers. AbortSignal.timeout
  // owns that deadline where the browser ships it; where it does not, an AbortController and a timer
  // of ours are the same deadline. The signal is built inside the try: calling a method the browser
  // never shipped throws right there, and a page that cannot arm a deadline has no more to report
  // than a server it cannot reach.
  async function requestJson(route) {
    let deadline = null;
    let armed = 0;
    try {
      let response;
      try {
        if (typeof AbortSignal.timeout === "function") {
          deadline = AbortSignal.timeout(FETCH_TIMEOUT_MS);
        } else {
          const controller = new AbortController();
          armed = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
          deadline = controller.signal;
        }
        response = await fetch(route, {headers: authHeaders(), cache: "no-store", signal: deadline});
      } catch (cause) {
        // A refused connection, a TimeoutError off the deadline and an AbortError are the same failure
        // here: no reading, which is what the offline banner already says. A browser that shipped
        // neither AbortSignal.timeout nor AbortController throws while the deadline is being armed,
        // and it gets the same answer: a page with no way to bound a reading cannot tell a wedged
        // server from a live one, so it says the server is gone.
        return {state: "offline"};
      }
      if (response.status === 401 || response.status === 403) return {state: "auth"};
      let body = null;
      try {
        body = await response.json();
      } catch (cause) {
        // Headers arrived and the body stopped: only the deadline can tell that from a body that came
        // in broken, and half a reading is no more a reading than a refused connection is.
        if (deadline.aborted) return {state: "offline"};
        body = null;
      }
      if (!response.ok) return {state: "busy", status: response.status, value: body};
      if (body === null) return {state: "busy", status: response.status, value: null};
      return {state: "ok", value: body};
    } finally {
      // A timer nobody cancels outlives the reading it was armed for; AbortSignal.timeout's own
      // deadline needs no cancelling, which is why it is preferred where it exists.
      if (armed !== 0) window.clearTimeout(armed);
    }
  }

  // How many ticks in a row the server could not be read, and how many in a row this page could
  // not draw what it read. Kept apart on purpose: one says the server is gone, the other says this
  // page is broken, and a healthy answer from a server does not excuse the second.
  let failures = 0;
  let drawing = 0;
  let lastHealth = null;
  let lastStats = null;
  let timer = 0;
  let inFlight = false;

  function stateOf(healthResult, statsResult) {
    if (statsResult.state === "auth" || healthResult.state === "auth") return "auth";
    // A page that has failed to draw the same reading three ticks running is as useless in front of
    // somebody as a server that stopped answering, and it says so rather than sitting there green.
    if (drawing >= REACH_LIMIT) return "broken";
    if (failures >= REACH_LIMIT) return "offline";
    const healthStatus = textAt(healthResult.value, "status") || textAt(lastHealth, "status");
    if (healthStatus === "unavailable") return "unavailable";
    if (statsResult.state === "ok") {
      return healthStatus && healthStatus !== "ok" ? "loading" : "online";
    }
    if (statsResult.state === "busy") {
      return statsResult.status === 503 && textAt(statsResult.value, "error", "code") === "model_loading"
        ? "loading"
        : (statsResult.status === 503 && healthStatus !== "ok" ? "loading" : "degraded");
    }
    return "stale";
  }

  async function tick() {
    const results = await Promise.all([requestJson("/health"), requestJson("/stats")]);
    const healthResult = results[0];
    const statsResult = results[1];
    if (healthResult.state === "ok") lastHealth = healthResult.value;
    if (statsResult.state === "ok") lastStats = statsResult.value;
    failures = healthResult.state === "offline" && statsResult.state === "offline"
      ? failures + 1
      : 0;
    const state = stateOf(healthResult, statsResult);
    const stats = lastStats || {};
    renderHeader(state, lastHealth, stats);
    renderThroughput(stats);
    renderScheduler(stats);
    renderKv(stats);
    renderSpeculation(stats);
    renderDevices(stats);
    renderHost(stats);
    renderPressure(stats);
    renderRequests(stats);
    // Only a tick that got every panel on the page has proved the drawing works, so this is
    // the one place the counter clears: anywhere earlier, a page that throws in a helper on every
    // tick would still call itself healthy.
    drawing = 0;
  }

  function plan() {
    // One timer, always re-planned by the poll that owns it, so a poll that ran long, failed or
    // timed out is retried at the same rate as one that answered.
    if (timer !== 0) {
      window.clearTimeout(timer);
      timer = 0;
    }
    // A hidden tab is nobody's dashboard: nothing is fetched until the page is looked at again.
    if (document.hidden) return;
    timer = window.setTimeout(() => { timer = 0; void poll(); }, POLL_MS);
  }

  async function poll() {
    // One flight at a time: the key field starts a poll of its own, and a slow one must not grow a
    // second running next to it.
    if (inFlight) return;
    inFlight = true;
    try {
      await tick();
    } catch (cause) {
      // A throw out of a render helper is this page failing, not the server going away, so it
      // feeds the drawing counter and not the reach one: the pill reads "Dashboard cannot draw"
      // once REACH_LIMIT ticks running have thrown, and tick() clears the counter only after it
      // drew every panel. A helper that dies leaves its panel half-drawn until a tick gets past it.
      drawing += 1;
    } finally {
      // Re-armed from the finally rather than after the try: plan() past the try is a loop that ends
      // for good the first time a tick throws, and a page frozen on a dash reports nothing at all.
      // A broken draw is exactly that throw, so the polling outlives it and the pill tells.
      inFlight = false;
      plan();
    }
  }

  function saveKey() {
    const field = node("api-key");
    const value = field.value.trim();
    if (value.length > 0) sessionStorage.setItem(KEY_STORAGE, value);
    else sessionStorage.removeItem(KEY_STORAGE);
    field.value = "";
    field.placeholder = "required for /stats";
    void poll();
  }

  node("key-save").addEventListener("click", saveKey);
  node("api-key").addEventListener("keydown", (event) => {
    if (event.key === "Enter") saveKey();
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (timer !== 0) {
        window.clearTimeout(timer);
        timer = 0;
      }
      return;
    }
    // Back in view: draw at once instead of showing a tab that went stale while it was hidden, and
    // let that poll re-plan the rest.
    void poll();
  });

  void poll();
})();
