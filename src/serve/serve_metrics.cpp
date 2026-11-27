#include "serve/serve_metrics.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {
namespace {

// A reading that is not a finite number would stop a scraper parsing the rest of the body, so no
// writer lets one through. One rule for both writers keeps them from drifting apart.
double finite_or_zero(double value) {
    return std::isfinite(value) ? value : 0.0;
}

void append(std::string& out, const char* name, const char* type, const char* help, double value) {
    char line[640];
    const double finite = finite_or_zero(value);
    std::snprintf(line, sizeof(line), "# HELP %s %s\n# TYPE %s %s\n%s %.17g\n", name, help, name,
                  type, name, finite);
    out += line;
}

double ratio(double numerator, double denominator) {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

// A labelled family: one HELP/TYPE header, then one sample per label set.
void append_family(std::string& out, const char* name, const char* type, const char* help) {
    out.append("# HELP ").append(name).append(" ").append(help).append("\n");
    out.append("# TYPE ").append(name).append(" ").append(type).append("\n");
}

void append_sample(std::string& out, const char* name, const std::string& labels,
                   std::uint64_t value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%llu", static_cast<unsigned long long>(value));
    out.append(name);
    if (!labels.empty()) { out.append("{").append(labels).append("}"); }
    out.append(" ").append(text).append("\n");
}

// The context cache's Engine counters. Selections count admissions by the source they started
// from: `root` is a miss (a prefill from token zero), every other source a reuse, so the hit rate
// is 1 - root / all. Pressure events are what planning did to inactive owners to make room.
void append_context_cache(std::string& out, const ninfer::RuntimeStats& stats) {
    const char* selections = "ninfer:context_selections_total";
    append_family(out, selections, "counter",
                  "Admissions by the context-cache source they started from; root is a miss.");
    append_sample(out, selections, "source=\"root\"", stats.root_selections);
    append_sample(out, selections, "source=\"private_endpoint\"",
                  stats.private_endpoint_selections);
    append_sample(out, selections, "source=\"private_turn_closure\"",
                  stats.private_turn_closure_selections);
    append_sample(out, selections, "source=\"private_response_replay\"",
                  stats.private_response_replay_selections);
    append_sample(out, selections, "source=\"private_long_anchor\"",
                  stats.private_long_anchor_selections);
    append_sample(out, selections, "source=\"shared_stable_prefix\"",
                  stats.shared_stable_prefix_selections);

    const char* pressure = "ninfer:context_pressure_events_total";
    append_family(out, pressure, "counter",
                  "What pressure planning did to inactive context-cache owners.");
    append_sample(out, pressure, "event=\"private_owner_evicted\"",
                  stats.pressure_private_owners_evicted);
    append_sample(out, pressure, "event=\"private_owner_degraded\"",
                  stats.pressure_private_owners_degraded);
    append_sample(out, pressure, "event=\"shared_owner_evicted\"",
                  stats.pressure_shared_owners_evicted);
    append_sample(out, pressure, "event=\"shared_owner_degraded\"",
                  stats.pressure_shared_owners_degraded);
    append_sample(out, pressure, "event=\"checkpoint_dropped\"",
                  stats.pressure_checkpoints_dropped);

    const char* searches = "ninfer:context_pressure_searches_total";
    append_family(out, searches, "counter", "Pressure planning searches by how they ended.");
    append_sample(out, searches, "result=\"started\"", stats.pressure_searches);
    append_sample(out, searches, "result=\"budget_exhausted\"",
                  stats.pressure_search_budget_exhaustions);
    append_sample(out, searches, "result=\"maximal_fallback\"",
                  stats.pressure_maximal_fallback_selections);

    const char* transfers = "ninfer:context_transfer_bytes_total";
    append_family(out, transfers, "counter",
                  "Context-cache bytes moved between Device and Host, by object and direction.");
    const auto transfer = [&](const char* object, const char* direction, std::uint64_t bytes) {
        append_sample(out, transfers,
                      std::string("object=\"") + object + "\",direction=\"" + direction + "\"",
                      bytes);
    };
    transfer("state", "d2h", stats.state_d2h_bytes);
    transfer("state", "h2d", stats.state_h2d_bytes);
    transfer("main_kv", "d2h", stats.main_kv_d2h_bytes);
    transfer("main_kv", "h2d", stats.main_kv_h2d_bytes);
    transfer("backend_kv", "d2h", stats.backend_kv_d2h_bytes);
    transfer("backend_kv", "h2d", stats.backend_kv_h2d_bytes);
    append(out, "ninfer:context_transfer_seconds_total", "counter",
           "Time admissions waited for context-cache transfers.",
           stats.actual_context_transfer_seconds);
    append(out, "ninfer:context_historical_fork_hits_total", "counter",
           "Admissions that forked a historical checkpoint instead of the latest endpoint.",
           static_cast<double>(stats.historical_fork_hits));

    const char* occupancy = "ninfer:context_occupancy";
    append_family(out, occupancy, "gauge",
                  "Context-cache occupancy by pool: state slots and KV pages on the Device, state "
                  "slots and KV bytes on the Host.");
    append_sample(out, occupancy, "pool=\"device_state_slots\"",
                  stats.device_state_occupied_slots);
    append_sample(out, occupancy, "pool=\"host_state_slots\"", stats.host_state_occupied_slots);
    append_sample(out, occupancy, "pool=\"device_main_kv_pages\"",
                  stats.device_main_kv_occupied_pages);
    append_sample(out, occupancy, "pool=\"device_backend_kv_pages\"",
                  stats.device_backend_kv_occupied_pages);
    append_sample(out, occupancy, "pool=\"host_kv_bytes\"",
                  static_cast<std::uint64_t>(stats.host_kv_occupied_bytes));
}


// One reading of a labelled family, whatever type the family is. A reading the driver did not give
// emits no sample at all: a zero there would report an idle device to an alert rule, which is the
// opposite of what an unreadable device means. A reading kept as a count or an integer is the same
// reading, so the families all reach this one writer instead of spelling out the conversion.
template <typename T>
void append_reading(std::string& out, const char* name, const std::string& labels,
                    const std::optional<T>& value) {
    if (!value.has_value()) { return; }
    char text[64];
    std::snprintf(text, sizeof(text), "%.17g", finite_or_zero(static_cast<double>(*value)));
    out.append(name);
    if (!labels.empty()) { out.append("{").append(labels).append("}"); }
    out.append(" ").append(text).append("\n");
}

// One family of device readings: the header it is described by, and the reading of one device that
// fills it. This table order is the order the families are written in, and one family's samples of
// every device are written before the next family starts. That is what the Prometheus text format
// (0.0.4) asks of a metric family: its samples are one block, opened by its own # TYPE line.
// Looping the devices outside the families -- each card's ten readings, then the next card's --
// leaves every GPU family in as many fragments as there are cards, and a scrape of a two-GPU host
// is rejected whole rather than losing one series.
struct DeviceFamily {
    const char* name;
    const char* type;
    const char* help;
    void (*reading)(std::string& out, const char* name, const std::string& labels,
                    const ninfer::DeviceTelemetry& device);
};

const DeviceFamily kDeviceFamilies[] = {
    {"ninfer:gpu_utilization_percent", "gauge",
     "What the device reported as its own utilization, percent.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.utilization_percent);
     }},
    {"ninfer:gpu_memory_used_bytes", "gauge",
     "Device memory the driver has committed, including to other processes.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.memory_used_bytes);
     }},
    {"ninfer:gpu_memory_total_bytes", "gauge", "Device memory the driver reports for that device.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.memory_total_bytes);
     }},
    {"ninfer:gpu_temperature_celsius", "gauge", "The device sensor reading, Celsius.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.temperature_celsius);
     }},
    {"ninfer:gpu_power_watts", "gauge", "What the device is drawing, watts.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.power_watts);
     }},
    {"ninfer:gpu_power_limit_watts", "gauge",
     "The power limit the device is running under, watts.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.power_limit_watts);
     }},
    // A monotonically accumulated reading, so the name says _total and the header says counter.
    {"ninfer:gpu_energy_joules_total", "counter", "Board energy since the driver loaded, joules.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.energy_joules);
     }},
    {"ninfer:gpu_pcie_link_generation", "gauge",
     "The PCIe link generation the device is trained to.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.pcie_link_generation);
     }},
    {"ninfer:gpu_pcie_link_width", "gauge",
     "The PCIe link width the device is trained to, in lanes.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.pcie_link_width);
     }},
    // The link's traffic, and what that traffic is a share of: the counters alone cannot say whether
    // 2 GB/s is a saturated gen 3 x8 slot or an idle gen 5 x16 one.
    {"ninfer:gpu_pcie_tx_bytes_per_second", "gauge",
     "Bytes per second the device sent over its PCIe link, sampled by the driver.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.pcie_tx_bytes_per_second);
     }},
    {"ninfer:gpu_pcie_rx_bytes_per_second", "gauge",
     "Bytes per second the device received over its PCIe link, sampled by the driver.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.pcie_rx_bytes_per_second);
     }},
    {"ninfer:gpu_pcie_utilization_percent", "gauge",
     "The busier PCIe direction as a percent of what the negotiated link carries one way.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.pcie_utilization_percent);
     }},
    {"ninfer:gpu_sm_clock_megahertz", "gauge", "The current SM clock as the device reports it.",
     [](std::string& out, const char* name, const std::string& labels,
        const ninfer::DeviceTelemetry& device) {
         append_reading(out, name, labels, device.sm_clock_mhz);
     }},
};

// The device and host readings, in the units each family name states. Device names stay out of the
// label sets: a name is a string that changes with the card, and a label set has to stay small and
// stable for anyone aggregating across servers. The name is on /stats, where it is only read.
void append_hardware(std::string& out, const MonitorFacts& monitor) {
    // One label set per device, built once and read by every family.
    std::vector<std::string> labels;
    labels.reserve(monitor.devices.size());
    for (const ninfer::DeviceTelemetry& device : monitor.devices) {
        labels.push_back("gpu=\"" + std::to_string(device.index) + "\"");
    }
    for (const DeviceFamily& family : kDeviceFamilies) {
        append_family(out, family.name, family.type, family.help);
        for (std::size_t i = 0; i < monitor.devices.size(); ++i) {
            family.reading(out, family.name, labels[i], monitor.devices[i]);
        }
    }

    append_family(out, "ninfer:host_cpu_utilization_percent", "gauge",
                  "How busy this machine\'s CPUs were over the last sampling interval, percent.");
    append_family(out, "ninfer:host_memory_used_bytes", "gauge",
                  "This machine's memory in use: total minus what the kernel calls available.");
    append_family(out, "ninfer:host_memory_total_bytes", "gauge", "This machine's memory, bytes.");
    append_reading(out, "ninfer:host_cpu_utilization_percent", "",
                   monitor.host.cpu_utilization_percent);
    append_reading(out, "ninfer:host_memory_used_bytes", "", monitor.host.memory_used_bytes);
    append_reading(out, "ninfer:host_memory_total_bytes", "", monitor.host.memory_total_bytes);

    // The scrape's own freshness check: it always has a value, and it grows when the sampler stops,
    // so a stalled monitor is visible instead of looking like a machine that stopped working.
    append(out, "ninfer:telemetry_sample_age_seconds", "gauge",
           "How long ago the last device and host sample was taken, seconds.",
           monitor.sample_age_seconds);
}

} // namespace

void ServeMetrics::record_done(const GenerationOutcome& outcome) {
    const GenerationMetrics& metrics = outcome.metrics;
    const std::lock_guard lock(mutex_);
    ++requests_total_;
    prefix_cache_hit_tokens_total_ += metrics.prefix_cache_hit_tokens;
    draft_tokens_total_ += metrics.speculative_draft_tokens;
    draft_accepted_tokens_total_ += metrics.speculative_accepted_tokens;
}

void ServeMetrics::record_failure() {
    const std::lock_guard lock(mutex_);
    ++requests_failed_total_;
}

void ServeMetrics::record_rejection() {
    const std::lock_guard lock(mutex_);
    ++requests_rejected_total_;
}

std::string ServeMetrics::render(const LoadCapacity& capacity, const LoadSample& sample,
                                 const MonitorFacts& monitor) const {
    const ninfer::RuntimeStats& stats = sample.stats;
    const double page_tokens =
        capacity.kv_capacity_pages == 0
            ? 0.0
            : static_cast<double>(capacity.kv_capacity_tokens) / capacity.kv_capacity_pages;
    const double kv_tokens = static_cast<double>(stats.device_main_kv_occupied_pages) * page_tokens;
    // Tokens and seconds both come from the Engine's per-unit counters, so they cover the same
    // work (in-flight, failed and cancelled requests included) and their ratio is a real rate.
    const auto prompt_tokens    = static_cast<double>(stats.computed_prefill_tokens);
    const auto predicted_tokens = static_cast<double>(stats.committed_decode_tokens);

    const std::lock_guard lock(mutex_);
    std::string out;
    out.reserve(4096);
    append(out, "llamacpp:prompt_tokens_total", "counter",
           "Prompt tokens evaluated by prefill; reused prefix tokens are excluded.", prompt_tokens);
    append(out, "llamacpp:prompt_seconds_total", "counter", "Prefill execution time in seconds.",
           stats.prefill_seconds_total);
    append(out, "llamacpp:tokens_predicted_total", "counter",
           "Tokens committed by decode rounds.", predicted_tokens);
    append(out, "llamacpp:tokens_predicted_seconds_total", "counter",
           "Decode execution time in seconds.", stats.decode_seconds_total);
    append(out, "llamacpp:n_decode_total", "counter", "Decode rounds executed.",
           static_cast<double>(stats.decode_rounds));
    append(out, "llamacpp:n_busy_slots_per_decode", "gauge",
           "Average number of requests per decode round.",
           ratio(static_cast<double>(stats.decode_row_rounds),
                 static_cast<double>(stats.decode_rounds)));
    append(out, "llamacpp:prompt_tokens_seconds", "gauge",
           "Average prefill throughput in tokens/s.",
           ratio(prompt_tokens, stats.prefill_seconds_total));
    append(out, "llamacpp:predicted_tokens_seconds", "gauge",
           "Average generation throughput in tokens/s.",
           ratio(predicted_tokens, stats.decode_seconds_total));
    append(out, "llamacpp:kv_cache_usage_ratio", "gauge",
           "Occupied share of the device KV cache; 1 means full.",
           ratio(static_cast<double>(stats.device_main_kv_occupied_pages),
                 static_cast<double>(capacity.kv_capacity_pages)));
    append(out, "llamacpp:kv_cache_tokens", "gauge", "Tokens held in the device KV cache.",
           kv_tokens);
    append(out, "llamacpp:requests_processing", "gauge", "Requests holding an execution lane.",
           static_cast<double>(stats.running_requests));
    append(out, "llamacpp:requests_deferred", "gauge", "Requests waiting for admission.",
           static_cast<double>(stats.waiting_requests));
    append(out, "ninfer:requests_total", "counter", "Requests completed with an outcome.",
           static_cast<double>(requests_total_));
    append(out, "ninfer:requests_failed_total", "counter",
           "Accepted requests that ended in an error.",
           static_cast<double>(requests_failed_total_));
    append(out, "ninfer:requests_rejected_total", "counter",
           "Generation requests rejected during preparation, one per request_rejected log event "
           "(overload, invalid or oversized prompt or media). Unparseable and oversized HTTP "
           "bodies are not counted; failures after acceptance, including a queue timeout after "
           "submission, count in ninfer:requests_failed_total.",
           static_cast<double>(requests_rejected_total_));
    append(out, "ninfer:requests_admitted", "gauge",
           "Requests holding server ingress capacity, in any phase.",
           static_cast<double>(sample.admitted_requests));
    append(out, "ninfer:prefix_cache_hit_tokens_total", "counter",
           "Prompt tokens of completed requests served from a cached prefix.",
           static_cast<double>(prefix_cache_hit_tokens_total_));
    append(out, "ninfer:reused_prompt_tokens_total", "counter",
           "Prompt tokens restored from the context cache instead of prefilled.",
           static_cast<double>(stats.reused_prompt_tokens));
    append(out, "ninfer:draft_tokens_total", "counter",
           "Speculative draft tokens proposed for completed requests.",
           static_cast<double>(draft_tokens_total_));
    append(out, "ninfer:draft_accepted_tokens_total", "counter",
           "Speculative draft tokens accepted for completed requests.",
           static_cast<double>(draft_accepted_tokens_total_));
    append(out, "ninfer:context_cache_exhausted_requests_total", "counter",
           "Requests failed because the context cache had no placement for them.",
           static_cast<double>(stats.context_cache_exhausted_requests));
    append(out, "ninfer:engine_recoveries_total", "counter",
           "Host-side worker failures the Engine survived instead of latching unavailable.",
           static_cast<double>(stats.engine_recoveries));
    append(out, "ninfer:uptime_seconds", "gauge", "Seconds since the Engine became ready.",
           sample.uptime_seconds);
    append(out, "ninfer:waiting_cancelled_requests_total", "counter",
           "Requests the client cancelled while they waited for admission.",
           static_cast<double>(stats.waiting_cancelled_requests));
    append(out, "ninfer:waiting_expired_requests_total", "counter",
           "Requests that reached the pending timeout before admission.",
           static_cast<double>(stats.waiting_expired_requests));
    append(out, "ninfer:waiting_abandoned_seconds_total", "counter",
           "Time cancelled and expired requests had waited before they left the queue.",
           stats.waiting_abandoned_seconds);
    append(out, "ninfer:cancelled_prefills_total", "counter",
           "Requests cancelled while their prompt prefilled.",
           static_cast<double>(stats.cancelled_prefills));
    append(out, "ninfer:cancelled_prefill_computed_tokens_total", "counter",
           "Prompt tokens those requests had computed when they were cancelled.",
           static_cast<double>(stats.cancelled_prefill_computed_tokens));
    append(out, "ninfer:cancelled_prefills_salvaged_total", "counter",
           "Cancelled prefills the context cache kept, so a retry resumes where they stopped.",
           static_cast<double>(stats.cancelled_prefills_salvaged));
    append_context_cache(out, stats);
    append_hardware(out, monitor);
    return out;
}

} // namespace ninfer::serve
