#include "serve/load_report.h"

#include "serve/request_events.h"
#include "serve/request_log.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <utility>

namespace ninfer::serve {

LoadCapacity make_load_capacity(std::string model_id, const ninfer::EngineOptions& engine,
                                const ninfer::MemorySummary& memory) {
    LoadCapacity capacity;
    capacity.model_id             = std::move(model_id);
    capacity.max_concurrency      = engine.max_concurrency;
    capacity.max_pending_requests = engine.max_pending_requests;
    capacity.max_context          = memory.max_context;
    capacity.kv_capacity_tokens   = memory.kv_capacity;
    capacity.kv_capacity_pages    = memory.kv_capacity_page_groups;
    // Engine::options() carries resolved values: C lane slots plus H extra checkpoint slots.
    capacity.device_state_slots =
        engine.max_concurrency + engine.context_cache.device_state_slots.value_or(0);
    capacity.host_state_slots       = memory.host_state_capacity_slots;
    capacity.host_kv_capacity_bytes = memory.host_kv_capacity_bytes;
    return capacity;
}

namespace {

using Json = nlohmann::json;

// A reading the driver or the kernel did not answer for is null. Turning it into zero would tell a
// dashboard the device was idle, which is a different fact and a worse one to act on.
template <typename T>
Json optional_json(const std::optional<T>& value) {
    return value.has_value() ? Json(*value) : Json(nullptr);
}

// A window is up to three hundred points per series and the page reads every one of them on each
// poll, so the points are constructed in the array instead of built beside it and moved in.
template <typename T>
Json optional_series(const std::vector<std::optional<T>>& series) {
    Json out = Json::array();
    for (const std::optional<T>& value : series) {
        if (value.has_value()) {
            out.emplace_back(*value);
        } else {
            out.push_back(nullptr);
        }
    }
    return out;
}

Json hardware_report(const MonitorFacts& monitor) {
    Json gpus = Json::array();
    for (const ninfer::DeviceTelemetry& device : monitor.devices) {
        gpus.push_back(Json{{"index", device.index},
                             {"name", device.name},
                             {"utilization_percent", optional_json(device.utilization_percent)},
                             {"memory_used_bytes", optional_json(device.memory_used_bytes)},
                             {"memory_total_bytes", optional_json(device.memory_total_bytes)},
                             {"temperature_celsius", optional_json(device.temperature_celsius)},
                             {"power_watts", optional_json(device.power_watts)},
                             {"power_limit_watts", optional_json(device.power_limit_watts)},
                             {"energy_joules", optional_json(device.energy_joules)},
                             {"pcie_link_generation", optional_json(device.pcie_link_generation)},
                             {"pcie_link_width", optional_json(device.pcie_link_width)},
                             {"pcie_tx_bytes_per_second",
                              optional_json(device.pcie_tx_bytes_per_second)},
                             {"pcie_rx_bytes_per_second",
                              optional_json(device.pcie_rx_bytes_per_second)},
                             {"pcie_utilization_percent",
                              optional_json(device.pcie_utilization_percent)},
                             {"sm_clock_mhz", optional_json(device.sm_clock_mhz)}});
    }
    return Json{{"sample_age_seconds", monitor.sample_age_seconds},
                {"gpu", std::move(gpus)},
                {"cpu", Json{{"utilization_percent",
                              optional_json(monitor.host.cpu_utilization_percent)}}},
                {"ram", Json{{"used_bytes", optional_json(monitor.host.memory_used_bytes)},
                              {"total_bytes", optional_json(monitor.host.memory_total_bytes)}}}};
}

// The window as parallel arrays, oldest sample first: the page draws them without aligning samples
// by hand, and the time series says when each was taken.
Json history_report(const MonitorHistory& history) {
    Json gpus = Json::array();
    for (const DeviceHistory& device : history.gpu) {
        gpus.push_back(Json{{"index", device.index},
                             {"utilization_percent", optional_series(device.utilization_percent)},
                             {"temperature_celsius", optional_series(device.temperature_celsius)},
                             {"power_watts", optional_series(device.power_watts)},
                             {"memory_used_bytes", optional_series(device.memory_used_bytes)},
                             {"pcie_utilization_percent",
                              optional_series(device.pcie_utilization_percent)}});
    }
    return Json{{"interval_seconds", history.interval_seconds},
                {"t", history.t},
                {"cpu_utilization_percent", optional_series(history.cpu_utilization_percent)},
                {"ram_used_bytes", optional_series(history.ram_used_bytes)},
                {"decode_tokens_per_second", optional_series(history.decode_tokens_per_second)},
                {"prefill_tokens_per_second", optional_series(history.prefill_tokens_per_second)},
                {"first_token_milliseconds", optional_series(history.first_token_milliseconds)},
                {"queue_depth", optional_series(history.queue_depth)},
                {"gpu", std::move(gpus)}};
}

Json recent_requests_report(const std::vector<RecentRequest>& recent) {
    Json entries = Json::array();
    for (const RecentRequest& request : recent) {
        entries.push_back(
            Json{{"request_id", request.request_id},
                 {"protocol", request.protocol},
                 {"model", request.model},
                 {"outcome", request.outcome},
                 {"finish", request.finish},
                 {"prompt_tokens", optional_json(request.prompt_tokens)},
                 {"completion_tokens", optional_json(request.completion_tokens)},
                 {"first_token_milliseconds", optional_json(request.first_token_milliseconds)},
                 {"total_milliseconds", optional_json(request.total_milliseconds)},
                 {"completion_tokens_per_second", optional_json(request.completion_tokens_per_second)},
                 {"prefix_cache_hit_tokens", optional_json(request.prefix_cache_hit_tokens)},
                 {"draft_tokens", optional_json(request.draft_tokens)},
                 {"draft_accepted_tokens", optional_json(request.draft_accepted_tokens)},
                 {"finished_at", request.finished_at}});
    }
    return entries;
}

Json load_report(const LoadCapacity& capacity, const LoadSample& sample) {
    const auto& stats = sample.stats;
    // kv_capacity is page_groups * page_tokens exactly (SequenceCapacityCurve::resolved_tokens).
    const std::uint32_t page_tokens =
        capacity.kv_capacity_pages == 0 ? 0
                                        : capacity.kv_capacity_tokens / capacity.kv_capacity_pages;
    const std::uint64_t occupied_tokens =
        static_cast<std::uint64_t>(stats.device_main_kv_occupied_pages) * page_tokens;

    Json report = {
        {"object", "ninfer.load"},
        {"model", capacity.model_id},
        {"uptime_seconds", std::isfinite(sample.uptime_seconds) ? sample.uptime_seconds : 0.0},
        {"capacity",
         Json{{"max_concurrency", capacity.max_concurrency},
              {"max_pending_requests", capacity.max_pending_requests},
              {"max_admitted_requests", static_cast<std::uint64_t>(capacity.max_concurrency) +
                                            capacity.max_pending_requests},
              {"max_context", capacity.max_context},
              {"kv_capacity_tokens", capacity.kv_capacity_tokens},
              {"kv_capacity_pages", capacity.kv_capacity_pages},
              {"kv_page_tokens", page_tokens},
              {"device_state_slots", capacity.device_state_slots},
              {"host_state_slots", capacity.host_state_slots},
              {"host_kv_bytes", capacity.host_kv_capacity_bytes}}},
        {"requests", Json{{"admitted", sample.admitted_requests},
                          {"running", stats.running_requests},
                          {"prefilling", stats.prefilling_requests},
                          {"decode_ready", stats.decode_ready_requests},
                          {"waiting", stats.waiting_requests},
                          {"materializing", stats.materializing_requests}}},
        {"occupancy", Json{{"device_main_kv_pages", stats.device_main_kv_occupied_pages},
                           {"device_main_kv_tokens", occupied_tokens},
                           {"device_state_slots", stats.device_state_occupied_slots},
                           {"host_state_slots", stats.host_state_occupied_slots},
                           {"host_kv_bytes", stats.host_kv_occupied_bytes}}},
        {"counters", Json{{"computed_prefill_tokens", stats.computed_prefill_tokens},
                          {"committed_decode_tokens", stats.committed_decode_tokens},
                          {"reused_prompt_tokens", stats.reused_prompt_tokens},
                          {"decode_rounds", stats.decode_rounds},
                          {"decode_row_rounds", stats.decode_row_rounds}}},
    };
    return report;
}

} // namespace

std::string make_load_report(const LoadCapacity& capacity, const LoadSample& sample) {
    return load_report(capacity, sample).dump();
}

std::string make_stats_report(const LoadCapacity& capacity, const LoadSample& sample,
                              const MonitorFacts& monitor) {
    Json report                         = load_report(capacity, sample);
    report["object"]                    = "ninfer.stats";
    report["requests"]["peak_admitted"] = sample.peak_admitted_requests;
    const ninfer::RuntimeStats& stats   = sample.stats;
    const ThroughputReport since_startup{
        .interval_seconds = std::isfinite(sample.uptime_seconds) ? sample.uptime_seconds : 0.0,
        .computed_prefill_tokens = stats.computed_prefill_tokens,
        .committed_decode_tokens = stats.committed_decode_tokens,
        .decode_rounds           = stats.decode_rounds,
        .decode_row_rounds       = stats.decode_row_rounds,
        .previous                = {},
        .current                 = stats,
    };
    Json cumulative = Json::parse(format_throughput_json({}, 0, since_startup));
    for (const char* block : {"tokens", "throughput_tokens_per_second", "scheduler", "decode_batch",
                              "host_work", "context_cache"}) {
        report[block] = std::move(cumulative.at(block));
    }
    for (const char* block : {"ngram_table", "experts"}) {
        if (auto found = cumulative.find(block); found != cumulative.end()) {
            report[block] = std::move(*found);
        }
    }
    Json entries = Json::array();
    for (std::uint32_t i = 0; i < stats.queue_entries; ++i) {
        entries.push_back(Json{{"request_id", stats.queue[i].request_id},
                               {"position", i + 1},
                               {"wait_seconds", stats.queue[i].wait_seconds}});
    }
    report["queue"] = Json{{"depth", stats.waiting_requests}, {"entries", std::move(entries)}};
    report["hardware"]            = hardware_report(monitor);
    report["history"]             = history_report(monitor.history);
    report["requests"]["recent"]  = recent_requests_report(monitor.recent);
    return report.dump();
}

} // namespace ninfer::serve
