#include "serve/load_report.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ninfer::serve;
using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// The object's keys against the set its reader is built for. The sets are spelled out rather than
// counted: a renamed key would pass a count, and a count that only moves when a field is renamed
// teaches nothing about what a field costs.
bool has_keys(const Json& object, std::vector<std::string> keys) {
    std::vector<std::string> actual;
    for (const auto& field : object.items()) { actual.push_back(field.key()); }
    std::sort(keys.begin(), keys.end());
    return actual == keys;
}

} // namespace

int main() {
    int failures = 0;

    ninfer::EngineOptions engine;
    engine.max_concurrency                  = 4;
    engine.max_pending_requests             = 32;
    engine.context_cache.device_state_slots = 4;

    ninfer::MemorySummary memory;
    memory.max_context               = 65536;
    memory.kv_capacity               = 131072; // 2048 page groups of 64 tokens
    memory.kv_capacity_page_groups   = 2048;
    memory.host_state_capacity_slots = 24;
    memory.host_kv_capacity_bytes    = 16ULL << 30;

    const LoadCapacity capacity = make_load_capacity("qwen3.8-27b", engine, memory);
    failures += check(capacity.device_state_slots == 8,
                      "device StateImage capacity is lane slots plus extra checkpoint slots");

    LoadSample sample;
    sample.uptime_seconds                      = 12.5;
    sample.admitted_requests                   = 6;
    sample.stats.running_requests              = 4;
    sample.stats.prefilling_requests           = 1;
    sample.stats.decode_ready_requests         = 3;
    sample.stats.waiting_requests              = 2;
    sample.stats.materializing_requests        = 0;
    sample.stats.device_main_kv_occupied_pages = 100;
    sample.stats.device_state_occupied_slots   = 5;
    sample.stats.host_state_occupied_slots     = 7;
    sample.stats.host_kv_occupied_bytes        = 1024;
    sample.stats.computed_prefill_tokens       = std::numeric_limits<std::uint64_t>::max() - 1;
    sample.stats.committed_decode_tokens       = 987654321;
    sample.stats.reused_prompt_tokens          = 5555;
    sample.stats.decode_rounds                 = 42;
    sample.stats.decode_row_rounds             = 160;

    const Json report = Json::parse(make_load_report(capacity, sample));
    failures += check(report.at("object") == "ninfer.load", "object tag");
    failures += check(report.at("model") == "qwen3.8-27b", "public model id");
    failures += check(report.at("uptime_seconds") == 12.5, "uptime");

    const Json& cap = report.at("capacity");
    failures += check(cap.at("max_concurrency") == 4 && cap.at("max_pending_requests") == 32,
                      "concurrency limits");
    failures += check(cap.at("max_admitted_requests") == 36,
                      "admission limit is max_concurrency + max_pending_requests");
    failures += check(cap.at("max_context") == 65536, "max_context");
    failures += check(cap.at("kv_capacity_tokens") == 131072 && cap.at("kv_capacity_pages") == 2048,
                      "KV capacity");
    failures += check(cap.at("kv_page_tokens") == 64, "KV page size derives from capacity");
    failures += check(cap.at("device_state_slots") == 8 && cap.at("host_state_slots") == 24 &&
                          cap.at("host_kv_bytes") == (16ULL << 30),
                      "checkpoint capacities");

    const Json& requests = report.at("requests");
    failures += check(requests.at("admitted") == 6 && requests.at("running") == 4 &&
                          requests.at("prefilling") == 1 && requests.at("decode_ready") == 3 &&
                          requests.at("waiting") == 2 && requests.at("materializing") == 0,
                      "request gauges");

    const Json& occupancy = report.at("occupancy");
    failures += check(occupancy.at("device_main_kv_pages") == 100 &&
                          occupancy.at("device_main_kv_tokens") == 6400,
                      "KV occupancy in pages and tokens");
    failures +=
        check(occupancy.at("device_state_slots") == 5 && occupancy.at("host_state_slots") == 7 &&
                  occupancy.at("host_kv_bytes") == 1024,
              "checkpoint occupancy");

    // /v1/load is what a load balancer parses on every poll: the keys it reads are the whole
    // contract, and one added per release is one more thing for every gateway to keep up with.
    failures += check(has_keys(report, {"object", "model", "uptime_seconds", "capacity", "requests",
                                        "occupancy", "counters"}),
                      "the load report grew or lost a top-level key");

    const Json& counters = report.at("counters");
    failures += check(counters.at("computed_prefill_tokens").get<std::uint64_t>() ==
                          std::numeric_limits<std::uint64_t>::max() - 1,
                      "64-bit counters survive JSON rendering");
    failures +=
        check(counters.at("committed_decode_tokens") == 987654321 &&
                  counters.at("reused_prompt_tokens") == 5555 &&
                  counters.at("decode_rounds") == 42 && counters.at("decode_row_rounds") == 160,
              "decode counters");

    // A capacity without resolved pages (never expected after attach) must not divide by zero.
    LoadCapacity unresolved      = capacity;
    unresolved.kv_capacity_pages = 0;
    const Json degenerate        = Json::parse(make_load_report(unresolved, sample));
    failures += check(degenerate.at("capacity").at("kv_page_tokens") == 0 &&
                          degenerate.at("occupancy").at("device_main_kv_tokens") == 0,
                      "zero page groups renders zero page size");

    // /stats: the same snapshot with the ingress peak, and the Engine counters since startup in
    // the throughput record's shape, averaged over the uptime.
    sample.peak_admitted_requests                 = 9;
    sample.stats.computed_prefill_tokens          = 5000;
    sample.stats.committed_decode_tokens          = 250;
    sample.stats.active_captures_completed        = 3;
    sample.stats.pressure_private_owners_demoted  = 2;
    sample.stats.pressure_private_owners_degraded = 2;
    const MonitorFacts unmonitored;
    const Json stats = Json::parse(make_stats_report(capacity, sample, unmonitored));
    failures += check(stats.at("object") == "ninfer.stats" &&
                          stats.at("capacity") == report.at("capacity") &&
                          stats.at("requests").at("admitted") == 6 &&
                          stats.at("requests").at("peak_admitted") == 9,
                      "stats report does not extend the load report with the ingress peak");
    failures += check(stats.at("tokens").at("computed_prefill") == 5000 &&
                          stats.at("tokens").at("committed_decode") == 250 &&
                          stats.at("throughput_tokens_per_second").at("prefill") == 400.0 &&
                          stats.at("throughput_tokens_per_second").at("decode") == 20.0,
                      "stats report does not average the counters over the uptime");
    failures +=
        check(stats.at("context_cache").at("captures").at("completed") == 3 &&
                  stats.at("context_cache").at("pressure").at("private_owners_demoted") == 2 &&
                  stats.at("scheduler").at("running") == 4 && stats.contains("host_work") &&
                  stats.contains("decode_batch"),
              "stats report does not carry the cumulative context-cache counters");
    failures += check(
        !Json::parse(make_load_report(capacity, sample)).at("requests").contains("peak_admitted"),
        "the load report grew the stats-only ingress peak");
    // /stats is the load report plus the since-startup throughput blocks, the queue and the three
    // monitor sections: the page is built against exactly that list.
    failures += check(has_keys(stats, {"object", "model", "uptime_seconds", "capacity", "requests",
                                       "occupancy", "counters", "tokens",
                                       "throughput_tokens_per_second", "scheduler", "decode_batch",
                                       "host_work", "context_cache", "queue", "hardware",
                                       "history"}),
                      "the stats report grew or lost a top-level section");
    failures += check(stats.at("requests").contains("recent") &&
                          stats.at("hardware").contains("gpu") &&
                          stats.at("history").contains("t"),
                      "a monitor section of the stats report was renamed or dropped");
    failures +=
        check(stats.at("queue").at("entries").empty(), "an empty queue reported waiting entries");
    failures += check(!stats.contains("ngram_table"), "a model without row reads reported n-gram activity");
    auto ngram_sample = sample;
    auto& rows = ngram_sample.stats.ngram_table;
    rows.rows = 64;
    rows.resident_rows = 16;
    rows.read_seconds = 0.002;
    rows.stalls = 1;
    rows.stall_seconds = 0.0001;
    rows.latency_histogram[3] = 3;
    rows.latency_histogram[5] = 1;
    const auto ngram_stats = Json::parse(make_stats_report(capacity, ngram_sample, unmonitored));
    failures += check(ngram_stats.contains("ngram_table"), "stats omitted observed n-gram reads");
    if (ngram_stats.contains("ngram_table")) {
        const auto& actual = ngram_stats.at("ngram_table");
        failures += check(actual.at("rows") == 64 && actual.at("resident_rows") == 16 &&
                              actual.at("batches") == 4 && actual.at("read_seconds") == 0.002 &&
                              actual.at("stalls") == 1 && actual.at("stall_seconds") == 0.0001 &&
                              actual.at("read_latency_us").at("p50") == 8 &&
                              actual.at("read_latency_us").at("p99") == 32,
                          "stats lost cumulative n-gram counters or latency quantiles");
    }
    failures += check(!Json::parse(make_load_report(capacity, ngram_sample)).contains("ngram_table"),
                      "load report grew stats-only n-gram details");
    sample.stats.queue[0]      = {.request_id = 41, .wait_seconds = 2.5};
    sample.stats.queue[1]      = {.request_id = 43, .wait_seconds = 0.5};
    sample.stats.queue_entries = 2;
    const Json queued =
        Json::parse(make_stats_report(capacity, sample, unmonitored)).at("queue");
    failures += check(queued.at("depth") == sample.stats.waiting_requests &&
                          queued.at("entries").size() == 2 &&
                          queued.at("entries")[0].at("request_id") == 41 &&
                          queued.at("entries")[0].at("position") == 1 &&
                          queued.at("entries")[0].at("wait_seconds") == 2.5 &&
                          queued.at("entries")[1].at("position") == 2,
                      "the stats report did not list the waiting requests in order");
    // A queue past the report cap: the depth is the whole queue, only the first kQueueReportCap
    // waiting requests are listed, and position is the place in the queue -- the page must tell
    // "16 of 40 waiting" from "16 waiting".
    auto deep                   = sample;
    deep.stats.waiting_requests = 40;
    deep.stats.queue_entries    = 0;
    for (std::uint32_t i = 0; i < ninfer::RuntimeStats::kQueueReportCap; ++i) {
        deep.stats.queue[deep.stats.queue_entries++] = ninfer::RuntimeStats::QueueEntry{
            .request_id   = 100 + i,
            .wait_seconds = 0.25 * (i + 1),
        };
    }
    const Json backlog = Json::parse(make_stats_report(capacity, deep, unmonitored)).at("queue");
    failures += check(
        backlog.at("depth") == 40 &&
            backlog.at("entries").size() == ninfer::RuntimeStats::kQueueReportCap &&
            backlog.at("entries").back().at("request_id") ==
                100 + ninfer::RuntimeStats::kQueueReportCap - 1 &&
            backlog.at("entries").back().at("position") ==
                ninfer::RuntimeStats::kQueueReportCap,
        "a queue longer than the report cap lost its depth or its entry list grew past the cap");


    // The monitor's sections: what the last tick read from the devices and the host, the window the
    // page plots, and the requests that finished last. A reading the driver did not give is null;
    // a zero there would show a device at rest to whoever is looking for the one that stopped.
    MonitorFacts monitor;
    monitor.sample_age_seconds   = 0.4;
    ninfer::DeviceTelemetry device;
    device.index               = 0;
    device.name                = "NVIDIA GeForce RTX 3090";
    device.utilization_percent = 61.0;
    device.memory_used_bytes   = 11000000000ULL;
    device.memory_total_bytes  = 24998000000ULL;
    device.temperature_celsius = 55.0;
    device.power_watts         = 210.5;
    device.pcie_link_generation     = 4;
    device.pcie_link_width          = 16;
    device.pcie_tx_bytes_per_second = 2.0e9;
    device.pcie_rx_bytes_per_second = 1.0e9;
    device.pcie_utilization_percent = 6.3;
    ninfer::DeviceTelemetry silent;
    silent.index = 1;
    monitor.devices = {device, silent};
    monitor.host.cpu_utilization_percent = 12.5;
    monitor.host.memory_used_bytes       = 8ULL << 30;
    monitor.host.memory_total_bytes      = 32ULL << 30;

    MonitorHistory window;
    window.t                       = {1000.0, 1001.0, 1002.0};
    window.cpu_utilization_percent = {4.0, std::nullopt, 9.0};
    window.queue_depth             = {0, 2, 2};
    DeviceHistory device_window;
    device_window.index                = 0;
    device_window.utilization_percent  = {10.0, std::nullopt, 30.0};
    device_window.pcie_utilization_percent = {0.4, 1.2, std::nullopt};
    window.gpu = {device_window};
    monitor.history = window;

    RecentRequest finished;
    finished.request_id        = 7;
    finished.protocol          = "openai_chat";
    finished.model             = "qwen3.8-27b";
    finished.outcome           = "done";
    finished.finish            = "stop_token";
    finished.prompt_tokens     = 120;
    finished.completion_tokens = 40;
    finished.first_token_milliseconds = 25.5;
    finished.finished_at       = 1002.0;
    // A request that failed before the Engine measured anything: its record has no token counts.
    RecentRequest unmeasured;
    unmeasured.request_id  = 8;
    unmeasured.protocol    = "anthropic_messages";
    unmeasured.model       = "qwen3.8-27b";
    unmeasured.outcome     = "failed";
    unmeasured.finish      = "invalid_request";
    unmeasured.finished_at = 1003.0;
    monitor.recent         = {finished, unmeasured};

    const std::string monitored_text = make_stats_report(capacity, sample, monitor);
    const Json monitored             = Json::parse(monitored_text);
    failures += check(monitored.at("hardware").at("sample_age_seconds") == 0.4 &&
                          monitored.at("hardware").at("gpu").size() == 2 &&
                          monitored.at("hardware").at("gpu")[0].at("name") ==
                              "NVIDIA GeForce RTX 3090" &&
                          monitored.at("hardware").at("gpu")[0].at("power_watts") == 210.5 &&
                          monitored.at("hardware").at("gpu")[0].at("memory_used_bytes") ==
                              11000000000ULL,
                      "the stats report lost the device readings");
    failures += check(monitored.at("hardware").at("gpu")[1].at("index") == 1 &&
                          monitored.at("hardware").at("gpu")[1].at("utilization_percent").is_null() &&
                          monitored.at("hardware").at("gpu")[1].at("memory_used_bytes").is_null() &&
                          monitored.at("hardware").at("gpu")[1].at("temperature_celsius").is_null(),
                      "a device the driver does not answer for was reported as a zero");
    // The link traffic and the share of it: a page that had to divide megabytes by a link width to
    // answer "is this card saturating its slot" gets the share from the report instead.
    failures += check(monitored.at("hardware").at("gpu")[0].at("pcie_tx_bytes_per_second") == 2.0e9 &&
                          monitored.at("hardware").at("gpu")[0].at("pcie_rx_bytes_per_second") == 1.0e9 &&
                          monitored.at("hardware").at("gpu")[0].at("pcie_utilization_percent") == 6.3,
                      "the stats report lost the PCIe link traffic");
    failures += check(monitored.at("hardware").at("gpu")[1].at("pcie_tx_bytes_per_second").is_null() &&
                          monitored.at("hardware").at("gpu")[1]
                              .at("pcie_utilization_percent").is_null(),
                      "a device with no link counters was reported as a link at rest");
    failures += check(monitored.at("hardware").at("cpu").at("utilization_percent") == 12.5 &&
                          monitored.at("hardware").at("ram").at("used_bytes") == (8ULL << 30) &&
                          monitored.at("hardware").at("ram").at("total_bytes") == (32ULL << 30),
                      "the stats report lost the host readings");
    failures += check(monitored.at("history").at("interval_seconds") == 1.0 &&
                          monitored.at("history").at("t").size() == 3 &&
                          monitored.at("history").at("cpu_utilization_percent").size() == 3 &&
                          monitored.at("history").at("cpu_utilization_percent")[1].is_null() &&
                          monitored.at("history").at("queue_depth")[1] == 2,
                      "the history window lost a sample or turned a gap into a zero");
    failures += check(monitored.at("history").at("gpu").size() == 1 &&
                          monitored.at("history").at("gpu")[0].at("index") == 0 &&
                          monitored.at("history").at("gpu")[0].at("utilization_percent").size() == 3 &&
                          monitored.at("history").at("gpu")[0].at("utilization_percent")[1].is_null() &&
                          monitored.at("history").at("gpu")[0].at("utilization_percent")[2] == 30.0,
                      "the per-device history series were not kept apart by index");
    failures += check(monitored.at("history").at("gpu")[0].at("pcie_utilization_percent").size() == 3 &&
                          monitored.at("history").at("gpu")[0].at("pcie_utilization_percent")[1] == 1.2 &&
                          monitored.at("history").at("gpu")[0]
                              .at("pcie_utilization_percent")[2].is_null(),
                      "the PCIe history series lost a sample or turned its gap into a zero");
    failures += check(monitored.at("requests").at("recent").size() == 2 &&
                          monitored.at("requests").at("recent")[0].at("request_id") == 7 &&
                          monitored.at("requests").at("recent")[0].at("outcome") == "done" &&
                          monitored.at("requests").at("recent")[0].at("finish") == "stop_token" &&
                          monitored.at("requests").at("recent")[0]
                              .at("first_token_milliseconds") == 25.5,
                      "the stats report lost the requests that finished last");
    failures += check(
        monitored.at("requests").at("recent")[0].at("total_milliseconds").is_null() &&
        monitored.at("requests").at("recent")[0]
            .at("completion_tokens_per_second").is_null(),
        "a request with no measured total was given an invented rate");
    // A measured request keeps its token counts; one the Engine never measured renders them as
    // null. A zero there is a different claim: a request that cost nothing, a cache that missed.
    failures += check(monitored.at("requests").at("recent")[0].at("prompt_tokens") == 120 &&
                          monitored.at("requests").at("recent")[0].at("completion_tokens") == 40,
                      "a finished request lost its token counts");
    const Json& failed = monitored.at("requests").at("recent")[1];
    failures += check(
        failed.at("outcome") == "failed" && failed.at("prompt_tokens").is_null() &&
            failed.at("completion_tokens").is_null() &&
            failed.at("prefix_cache_hit_tokens").is_null() &&
            failed.at("draft_tokens").is_null() &&
            failed.at("draft_accepted_tokens").is_null() &&
            failed.at("first_token_milliseconds").is_null() &&
            failed.at("total_milliseconds").is_null() &&
            failed.at("completion_tokens_per_second").is_null(),
        "an unmeasured request was reported with a zero token count");
    // What a recent entry carries: an id, an outcome and measurements. The prompt, the response and
    // any other request text stay in the request log, so an entry that grew a text field would put
    // caller-supplied words where a metric is read -- hence the allowed names, not a field count.
    failures += check(has_keys(monitored.at("requests").at("recent")[0],
                               {"request_id", "protocol", "model", "outcome", "finish",
                                "prompt_tokens", "completion_tokens", "first_token_milliseconds",
                                "total_milliseconds", "completion_tokens_per_second",
                                "prefix_cache_hit_tokens", "draft_tokens", "draft_accepted_tokens",
                                "finished_at"}),
                      "a recent-request entry grew a field the monitor does not read");
    failures += check(!Json::parse(make_load_report(capacity, sample)).contains("hardware"),
                      "the load report grew the stats-only monitor sections");

    if (failures != 0) { std::cerr << failures << " load report check(s) failed\n"; }
    return failures == 0 ? 0 : 1;
}
