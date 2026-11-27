#pragma once

// GET /v1/load: a cheap, pollable view of serving capacity, current load, and the Engine's
// monotonic token counters, for load balancers and gateways that schedule across servers.
//
// GET /stats is the same view for the monitor page, with the machine's own readings (hardware), the
// last window of those readings (history) and the requests that finished most recently added to it.

#include "core/gpu_telemetry.h"
#include "core/host_telemetry.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

// Capacity facts that are fixed once the Engine is ready. Captured at attach time because
// Engine::memory_summary() takes the execution lock and must not be called per poll.
struct LoadCapacity {
    std::string model_id;
    std::uint32_t max_concurrency      = 0;
    std::size_t max_pending_requests   = 0;
    std::uint32_t max_context          = 0;
    std::uint32_t kv_capacity_tokens   = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_pages    = 0; // Main KV page groups backing kv_capacity_tokens.
    std::uint32_t device_state_slots   = 0;
    std::uint32_t host_state_slots     = 0;
    std::size_t host_kv_capacity_bytes = 0;
};

// One poll: ingress occupancy plus the Engine's published runtime snapshot.
struct LoadSample {
    double uptime_seconds = 0.0;
    // Requests holding server ingress capacity: preparing, waiting, running, or releasing their
    // response. Admission rejects with 429 once this reaches max_concurrency +
    // max_pending_requests.
    std::size_t admitted_requests = 0;
    // The most requests admitted at once since startup; /stats reports it, /v1/load does not.
    std::size_t peak_admitted_requests = 0;
    ninfer::RuntimeStats stats;
};

// The machine's readings and the recent requests that /stats adds. ServeTelemetry owns and produces
// these; the renderers print what they are given, and every value here was copied from a snapshot a
// background tick had already taken, so a poll never asks the driver or the kernel anything.
//
// An absent optional renders as JSON null, never as zero: a device the driver would not answer about
// and a device sitting idle are different facts, and a dashboard has to be able to tell them apart.

// One device's share of the history window, oldest sample first.
struct DeviceHistory {
    int index = -1;
    std::vector<std::optional<double>> utilization_percent;
    std::vector<std::optional<double>> temperature_celsius;
    std::vector<std::optional<double>> power_watts;
    std::vector<std::optional<std::uint64_t>> memory_used_bytes;
    std::vector<std::optional<double>> pcie_utilization_percent;
};

// The window of past ticks; every series the same length as the time series.
struct MonitorHistory {
    double interval_seconds = 1.0;
    std::vector<double> t; // unix seconds
    std::vector<std::optional<double>> cpu_utilization_percent;
    std::vector<std::optional<std::uint64_t>> ram_used_bytes;
    std::vector<std::optional<double>> decode_tokens_per_second;
    std::vector<std::optional<double>> prefill_tokens_per_second;
    std::vector<std::optional<double>> first_token_milliseconds;
    std::vector<std::optional<std::uint64_t>> queue_depth;
    std::vector<DeviceHistory> gpu;
};

// What one request cost, once it had finished or failed. Deliberately no prompt, no response and no
// other request content: the page names requests, the request log carries their bodies.
struct RecentRequest {
    std::uint64_t request_id = 0;
    std::string protocol;
    std::string model;
    std::string outcome; // "done" or "failed"
    std::string finish;  // the Engine's finish reason; empty for a failed request
    // What the Engine measured for this request. A count it never reached -- a request that failed
    // before the Engine ran, or a stage it never got to -- stays absent and renders as null, so the
    // panel never plots an unmeasured request as one that cost nothing.
    std::optional<std::uint64_t> prompt_tokens;
    std::optional<std::uint64_t> completion_tokens;
    std::optional<double> first_token_milliseconds;
    std::optional<double> total_milliseconds;
    std::optional<double> completion_tokens_per_second;
    std::optional<std::uint64_t> prefix_cache_hit_tokens;
    std::optional<std::uint64_t> draft_tokens;
    std::optional<std::uint64_t> draft_accepted_tokens;
    double finished_at = 0.0; // unix seconds
};

struct MonitorFacts {
    // How stale the readings are: the age of the last tick, so a page can say so rather than present
    // an old number as a live one.
    double sample_age_seconds = 0.0;
    std::vector<ninfer::DeviceTelemetry> devices;
    ninfer::HostTelemetrySample host;
    MonitorHistory history;
    std::vector<RecentRequest> recent;
};

[[nodiscard]] LoadCapacity make_load_capacity(std::string model_id,
                                              const ninfer::EngineOptions& engine,
                                              const ninfer::MemorySummary& memory);

// Renders the /v1/load JSON body.
[[nodiscard]] std::string make_load_report(const LoadCapacity& capacity, const LoadSample& sample);

// Renders the /stats JSON body: the /v1/load report with the ingress peak, every Engine counter
// since startup in the throughput record's shape (its interval the uptime), and the monitor's
// hardware, history and recent-request sections.
[[nodiscard]] std::string make_stats_report(const LoadCapacity& capacity, const LoadSample& sample,
                                            const MonitorFacts& monitor);

} // namespace ninfer::serve
