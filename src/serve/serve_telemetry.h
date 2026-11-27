#pragma once

// The monitor's one data source. A thread reads what the devices and the host report and what the
// Engine has published, once a second, and keeps a bounded window of those readings plus the
// requests that finished most recently. /stats, /metrics and the monitor page read that published
// state: answering a poll never calls the driver, never reads procfs and never enters the Engine, so
// a server that is busy -- or wedged -- still answers the page that shows why.
//
// History keeps a fixed number of samples, not a fixed span of wall time: a tick costs one sample
// whatever the machine was doing, and the page labels its window with the interval the samples were
// taken at.

#include "serve/load_report.h"

#include "core/gpu_telemetry.h"
#include "core/host_telemetry.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::serve {

// The part of a history sample that costs more than reading a published counter: the rates measured
// between two ticks. The sampler calls the source on its own thread and nowhere else, so a source
// may keep the state of its previous call without a lock. The source may throw: Engine's
// published counters come from a route that throws once the Engine has no core, and a source that
// threw leaves this tick's Engine fields empty rather than ending the sampler or inventing a zero.
struct EngineFacts {
    std::optional<double> decode_tokens_per_second;
    std::optional<double> prefill_tokens_per_second;
    std::uint64_t waiting_requests = 0;
};

// What one tick read, in the shape the window stores it: per sample rather than per series, so a
// device that appears or goes away changes the series the page is handed without rewriting the
// samples already in the window.
struct DeviceHistorySample {
    int index = -1;
    std::optional<double> utilization_percent;
    std::optional<double> temperature_celsius;
    std::optional<double> power_watts;
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<double> pcie_utilization_percent;
};

struct HistorySample {
    double at_seconds = 0.0; // unix seconds, so the page can put a clock on its x-axis
    std::vector<DeviceHistorySample> gpu;
    std::optional<double> cpu_utilization_percent;
    std::optional<std::uint64_t> ram_used_bytes;
    std::optional<double> decode_tokens_per_second;
    std::optional<double> prefill_tokens_per_second;
    std::optional<double> first_token_milliseconds;
    // Empty when the tick could not ask the Engine: a queue that was not read is not a queue that
    // was empty.
    std::optional<std::uint64_t> waiting_requests;
};

// The window in the parallel-array shape /stats and the page plot: one series per device in
// `devices`, in that order, oldest sample first. A point of a series comes only from a reading that
// carries that series' own index, so a sample taken before the device existed -- or taken while the
// devices were reported in another order -- leaves the point empty rather than putting one device's
// reading on its neighbour's curve.
[[nodiscard]] MonitorHistory build_window_series(std::span<const ninfer::DeviceTelemetry> devices,
                                                 const std::deque<HistorySample>& window);

class ServeTelemetry {
public:
    // Five minutes at the page's own cadence: long enough to watch a wedge form and see what
    // preceded it, bounded so the window costs tens of kilobytes rather than growing with uptime.
    static constexpr std::size_t kHistorySamples = 300;
    // Enough finished requests to answer "what did this server just do" without keeping any prompt
    // or response text -- that stays the request log's job.
    static constexpr std::size_t kRecentRequests = 24;
    static constexpr std::chrono::seconds kSampleInterval{1};

    ServeTelemetry(std::span<const int> devices, std::function<EngineFacts()> engine_facts);
    // Stops the sampler.
    ~ServeTelemetry();

    ServeTelemetry(const ServeTelemetry&)            = delete;
    ServeTelemetry& operator=(const ServeTelemetry&) = delete;

    void start();
    // Idempotent, and safe when start() was never called; the destructor calls it.
    void stop();

    // From the request-done funnel. The newest entry is first.
    void record_request(RecentRequest request);

    // What the last tick published, as a copy: /stats and /metrics may hold it as long as they like.
    [[nodiscard]] MonitorFacts facts() const;
    // One line per device NVML would not answer about, for the server's startup report.
    [[nodiscard]] std::vector<std::string> device_report() const;

private:
    void run();
    void sample_once();
    // Publish one tick: the newest reading of the machine and the sample appended to the window.
    void publish(std::vector<ninfer::DeviceTelemetry> devices, ninfer::HostTelemetrySample host,
                 HistorySample sample);
    // The first-token time of a request that finished since the last tick reported one, so the
    // window plots one request per tick instead of repeating one request across all of it.
    [[nodiscard]] std::optional<double> first_token_since_last_tick();

    ninfer::GpuTelemetry gpu_;
    ninfer::HostTelemetry host_;
    std::function<EngineFacts()> engine_facts_;

    // Guards what a poll copies about the machine: held for copies only, never across a driver.
    mutable std::mutex state_mutex_;
    std::deque<HistorySample> history_;
    std::vector<ninfer::DeviceTelemetry> devices_;
    ninfer::HostTelemetrySample host_sample_;
    std::optional<std::chrono::steady_clock::time_point> last_sample_;

    // The finished-request list has a lock of its own. The request-done funnel appends to it on the
    // hot path, and that append must never wait behind a poll copying the whole window -- three
    // hundred samples are tens of kilobytes of JSON on a live instance.
    mutable std::mutex recent_mutex_;
    std::deque<RecentRequest> recent_;
    // The newest finished_at the window has already reported a first-token time for.
    double first_token_watermark_ = 0.0;

    std::thread thread_;
    std::mutex wake_mutex_;
    std::condition_variable wake_;
    std::atomic<bool> stopping_{false};
    // One start()/stop() at a time: the thread handle and the stopping flag only mean something
    // together, and a shutdown path's stop() races the destructor's.
    std::mutex lifecycle_mutex_;
};

} // namespace ninfer::serve
