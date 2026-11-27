#include "serve/serve_telemetry.h"

#include <algorithm>
#include <utility>

namespace ninfer::serve {
namespace {

double unix_seconds() {
    return std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace

ServeTelemetry::ServeTelemetry(std::span<const int> devices,
                               std::function<EngineFacts()> engine_facts)
    : gpu_(devices), engine_facts_(std::move(engine_facts)) {}

ServeTelemetry::~ServeTelemetry() {
    stop();
}

void ServeTelemetry::start() {
    // The thread handle and the stopping flag are one decision: a second start() during a shutdown
    // must not resurrect a thread that is about to be joined, and a stop() concurrent with a
    // start() must not join a handle another thread is writing.
    const std::lock_guard lifecycle(lifecycle_mutex_);
    if (thread_.joinable()) { return; }
    {
        const std::lock_guard lock(wake_mutex_);
        stopping_ = false;
    }
    // The first sample goes in before the thread starts so that a page opening the instant the
    // server is ready sees a populated panel instead of an empty one for a second. That sample runs
    // on the caller's thread, so nothing it reads may take a listener that is still coming up down
    // with it.
    try {
        sample_once();
    } catch (...) {
        // Nothing to publish: a value this tick did not read must not become a zero, and must not
        // be filled in with the previous tick's readings either. sample_once() answers for the one
        // source that throws by contract, so this is the unexpected case: the page sees the
        // snapshot going stale, which is what a stalled sampler should look like.
    }
    thread_ = std::thread([this] { run(); });
}

void ServeTelemetry::stop() {
    const std::lock_guard lifecycle(lifecycle_mutex_);
    {
        // The flag goes under the waiters' mutex, which is what makes the notify land. Set without
        // it, a tick that has just entered wait_for has not looked at the flag yet, misses the
        // notify, and join() waits out the rest of the interval.
        const std::lock_guard lock(wake_mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) { thread_.join(); }
}

void ServeTelemetry::record_request(RecentRequest request) {
    const std::lock_guard lock(recent_mutex_);
    recent_.push_front(std::move(request));
    if (recent_.size() > kRecentRequests) { recent_.resize(kRecentRequests); }
}

std::vector<std::string> ServeTelemetry::device_report() const { return gpu_.report(); }

void ServeTelemetry::run() {
    while (!stopping_.load()) {
        std::unique_lock lock(wake_mutex_);
        // The interval is measured from one sample to the next, so a slow tick shifts the following
        // samples rather than letting the sampler run ahead and queue up work.
        wake_.wait_for(lock, kSampleInterval, [this] { return stopping_.load(); });
        if (stopping_.load()) { break; }
        lock.unlock();
        // Last line: this thread answers the page that shows a wedged server, so it must outlive
        // anything a tick can throw, whatever it throws. The Engine route is answered where it is
        // called; a throw from anywhere else publishes nothing: the window keeps its last point,
        // the snapshot's age grows, and nobody invents a second of readings.
        try {
            sample_once();
        } catch (...) {
        }
    }
}

void ServeTelemetry::sample_once() {
    std::vector<ninfer::DeviceTelemetry> devices = gpu_.sample();
    ninfer::HostTelemetrySample host             = host_.sample();
    // Engine::runtime_stats() throws once the Engine has lost its core, and that is a fact about
    // the Engine, not about the machine: the device and host readings this tick just took stay, and
    // only this tick's Engine fields go empty. An unread queue is not a queue that was empty, so
    // this path holds no EngineFacts at all rather than a default one with its zero in it.
    std::optional<EngineFacts> engine;
    try {
        if (engine_facts_) { engine = engine_facts_(); }
    } catch (const std::exception&) {
        engine = std::nullopt;
    }

    HistorySample sample;
    sample.at_seconds       = unix_seconds();
    sample.cpu_utilization_percent  = host.cpu_utilization_percent;
    sample.ram_used_bytes           = host.memory_used_bytes;
    if (engine.has_value()) {
        sample.decode_tokens_per_second  = engine->decode_tokens_per_second;
        sample.prefill_tokens_per_second = engine->prefill_tokens_per_second;
        sample.waiting_requests          = engine->waiting_requests;
    }
    sample.gpu.reserve(devices.size());
    for (const ninfer::DeviceTelemetry& device : devices) {
        DeviceHistorySample entry;
        entry.index               = device.index;
        entry.utilization_percent = device.utilization_percent;
        entry.temperature_celsius      = device.temperature_celsius;
        entry.power_watts              = device.power_watts;
        entry.memory_used_bytes        = device.memory_used_bytes;
        entry.pcie_utilization_percent = device.pcie_utilization_percent;
        sample.gpu.push_back(std::move(entry));
    }
    sample.first_token_milliseconds = first_token_since_last_tick();
    publish(std::move(devices), std::move(host), std::move(sample));
}

std::optional<double> ServeTelemetry::first_token_since_last_tick() {
    const std::lock_guard lock(recent_mutex_);
    std::optional<double> first_token;
    double newest_finished = first_token_watermark_;
    // Newest first, so the first entry past the watermark is the newest one this tick may report.
    // Strictly past: two requests stamped with the same finished_at report one first-token time --
    // the cheaper mistake than reporting one request's time twice.
    for (const RecentRequest& request : recent_) {
        newest_finished = std::max(newest_finished, request.finished_at);
        if (!first_token.has_value() && request.finished_at > first_token_watermark_ &&
            request.first_token_milliseconds.has_value()) {
            first_token = request.first_token_milliseconds;
        }
    }
    first_token_watermark_ = newest_finished;
    return first_token;
}

void ServeTelemetry::publish(std::vector<ninfer::DeviceTelemetry> devices,
                             ninfer::HostTelemetrySample host, HistorySample sample) {
    const std::lock_guard lock(state_mutex_);
    devices_     = std::move(devices);
    host_sample_ = std::move(host);
    last_sample_ = std::chrono::steady_clock::now();
    history_.push_back(std::move(sample));
    if (history_.size() > kHistorySamples) { history_.pop_front(); }
}

MonitorHistory build_window_series(std::span<const ninfer::DeviceTelemetry> devices,
                                   const std::deque<HistorySample>& window) {
    MonitorHistory history;
    history.interval_seconds = ServeTelemetry::kSampleInterval.count();
    history.t.reserve(window.size());
    history.cpu_utilization_percent.reserve(window.size());
    history.ram_used_bytes.reserve(window.size());
    history.decode_tokens_per_second.reserve(window.size());
    history.prefill_tokens_per_second.reserve(window.size());
    history.first_token_milliseconds.reserve(window.size());
    history.queue_depth.reserve(window.size());
    // One series per device the last tick reported, in that order; a device that appeared or went
    // away changes the series set, which the page redraws rather than interpolates.
    for (const ninfer::DeviceTelemetry& device : devices) {
        DeviceHistory series;
        series.index = device.index;
        series.utilization_percent.reserve(window.size());
        series.temperature_celsius.reserve(window.size());
        series.power_watts.reserve(window.size());
        series.memory_used_bytes.reserve(window.size());
        series.pcie_utilization_percent.reserve(window.size());
        history.gpu.push_back(std::move(series));
    }
    for (const HistorySample& sample : window) {
        history.t.push_back(sample.at_seconds);
        history.cpu_utilization_percent.push_back(sample.cpu_utilization_percent);
        history.ram_used_bytes.push_back(sample.ram_used_bytes);
        history.decode_tokens_per_second.push_back(sample.decode_tokens_per_second);
        history.prefill_tokens_per_second.push_back(sample.prefill_tokens_per_second);
        history.first_token_milliseconds.push_back(sample.first_token_milliseconds);
        history.queue_depth.push_back(sample.waiting_requests);
        for (std::size_t slot = 0; slot < history.gpu.size(); ++slot) {
            // The reading that belongs to this series carries its index, wherever it was
            // reported: a sample taken before this device existed, or taken with the devices in
            // another order,
            // leaves this point empty rather than copying a neighbour onto this curve.
            const DeviceHistorySample* found = nullptr;
            for (const DeviceHistorySample& entry : sample.gpu) {
                if (entry.index == history.gpu[slot].index) {
                    found = &entry;
                    break;
                }
            }
            history.gpu[slot].utilization_percent.push_back(
                found != nullptr ? found->utilization_percent : std::nullopt);
            history.gpu[slot].temperature_celsius.push_back(
                found != nullptr ? found->temperature_celsius : std::nullopt);
            history.gpu[slot].power_watts.push_back(
                found != nullptr ? found->power_watts : std::nullopt);
            history.gpu[slot].memory_used_bytes.push_back(
                found != nullptr ? found->memory_used_bytes : std::nullopt);
            history.gpu[slot].pcie_utilization_percent.push_back(
                found != nullptr ? found->pcie_utilization_percent : std::nullopt);
        }
    }
    return history;
}

MonitorFacts ServeTelemetry::facts() const {
    MonitorFacts facts;
    // Two scopes, never both at once: the window copy is the expensive one, and holding its lock
    // while the request list is copied too would put the request-done funnel behind a poll. A
    // request that finishes between the two scopes shows up in the recent list and waits one tick
    // for its first-token time to appear in the window, which is where a reader expects them apart.
    {
        const std::lock_guard lock(state_mutex_);
        facts.devices = devices_;
        facts.host    = host_sample_;
        if (last_sample_.has_value()) {
            const double age = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                             *last_sample_)
                                   .count();
            facts.sample_age_seconds = age > 0.0 ? age : 0.0;
        }
        facts.history = build_window_series(devices_, history_);
    }
    {
        const std::lock_guard lock(recent_mutex_);
        facts.recent.assign(recent_.begin(), recent_.end());
    }
    return facts;
}

} // namespace ninfer::serve
