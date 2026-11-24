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
    if (thread_.joinable()) { return; }
    stopping_ = false;
    // The first sample goes in before the thread starts so that a page opening the instant the
    // server is ready sees a populated panel instead of an empty one for a second.
    sample_once();
    thread_ = std::thread([this] { run(); });
}

void ServeTelemetry::stop() {
    stopping_ = true;
    wake_.notify_all();
    if (thread_.joinable()) { thread_.join(); }
}

void ServeTelemetry::record_request(RecentRequest request) {
    const std::lock_guard lock(state_mutex_);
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
        sample_once();
    }
}

void ServeTelemetry::sample_once() {
    const std::vector<ninfer::DeviceTelemetry> devices = gpu_.sample();
    const ninfer::HostTelemetrySample host             = host_.sample();
    const EngineFacts engine = engine_facts_ ? engine_facts_() : EngineFacts{};

    HistorySample sample;
    sample.at_seconds       = unix_seconds();
    sample.cpu_utilization_percent = host.cpu_utilization_percent;
    sample.ram_used_bytes          = host.memory_used_bytes;
    sample.decode_tokens_per_second = engine.decode_tokens_per_second;
    sample.prefill_tokens_per_second = engine.prefill_tokens_per_second;
    sample.waiting_requests          = engine.waiting_requests;
    sample.gpu.reserve(devices.size());
    for (const ninfer::DeviceTelemetry& device : devices) {
        DeviceHistorySample entry;
        entry.index               = device.index;
        entry.utilization_percent = device.utilization_percent;
        entry.temperature_celsius = device.temperature_celsius;
        entry.power_watts         = device.power_watts;
        entry.memory_used_bytes   = device.memory_used_bytes;
        sample.gpu.push_back(std::move(entry));
    }

    const std::lock_guard lock(state_mutex_);
    // The newest request's time to first token is what the history is plotting: a window over
    // individual requests, not an average, so a single slow request stays visible.
    for (const RecentRequest& request : recent_) {
        if (request.first_token_milliseconds.has_value()) {
            sample.first_token_milliseconds = request.first_token_milliseconds;
            break;
        }
    }
    devices_      = devices;
    host_sample_  = host;
    last_sample_  = std::chrono::steady_clock::now();
    history_.push_back(std::move(sample));
    if (history_.size() > kHistorySamples) { history_.pop_front(); }
}

MonitorFacts ServeTelemetry::facts() const {
    MonitorFacts facts;
    const std::lock_guard lock(state_mutex_);
    facts.devices = devices_;
    facts.host    = host_sample_;
    if (last_sample_.has_value()) {
        const double age =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - *last_sample_).count();
        facts.sample_age_seconds = age > 0.0 ? age : 0.0;
    }
    facts.history.interval_seconds = kSampleInterval.count();
    facts.history.t.reserve(history_.size());
    facts.history.cpu_utilization_percent.reserve(history_.size());
    facts.history.ram_used_bytes.reserve(history_.size());
    facts.history.decode_tokens_per_second.reserve(history_.size());
    facts.history.prefill_tokens_per_second.reserve(history_.size());
    facts.history.first_token_milliseconds.reserve(history_.size());
    facts.history.queue_depth.reserve(history_.size());
    // One series per device the last tick reported, in that order; a device that appeared or went
    // away changes the series set, which the page redraws rather than interpolates.
    for (const ninfer::DeviceTelemetry& device : devices_) {
        DeviceHistory series;
        series.index = device.index;
        series.utilization_percent.reserve(history_.size());
        series.temperature_celsius.reserve(history_.size());
        series.power_watts.reserve(history_.size());
        series.memory_used_bytes.reserve(history_.size());
        facts.history.gpu.push_back(std::move(series));
    }
    for (const HistorySample& sample : history_) {
        facts.history.t.push_back(sample.at_seconds);
        facts.history.cpu_utilization_percent.push_back(sample.cpu_utilization_percent);
        facts.history.ram_used_bytes.push_back(sample.ram_used_bytes);
        facts.history.decode_tokens_per_second.push_back(sample.decode_tokens_per_second);
        facts.history.prefill_tokens_per_second.push_back(sample.prefill_tokens_per_second);
        facts.history.first_token_milliseconds.push_back(sample.first_token_milliseconds);
        facts.history.queue_depth.push_back(sample.waiting_requests);
        for (std::size_t device = 0; device < facts.history.gpu.size(); ++device) {
            // Samples taken before this device existed leave the series empty rather than at zero.
            const DeviceHistorySample* found = device < sample.gpu.size()
                                                   ? &sample.gpu[device]
                                                   : nullptr;
            if (found != nullptr && found->index != facts.history.gpu[device].index) {
                found = nullptr;
            }
            facts.history.gpu[device].utilization_percent.push_back(
                found != nullptr ? found->utilization_percent : std::nullopt);
            facts.history.gpu[device].temperature_celsius.push_back(
                found != nullptr ? found->temperature_celsius : std::nullopt);
            facts.history.gpu[device].power_watts.push_back(
                found != nullptr ? found->power_watts : std::nullopt);
            facts.history.gpu[device].memory_used_bytes.push_back(
                found != nullptr ? found->memory_used_bytes : std::nullopt);
        }
    }
    facts.recent.assign(recent_.begin(), recent_.end());
    return facts;
}

} // namespace ninfer::serve
