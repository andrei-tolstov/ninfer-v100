#include "serve/serve_telemetry.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

RecentRequest finished(std::uint64_t id) {
    RecentRequest record;
    record.request_id = id;
    record.protocol   = "openai_chat";
    record.model      = "qwen3.8-27b";
    record.outcome    = id % 5 == 0 ? "failed" : "done";
    record.finish     = id % 5 == 0 ? "rate_limit_error" : "stop_token";
    return record;
}

} // namespace

int main() {
    int failures = 0;

    const std::vector<int> devices{0};
    // A fixed Engine answer: what is under test is the window and its publication, not how the
    // rates are measured out of the Engine counters.
    ServeTelemetry telemetry(devices, [] {
        EngineFacts facts;
        facts.decode_tokens_per_second  = 42.5;
        facts.prefill_tokens_per_second = 900.0;
        facts.waiting_requests          = 3;
        return facts;
    });

    failures += check(telemetry.facts().history.t.empty(),
                      "the history window was not empty before the first tick");

    // start() takes one sample itself, so a poll that arrives immediately finds a window rather
    // than an empty page while the first tick is still in flight.
    telemetry.start();
    const MonitorFacts snapshot = telemetry.facts();
    failures += check(snapshot.history.t.size() >= 1, "the first tick published no sample");
    failures += check(snapshot.devices.size() == devices.size() && snapshot.devices[0].index == 0,
                      "the published devices do not match what the server was given");
    failures += check(snapshot.history.interval_seconds == 1.0,
                      "the window does not publish the interval its samples were taken at");
    if (!snapshot.history.t.empty()) {
        const MonitorHistory& history = snapshot.history;
        failures += check(history.gpu.size() == devices.size() && history.gpu[0].index == 0,
                          "the history lost the per-device series");
        // Every series is as long as t: the page plots them side by side without aligning samples,
        // so a short series would shift a whole panel one second to the left.
        failures += check(history.cpu_utilization_percent.size() == history.t.size() &&
                              history.ram_used_bytes.size() == history.t.size() &&
                              history.queue_depth.size() == history.t.size() &&
                              history.decode_tokens_per_second.size() == history.t.size() &&
                              history.first_token_milliseconds.size() == history.t.size(),
                          "a host or engine history series is not aligned with the sample times");
        if (history.gpu.size() == devices.size()) {
            failures += check(history.gpu[0].utilization_percent.size() == history.t.size() &&
                                  history.gpu[0].memory_used_bytes.size() == history.t.size(),
                              "a device history series is not aligned with the sample times");
        }
        failures += check(history.decode_tokens_per_second.back().has_value() &&
                              *history.decode_tokens_per_second.back() == 42.5,
                          "the engine rate did not reach the window");
        failures += check(history.queue_depth.back().has_value() && *history.queue_depth.back() == 3,
                          "the queue depth did not reach the window");
        failures += check(history.t.back() > 1.7e9, "sample times are not seconds since the epoch");
        failures += check(history.first_token_milliseconds.back() == std::nullopt,
                          "a window with no finished request invented a first-token time");
    }

    // The recent list: newest first and bounded, so the page answers what the server did last
    // without keeping a log of it.
    for (std::uint64_t id = 1; id <= 30; ++id) { telemetry.record_request(finished(id)); }
    const MonitorFacts with_requests = telemetry.facts();
    failures += check(with_requests.recent.size() == ServeTelemetry::kRecentRequests,
                      "the recent-request list is not bounded");
    failures += check(!with_requests.recent.empty() && with_requests.recent.front().request_id == 30,
                      "the recent-request list is not newest first");
    failures += check(with_requests.recent.front().outcome == "failed" &&
                          with_requests.recent.front().finish == "rate_limit_error",
                      "a failed request lost its outcome or its error type");
    failures += check(with_requests.recent.back().request_id == 30 - ServeTelemetry::kRecentRequests + 1,
                      "the recent-request list kept the wrong end of the window");

    // Stopping is idempotent, joins the thread, and leaves the last window published: a server on
    // its way out still answers the page that says why.
    telemetry.stop();
    telemetry.stop();
    const std::size_t frozen = telemetry.facts().history.t.size();
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    const MonitorFacts after = telemetry.facts();
    failures += check(after.history.t.size() == frozen, "the sampler kept sampling after stop()");
    failures += check(after.recent.size() == ServeTelemetry::kRecentRequests,
                      "stopping emptied the recent-request list");
    failures += check(after.sample_age_seconds >= 0.0, "the published snapshot has no age");

    if (failures != 0) { return 1; }
    std::cout << "serve telemetry publishes one bounded window for every reader\n";
    return 0;
}
