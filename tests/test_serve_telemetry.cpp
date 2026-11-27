#include "serve/serve_telemetry.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <stdexcept>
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
                                  history.gpu[0].memory_used_bytes.size() == history.t.size() &&
                                  history.gpu[0].pcie_utilization_percent.size() == history.t.size(),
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

    // A request that finishes while the server is shutting down still reaches the page: the funnel
    // that records it is the request path's own, not the sampler's, with no thread to wait on.
    telemetry.record_request(finished(31));
    failures += check(telemetry.facts().recent.front().request_id == 31,
                      "a request that finished after stop() never reached the snapshot");

    // Starting twice while the sampler runs starts one thread, not two. Neither claim counts wall
    // seconds: the second start() adds no point of its own, and a second sampler started together
    // with it would put two points of nearly the same timestamp side by side in the window.
    const std::size_t before_restart = telemetry.facts().history.t.size();
    telemetry.start();
    telemetry.start();
    failures += check(telemetry.facts().history.t.size() == before_restart + 1,
                      "start() on a running sampler took a sample of its own");
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    const MonitorFacts running = telemetry.facts();
    failures += check(running.history.t.size() >= before_restart + 2,
                      "the sampler stopped taking samples after a double start()");
    bool one_per_interval = true;
    for (std::size_t at = before_restart + 1; at < running.history.t.size(); ++at) {
        if (running.history.t[at] - running.history.t[at - 1] < 0.5) { one_per_interval = false; }
    }
    failures += check(one_per_interval,
                      "double start() ran the window at more than one sample per interval");
    // A stopped sampler takes no samples at all, which is only visible over an interval: the window
    // size is read twice with a gap between, and a live thread would move it.
    telemetry.stop();
    telemetry.stop();
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    const std::size_t stopped = telemetry.facts().history.t.size();
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    failures += check(telemetry.facts().history.t.size() == stopped,
                      "the second stop() left the sampler running");

    // The window is a fixed number of samples, not a fixed span of uptime: five minutes of ticks
    // arrive in seconds here because every start()/stop() pair takes its sample on this thread, and
    // a /stats body that grew with uptime would stop answering at all.
    std::uint64_t batches = 0;
    ServeTelemetry bounded(devices, [&] {
        EngineFacts facts;
        facts.waiting_requests = ++batches;
        return facts;
    });
    for (std::size_t tick = 0; tick < ServeTelemetry::kHistorySamples + 20; ++tick) {
        bounded.start();
        bounded.stop();
    }
    const MonitorFacts full = bounded.facts();
    failures += check(full.history.t.size() == ServeTelemetry::kHistorySamples,
                      "the history window is not bounded at kHistorySamples");
    const std::size_t window = ServeTelemetry::kHistorySamples;
    failures += check(full.history.queue_depth.size() == window &&
                          full.history.decode_tokens_per_second.size() == window &&
                          full.history.first_token_milliseconds.size() == window,
                      "a history series outgrew the window it belongs to");
    // Trimming drops the left end: the newest samples stay, numbered by the source that made them.
    failures += check(full.history.queue_depth.front().has_value() &&
                          full.history.queue_depth.back().has_value() &&
                          *full.history.queue_depth.back() == batches &&
                          *full.history.queue_depth.front() ==
                              batches - ServeTelemetry::kHistorySamples + 1,
                      "the trimmed window kept the oldest samples instead of the newest");

    // One request's first-token time belongs to the one tick that saw it finish. Repeating it would
    // draw a flat line across a server that did that work once.
    ServeTelemetry one_request(devices, [] { return EngineFacts{}; });
    one_request.start();
    one_request.stop();
    RecentRequest slow;
    slow.request_id               = 1;
    slow.outcome                  = "done";
    slow.first_token_milliseconds = 900.0;
    slow.finished_at              = 1000.0;
    one_request.record_request(slow);
    one_request.start();
    one_request.stop();
    one_request.start();
    one_request.stop();
    const MonitorFacts reported = one_request.facts();
    std::size_t repeats = 0;
    for (const std::optional<double>& value : reported.history.first_token_milliseconds) {
        if (value.has_value() && *value == 900.0) { ++repeats; }
    }
    failures += check(reported.history.first_token_milliseconds.size() ==
                          reported.history.t.size() &&
                          repeats == 1,
                      "one request's first-token time was repeated through the window");
    failures += check(reported.history.first_token_milliseconds.back() == std::nullopt,
                      "a tick that saw no request finish reported a first-token time");

    // A source that throws must not take the sampler with it: the Engine's published counters come
    // from a route that throws once the Engine has lost its core. That is a fact about the Engine
    // alone -- this tick's Engine fields go empty while the devices and the host it read stay, so
    // one failed second does not hide the instruments from the page.
    ServeTelemetry wedged(devices, []() -> EngineFacts {
        throw std::runtime_error("Engine core is unavailable");
    });
    const std::size_t wedged_before = wedged.facts().history.t.size();
    wedged.start();
    const MonitorFacts failed_tick = wedged.facts();
    failures += check(failed_tick.history.t.size() == wedged_before + 1,
                      "a tick whose Engine source threw published nothing at all");
    failures += check(failed_tick.history.decode_tokens_per_second.back() == std::nullopt &&
                          failed_tick.history.prefill_tokens_per_second.back() == std::nullopt &&
                          failed_tick.history.queue_depth.back() == std::nullopt &&
                          failed_tick.history.first_token_milliseconds.back() == std::nullopt,
                      "a tick that could not ask the Engine invented a rate or a queue depth");
    // The machine readings of that same tick are what must survive. No driver answers in a test, so
    // what is pinned is the tick's presence in its own device and host series: a point that is not
    // there cannot be filled in later, and a hidden device empties the series set itself.
    failures += check(failed_tick.devices.size() == devices.size() &&
                          failed_tick.history.gpu.size() == devices.size() &&
                          failed_tick.history.gpu[0].index == devices[0],
                      "a failed Engine reading hid the machine's devices from the snapshot");
    if (failed_tick.history.gpu.size() == devices.size()) {
        failures += check(failed_tick.history.gpu[0].utilization_percent.size() ==
                                  failed_tick.history.t.size() &&
                              failed_tick.history.cpu_utilization_percent.size() ==
                                  failed_tick.history.t.size(),
                          "the tick that lost the Engine reading dropped its own machine points");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    failures += check(wedged.facts().history.t.size() >= failed_tick.history.t.size() + 1,
                      "the sampler thread died with the source that threw");
    wedged.stop();
    wedged.stop();

    // The last line of defence is for a throw that is not the Engine's -- the Engine answer next to
    // the call catches the documented one. Such a tick publishes nothing, so the window keeps the
    // point it had instead of inventing a second of readings nobody took, and the thread lives to
    // take the next one. A throw that is not a std::exception is what reaches this guard.
    int broken_ticks = 1;
    ServeTelemetry broken(devices, [&broken_ticks]() -> EngineFacts {
        if (broken_ticks > 0) {
            --broken_ticks;
            throw 7;
        }
        EngineFacts facts;
        facts.waiting_requests = 3;
        return facts;
    });
    broken.start();
    const MonitorFacts skipped = broken.facts();
    failures += check(skipped.history.t.empty() && skipped.devices.empty(),
                      "a throw inside the tick body published a point of its own");
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    const MonitorFacts resumed = broken.facts();
    failures += check(resumed.history.t.size() >= 1 &&
                          resumed.history.queue_depth.back().value_or(0) == 3,
                      "the sampler thread died on a throw the Engine answer does not catch");
    broken.stop();

    // The window's series follow the device index, not the position a reading was reported at: a
    // device that joined part-way through the window starts its series empty, and a sample that
    // reported its devices in another order does not move one card onto another card's curve.
    using Sample = HistorySample;
    using Gpu    = DeviceHistorySample;
    std::deque<Sample> shifting(2);
    shifting[0].at_seconds = 1000.0;
    shifting[1].at_seconds = 1001.0;
    shifting[0].gpu.push_back(Gpu{.index = 1, .utilization_percent = 70.0});
    shifting[1].gpu.push_back(Gpu{.index = 1, .utilization_percent = 75.0});
    shifting[1].gpu.push_back(Gpu{.index = 0, .utilization_percent = 20.0});
    const std::vector<ninfer::DeviceTelemetry> last_tick{
        ninfer::DeviceTelemetry{.index = 0}, ninfer::DeviceTelemetry{.index = 1}};
    const MonitorHistory aligned = build_window_series(last_tick, shifting);
    failures += check(aligned.gpu.size() == 2 && aligned.gpu[0].index == 0 &&
                          aligned.gpu[1].index == 1,
                      "the window's series do not follow the devices the last tick reported");
    if (aligned.gpu.size() == 2) {
        failures += check(aligned.gpu[0].utilization_percent.size() == 2 &&
                              aligned.gpu[0].utilization_percent[0] == std::nullopt &&
                              aligned.gpu[0].utilization_percent[1] == 20.0,
                          "a device that appeared mid-window took its neighbour's readings");
        failures += check(aligned.gpu[1].utilization_percent[0] == 70.0 &&
                              aligned.gpu[1].utilization_percent[1] == 75.0,
                          "a sample reported in another order moved a reading to the wrong device");
    }

    if (failures != 0) { return 1; }
    std::cout << "serve telemetry publishes one bounded window for every reader\n";
    return 0;
}
