#pragma once

// What the machine the server runs on reports about itself: how busy its CPUs were since the last
// sample, and how much memory is in use. Read from procfs, cheaply and without locks, once per
// telemetry tick -- never while answering a request.
//
// Only Linux answers. Elsewhere both stay empty rather than invented, so the monitor leaves the
// host panels out instead of drawing a machine at rest.

#include <cstdint>
#include <optional>
#include <string>

namespace ninfer {

struct HostTelemetrySample {
    std::optional<double> cpu_utilization_percent;
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<std::uint64_t> memory_total_bytes;
};

// CPU utilization is a delta between two reads of the aggregate cpu line, so the first sample has
// no CPU figure to give: there is no interval to measure yet. Neither has a delta that runs
// backwards, and a percentage that would land outside 0..100 is left out rather than squeezed into
// it. Keep one instance and call sample() from one thread.
//
// proc_root is the tree those counters are read from, /proc on the machine that runs the server. A
// captured copy is what the tests read, so a tick pair the test chose can be handed to the parser
// instead of whatever the host's procfs happens to say between two samples.
class HostTelemetry {
public:
    explicit HostTelemetry(std::string proc_root = "/proc");
    [[nodiscard]] HostTelemetrySample sample();

private:
    std::string proc_root_;

    std::uint64_t previous_busy_ticks_  = 0;
    std::uint64_t previous_total_ticks_ = 0;
    bool have_previous_                 = false;
};

} // namespace ninfer
