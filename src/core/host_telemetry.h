#pragma once

// What the machine the server runs on reports about itself: how busy its CPUs were since the last
// sample, and how much memory is in use. Read from procfs, cheaply and without locks, once per
// telemetry tick -- never while answering a request.
//
// Only Linux answers. Elsewhere both stay empty rather than invented, so the monitor leaves the
// host panels out instead of drawing a machine at rest.

#include <cstdint>
#include <optional>

namespace ninfer {

struct HostTelemetrySample {
    std::optional<double> cpu_utilization_percent;
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<std::uint64_t> memory_total_bytes;
};

// CPU utilization is a delta between two reads of /proc/stat, so the first sample has no CPU figure
// to give: there is no interval to measure yet. Keep one instance and call sample() from one thread.
class HostTelemetry {
public:
    HostTelemetry();
    [[nodiscard]] HostTelemetrySample sample();

private:
    std::uint64_t previous_busy_ticks_  = 0;
    std::uint64_t previous_total_ticks_ = 0;
    bool have_previous_                 = false;
};

} // namespace ninfer
