#include "core/host_telemetry.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>

namespace ninfer {
namespace {

#if defined(__linux__)

// /proc/stat's aggregate line: "cpu  user nice system idle iowait irq softirq steal ...", in ticks
// of an unspecified but fixed clock. Only the ratio of two reads matters, so the tick length never
// has to be known.
bool read_cpu_totals(std::uint64_t& busy, std::uint64_t& total) {
    std::FILE* file = std::fopen("/proc/stat", "r");
    if (file == nullptr) { return false; }
    std::array<char, 512> line{};
    const bool parsed = std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr;
    std::fclose(file);
    if (!parsed) { return false; }

    unsigned long long values[10] = {};
    const int counts              = std::sscanf(line.data(),
                                               "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",
                                               &values[0], &values[1], &values[2], &values[3],
                                               &values[4], &values[5], &values[6], &values[7],
                                               &values[8], &values[9]);
    if (counts < 4) { return false; }
    // Everything the CPU spent doing something, idle and waiting excluded. guest time is already
    // counted inside user by the kernel, so it is not added again.
    const std::uint64_t idle = values[3] + values[4];
    std::uint64_t all        = 0;
    for (int index = 0; index < counts && index < 8; ++index) { all += values[index]; }
    if (all < idle) { return false; }
    busy  = all - idle;
    total = all;
    return true;
}

// /proc/meminfo's MemTotal and MemAvailable, in kilobytes: used is the difference, which is what an
// operator means by "how much RAM is gone" -- reclaimable cache is not gone.
bool read_memory(std::uint64_t& used, std::uint64_t& total) {
    std::FILE* file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) { return false; }
    std::array<char, 256> line{};
    std::uint64_t total_kib     = 0;
    std::uint64_t available_kib = 0;
    bool have_total             = false;
    bool have_available         = false;
    while (std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr) {
        unsigned long long value = 0;
        if (std::sscanf(line.data(), "MemTotal: %llu kB", &value) == 1) {
            total_kib     = value;
            have_total    = true;
        } else if (std::sscanf(line.data(), "MemAvailable: %llu kB", &value) == 1) {
            available_kib = value;
            have_available = true;
        }
        if (have_total && have_available) { break; }
    }
    std::fclose(file);
    if (!have_total || !have_available || total_kib < available_kib) { return false; }
    total = total_kib * 1024ULL;
    used  = (total_kib - available_kib) * 1024ULL;
    return true;
}

#endif // defined(__linux__)

} // namespace

HostTelemetry::HostTelemetry() = default;

HostTelemetrySample HostTelemetry::sample() {
    HostTelemetrySample sample;
#if defined(__linux__)
    std::uint64_t busy  = 0;
    std::uint64_t total = 0;
    if (read_cpu_totals(busy, total)) {
        if (have_previous_ && total > previous_total_ticks_) {
            const std::uint64_t busy_delta  = busy - previous_busy_ticks_;
            const std::uint64_t total_delta = total - previous_total_ticks_;
            sample.cpu_utilization_percent =
                100.0 * static_cast<double>(busy_delta) / static_cast<double>(total_delta);
        }
        previous_busy_ticks_  = busy;
        previous_total_ticks_ = total;
        have_previous_        = true;
    }
    std::uint64_t used  = 0;
    std::uint64_t ram   = 0;
    if (read_memory(used, ram)) {
        sample.memory_used_bytes  = used;
        sample.memory_total_bytes = ram;
    }
#endif
    return sample;
}

} // namespace ninfer
