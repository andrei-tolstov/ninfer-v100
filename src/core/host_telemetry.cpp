#include "core/host_telemetry.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

namespace ninfer {
namespace {

#if defined(__linux__)

// The aggregate cpu line of a stat file: "cpu  user nice system idle iowait irq softirq steal ...",
// in ticks of an unspecified but fixed clock. Only the ratio of two reads matters, so the tick
// length never has to be known.
bool read_cpu_totals(const std::string& path, std::uint64_t& busy, std::uint64_t& total) {
    std::FILE* file = std::fopen(path.c_str(), "r");
    if (file == nullptr) { return false; }
    std::array<char, 512> line{};
    const bool parsed = std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr;
    std::fclose(file);
    if (!parsed) { return false; }

    // "cpu" and the first counter have to be separated. A blank in a scanf format matches no blank
    // at all, so without this the per-core line "cpu0 50525 ..." parses as the aggregate one: the
    // core number read as the user ticks and every counter shifted one field to the right.
    if (std::strncmp(line.data(), "cpu ", 4) != 0) { return false; }

    unsigned long long values[10] = {};
    const int counts              = std::sscanf(line.data(),
                                               "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",
                                               &values[0], &values[1], &values[2], &values[3],
                                               &values[4], &values[5], &values[6], &values[7],
                                               &values[8], &values[9]);
    if (counts < 4) { return false; }
    //   busy = user + nice + system + irq + softirq + steal = total - (idle + iowait)
    // Idle and iowait are the only ticks the CPU was not working through; guest time is already
    // counted inside user by the kernel, so it is not added again. steal stays in busy on purpose:
    // a vCPU the hypervisor took away was not available to this machine, which is load an operator
    // has to see, not an idle core.
    const std::uint64_t idle = values[3] + values[4];
    std::uint64_t all        = 0;
    for (int index = 0; index < counts && index < 8; ++index) { all += values[index]; }
    if (all < idle) { return false; }
    busy  = all - idle;
    total = all;
    return true;
}

// MemTotal and MemAvailable of a meminfo file, in kilobytes: used is the difference, which is what
// an operator means by "how much RAM is gone" -- reclaimable cache is not gone.
bool read_memory(const std::string& path, std::uint64_t& used, std::uint64_t& total) {
    std::FILE* file = std::fopen(path.c_str(), "r");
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
    // MemAvailable is the only field that says how much RAM is really free for use: MemFree alone
    // would call a machine that spends most of its RAM on reclaimable cache nearly full. A file
    // without it -- an old kernel, a truncated read -- says nothing instead of guessing.
    if (!have_total || !have_available || total_kib < available_kib) { return false; }
    total = total_kib * 1024ULL;
    used  = (total_kib - available_kib) * 1024ULL;
    return true;
}

#endif // defined(__linux__)

} // namespace

HostTelemetry::HostTelemetry(std::string proc_root) : proc_root_(std::move(proc_root)) {}

HostTelemetrySample HostTelemetry::sample() {
    HostTelemetrySample sample;
#if defined(__linux__)
    std::uint64_t busy  = 0;
    std::uint64_t total = 0;
    if (read_cpu_totals(proc_root_ + "/stat", busy, total)) {
        // Both counters only ever move forward, so a read that went backwards -- a counter reset, a
        // tree that is not the one the last tick came from -- has no interval to measure and stays
        // empty instead of inventing a percentage from a negative delta.
        if (have_previous_ && busy >= previous_busy_ticks_ && total > previous_total_ticks_) {
            const std::uint64_t busy_delta  = busy - previous_busy_ticks_;
            const std::uint64_t total_delta = total - previous_total_ticks_;
            const double percent =
                100.0 * static_cast<double>(busy_delta) / static_cast<double>(total_delta);
            // busy is part of total, so a delta larger than the whole interval is arithmetic that
            // does not come from one kernel; a panel would draw it past its axis.
            if (percent >= 0.0 && percent <= 100.0) { sample.cpu_utilization_percent = percent; }
        }
        previous_busy_ticks_  = busy;
        previous_total_ticks_ = total;
        have_previous_        = true;
    }
    std::uint64_t used  = 0;
    std::uint64_t ram   = 0;
    if (read_memory(proc_root_ + "/meminfo", used, ram)) {
        sample.memory_used_bytes  = used;
        sample.memory_total_bytes = ram;
    }
#endif
    return sample;
}

} // namespace ninfer
