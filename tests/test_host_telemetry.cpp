#include "core/host_telemetry.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// The fixtures are the ticks the tests read. A scenario that needs a second tick to differ from the
// first runs on a copy in a temporary directory, because the tick pair belongs to one instance and
// the checked-in snapshot stays untouched.
std::filesystem::path scratch(const std::string& scenario) {
    const auto root = std::filesystem::temp_directory_path() / ("ninfer_host_proc_" + scenario);
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    return root;
}

void copy_tree(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code ec;
    std::filesystem::copy(from, to, std::filesystem::copy_options::recursive, ec);
    if (ec) { throw std::runtime_error("could not copy a proc fixture to " + to.string()); }
}

// Swap one counter file of the scratch tree for the snapshot the next tick should read.
void swap_counter(const std::filesystem::path& root, const std::filesystem::path& snapshot,
                  const std::string& name) {
    std::error_code ec;
    std::filesystem::copy_file(snapshot, root / name,
                               std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) { throw std::runtime_error("could not swap in " + snapshot.string()); }
}

} // namespace

int main() {
    int failures = 0;

    // The fixtures live in the source tree, named by the directory CMake hands a test that asks for
    // it, so the test finds them whatever build tree it was compiled in and whatever directory the
    // runner starts it from.
    const std::filesystem::path fixtures = std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/proc";

    // A procfs tree that does not move between two reads gives no CPU figure: the two reads are the
    // same instant, so there is no interval to divide. Memory answers at once, in bytes.
    ninfer::HostTelemetry steady((fixtures / "plausible").string());
    const ninfer::HostTelemetrySample opened = steady.sample();
    failures += check(!opened.cpu_utilization_percent.has_value(),
                      "the first host tick invented a CPU figure");
    failures += check(opened.memory_total_bytes.has_value() &&
                          *opened.memory_total_bytes == 32786116ULL * 1024ULL,
                      "the memory total is not the fixture's MemTotal converted to bytes");
    failures += check(opened.memory_used_bytes.has_value() && *opened.memory_used_bytes > 0 &&
                          *opened.memory_used_bytes < *opened.memory_total_bytes,
                      "the memory use is not between zero and the total");
    const ninfer::HostTelemetrySample unchanged = steady.sample();
    failures += check(!unchanged.cpu_utilization_percent.has_value(),
                      "a second tick over counters that never moved gave a CPU figure");
    failures += check(unchanged.memory_used_bytes == opened.memory_used_bytes,
                      "the same meminfo read twice gave two different answers");

    // Two ticks that move forward: the fixture pair differs by 1500 busy ticks of a 5000 tick
    // interval, so the panel has to say 30% and not something derived from idle alone.
    const std::filesystem::path rising = scratch("rising");
    copy_tree(fixtures / "plausible", rising);
    ninfer::HostTelemetry forward(rising.string());
    failures += check(!forward.sample().cpu_utilization_percent.has_value(),
                      "the tick that opens an interval already gave a CPU figure");
    swap_counter(rising, fixtures / "rising/stat", "stat");
    const ninfer::HostTelemetrySample busy = forward.sample();
    failures += check(busy.cpu_utilization_percent.has_value(), "two forward ticks gave no CPU figure");
    if (busy.cpu_utilization_percent) {
        const double percent = *busy.cpu_utilization_percent;
        failures += check(percent >= 0.0 && percent <= 100.0, "the CPU figure left the 0..100 range");
        failures += check(percent > 29.9 && percent < 30.1,
                          "the CPU figure is not the busy share of the interval");
    }

    // A tick whose busy counter fell -- a counter reset, or a tree that is not the one the previous
    // tick came from -- has no interval, and the honest answer is no answer.
    const std::filesystem::path backwards = scratch("declining");
    copy_tree(fixtures / "plausible", backwards);
    ninfer::HostTelemetry reset(backwards.string());
    failures += check(!reset.sample().cpu_utilization_percent.has_value(),
                      "the tick that opens an interval already gave a CPU figure");
    swap_counter(backwards, fixtures / "declining/stat", "stat");
    failures += check(!reset.sample().cpu_utilization_percent.has_value(),
                      "a busy counter that went backwards still gave a CPU figure");

    // A busy delta larger than the whole interval is arithmetic no kernel produces; drawing it would
    // put the panel past its own axis, so it stays empty instead of clamped to 100.
    const std::filesystem::path nonsense = scratch("impossible");
    copy_tree(fixtures / "plausible", nonsense);
    ninfer::HostTelemetry impossible(nonsense.string());
    failures += check(!impossible.sample().cpu_utilization_percent.has_value(),
                      "the tick that opens an interval already gave a CPU figure");
    swap_counter(nonsense, fixtures / "impossible/stat", "stat");
    failures += check(!impossible.sample().cpu_utilization_percent.has_value(),
                      "a CPU figure above 100 was reported anyway");

    // A stat file whose first line names one core -- "cpu0 50525 ..." -- is not the aggregate line.
    // The blank of the scanf format matches no blank at all, so such a line reads as "cpu" followed
    // by
    // a zero: every counter one field to the right, and a percentage computed from shifted numbers.
    // The pair of reads here is what catches it: the per-core line first, then the aggregate one,
    // so
    // the shifted pair would be the earlier of the two and a figure would come out.
    const std::filesystem::path percore = scratch("percore");
    copy_tree(fixtures / "plausible", percore);
    swap_counter(percore, fixtures / "percore/stat", "stat");
    ninfer::HostTelemetry core_only(percore.string());
    failures += check(!core_only.sample().cpu_utilization_percent.has_value(),
                      "a stat file whose first line names one core gave a CPU figure");
    swap_counter(percore, fixtures / "rising/stat", "stat");
    failures += check(!core_only.sample().cpu_utilization_percent.has_value(),
                      "the per-core line still fed a percentage of shifted counters");

    // MemAvailable is the field that says how much RAM is still usable. A meminfo without it -- an
    // old kernel, a truncated read -- leaves the memory pair empty rather than substituting MemFree,
    // which would call a cache-heavy machine nearly full.
    ninfer::HostTelemetry no_available((fixtures / "missing_memavailable").string());
    const ninfer::HostTelemetrySample partial = no_available.sample();
    failures += check(!partial.memory_used_bytes.has_value() && !partial.memory_total_bytes.has_value(),
                      "a meminfo without MemAvailable still gave a memory figure");

    // A meminfo that claims more is available than the machine has -- counters read across a memory
    // hotplug, a corrupt file -- has no difference to give: "used" is total minus available, and
    // subtracting here would wrap around into a huge figure a panel would draw as an overfull
    // machine.
    ninfer::HostTelemetry inflated((fixtures / "impossible_meminfo").string());
    const ninfer::HostTelemetrySample overclaimed = inflated.sample();
    failures += check(!overclaimed.memory_used_bytes.has_value() &&
                          !overclaimed.memory_total_bytes.has_value(),
                      "a meminfo with MemAvailable above MemTotal still gave a memory figure");

    // Garbage is answered the same way: nothing parsed is nothing reported, not a zero that a panel
    // would draw as an idle machine.
    ninfer::HostTelemetry garbage((fixtures / "garbage").string());
    const ninfer::HostTelemetrySample junk = garbage.sample();
    failures += check(!junk.cpu_utilization_percent.has_value(),
                      "a stat file of garbage produced a CPU figure");
    failures += check(!junk.memory_used_bytes.has_value() && !junk.memory_total_bytes.has_value(),
                      "a meminfo file of garbage produced a memory figure");

    // A procfs tree that is not there at all -- a container without /proc mounted, a proc_root that
    // names nothing -- is an empty snapshot, not a zero-filled one and not a failure of the call.
    ninfer::HostTelemetry nowhere((fixtures / "absent").string());
    const ninfer::HostTelemetrySample blank = nowhere.sample();
    failures += check(!blank.cpu_utilization_percent.has_value() &&
                          !blank.memory_used_bytes.has_value() &&
                          !blank.memory_total_bytes.has_value(),
                      "a procfs tree that does not exist still gave a reading");

    std::error_code ignored;
    for (const std::filesystem::path& dir : {rising, backwards, nonsense, percore}) {
        std::filesystem::remove_all(dir, ignored);
    }

    if (failures != 0) { return 1; }
    std::cout << "host telemetry keeps a host it cannot read unreported\n";
    return 0;
}
