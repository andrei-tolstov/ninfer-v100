#include "serve/serve_metrics.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::map<std::string, double> samples(const std::string& body) {
    std::map<std::string, double> out;
    std::istringstream lines(body);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        const auto space = line.find(' ');
        out[line.substr(0, space)] = std::stod(line.substr(space + 1));
    }
    return out;
}

// How many times a header line appears: a family that is described twice is not one family, and a
// scraper rejects the body before it reaches the samples.
std::size_t header_lines(const std::string& body, std::string_view header) {
    std::size_t found = 0;
    for (std::size_t at = body.find(header); at != std::string::npos;) {
        if (at == 0 || body[at - 1] == '\n') { ++found; }
        at = body.find(header, at + 1);
    }
    return found;
}

// The scrape as one entry per exposition line, so the shape a parser reads can be checked next to
// the values it parses.
std::vector<std::string> body_lines(const std::string& body) {
    std::istringstream lines(body);
    std::vector<std::string> out;
    std::string line;
    while (std::getline(lines, line)) { out.push_back(line); }
    return out;
}

// The family a sample line belongs to: its metric name, up to the label set or the separating
// space.
std::string sample_family(const std::string& line) {
    const std::size_t end = line.find_first_of("{ ");
    return end == std::string::npos ? line : line.substr(0, end);
}

// What a Prometheus 0.0.4 parser would refuse about this body. One metric family is one block of
// samples, opened by that family's own "# TYPE" line: a family that turns up in two blocks -- what
// looping the devices outside the families does, splitting each family once per card -- and a
// sample ahead of the line that describes it, both stop the whole scrape rather than losing one
// series.
// Everything else the format tolerates: a HELP line, blank lines, and the families in any order.
std::vector<std::string> family_block_defects(const std::string& body) {
    std::vector<std::string> defects;
    const std::vector<std::string> lines = body_lines(body);
    std::map<std::string, std::size_t> type_line;
    std::set<std::string> blocks_closed;
    std::string current;
    for (std::size_t at = 0; at < lines.size(); ++at) {
        const std::string& line = lines[at];
        if (line.empty()) { continue; }
        if (line[0] == '#') {
            if (line.rfind("# TYPE ", 0) == 0) {
                const std::size_t space = line.find(' ', 7);
                if (space != std::string::npos) { type_line[line.substr(7, space - 7)] = at; }
            }
            continue;
        }
        const std::string family = sample_family(line);
        if (family == current) { continue; }
        if (!current.empty()) { blocks_closed.insert(current); }
        current = family;
        if (blocks_closed.count(family) != 0) { defects.push_back(family + " is in two blocks"); }
        const auto header = type_line.find(family);
        if (header == type_line.end() || header->second > at) {
            defects.push_back(family + " has a sample before its own # TYPE line");
        }
    }
    return defects;
}

} // namespace

int main() {
    int failures = 0;
    LoadCapacity capacity;
    capacity.max_concurrency    = 4;
    capacity.kv_capacity_tokens = 131072;
    capacity.kv_capacity_pages  = 2048;

    LoadSample sample;
    sample.uptime_seconds                      = 30.0;
    sample.admitted_requests                   = 5;
    sample.stats.computed_prefill_tokens       = 9000;
    sample.stats.committed_decode_tokens       = 80;
    sample.stats.prefill_seconds_total         = 3.0;
    sample.stats.decode_seconds_total          = 4.0;
    sample.stats.decode_rounds                 = 10;
    sample.stats.decode_row_rounds             = 25;
    sample.stats.device_main_kv_occupied_pages = 512;
    sample.stats.running_requests              = 3;
    sample.stats.waiting_requests              = 2;
    sample.stats.reused_prompt_tokens          = 700;
    sample.stats.engine_recoveries             = 1;
    sample.stats.root_selections               = 3;
    sample.stats.private_endpoint_selections   = 9;
    sample.stats.pressure_checkpoints_dropped  = 4;
    sample.stats.main_kv_h2d_bytes             = 1 << 20;
    sample.stats.host_state_occupied_slots     = 6;
    sample.stats.waiting_expired_requests      = 2;
    sample.stats.cancelled_prefills_salvaged   = 1;

    ServeMetrics metrics;
    GenerationOutcome outcome;
    outcome.completion_tokens                   = 40;
    outcome.metrics.prefill_seconds             = 100.0; // per-request wall time is not a rate input
    outcome.metrics.decode_seconds              = 100.0;
    outcome.metrics.prefix_cache_hit_tokens     = 300;
    outcome.metrics.speculative_draft_tokens    = 30;
    outcome.metrics.speculative_accepted_tokens = 21;
    metrics.record_done(outcome);
    metrics.record_done(outcome);
    metrics.record_failure();
    metrics.record_rejection();
    metrics.record_rejection();

    // What the machine said at the last tick: two devices, one of which the driver answers about.',
    MonitorFacts monitor;
    monitor.sample_age_seconds   = 0.4;
    ninfer::DeviceTelemetry live;
    live.index               = 0;
    live.name                = "NVIDIA GeForce RTX 3090";
    live.utilization_percent = 61.0;
    live.temperature_celsius = 55.0;
    live.power_watts         = 210.5;
    live.power_limit_watts   = 300.0;
    live.energy_joules       = 1234567.0;
    live.memory_used_bytes   = 11000000000ULL;
    live.memory_total_bytes  = 24998000000ULL;
    live.pcie_link_generation = 4;
    live.pcie_link_width      = 16;
    live.pcie_tx_bytes_per_second = 2.0e9;
    live.pcie_rx_bytes_per_second = 1.0e9;
    live.pcie_utilization_percent = 6.3;
    live.sm_clock_mhz         = 1700;
    ninfer::DeviceTelemetry silent;
    silent.index = 1;
    monitor.devices = {live, silent};
    monitor.host.cpu_utilization_percent = 12.5;
    monitor.host.memory_used_bytes       = 8ULL << 30;
    monitor.host.memory_total_bytes      = 32ULL << 30;

    const std::string body = metrics.render(capacity, sample, monitor);
    const auto values      = samples(body);
    failures += check(body.find("# TYPE llamacpp:prompt_tokens_total counter") != std::string::npos &&
                          body.find("# TYPE llamacpp:requests_processing gauge") !=
                              std::string::npos,
                      "series carry their Prometheus type");
    failures += check(values.at("llamacpp:prompt_tokens_total") == 9000.0 &&
                          values.at("llamacpp:prompt_seconds_total") == 3.0 &&
                          values.at("llamacpp:tokens_predicted_total") == 80.0 &&
                          values.at("llamacpp:tokens_predicted_seconds_total") == 4.0,
                      "token and seconds counters come from the Engine's live per-unit totals");
    failures += check(values.at("llamacpp:predicted_tokens_seconds") == 20.0 &&
                          values.at("llamacpp:prompt_tokens_seconds") == 3000.0,
                      "average throughputs divide the matching live counters");
    failures += check(values.at("llamacpp:n_decode_total") == 10.0 &&
                          values.at("llamacpp:n_busy_slots_per_decode") == 2.5,
                      "decode rounds and their average batch are reported");
    failures += check(values.at("llamacpp:kv_cache_usage_ratio") == 0.25 &&
                          values.at("llamacpp:kv_cache_tokens") == 32768.0,
                      "KV occupancy is reported in pages and tokens");
    failures += check(values.at("llamacpp:requests_processing") == 3.0 &&
                          values.at("llamacpp:requests_deferred") == 2.0 &&
                          values.at("ninfer:requests_admitted") == 5.0,
                      "request gauges follow the Engine snapshot and ingress");
    failures += check(values.at("ninfer:requests_total") == 2.0 &&
                          values.at("ninfer:requests_failed_total") == 1.0 &&
                          values.at("ninfer:requests_rejected_total") == 2.0,
                      "completed, failed and rejected requests are counted separately");
    failures += check(values.at("ninfer:prefix_cache_hit_tokens_total") == 600.0 &&
                          values.at("ninfer:draft_tokens_total") == 60.0 &&
                          values.at("ninfer:draft_accepted_tokens_total") == 42.0 &&
                          values.at("ninfer:reused_prompt_tokens_total") == 700.0 &&
                          values.at("ninfer:engine_recoveries_total") == 1.0,
                      "ninfer series accumulate reuse, speculation and recoveries");
    const auto at = [&](const char* series) { return values.at(series); };
    failures += check(at("ninfer:context_selections_total{source=\"root\"}") == 3.0 &&
                          at("ninfer:context_selections_total"
                             "{source=\"private_endpoint\"}") == 9.0 &&
                          at("ninfer:context_pressure_events_total"
                             "{event=\"checkpoint_dropped\"}") == 4.0 &&
                          at("ninfer:context_transfer_bytes_total"
                             "{object=\"main_kv\",direction=\"h2d\"}") == 1048576.0 &&
                          at("ninfer:context_occupancy{pool=\"host_state_slots\"}") == 6.0 &&
                          body.find("# TYPE ninfer:context_selections_total counter") !=
                              std::string::npos &&
                          body.find("# TYPE ninfer:context_occupancy gauge") != std::string::npos,
                      "context-cache selections, pressure, transfers and occupancy are exported");
    failures += check(at("ninfer:waiting_expired_requests_total") == 2.0 &&
                          at("ninfer:waiting_cancelled_requests_total") == 0.0 &&
                          at("ninfer:cancelled_prefills_salvaged_total") == 1.0,
                      "abandoned and cancelled requests are counted");

    failures += check(at("ninfer:gpu_utilization_percent{gpu=\"0\"}") == 61.0 &&
                          at("ninfer:gpu_temperature_celsius{gpu=\"0\"}") == 55.0 &&
                          at("ninfer:gpu_power_watts{gpu=\"0\"}") == 210.5 &&
                          at("ninfer:gpu_memory_used_bytes{gpu=\"0\"}") ==
                              11000000000.0 &&
                          at("ninfer:gpu_sm_clock_megahertz{gpu=\"0\"}") == 1700.0,
                      "device readings are exported with the device index as their only label");
    // A device the driver gives nothing for gets no sample at all: a zero would tell an alert rule
    // that the card is idle, which is the opposite of what an unreadable card means.
    failures += check(values.count("ninfer:gpu_utilization_percent{gpu=\"1\"}") ==
                          0 &&
                          values.count("ninfer:gpu_temperature_celsius{gpu=\"1\"}") ==
                          0,
                      "a device without readings was exported as a zero");
    failures += check(at("ninfer:host_cpu_utilization_percent") == 12.5 &&
                          at("ninfer:host_memory_used_bytes") == 8589934592.0 &&
                          at("ninfer:host_memory_total_bytes") == 34359738368.0,
                      "host readings are exported without a label");
    failures += check(at("ninfer:telemetry_sample_age_seconds") == 0.4,
                      "the scrape has no reading of its own freshness");
    failures += check(body.find("# TYPE ninfer:gpu_energy_joules_total counter") !=
                          std::string::npos &&
                          body.find("# TYPE ninfer:gpu_temperature_celsius gauge") !=
                              std::string::npos &&
                          body.find("# TYPE ninfer:host_memory_used_bytes gauge") !=
                              std::string::npos,
                      "the machine families do not carry their Prometheus type");
    // Board energy accumulates, so its name says _total and its header says counter: one HELP, one
    // TYPE, and the old gauge-shaped name gone rather than kept beside it.
    failures += check(header_lines(body, "# HELP ninfer:gpu_energy_joules_total ") == 1 &&
                          header_lines(body, "# TYPE ninfer:gpu_energy_joules_total counter") ==
                              1 &&
                          body.find("ninfer:gpu_energy_joules{") == std::string::npos &&
                          at("ninfer:gpu_energy_joules_total{gpu=\"0\"}") == 1234567.0,
                      "the energy family is not one counter named ninfer:gpu_energy_joules_total");

    // Two cards the driver answers about. The text format groups by metric family, so the devices
    // are the inner loop and each family stays one block. With the devices outermost, every GPU
    // family is written once per card and the scrape of a two-card host is a parse error rather
    // than a dashboard.
    ninfer::DeviceTelemetry second   = live;
    second.index                     = 1;
    second.name                      = "second card";
    second.utilization_percent       = 24.0;
    second.memory_used_bytes         = 4000000000ULL;
    second.memory_total_bytes        = 24900000000ULL;
    second.temperature_celsius       = 41.0;
    second.power_watts               = 88.25;
    second.power_limit_watts         = 450.0;
    second.energy_joules             = 987654.0;
    second.pcie_link_generation      = 3;
    second.pcie_link_width           = 8;
    second.pcie_tx_bytes_per_second  = 1.5e9;
    second.pcie_rx_bytes_per_second  = 0.0;
    second.pcie_utilization_percent  = 19.0;
    second.sm_clock_mhz              = 900;
    MonitorFacts two_cards = monitor;
    two_cards.devices                = {live, second};
    const std::string pair = metrics.render(capacity, sample, two_cards);
    const auto pair_values           = samples(pair);
    failures += check(pair_values.at("ninfer:gpu_utilization_percent{gpu=\"1\"}") == 24.0 &&
                          pair_values.at("ninfer:gpu_sm_clock_megahertz{gpu=\"1\"}") == 900.0,
                      "the second card did not reach the scrape");
    failures += check(header_lines(pair, "# TYPE ninfer:gpu_utilization_percent ") == 1 &&
                          header_lines(pair, "# TYPE ninfer:gpu_temperature_celsius ") == 1,
                      "one device family was described twice in one scrape");
    failures += check(pair_values.at("ninfer:gpu_pcie_utilization_percent{gpu=\"1\"}") == 19.0 &&
                          pair_values.at("ninfer:gpu_pcie_rx_bytes_per_second{gpu=\"1\"}") == 0.0 &&
                          pair_values.at("ninfer:gpu_pcie_utilization_percent{gpu=\"0\"}") == 6.3 &&
                          at("ninfer:gpu_pcie_tx_bytes_per_second{gpu=\"0\"}") == 2.0e9,
                      "the PCIe link families did not reach the scrape with their card");
    failures += check(header_lines(pair, "# TYPE ninfer:gpu_pcie_utilization_percent ") == 1 &&
                          header_lines(pair, "# TYPE ninfer:gpu_pcie_tx_bytes_per_second ") == 1,
                      "a PCIe link family was described twice in one scrape");
    const std::vector<std::string> defects = family_block_defects(pair);
    for (const std::string& defect : defects) { std::cerr << "scrape shape: " << defect << '\n'; }
    failures += check(defects.empty(),
                      "a metric family is not one block opened by its own # TYPE line");

    // Names move with the card and are not a fixed set: they belong on /stats, never in a label.
    failures += check(body.find("RTX") == std::string::npos &&
                          body.find("name=") == std::string::npos,
                      "a device name reached a metric label");

    // A driver reading that is not a finite number would stop a scraper parsing every series that
    // follows it, so it is coerced the way the unlabelled writer coerces one: every sample line of
    // the scrape still has a number in it.
    MonitorFacts poisoned = monitor;
    poisoned.devices[0].temperature_celsius = std::numeric_limits<double>::quiet_NaN();
    poisoned.devices[0].energy_joules       = std::numeric_limits<double>::infinity();
    poisoned.host.memory_used_bytes         = -std::numeric_limits<double>::infinity();
    const std::string unstable              = metrics.render(capacity, sample, poisoned);
    const auto coerced                      = samples(unstable);
    bool every_sample_is_a_number = true;
    for (const auto& [series, value] : coerced) {
        if (!std::isfinite(value)) { every_sample_is_a_number = false; }
    }
    failures += check(every_sample_is_a_number, "a non-finite machine reading reached the scrape");
    failures += check(coerced.at("ninfer:gpu_temperature_celsius{gpu=\"0\"}") == 0.0 &&
                          coerced.at("ninfer:gpu_energy_joules_total{gpu=\"0\"}") == 0.0 &&
                          coerced.at("ninfer:host_memory_used_bytes") == 0.0,
                      "a non-finite machine reading was not written as a parseable number");

    const auto empty = samples(ServeMetrics{}.render(LoadCapacity{}, LoadSample{}, MonitorFacts{}));
    failures += check(empty.at("llamacpp:predicted_tokens_seconds") == 0.0 &&
                          empty.at("llamacpp:prompt_tokens_seconds") == 0.0 &&
                          empty.at("llamacpp:kv_cache_usage_ratio") == 0.0 &&
                          empty.at("ninfer:requests_total") == 0.0,
                      "an idle server reports zero rather than a division by zero");
    // Nothing sampled: no machine sample is invented, while the age of the last one is still there
    // so a stalled sampler is visible instead of looking like an idle machine.
    failures += check(empty.count("ninfer:gpu_utilization_percent") == 0 &&
                          empty.count("ninfer:gpu_pcie_utilization_percent") == 0 &&
                          empty.count("ninfer:gpu_pcie_tx_bytes_per_second") == 0 &&
                          empty.count("ninfer:host_cpu_utilization_percent") == 0,
                      "an empty snapshot invented a machine reading");
    failures += check(empty.count("ninfer:telemetry_sample_age_seconds") == 1,
                      "an empty snapshot lost the freshness reading");
    if (failures != 0) { return 1; }
    std::cout << "serve metrics render llama.cpp-compatible Prometheus series\n";
    return 0;
}
