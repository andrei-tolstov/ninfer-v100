#include "core/gpu_telemetry.h"
#include "core/host_telemetry.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool plausible(const ninfer::DeviceTelemetry& device) {
    if (device.utilization_percent &&
        (*device.utilization_percent < 0.0 || *device.utilization_percent > 100.0)) {
        return false;
    }
    if (device.temperature_celsius &&
        (*device.temperature_celsius < 0.0 || *device.temperature_celsius > 150.0)) {
        return false;
    }
    if (device.power_watts && (*device.power_watts < 0.0 || *device.power_watts > 2000.0)) {
        return false;
    }
    // The enforced limit is what the watts are a share of: zero or negative means the driver
    // answered
    // with nothing, and a value past any board's ceiling means the units are wrong.
    if (device.power_limit_watts &&
        (*device.power_limit_watts <= 0.0 || *device.power_limit_watts > 2000.0)) {
        return false;
    }
    // Drawing past the enforced limit happens -- a transient spike the driver still reports -- but
    // not
    // by a factor: power read in milliwatts and the limit in watts would be off by 1000 here.
    if (device.power_watts && device.power_limit_watts &&
        *device.power_watts > *device.power_limit_watts * 1.25) {
        return false;
    }
    if (device.sm_clock_mhz && (*device.sm_clock_mhz < 0 || *device.sm_clock_mhz > 5000)) {
        return false;
    }
    if (device.energy_joules && *device.energy_joules < 0.0) { return false; }
    if (device.pcie_link_generation &&
        (*device.pcie_link_generation < 1 || *device.pcie_link_generation > 6)) {
        return false;
    }
    if (device.pcie_link_width && (*device.pcie_link_width < 1 || *device.pcie_link_width > 16)) {
        return false;
    }
    if (device.memory_used_bytes && device.memory_total_bytes &&
        *device.memory_used_bytes > *device.memory_total_bytes) {
        return false;
    }
    return true;
}

// Whether the operator was told about one specific device, by the index they asked for.
bool names_device(const std::vector<std::string>& report, const std::string& device) {
    for (const std::string& line : report) {
        if (line.find(device) != std::string::npos) { return true; }
    }
    return false;
}

} // namespace

int main() {
    int failures = 0;

    // The bus id is what pairs a CUDA index with an NVML device, and the two libraries spell one
    // slot differently: CUDA writes a four-digit domain in lower case, NVML an eight-digit domain in
    // upper case. Matching the strings instead of the four fields they encode pairs the wrong cards.
    failures += check(ninfer::bus_ids_match("0000:3b:00.0", "00000000:3B:00.0"),
                      "the two spellings of one PCI slot did not match");
    failures += check(ninfer::bus_ids_match("0000:01:00.0", "0000:1:00.0"),
                      "a padded bus number did not match the same number unpadded");
    failures += check(ninfer::bus_ids_match("00000000:3b:00.0", "0000:3B:00.0"),
                      "the wide and the narrow spelling of one slot did not match");
    failures += check(!ninfer::bus_ids_match("0000:3b:00.0", "0000:3c:00.0"),
                      "two different slots matched");
    failures += check(!ninfer::bus_ids_match("0000:3b:00.0", "0000:3b:00.1"),
                      "two functions of one slot matched");
    failures += check(!ninfer::bus_ids_match("0001:3b:00.0", "0000:3b:00.0"),
                      "two different domains matched");
    failures += check(!ninfer::bus_ids_match("", "0000:3b:00.0"),
                      "an id that was never read matched a real slot");
    failures += check(!ninfer::bus_ids_match("", ""),
                      "two ids that were never read matched each other");
    failures += check(!ninfer::bus_ids_match("0000:3b:00", "0000:3b:00.0"),
                      "an id without a function matched a complete one");
    failures += check(!ninfer::bus_ids_match("0000:3b:00.0", "nonsense"),
                      "a word matched a bus id");

    // The pairing resolve() does, tested on its own: match_slot takes the slots and one CUDA bus
    // id, so
    // the rules above hold once the comparison is inside the slot walk. The handles are tokens this
    // test makes up -- only their identity matters, and the list is deliberately in the other order
    // from the CUDA ids asked for, because the NVML order is not the CUDA order.
    const ninfer::NvmlSlot card_a{reinterpret_cast<void*>(1), "00000000:3B:00.0"};
    const ninfer::NvmlSlot card_b{reinterpret_cast<void*>(2), "00000000:3C:00.0"};
    const std::array<ninfer::NvmlSlot, 2> slots{card_b, card_a};
    failures += check(ninfer::match_slot(slots, "0000:3b:00.0") == card_a.device,
                      "the narrow lower-case spelling of a slot did not find its own device");
    failures += check(ninfer::match_slot(slots, "0000:3c:00.0") == card_b.device,
                      "a device found through the slot walk in the other order");
    failures += check(ninfer::match_slot(slots, "0000:3d:00.0") == nullptr,
                      "a bus id of no slot in the list matched anyway");
    failures += check(ninfer::match_slot(slots, "") == nullptr,
                      "the empty bus id a failed CUDA read leaves behind matched a slot");
    failures += check(ninfer::match_slot({}, "0000:3b:00.0") == nullptr,
                      "a host that enumerates no NVML slot still paired a CUDA index");
    // Two slots printing one bus id -- a driver that reports a card twice -- pair with the first,
    // so
    // the pairing does not move between runs.
    const std::array<ninfer::NvmlSlot, 2> twins{
        ninfer::NvmlSlot{reinterpret_cast<void*>(3), "00000000:3B:00.0"},
        ninfer::NvmlSlot{reinterpret_cast<void*>(4), "00000000:3B:00.0"},
    };
    failures += check(ninfer::match_slot(twins, "0000:3b:00.0") == twins[0].device,
                      "two slots spelling one bus id paired with a slot that moved");

    // The order the Engine chose is the order reported, and a device the driver refuses keeps its
    // slot: a panel has to be able to say which one is missing rather than show one fewer card.
    const std::vector<int> devices{0, 1};
    ninfer::GpuTelemetry gpu(devices);
    const std::vector<ninfer::DeviceTelemetry> readings = gpu.sample();
    failures += check(readings.size() == devices.size(), "one reading per requested device");
    if (readings.size() == 2) {
        failures += check(readings[0].index == 0 && readings[1].index == 1,
                          "the requested device order was changed");
        failures += check(plausible(readings[0]) && plausible(readings[1]),
                          "a device reading is out of range for any real device");
        const bool answered = !readings[0].name.empty() || readings[0].memory_total_bytes.has_value();
        failures += check(!answered || gpu.available(),
                          "a device answered without the driver being loaded");
        if (!gpu.available()) {
            failures += check(!readings[0].utilization_percent && !readings[0].memory_used_bytes &&
                                  !readings[0].temperature_celsius && !readings[0].power_watts,
                              "a host without the driver reported a device reading");
            failures += check(!gpu.report().empty(),
                              "a host without the driver said nothing about why");
        }
        // Energy is what the board has spent since the driver was reloaded and power is what it draws
        // this instant, so any card that has been up for longer than a second has spent more joules
        // than its current watts. NVML counts that counter in millijoules; reading it as microjoules
        // puts it a thousand times low and fails here. Only a real driver can show this, so a host
        // without one skips it rather than passing it vacuously.
        if (gpu.available()) {
            for (const ninfer::DeviceTelemetry& device : readings) {
                if (device.energy_joules && device.power_watts) {
                    failures += check(*device.energy_joules >= *device.power_watts,
                                      "the energy counter is below the instantaneous power, so one "
                                      "of the two units is wrong");
                }
            }
        }
    }
    // Handles resolve once, so the next tick costs only the driver calls.
    failures += check(gpu.sample().size() == readings.size(), "a second sample lost a device");

    // A device index this process does not have is still a device the operator asked about, and what
    // it is missing has to be said in the report rather than left as a blank card.
    const std::vector<int> unknown{63};
    ninfer::GpuTelemetry absent(unknown);
    const std::vector<ninfer::DeviceTelemetry> alone = absent.sample();
    failures += check(alone.size() == 1 && alone[0].index == 63,
                      "an unknown device index vanished from the report");
    failures += check(alone.size() == 1 && alone[0].name.empty() &&
                          !alone[0].utilization_percent && !alone[0].memory_used_bytes &&
                          !alone[0].memory_total_bytes && !alone[0].temperature_celsius &&
                          !alone[0].power_watts && !alone[0].power_limit_watts &&
                          !alone[0].energy_joules && !alone[0].pcie_link_generation &&
                          !alone[0].sm_clock_mhz,
                      "an unknown device index reported readings");
    failures += check(!absent.report().empty(),
                      "a device that could not be asked was not reported to the operator");
    if (absent.available()) {
        failures += check(names_device(absent.report(), "CUDA device 63"),
                          "the report did not name the device with no NVML handle");
    }

    // An index asked for twice is one device, not two identical cards on the panel, and an index that
    // is not one is not a device at all. Both are decided before NVML is asked anything, so they hold
    // on a host without a driver too.
    const std::vector<int> repeats{0, 0, 1};
    ninfer::GpuTelemetry twice(repeats);
    const std::vector<ninfer::DeviceTelemetry> repeated = twice.sample();
    failures += check(repeated.size() == 2 && repeated[0].index == 0 && repeated[1].index == 1,
                      "a repeated device index became a duplicate row");
    failures += check(names_device(twice.report(), "CUDA device 0"),
                      "the dropped duplicate index was not named in the report");

    const std::vector<int> impossible{-1, 0};
    ninfer::GpuTelemetry negative(impossible);
    const std::vector<ninfer::DeviceTelemetry> refused = negative.sample();
    failures += check(refused.size() == 1 && refused[0].index == 0,
                      "an index that is not a device became a row");
    failures += check(names_device(negative.report(), "CUDA device -1"),
                      "the index that is not a device was not named in the report");

    // The machine itself. CPU utilization is a difference between two reads, so the first sample
    // has no CPU figure to give; memory answers at once.
    ninfer::HostTelemetry host;
    const ninfer::HostTelemetrySample first = host.sample();
    failures += check(!first.cpu_utilization_percent.has_value(),
                      "the first host sample invented a CPU figure");
#if defined(__linux__)
    failures += check(first.memory_total_bytes.has_value() && *first.memory_total_bytes > 0,
                      "the host memory total was not read");
    failures += check(first.memory_used_bytes.has_value() && *first.memory_used_bytes > 0 &&
                          *first.memory_used_bytes < *first.memory_total_bytes,
                      "the host memory use is not between zero and the total");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const ninfer::HostTelemetrySample second = host.sample();
    failures += check(second.cpu_utilization_percent.has_value() &&
                          *second.cpu_utilization_percent >= 0.0 &&
                          *second.cpu_utilization_percent <= 100.0,
                      "the second host sample did not give a CPU percentage");
#endif

    if (failures != 0) { return 1; }
    std::cout << "device and host telemetry keep a missing reading missing\n";
    return 0;
}
