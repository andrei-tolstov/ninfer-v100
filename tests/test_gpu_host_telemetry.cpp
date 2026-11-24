#include "core/gpu_telemetry.h"
#include "core/host_telemetry.h"

#include <chrono>
#include <cstdint>
#include <iostream>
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

} // namespace

int main() {
    int failures = 0;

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
    }
    // Handles resolve once, so the next tick costs only the driver calls.
    failures += check(gpu.sample().size() == readings.size(), "a second sample lost a device");

    // A device index this process does not have is still a device the operator asked about.
    const std::vector<int> unknown{63};
    ninfer::GpuTelemetry absent(unknown);
    const std::vector<ninfer::DeviceTelemetry> alone = absent.sample();
    failures += check(alone.size() == 1 && alone[0].index == 63,
                      "an unknown device index vanished from the report");
    failures += check(alone.size() == 1 && !alone[0].memory_total_bytes.has_value() &&
                          alone[0].name.empty(),
                      "an unknown device index reported readings");
    failures += check(!absent.report().empty(),
                      "a device that could not be asked was not reported to the operator");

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
