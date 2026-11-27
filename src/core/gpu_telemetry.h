#pragma once

// What the graphics devices report about themselves: utilization, memory, temperature, power,
// board energy, and the PCIe link with the traffic crossing it. NVML belongs to the driver and is loaded at run time, the same
// route gpu_clock_floor.cpp takes, so the build needs no NVML headers and a host without the
// driver still starts and simply reports nothing. A field NVML does not answer for -- an older
// driver, a device it will not talk to, a board without an energy counter -- stays empty instead
// of becoming zero, because a dashboard reading zero would show a device at rest.
//
// Units are SI: bytes, watts, joules, Celsius. Converting to MiB or a percent of the power limit is
// the reporter's job, not the reader's.

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

struct DeviceTelemetry {
    int index = -1;
    std::string name;
    std::optional<double> utilization_percent;
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<std::uint64_t> memory_total_bytes;
    std::optional<double> temperature_celsius;
    std::optional<double> power_watts;
    std::optional<double> power_limit_watts;
    std::optional<double> energy_joules;
    std::optional<int> pcie_link_generation;
    std::optional<int> pcie_link_width;
    // What the driver counted on that link since the previous ask: bytes per second in each
    // direction, from the card's side -- tx leaves it, rx arrives at it. The driver samples the link
    // for 20 ms per read, so this is what the bus was doing when the tick asked, not the average of
    // the second around it.
    std::optional<double> pcie_tx_bytes_per_second;
    std::optional<double> pcie_rx_bytes_per_second;
    // That traffic against what the negotiated link carries in one direction: the busier of the two
    // directions as a percent of pcie_link_bytes_per_second(). Empty when the driver counted nothing
    // or named no link to measure the traffic against; a card at rest still answers 0.
    std::optional<double> pcie_utilization_percent;
    std::optional<int> sm_clock_mhz;
};

// What one direction of a PCIe link of that generation and width can carry, in bytes per second: the
// encoded line rate of one lane -- 2.5 GT/s at generation 1, 5 at generation 2, 8 at generation 3 and
// doubling from there, carried 8b/10b through generation 2 and 128b/130b from generation 3 -- times the
// number of lanes. The link is full
// duplex, so this is what each direction gets on its own, and it is what the traffic counters above
// are a share of. Empty for a generation or width this table does not name: a guessed denominator
// would print a utilization the link does not have. Generation 6 adds forward error correction below
// the encoding applied here, so its figure is a line rate rather than a goodput.
[[nodiscard]] std::optional<double> pcie_link_bytes_per_second(int generation, int width) noexcept;

// The two spellings one PCI slot gets from the two libraries, compared as what they mean. CUDA
// prints the bus id of cudaDeviceGetPCIBusId as "0000:3b:00.0" and NVML prints
// nvmlPciInfo_t::busId as "00000000:3B:00.0": same slot, different case and different field
// widths. So the comparison is per field -- domain, bus, device and function -- once the case and
// the leading zeros that only say how wide the printer padded are dropped. An id that does not
// parse, the empty id a failed read leaves behind, matches nothing: half a bus id must not pick a
// device out of the pool.
[[nodiscard]] bool bus_ids_match(std::string_view cuda_bus_id, std::string_view nvml_bus_id) noexcept;

// One NVML slot: the device handle the driver answers for, and the wide bus id it prints for it.
// The handle is an opaque token to this code, so a test can name a slot with a token of its own.
struct NvmlSlot {
    void* device = nullptr;
    std::string bus_id;
};

// The slot whose bus id names the same PCI slot as cuda_bus_id, or nullptr when none does -- the
// first such slot when two spell one slot, since a card cannot be in two NVML slots at once. This
// is
// the whole CUDA-to-NVML pairing decision, with no driver and no CUDA call inside it, which is what
// lets the pairing be tested on a host with neither.
[[nodiscard]] void* match_slot(std::span<const NvmlSlot> slots,
                               std::string_view cuda_bus_id) noexcept;

// One NVML session over the devices a process runs on. Handles resolve once, in the constructor,
// by matching each CUDA device's PCI bus id against the devices NVML enumerates, so the CUDA order
// the Engine chose stays the order reported and a sample costs nothing but NVML calls. A repeated
// or impossible index is dropped there rather than reported twice, and a device whose slot NVML does
// not name stays a slot with no readings. Call sample() from one thread: the handles are used
// without a lock, and its only caller is the serve telemetry sampler.
class GpuTelemetry {
public:
    // Never throws. Without NVML the object stays unavailable and sample() returns one entry per
    // accepted index with only that index filled in. The accepted indices are the requested ones
    // without the negatives and without repeats, and every index it dropped is named in report().
    explicit GpuTelemetry(std::span<const int> devices);
    ~GpuTelemetry();

    GpuTelemetry(const GpuTelemetry&)            = delete;
    GpuTelemetry& operator=(const GpuTelemetry&) = delete;

    [[nodiscard]] bool available() const noexcept { return nvml_ != nullptr; }
    // One line per device that could not be asked about, empty when every device answers. Printed at
    // startup, because a panel that silently omits a GPU is indistinguishable from a host without
    // one.
    [[nodiscard]] const std::vector<std::string>& report() const noexcept { return report_; }
    [[nodiscard]] std::vector<DeviceTelemetry> sample() const;

private:
    struct Nvml;
    struct Handle {
        int index    = -1;
        void* device = nullptr;
        std::string name;
    };

    static std::shared_ptr<Nvml> load_nvml(std::vector<std::string>& report);
    void resolve(std::span<const int> devices);

    std::shared_ptr<Nvml> nvml_;
    std::vector<Handle> handles_;
    std::vector<std::string> report_;
};

} // namespace ninfer
