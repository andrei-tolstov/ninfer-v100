#include "core/gpu_telemetry.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace ninfer {
namespace {

// The entry points and structures this needs, declared from NVML's stable C ABI the way
// gpu_clock_floor.cpp does it. The session, the identity queries and the walk that pairs a CUDA
// index with an NVML device are required; the power, energy and PCIe queries are looked up but may
// legitimately be missing from an older driver, in which case those fields stay empty.
using NvmlReturn = int;
using NvmlDevice = void*;
using InitFn     = NvmlReturn (*)();
using ShutdownFn = NvmlReturn (*)();
using ErrorFn    = const char* (*)(NvmlReturn);
using ByIndexFn  = NvmlReturn (*)(unsigned int, NvmlDevice*);
using CountFn      = NvmlReturn (*)(unsigned int*);
using PciInfoFn  = NvmlReturn (*)(NvmlDevice, struct NvmlPciInfo*);
using NameFn     = NvmlReturn (*)(NvmlDevice, char*, unsigned int);
using UtilFn     = NvmlReturn (*)(NvmlDevice, struct NvmlUtilization*);
using MemoryFn   = NvmlReturn (*)(NvmlDevice, struct NvmlMemory*);
using TempFn     = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
using PowerFn    = NvmlReturn (*)(NvmlDevice, unsigned int*);
using EnergyFn   = NvmlReturn (*)(NvmlDevice, unsigned long long*);
using LinkFn     = NvmlReturn (*)(NvmlDevice, unsigned int*);
using ClockFn    = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
using TrafficFn  = NvmlReturn (*)(NvmlDevice, unsigned int, unsigned int*);

constexpr NvmlReturn kNvmlSuccess       = 0;
constexpr int kNvmlTemperatureGpu       = 0;
constexpr int kNvmlClockSm              = 1;
// nvmlPcieUtilCounter_t: which direction of the link to count, as the card sees it.
constexpr unsigned int kNvmlPcieCounterTx = 0;
constexpr unsigned int kNvmlPcieCounterRx = 1;
constexpr unsigned int kNameBufferBytes = 96;
// NVML's own buffer sizes for a PCI bus id: the wide spelling nvmlDeviceGetPciInfo_v3 writes and
// the legacy one that shares the record. cudaDeviceGetPCIBusId asks for the same width.
constexpr int kPciBusIdBufferBytes = 32;
constexpr int kPciBusIdLegacyBytes = 16;

struct NvmlUtilization {
    unsigned int gpu;
    unsigned int memory;
};

// NVML's v1 memory record: the total, the free and the used bytes of the whole device, not of one
// process. Reading only the used field is why the free field is not named.
struct NvmlMemory {
    unsigned long long total;
    unsigned long long unused;
    unsigned long long used;
};

// nvmlPciInfo_t as nvml.h declares it and nvmlDeviceGetPciInfo_v3 leaves it: the legacy bus id, the
// numeric identity -- domain, bus, device, the combined vendor/device id and the subsystem id, with
// no
// function field, since that part reaches the driver inside the bus ids -- and the wide bus id.
// Only
// the wide bus id is read, but the record has to be the size and shape the driver writes into or
// the
// answer lands in the wrong field.
struct NvmlPciInfo {
    char bus_id_legacy[kPciBusIdLegacyBytes];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pci_device_id;
    unsigned int pci_subsystem_id;
    char bus_id[kPciBusIdBufferBytes];
};
static_assert(sizeof(NvmlPciInfo) == 68 && offsetof(NvmlPciInfo, bus_id) == 36,
              "NvmlPciInfo has to stay the record nvml.h's nvmlPciInfo_t describes");

const char* symbol_source(void* library, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<const char*>(
        GetProcAddress(static_cast<HMODULE>(library), name));
#else
    return reinterpret_cast<const char*>(dlsym(library, name));
#endif
}

template <typename Fn>
Fn load_symbol(void* library, const char* name) {
    return reinterpret_cast<Fn>(symbol_source(library, name));
}

// One field of a PCI bus id: a small hexadecimal number whose leading zeros only record how wide
// the printer padded the field, so they carry no identity.
bool parse_bus_id_field(std::string_view field, unsigned int& value) noexcept {
    if (field.empty() || field.size() > 8) { return false; }
    value = 0;
    for (const char character : field) {
        unsigned int digit = 0;
        if (character >= '0' && character <= '9') { digit = static_cast<unsigned int>(character - '0'); }
        else if (character >= 'a' && character <= 'f') { digit = static_cast<unsigned int>(character - 'a') + 10u; }
        else if (character >= 'A' && character <= 'F') { digit = static_cast<unsigned int>(character - 'A') + 10u; }
        else { return false; }
        value = value * 16u + digit;
    }
    return true;
}

// domain:bus:device.function as four numbers. Anything the separators do not divide that way, or a
// field that is not hexadecimal, is not a bus id; a stray separator is left inside a field and the
// parse refuses it there.
bool split_bus_id(std::string_view bus_id, std::array<unsigned int, 4>& fields) noexcept {
    const auto first = bus_id.find(':');
    if (first == std::string_view::npos) { return false; }
    const auto second = bus_id.find(':', first + 1);
    if (second == std::string_view::npos) { return false; }
    const auto dot = bus_id.find('.', second + 1);
    if (dot == std::string_view::npos) { return false; }
    return parse_bus_id_field(bus_id.substr(0, first), fields[0]) &&
           parse_bus_id_field(bus_id.substr(first + 1, second - first - 1), fields[1]) &&
           parse_bus_id_field(bus_id.substr(second + 1, dot - second - 1), fields[2]) &&
           parse_bus_id_field(bus_id.substr(dot + 1), fields[3]);
}

} // namespace

bool bus_ids_match(std::string_view cuda_bus_id, std::string_view nvml_bus_id) noexcept {
    std::array<unsigned int, 4> cuda{};
    std::array<unsigned int, 4> nvml{};
    if (!split_bus_id(cuda_bus_id, cuda) || !split_bus_id(nvml_bus_id, nvml)) { return false; }
    return cuda == nvml;
}

void* match_slot(std::span<const NvmlSlot> slots, std::string_view cuda_bus_id) noexcept {
    for (const NvmlSlot& slot : slots) {
        if (bus_ids_match(cuda_bus_id, slot.bus_id)) { return slot.device; }
    }
    return nullptr;
}

std::optional<double> pcie_link_bytes_per_second(const int generation, const int width) noexcept {
    // The line rate per lane is not a doubling from generation 1: the generations are 2.5, 5, 8, 16, 32
    // and 64 GT/s, the jump to generation 3 being a step of 8/5 rather than a shift. Only from
    // generation 3 does doubling resume, which is why the rates are named rather than computed.
    // What reaches the payload of that line rate is 8/10 through generation 2 (8b/10b) and 128/130
    // from generation 3 (128b/130b).
    constexpr double kGatransfersPerLane[] = {2.5, 5.0, 8.0, 16.0, 32.0, 64.0};
    if (generation < 1 || generation > 6 || width < 1 || width > 16) { return std::nullopt; }
    const double per_lane_gatransfers =
        kGatransfersPerLane[static_cast<std::size_t>(generation - 1)];
    const double carried              = generation <= 2 ? 0.8 : 128.0 / 130.0;
    return per_lane_gatransfers * 1.0e9 / 8.0 * carried * static_cast<double>(width);
}

struct GpuTelemetry::Nvml {
    ~Nvml() {
        if (initialized && shutdown != nullptr) { shutdown(); }
#if defined(_WIN32)
        if (library != nullptr) { FreeLibrary(static_cast<HMODULE>(library)); }
#else
        if (library != nullptr) { dlclose(library); }
#endif
    }

    [[nodiscard]] std::string describe(NvmlReturn result) const {
        const char* text = error_string != nullptr ? error_string(result) : nullptr;
        return text != nullptr ? text : "NVML error " + std::to_string(result);
    }

    void* library        = nullptr;
    bool initialized     = false;
    InitFn init          = nullptr;
    ShutdownFn shutdown  = nullptr;
    ErrorFn error_string = nullptr;
    ByIndexFn by_index   = nullptr;
    CountFn count          = nullptr;
    PciInfoFn pci_info   = nullptr;
    NameFn name          = nullptr;
    UtilFn utilization   = nullptr;
    MemoryFn memory      = nullptr;
    TempFn temperature   = nullptr;
    PowerFn power        = nullptr;
    PowerFn power_limit  = nullptr;
    EnergyFn energy      = nullptr;
    LinkFn pcie_generation = nullptr;
    LinkFn pcie_width      = nullptr;
    TrafficFn pcie_traffic   = nullptr;
    ClockFn clock            = nullptr;
};

// Loads the driver's NVML and starts a session. A host without the driver, or without permission
// to talk to it, is a normal state for a CPU-only or containerized server: it returns nullptr and
// names the reason once, at startup.
std::shared_ptr<GpuTelemetry::Nvml> GpuTelemetry::load_nvml(std::vector<std::string>& report) {
    auto nvml = std::make_shared<GpuTelemetry::Nvml>();
#if defined(_WIN32)
    void* library = GetModuleHandleW(L"nvml.dll");
    if (library == nullptr) {
        library = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (library == nullptr) {
        wchar_t root[MAX_PATH] = {};
        if (GetEnvironmentVariableW(L"SystemRoot", root, MAX_PATH) > 0) {
            const std::wstring path = std::wstring(root) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
            library = LoadLibraryW(path.c_str());
        }
    }
#else
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) { library = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL); }
#endif
    if (library == nullptr) {
        report.push_back("device telemetry: the NVML library is not present, so the monitor reports "
                         "no GPU values");
        return nullptr;
    }
    nvml->library       = library;
    nvml->init          = load_symbol<InitFn>(library, "nvmlInit_v2");
    nvml->shutdown      = load_symbol<ShutdownFn>(library, "nvmlShutdown");
    nvml->error_string  = load_symbol<ErrorFn>(library, "nvmlErrorString");
    nvml->by_index      = load_symbol<ByIndexFn>(library, "nvmlDeviceGetHandleByIndex_v2");
    // Not required: an older driver without the count symbol is answered by the walk below stopping
    // where by_index does, which is what a driver that cannot count is left with anyway.
    nvml->count         = load_symbol<CountFn>(library, "nvmlDeviceGetCount_v2");
    nvml->pci_info      = load_symbol<PciInfoFn>(library, "nvmlDeviceGetPciInfo_v3");
    nvml->name          = load_symbol<NameFn>(library, "nvmlDeviceGetName");
    nvml->utilization   = load_symbol<UtilFn>(library, "nvmlDeviceGetUtilizationRates");
    nvml->memory        = load_symbol<MemoryFn>(library, "nvmlDeviceGetMemoryInfo");
    nvml->temperature   = load_symbol<TempFn>(library, "nvmlDeviceGetTemperature");
    nvml->power         = load_symbol<PowerFn>(library, "nvmlDeviceGetPowerUsage");
    nvml->power_limit   = load_symbol<PowerFn>(library, "nvmlDeviceGetEnforcedPowerLimit");
    nvml->energy        = load_symbol<EnergyFn>(library, "nvmlDeviceGetTotalEnergyConsumption");
    nvml->pcie_generation = load_symbol<LinkFn>(library, "nvmlDeviceGetCurrPcieLinkGeneration");
    nvml->pcie_width      = load_symbol<LinkFn>(library, "nvmlDeviceGetCurrPcieLinkWidth");
    nvml->pcie_traffic    = load_symbol<TrafficFn>(library, "nvmlDeviceGetPcieThroughput");
    nvml->clock         = load_symbol<ClockFn>(library, "nvmlDeviceGetClockInfo");

    // The session, the shutdown and the walk that names each device are what every reading depends
    // on: without by_index and pci_info there is no way to say which NVML device a CUDA index is,
    // and a panel that guessed would show one card's temperature under another card's name.
    const bool required = nvml->init != nullptr && nvml->shutdown != nullptr &&
                          nvml->by_index != nullptr && nvml->pci_info != nullptr &&
                          nvml->name != nullptr && nvml->utilization != nullptr &&
                          nvml->memory != nullptr;
    if (!required) {
        report.push_back("device telemetry: the NVML library is older than this build expects, so "
                         "the monitor reports no GPU values");
        return nullptr;
    }
    if (const NvmlReturn result = nvml->init(); result != kNvmlSuccess) {
        report.push_back("device telemetry: NVML refused to start (" + nvml->describe(result) +
                         "), so the monitor reports no GPU values");
        return nullptr;
    }
    nvml->initialized = true;
    return nvml;
}

GpuTelemetry::GpuTelemetry(std::span<const int> devices) {
    // One row per device asked for: an index named twice would put the same card on the panel
    // twice, and a negative index is not a device at all. Either way the operator is told which
    // index was dropped instead of wondering why a row is missing.
    std::vector<int> wanted;
    wanted.reserve(devices.size());
    for (const int index : devices) {
        if (index < 0) {
            report_.push_back("device telemetry: CUDA device " + std::to_string(index) +
                              " is not a device index, so the monitor leaves it out");
            continue;
        }
        if (std::find(wanted.begin(), wanted.end(), index) != wanted.end()) {
            report_.push_back("device telemetry: CUDA device " + std::to_string(index) +
                              " was asked for more than once, so the monitor reports it once");
            continue;
        }
        wanted.push_back(index);
    }

    nvml_ = load_nvml(report_);
    if (nvml_ == nullptr) {
        handles_.reserve(wanted.size());
        for (const int index : wanted) { handles_.push_back(Handle{index, nullptr, {}}); }
        return;
    }
    resolve(wanted);
}

GpuTelemetry::~GpuTelemetry() = default;

void GpuTelemetry::resolve(std::span<const int> devices) {
    // NVML numbers its devices in the driver's order, CUDA in the order this process chose, and
    // CUDA_DEVICE_ORDER or the runtime's own sorting moves a device between the two without moving
    // its slot on the bus. A PCI bus id is the one name both sides print for the same slot, so NVML
    // is walked once here and each CUDA index keeps the NVML device with the matching bus id -- the
    // matching itself is match_slot, above. Assuming the two numbers are equal would silently
    // report
    // the wrong card.
    std::vector<NvmlSlot> slots;
    // Where the driver has nvmlDeviceGetCount_v2, it says how far the walk can reach; without the
    // symbol the walk stops where by_index refuses a slot, which is all an older driver answers.
    unsigned int slot_count = 0;
    const bool counted = nvml_->count != nullptr && nvml_->count(&slot_count) == kNvmlSuccess;
    for (unsigned int slot_number = 0; !counted || slot_number < slot_count; ++slot_number) {
        NvmlDevice device = nullptr;
        if (nvml_->by_index(slot_number, &device) != kNvmlSuccess) { break; }
        NvmlPciInfo pci{};
        if (nvml_->pci_info(device, &pci) != kNvmlSuccess) { continue; }
        slots.push_back(NvmlSlot{device, pci.bus_id});
    }

    for (const int index : devices) {
        Handle handle;
        handle.index = index;
        char bus_id[kPciBusIdBufferBytes] = {};
        if (cudaDeviceGetPCIBusId(bus_id, kPciBusIdBufferBytes, index) == cudaSuccess) {
            handle.device = match_slot(slots, bus_id);
        }
        // The row stays with only its index filled in: a panel that drew one fewer card could not
        // say
        // which device the driver refused, and an unnamed row is what tells the operator to look.
        if (handle.device == nullptr) {
            report_.push_back("device telemetry: CUDA device " + std::to_string(index) +
                              " has no matching NVML handle, so its row shows no readings");
        } else {
            char name[kNameBufferBytes] = {};
            if (nvml_->name(handle.device, name, kNameBufferBytes) == kNvmlSuccess) {
                handle.name = name;
            } else {
                report_.push_back("device telemetry: CUDA device " + std::to_string(index) +
                                  " answered for no device name, so its row is unnamed");
            }
        }
        handles_.push_back(std::move(handle));
    }
}

std::vector<DeviceTelemetry> GpuTelemetry::sample() const {
    std::vector<DeviceTelemetry> samples;
    samples.reserve(handles_.size());
    for (const Handle& handle : handles_) {
        DeviceTelemetry sample;
        sample.index = handle.index;
        sample.name  = handle.name;
        if (handle.device == nullptr || nvml_ == nullptr) {
            samples.push_back(std::move(sample));
            continue;
        }
        if (nvml_->utilization != nullptr) {
            NvmlUtilization rates{};
            if (nvml_->utilization(handle.device, &rates) == kNvmlSuccess) {
                sample.utilization_percent = static_cast<double>(rates.gpu);
            }
        }
        if (nvml_->memory != nullptr) {
            NvmlMemory memory{};
            if (nvml_->memory(handle.device, &memory) == kNvmlSuccess) {
                sample.memory_used_bytes  = memory.used;
                sample.memory_total_bytes = memory.total;
            }
        }
        if (nvml_->temperature != nullptr) {
            unsigned int celsius = 0;
            if (nvml_->temperature(handle.device, kNvmlTemperatureGpu, &celsius) == kNvmlSuccess) {
                sample.temperature_celsius = static_cast<double>(celsius);
            }
        }
        if (nvml_->power != nullptr) {
            unsigned int milliwatts = 0;
            if (nvml_->power(handle.device, &milliwatts) == kNvmlSuccess) {
                sample.power_watts = static_cast<double>(milliwatts) / 1000.0;
            }
        }
        // The limit the driver actually holds the board to -- the user limit narrowed by the
        // thermal and locked limits -- is what a percent-of-limit bar has to be measured against.
        if (nvml_->power_limit != nullptr) {
            unsigned int milliwatts = 0;
            if (nvml_->power_limit(handle.device, &milliwatts) == kNvmlSuccess) {
                sample.power_limit_watts = static_cast<double>(milliwatts) / 1000.0;
            }
        }
        // nvmlDeviceGetTotalEnergyConsumption counts millijoules since the driver was last
        // reloaded, not microseconds, so a joule is a thousand of them. Getting this wrong moves
        // the counter by 1000x, and the same call's power reading then looks a thousand times
        // bigger than the energy accumulated over hours of uptime.
        if (nvml_->energy != nullptr) {
            unsigned long long millijoules = 0;
            if (nvml_->energy(handle.device, &millijoules) == kNvmlSuccess) {
                sample.energy_joules = static_cast<double>(millijoules) / 1000.0;
            }
        }
        if (nvml_->pcie_generation != nullptr) {
            unsigned int generation = 0;
            if (nvml_->pcie_generation(handle.device, &generation) == kNvmlSuccess && generation > 0) {
                sample.pcie_link_generation = static_cast<int>(generation);
            }
        }
        if (nvml_->pcie_width != nullptr) {
            unsigned int width = 0;
            if (nvml_->pcie_width(handle.device, &width) == kNvmlSuccess && width > 0) {
                sample.pcie_link_width = static_cast<int>(width);
            }
        }
        // nvmlDeviceGetPcieThroughput answers with KB/s counted over a 20 ms window of the link, one
        // direction per call: tx is what the card sent, rx what it received. NVML's KB is 1000 bytes,
        // so the fields stay bytes per second like every other byte count here. The counter is missing
        // on some drivers and refused under a vGPU, which leaves both directions empty.
        if (nvml_->pcie_traffic != nullptr) {
            unsigned int kilobytes = 0;
            const NvmlReturn sent =
                nvml_->pcie_traffic(handle.device, kNvmlPcieCounterTx, &kilobytes);
            if (sent == kNvmlSuccess) {
                sample.pcie_tx_bytes_per_second = static_cast<double>(kilobytes) * 1000.0;
            }
            kilobytes = 0;
            const NvmlReturn received =
                nvml_->pcie_traffic(handle.device, kNvmlPcieCounterRx, &kilobytes);
            if (received == kNvmlSuccess) {
                sample.pcie_rx_bytes_per_second = static_cast<double>(kilobytes) * 1000.0;
            }
        }
        // Traffic alone does not say whether the bus is tight: 2 GB/s saturates a gen 3 x8 link and
        // is idle on a gen 5 x16. The share is therefore taken against the link this same tick
        // reported being trained to, and it is the busier direction that is reported -- the two run
        // on their own capacity each, so the busier one is what a reader asks about and the share
        // cannot pass 100 while the counters and the trained link agree.
        if (sample.pcie_tx_bytes_per_second.has_value() ||
            sample.pcie_rx_bytes_per_second.has_value()) {
            const double busiest =
                std::max(sample.pcie_tx_bytes_per_second.value_or(0.0),
                         sample.pcie_rx_bytes_per_second.value_or(0.0));
            if (sample.pcie_link_generation.has_value() && sample.pcie_link_width.has_value()) {
                const std::optional<double> capacity = pcie_link_bytes_per_second(
                    *sample.pcie_link_generation, *sample.pcie_link_width);
                if (capacity.has_value() && *capacity > 0.0) {
                    sample.pcie_utilization_percent = busiest / *capacity * 100.0;
                }
            }
        }
        if (nvml_->clock != nullptr) {
            unsigned int mhz = 0;
            if (nvml_->clock(handle.device, kNvmlClockSm, &mhz) == kNvmlSuccess && mhz > 0) {
                sample.sm_clock_mhz = static_cast<int>(mhz);
            }
        }
        samples.push_back(std::move(sample));
    }
    return samples;
}

} // namespace ninfer
