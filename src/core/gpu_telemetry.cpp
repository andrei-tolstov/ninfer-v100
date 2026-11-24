#include "core/gpu_telemetry.h"

#include <cuda_runtime_api.h>

#include <cstdio>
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
// gpu_clock_floor.cpp does it. Only nvmlInit_v2 and the identity queries are required; the power,
// energy and PCIe queries are looked up but may legitimately be missing from an older driver, in
// which case those fields stay empty.
using NvmlReturn = int;
using NvmlDevice = void*;
using InitFn     = NvmlReturn (*)();
using ShutdownFn = NvmlReturn (*)();
using ErrorFn    = const char* (*)(NvmlReturn);
using ByPciFn    = NvmlReturn (*)(const char*, NvmlDevice*);
using ByIndexFn  = NvmlReturn (*)(unsigned int, NvmlDevice*);
using NameFn     = NvmlReturn (*)(NvmlDevice, char*, unsigned int);
using UtilFn     = NvmlReturn (*)(NvmlDevice, struct NvmlUtilization*);
using MemoryFn   = NvmlReturn (*)(NvmlDevice, struct NvmlMemory*);
using TempFn     = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
using PowerFn    = NvmlReturn (*)(NvmlDevice, unsigned int*);
using EnergyFn   = NvmlReturn (*)(NvmlDevice, unsigned long long*);
using LinkFn     = NvmlReturn (*)(NvmlDevice, int*);
using ClockFn    = NvmlReturn (*)(NvmlDevice, int, unsigned int*);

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

constexpr NvmlReturn kNvmlSuccess         = 0;
constexpr int kNvmlTemperatureGpu         = 0;
constexpr int kNvmlClockSm                = 1;
constexpr unsigned int kNameBufferBytes   = 96;
constexpr int kPciBusIdBufferBytes         = 32;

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

} // namespace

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

    void* library       = nullptr;
    bool initialized    = false;
    InitFn init         = nullptr;
    ShutdownFn shutdown = nullptr;
    ErrorFn error_string = nullptr;
    ByPciFn by_pci      = nullptr;
    ByIndexFn by_index  = nullptr;
    NameFn name         = nullptr;
    UtilFn utilization  = nullptr;
    MemoryFn memory     = nullptr;
    TempFn temperature  = nullptr;
    PowerFn power       = nullptr;
    PowerFn power_limit = nullptr;
    EnergyFn energy     = nullptr;
    LinkFn pcie_generation = nullptr;
    LinkFn pcie_width      = nullptr;
    ClockFn clock            = nullptr;
};

namespace {

// Loads the driver's NVML and starts a session. A host without the driver, or without permission
// to talk to it, is a normal state for a CPU-only or containerized server: it returns nullptr and
// names the reason once, at startup.
std::shared_ptr<GpuTelemetry::Nvml> load_nvml(std::vector<std::string>& report) {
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
    nvml->by_pci        = load_symbol<ByPciFn>(library, "nvmlDeviceGetHandleByPciBusId_v2");
    nvml->by_index      = load_symbol<ByIndexFn>(library, "nvmlDeviceGetHandleByIndex_v2");
    nvml->name          = load_symbol<NameFn>(library, "nvmlDeviceGetName");
    nvml->utilization   = load_symbol<UtilFn>(library, "nvmlDeviceGetUtilizationRates");
    nvml->memory        = load_symbol<MemoryFn>(library, "nvmlDeviceGetMemoryInfo");
    nvml->temperature   = load_symbol<TempFn>(library, "nvmlDeviceGetTemperature");
    nvml->power         = load_symbol<PowerFn>(library, "nvmlDeviceGetPowerUsage");
    nvml->power_limit   = load_symbol<PowerFn>(library, "nvmlDeviceGetPowerManagementLimit");
    nvml->energy        = load_symbol<EnergyFn>(library, "nvmlDeviceGetTotalEnergyConsumption");
    nvml->pcie_generation = load_symbol<LinkFn>(library, "nvmlDeviceGetCurrPcieLinkGeneration");
    nvml->pcie_width      = load_symbol<LinkFn>(library, "nvmlDeviceGetCurrPcieLinkWidth");
    nvml->clock         = load_symbol<ClockFn>(library, "nvmlDeviceGetClockInfo");

    const bool required = nvml->init != nullptr && nvml->by_pci != nullptr && nvml->name != nullptr &&
                          nvml->utilization != nullptr && nvml->memory != nullptr;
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

} // namespace

GpuTelemetry::GpuTelemetry(std::span<const int> devices) {
    nvml_ = load_nvml(report_);
    if (nvml_ == nullptr) { return; }
    resolve(devices);
}

GpuTelemetry::~GpuTelemetry() = default;

void GpuTelemetry::resolve(std::span<const int> devices) {
    for (const int index : devices) {
        Handle handle;
        handle.index = index;
        char bus_id[kPciBusIdBufferBytes] = {};
        const cudaError_t bus             = cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), index);
        if (bus == cudaSuccess) {
            if (nvml_->by_pci(bus_id, &handle.device) != kNvmlSuccess) { handle.device = nullptr; }
        }
        // A bus id CUDA cannot read, or an NVML that does not know that bus, is still usually the
        // device at the same index; the CUDA and NVML orders agree unless the operator reordered
        // with CUDA_DEVICE_ORDER, and a wrong handle is worse than no handle only when the label
        // says which device it is.
        if (handle.device == nullptr && nvml_->by_index != nullptr && index >= 0) {
            if (nvml_->by_index(static_cast<unsigned int>(index), &handle.device) != kNvmlSuccess) {
                handle.device = nullptr;
            }
        }
        if (handle.device == nullptr) {
            report_.push_back("device telemetry: CUDA device " + std::to_string(index) +
                              " has no NVML handle, so the monitor leaves it out");
        } else if (nvml_->name != nullptr) {
            char name[kNameBufferBytes] = {};
            if (nvml_->name(handle.device, name, kNameBufferBytes) == kNvmlSuccess) {
                handle.name = name;
            }
        }
        handles_.push_back(std::move(handle));
    }
}

std::vector<DeviceTelemetry> GpuTelemetry::sample() const {
    std::vector<DeviceTelemetry> samples;
    samples.reserve(handles_.empty() ? 1 : handles_.size());
    if (handles_.empty()) {
        // No device was resolved: report the absence as empty rather than as an idle device.
        samples.emplace_back();
        return samples;
    }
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
        if (nvml_->power_limit != nullptr) {
            unsigned int milliwatts = 0;
            if (nvml_->power_limit(handle.device, &milliwatts) == kNvmlSuccess) {
                sample.power_limit_watts = static_cast<double>(milliwatts) / 1000.0;
            }
        }
        // NVML counts board energy in microjoules since the driver loaded; joules are what a
        // dashboard integrates and what the Prometheus series name says.
        if (nvml_->energy != nullptr) {
            unsigned long long microjoules = 0;
            if (nvml_->energy(handle.device, &microjoules) == kNvmlSuccess) {
                sample.energy_joules = static_cast<double>(microjoules) / 1e6;
            }
        }
        if (nvml_->pcie_generation != nullptr) {
            int generation = 0;
            if (nvml_->pcie_generation(handle.device, &generation) == kNvmlSuccess && generation > 0) {
                sample.pcie_link_generation = generation;
            }
        }
        if (nvml_->pcie_width != nullptr) {
            int width = 0;
            if (nvml_->pcie_width(handle.device, &width) == kNvmlSuccess && width > 0) {
                sample.pcie_link_width = width;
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
