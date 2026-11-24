#pragma once

// Static files compiled into ninfer-serve: the monitor page always, a WebUI only when the build names
// one with -DNINFER_WEBUI_DIR. One generated translation unit per directory, so the two sets never
// share a name; a build without a WebUI answers no WebUI route.

#include <cstddef>
#include <span>
#include <string_view>

namespace ninfer::serve {

struct WebUiAsset {
    std::string_view path;         // relative to the WebUI root, "index.html" for the entry page
    std::string_view content_type; // of the file as served, after any Content-Encoding is removed
    std::string_view encoding;     // "gzip" for a precompressed file, empty otherwise
    std::string_view etag;
    std::span<const unsigned char> bytes;
};

[[nodiscard]] std::span<const WebUiAsset> webui_assets() noexcept;

// The file served for `path` (without its leading '/'). A precompressed copy is preferred when the
// client accepts gzip, and is the fallback when it is the only copy.
[[nodiscard]] const WebUiAsset* find_webui_asset(std::string_view path, bool accepts_gzip) noexcept;

// The monitor page and its files, from src/serve/monitor_web, compiled into every build: the server
// documents GET /monitor as how its state is read, so an option that could remove it would make that
// sentence a lie. Same shape as the WebUI assets, with monitor.html as its entry.
[[nodiscard]] std::span<const WebUiAsset> monitor_assets() noexcept;
[[nodiscard]] const WebUiAsset* find_monitor_asset(std::string_view path,
                                                   bool accepts_gzip) noexcept;

} // namespace ninfer::serve
