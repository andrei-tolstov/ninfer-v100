#pragma once

#include <httplib.h>

#include <string_view>

namespace ninfer::serve {

// Whether a path is the monitor page or one of its files. It says only which handler answers: the
// name under /monitor/ has to be one the build compiled in (webui.h), so there is no file below the
// path to resolve. requires_api_key's exemption is written against exactly this shape and the routes
// below answer exactly it, so both have to read one definition -- a route outside the exempt shape
// would ask the page for a key it never sends, and an exempt shape with no route would be a 404 an
// operator cannot tell from a firewall.
[[nodiscard]] bool is_monitor_path(std::string_view path) noexcept;

// Registers GET /monitor and GET /monitor/<file> on `listener`: the page and its files, compiled
// into every build from src/serve/monitor_web. HttpServer calls this for its main listener and, when
// --stats-port names one, for the pollers' listener; both answer the same files by the same rules.
void register_monitor_routes(httplib::Server& listener);

} // namespace ninfer::serve
