#include "serve/monitor_routes.h"

#include "serve/http_server.h"
#include "serve/webui.h"

#include <httplib.h>

#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

// The two shapes the monitor answers: the page itself, and one file under it. is_monitor_path, the
// route patterns below and the key exemption all read these, which is the point of putting this
// route in its own translation unit.
constexpr std::string_view kMonitorPage   = "/monitor";
constexpr std::string_view kMonitorPrefix = "/monitor/";

// What the monitor's answers say about themselves. The page is HTML the browser renders from this
// origin without any credential of its own, and it needs nothing but this build's own script and
// stylesheet and this origin's own /stats and /metrics -- so nothing else may run, be framed, be
// embedded or be loaded, and a file whose stored type disagrees with its label is never sniffed
// into another one. Both handlers set it, the 404s included: an error body this route answers with
// is HTML as well. The WebUI's routes (http_server.cpp) are untouched.
constexpr std::string_view kMonitorCsp =
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'";

void set_monitor_headers(httplib::Response& res) {
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("Content-Security-Policy", std::string(kMonitorCsp));
}

// GET /monitor. The page is compiled into every build, so a missing page means a tree without
// src/serve/monitor_web -- a broken build, not a configuration the operator chose.
void handle_monitor_page(const httplib::Request& req, httplib::Response& res) {
    set_monitor_headers(res);
    const WebUiAsset* page = find_monitor_asset("monitor.html", accepts_gzip(req));
    if (page == nullptr) {
        res.status = 404;
        return;
    }
    write_static_asset(req, res, *page);
}

// GET /monitor/<file>. The route's pattern is what keeps a slash and a dot-dot out of the name; the
// name then has to be one that was compiled in, so there is no path here to resolve.
void handle_monitor_asset(const httplib::Request& req, httplib::Response& res) {
    set_monitor_headers(res);
    const std::string name  = req.matches.size() > 1 ? std::string(req.matches[1]) : std::string();
    const WebUiAsset* asset = find_monitor_asset(name, accepts_gzip(req));
    if (asset == nullptr) {
        res.status = 404;
        return;
    }
    write_static_asset(req, res, *asset);
}

} // namespace

bool is_monitor_path(std::string_view path) noexcept {
    // The prefix and at least one character after it: "/monitor/" names no file, so it is neither a
    // route nor an exempt path.
    return path == kMonitorPage ||
           (path.size() > kMonitorPrefix.size() && path.starts_with(kMonitorPrefix));
}

void register_monitor_routes(httplib::Server& listener) {
    listener.Get("/monitor",
                 [](const httplib::Request& req, httplib::Response& res) {
                     handle_monitor_page(req, res);
                 });
    // Exactly one path segment, of the characters a file name of this tree uses. That pattern, and not
    // a check inside the handler, is what stops an encoded or literal traversal from naming a file: a
    // path with a separator in it never reaches a handler at all.
    listener.Get(R"(/monitor/([A-Za-z0-9._-]+))",
                 [](const httplib::Request& req, httplib::Response& res) {
                     handle_monitor_asset(req, res);
                 });
}

} // namespace ninfer::serve
