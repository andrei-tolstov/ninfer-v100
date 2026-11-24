#include "serve/webui.h"

#include <iostream>
#include <string>
#include <string_view>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string text(const WebUiAsset& asset) {
    return std::string(asset.bytes.begin(), asset.bytes.end());
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.substr(0, prefix.size()) == prefix;
}

} // namespace

int main() {
    int failures = 0;

    // The monitor page is in every build, so a build without it is a broken tree rather than a
    // configuration: GET /monitor would answer 404 while the documentation still offers it.
    failures += check(!monitor_assets().empty(),
                      "the monitor page was not compiled into this build");
    const WebUiAsset* page   = find_monitor_asset("monitor.html", false);
    const WebUiAsset* script = find_monitor_asset("monitor.js", false);
    const WebUiAsset* style  = find_monitor_asset("monitor.css", false);
    failures += check(page != nullptr && script != nullptr && style != nullptr,
                      "a monitor file is missing from the build");

    if (page != nullptr) {
        failures += check(starts_with(page->content_type, "text/html"),
                          "the monitor page is not served as HTML");
        // No library, no font, no remote asset: the server is the only thing the page can reach, so
        // it still draws when the machine it runs on has no route out.
        failures += check(text(*page).find("://") == std::string::npos,
                          "the monitor page reaches out past the server");
        failures += check(!page->etag.empty() && !page->bytes.empty(),
                          "the monitor page has no bytes or no etag to revalidate against");
    }
    if (style != nullptr) {
        failures += check(starts_with(style->content_type, "text/css"),
                          "the monitor stylesheet is not served as CSS");
    }
    if (script != nullptr) {
        failures += check(starts_with(script->content_type, "text/javascript"),
                          "the monitor script is not served as JavaScript");
        const std::string body = text(*script);
        // The page builds its DOM from nodes and text. Handing a server response to innerHTML would
        // let a device name or an error type, both of which a caller can influence, run as markup in
        // a page that is readable without an API key.
        failures += check(body.find("innerHTML") == std::string::npos &&
                              body.find("outerHTML") == std::string::npos &&
                              body.find("document.write") == std::string::npos &&
                              body.find("eval(") == std::string::npos,
                          "the monitor script writes markup instead of building nodes");
        std::string without_svg_ns = body;
        const std::string svg_ns   = "http://www.w3.org/2000/svg";
        for (std::size_t pos = without_svg_ns.find(svg_ns); pos != std::string::npos;
             pos             = without_svg_ns.find(svg_ns, pos)) {
            without_svg_ns.erase(pos, svg_ns.size());
        }
        failures += check(body.find("src=") == std::string::npos &&
                              without_svg_ns.find("://") == std::string::npos,
                          "the monitor script loads something from outside the server");
        // The shapes are drawn by the page, so a build cannot carry a chart library in it.
        failures += check(body.find("<svg") == std::string::npos &&
                              body.find("canvas") == std::string::npos,
                          "the monitor script carries markup or a canvas instead of drawing");
    }

    // The lookup is a table of compiled-in names, not a path: there is nothing here to traverse, and
    // a name that is not one of the files the build embedded has no answer.
    failures += check(find_monitor_asset("..", false) == nullptr &&
                          find_monitor_asset("../monitor.html", false) == nullptr &&
                          find_monitor_asset("monitor.html/../../x", false) == nullptr &&
                          find_monitor_asset("", false) == nullptr &&
                          find_monitor_asset("monitor.js.gz", false) == nullptr,
                      "an asset lookup accepted a path instead of a compiled-in name");

    if (failures != 0) { return 1; }
    std::cout << "monitor assets are compiled in and looked up by name\n";
    return 0;
}
