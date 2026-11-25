#include "serve/webui.h"

#include <cstddef>
#include <iostream>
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

std::string text(const WebUiAsset& asset) {
    return std::string(asset.bytes.begin(), asset.bytes.end());
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.substr(0, prefix.size()) == prefix;
}

// The route the server registers (http_server.cpp) is the prefix of every reference the markup
// carries: the route, then the name the build compiled in. The names below come from that prefix and
// from the compiled-in table, so the test cannot drift from the files the build actually embeds.
constexpr std::string_view monitor_prefix = "/monitor/";

// Every attribute="value" of that name in the markup, in document order.
std::vector<std::string> references(std::string_view markup, std::string_view attribute) {
    const std::string needle = std::string(attribute) + "=\"";
    std::vector<std::string> found;
    for (std::size_t at = markup.find(needle); at != std::string_view::npos;
         at             = markup.find(needle, at + 1)) {
        const std::size_t begin = at + needle.size();
        const std::size_t end   = markup.find('"', begin);
        if (end == std::string_view::npos) { break; }
        found.emplace_back(markup.substr(begin, end - begin));
        at = end;
    }
    return found;
}

// Whether a reference can name something other than this server. A scheme is the obvious one; a
// scheme-less "//host" and a data: URL are the two a filter that only looks for a scheme lets pass.
bool leaves_the_server(std::string_view reference) {
    return reference.find("://") != std::string_view::npos ||
           reference.find("data:") != std::string_view::npos ||
           starts_with(reference, "//");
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

    // The table is the build's own: each entry answers a lookup of its own name and carries bytes.
    // Everything below is checked against it, not against a list of file names copied here.
    for (const WebUiAsset& asset : monitor_assets()) {
        failures += check(!asset.path.empty() && !asset.bytes.empty() &&
                              find_monitor_asset(asset.path, false) != nullptr,
                          "a compiled-in monitor file is not reachable by its own name");
    }

    if (page != nullptr) {
        failures += check(starts_with(page->content_type, "text/html"),
                          "the monitor page is not served as HTML");
        const std::string body = text(*page);
        // No library, no font, no remote asset: the server is the only thing the page can reach, so
        // it still draws when the machine it runs on has no route out.
        failures += check(body.find("://") == std::string::npos,
                          "the monitor page reaches out past the server");
        // The markup is where a reference lives, so this is where the filter belongs. A reference
        // that leaves the box, or that names a file the build did not embed, shows up as a panel
        // that never fills in rather than as an error the reader can act on.
        std::vector<std::string> refs = references(body, "href");
        const std::vector<std::string> scripts = references(body, "src");
        refs.insert(refs.end(), scripts.begin(), scripts.end());
        failures += check(!refs.empty(), "the monitor page links no file of its own");
        for (const std::string& reference : refs) {
            failures += check(!leaves_the_server(reference) &&
                                  starts_with(reference, monitor_prefix) &&
                                  find_monitor_asset(reference.substr(monitor_prefix.size()), false) !=
                                      nullptr,
                              "the monitor page references something the server cannot answer");
        }
        // Every compiled-in file but the page is linked from the page by its route name: an entry
        // nothing links to is a file the page does not load.
        for (const WebUiAsset& asset : monitor_assets()) {
            if (asset.path == "monitor.html") { continue; }
            const std::string linked = std::string(monitor_prefix) + std::string(asset.path);
            bool named               = false;
            for (const std::string& reference : refs) {
                if (reference == linked) { named = true; break; }
            }
            failures += check(named, "a compiled-in monitor file is not linked by the page");
        }
        failures += check(!page->etag.empty() && !page->bytes.empty(),
                          "the monitor page has no bytes or no etag to revalidate against");
    }
    if (style != nullptr) {
        failures += check(starts_with(style->content_type, "text/css"),
                          "the monitor stylesheet is not served as CSS");
        // A stylesheet is as much a network client as a script: url() and @import reach out with no
        // markup in sight.
        const std::string body = text(*style);
        failures += check(body.find("url(") == std::string::npos &&
                              body.find("@import") == std::string::npos &&
                              body.find("://") == std::string::npos &&
                              body.find("data:") == std::string::npos,
                          "the monitor stylesheet reaches out past the server");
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
        // The one absolute URL a page like this may name is the SVG namespace: it identifies the
        // element the DOM asks for and is never fetched. Erasing it leaves any other scheme.
        std::string without_svg_ns = body;
        const std::string svg_ns   = "http://www.w3.org/2000/svg";
        for (std::size_t pos = without_svg_ns.find(svg_ns); pos != std::string::npos;
             pos             = without_svg_ns.find(svg_ns, pos)) {
            without_svg_ns.erase(pos, svg_ns.size());
        }
        failures += check(without_svg_ns.find("://") == std::string::npos &&
                              body.find("data:") == std::string::npos,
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
