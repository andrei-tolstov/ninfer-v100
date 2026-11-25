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

// What ends one srcset candidate, and what ends a bare attribute value: the '>' that closes the tag
// ends only the latter, because a candidate list is still inside its own quotes or its own tag.
constexpr std::string_view blanks    = " \t\r\n\f";
constexpr std::string_view bare_ends = " \t\r\n\f>";

// Every attribute value of that name in the markup, in document order. A value comes in three
// shapes, "double quoted", 'single quoted' and bare, and a reader that knows only the first reads
// only the markup that happens to be written that way today: rewriting href="/monitor/x" as
// href=/monitor/x or as href='/monitor/x' takes it out of the filter and leaves it in the page.
// srcset is a list rather than a reference, and every candidate in it is a fetch of its own.
std::vector<std::string> references(std::string_view markup, std::string_view attribute) {
    const std::string needle = std::string(attribute) + "=";
    std::vector<std::string> found;
    for (std::size_t at = markup.find(needle); at != std::string_view::npos;
         at             = markup.find(needle, at + 1)) {
        const std::size_t begin = at + needle.size();
        std::string_view value;
        if (begin < markup.size() && (markup[begin] == '"' || markup[begin] == '\'')) {
            const char quote      = markup[begin];
            const std::size_t end = markup.find(quote, begin + 1);
            if (end == std::string_view::npos) { break; }
            value = markup.substr(begin + 1, end - begin - 1);
            at    = end;
        } else {
            const std::size_t last = markup.find_first_of(bare_ends, begin);
            const std::size_t stop = last == std::string_view::npos ? markup.size() : last;
            value = markup.substr(begin, stop - begin);
            at    = begin + value.size() - 1;
        }
        if (attribute != "srcset") {
            if (!value.empty()) { found.emplace_back(value); }
            continue;
        }
        for (std::size_t piece = 0; piece < value.size();) {
            const std::size_t comma = value.find(',', piece);
            const std::size_t stop  = comma == std::string_view::npos ? value.size() : comma;
            std::string_view candidate = value.substr(piece, stop - piece);
            const std::size_t url      = candidate.find_first_not_of(blanks);
            if (url != std::string_view::npos) {
                candidate = candidate.substr(url);
                const std::size_t space = candidate.find_first_of(blanks);
                if (space != std::string_view::npos) { candidate = candidate.substr(0, space); }
                if (!candidate.empty()) { found.emplace_back(candidate); }
            }
            piece = stop + 1;
        }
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

// Whether a pair of slashes appears anywhere in the markup. Markup has no strings of its own, so a
// pair this reader never opened is still host-relative to the parser that reads the page: the
// whole-file pair is what turns the per-attribute reader from a sample into a gate.
bool carries_double_slash(std::string_view markup) {
    return markup.find("//") != std::string_view::npos;
}

// The string literals of a script, in source order, with the comments stepped over. A script
// reaches outside its server from inside a literal, where no markup filter can see it: a fetch of
// "//host/stats" asks for this server's path on somebody else's machine. Comments are stepped over
// because this page describes that very shape in prose, and prose read as a reference leaves a
// defect report nobody can act on. Regex literals are not recognised as anything but operators: one
// carrying a quote would read as a literal, and that reads as this test failing rather than as a
// page passing it.
std::vector<std::string> string_literals(std::string_view source) {
    std::vector<std::string> found;
    for (std::size_t at = 0; at < source.size();) {
        const char c = source[at];
        if (c == '/' && at + 1 < source.size()) {
            if (source[at + 1] == '/') {
                const std::size_t end = source.find('\n', at);
                at = end == std::string_view::npos ? source.size() : end;
                continue;
            }
            if (source[at + 1] == '*') {
                const std::size_t end = source.find("*/", at + 2);
                at = end == std::string_view::npos ? source.size() : end + 2;
                continue;
            }
        }
        if (c == '"' || c == '\'' || c == '`') {
            std::string literal;
            std::size_t next = at + 1;
            while (next < source.size() && source[next] != c) {
                if (source[next] == '\\' && next + 1 < source.size()) {
                    next += 2;
                    continue;
                }
                literal.push_back(source[next]);
                next += 1;
            }
            found.push_back(std::move(literal));
            at = next < source.size() ? next + 1 : source.size();
            continue;
        }
        at += 1;
    }
    return found;
}

// Whether any literal opens with a pair of slashes: the one shape a page like this has no reason to
// write and every reason not to.
bool reads_a_host_relative_path(const std::vector<std::string>& literals) {
    for (const std::string& literal : literals) {
        if (starts_with(literal, "//")) { return true; }
    }
    return false;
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

    // The two readers are proven on planted values before they are trusted on the files the build
    // embeds: a reader that misses a single-quoted value, a bare value, a srcset candidate or a
    // host-relative literal passes every page it was written for, which is not the same thing as a
    // reader that works. These samples live here; no monitor file carries a defect for them.
    {
        const std::string markup = "<link href='//elsewhere/x.css'>"
                                   "<link href=//elsewhere/y.css>"
                                   "<img srcset='a.png 1x, //elsewhere/z.png 2x'>";
        const std::vector<std::string> hrefs = references(markup, "href");
        failures += check(hrefs.size() == 2 && hrefs[0] == "//elsewhere/x.css" &&
                              hrefs[1] == "//elsewhere/y.css",
                          "the reference reader misses a single-quoted or bare attribute value");
        failures += check(hrefs.size() == 2 && leaves_the_server(hrefs[0]) &&
                              leaves_the_server(hrefs[1]),
                          "a reference in a quoting the reader knows is not filtered");
        const std::vector<std::string> candidates = references(markup, "srcset");
        failures += check(candidates.size() == 2 && !leaves_the_server(candidates[0]) &&
                              leaves_the_server(candidates[1]),
                          "the reference reader misses a srcset candidate or a host-relative one");
        failures += check(carries_double_slash(markup), "a pair of slashes in markup is not seen");

        const std::string code  = "const routes = [\"/stats\"];\n"
                                  "// never fetch(\"//elsewhere/stats\"): that asks a stranger\n"
                                  "fetch(\"//elsewhere/stats\");\n";
        failures += check(reads_a_host_relative_path(string_literals(code)),
                          "a host-relative literal in a script is not seen");
        const std::string prose = "// a fetch of \"//elsewhere/stats\" is what must not happen\n"
                                  "const route = \"/stats\";";
        const std::vector<std::string> prose_literals = string_literals(prose);
        failures += check(prose_literals.size() == 1 && prose_literals[0] == "/stats" &&
                              !reads_a_host_relative_path(prose_literals),
                          "the literal reader does not step over what a comment only says");
    }

    if (page != nullptr) {
        failures += check(starts_with(page->content_type, "text/html"),
                          "the monitor page is not served as HTML");
        const std::string body = text(*page);
        // No library, no font, no remote asset: the server is the only thing the page can reach, so
        // it still draws when the machine it runs on has no route out.
        failures += check(body.find("://") == std::string::npos,
                          "the monitor page reaches out past the server");
        // And no pair of slashes anywhere in the file, not merely in the attributes this reader
        // knows to open: quoting a reference differently, or moving one into an attribute no
        // reader names, is a page that reaches out while the filter still reports nothing.
        failures += check(!carries_double_slash(body),
                          "the page carries a pair of slashes, which reads as host-relative");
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
        // A pair of slashes with no scheme in front of it is the other way out of the same box,
        // and in a script it lives inside a literal, where no markup filter reaches: the page
        // names this server's paths, so a literal opening with a pair of slashes asks a stranger.
        const std::vector<std::string> literals = string_literals(body);
        failures += check(!reads_a_host_relative_path(literals),
                          "the monitor script reads a path off somebody else's server");
        // The routes the page asks for, as its own code states them: /health and /stats and
        // nothing else. The serving documentation names that pair as what the page is built from,
        // and /metrics is the route a reader would reach for next, so a page that never asks for
        // it does not name it either.
        std::size_t health = 0;
        std::size_t stats  = 0;
        std::size_t other  = 0;
        for (const std::string& literal : literals) {
            if (!starts_with(literal, "/")) { continue; }
            if (literal == "/health") { health += 1; }
            else if (literal == "/stats") { stats += 1; }
            else { other += 1; }
        }
        failures += check(health >= 1 && stats >= 1 && other == 0,
                          "the monitor script polls a route other than /health and /stats");
        failures += check(body.find("/metrics") == std::string::npos,
                          "the monitor script names /metrics, which it never polls");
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
