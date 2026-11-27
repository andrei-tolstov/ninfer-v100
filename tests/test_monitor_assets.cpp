#include "serve/load_report.h"
#include "serve/webui.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::serve;
using Json = nlohmann::json;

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


// Whether a byte starts an identifier character: the check that keeps a 'put(' inside 'svgNode(' out
// of the readers below, which match calls by name rather than by substring.
bool word_char(char c) {
    return c == '_' || c == '$' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z');
}

// Every offset at which the script calls that function by name.
std::vector<std::size_t> call_offsets(std::string_view source, std::string_view name) {
    std::vector<std::size_t> found;
    for (std::size_t at = source.find(name); at != std::string_view::npos;
         at             = source.find(name, at + 1)) {
        if (at > 0 && word_char(source[at - 1])) { continue; }
        if (at + name.size() >= source.size() || source[at + name.size()] != '(') { continue; }
        found.push_back(at);
    }
    return found;
}

// Whitespace collapsed to single spaces, so an argument the script wraps across lines still names the
// same object here as it does written on one line.
std::string spaced(std::string_view value) {
    std::string out;
    bool blank = false;
    for (const char c : value) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { blank = true; continue; }
        if (blank && !out.empty()) { out.push_back(' '); }
        blank = false;
        out.push_back(c);
    }
    return out;
}

// The arguments of the call whose opening paren sits at 'open', cut at top-level commas only. Quoted
// text, comments and nested brackets are stepped over: a comma inside a JSON key or inside a
// subscript is not a cut, and a comment in the middle of an argument list is not an argument. The
// backtick is written as its code point, 0x60, because it opens a JavaScript template literal.
std::vector<std::string> call_arguments(std::string_view source, std::size_t open) {
    std::vector<std::string> args;
    std::string current;
    int depth = 0;
    for (std::size_t at = open + 1; at < source.size(); at += 1) {
        const char c = source[at];
        if (c == '/' && at + 1 < source.size() && source[at + 1] == '/') {
            const std::size_t end = source.find('\n', at);
            at                    = end == std::string_view::npos ? source.size() : end - 1;
            continue;
        }
        if (c == '/' && at + 1 < source.size() && source[at + 1] == '*') {
            const std::size_t end = source.find("*/", at + 2);
            at                    = end == std::string_view::npos ? source.size() : end + 1;
            continue;
        }
        if (c == '"' || c == '\'' || c == 0x60) {
            const std::size_t begin = at;
            std::size_t next        = at + 1;
            while (next < source.size() && source[next] != c) {
                next += source[next] == '\\' ? 2 : 1;
            }
            const std::size_t stop = next < source.size() ? next : source.size() - 1;
            current.append(source.substr(begin, stop - begin + 1));
            at = stop;
            continue;
        }
        if (c == '(' || c == '[' || c == '{') {
            depth += 1;
            current.push_back(c);
            continue;
        }
        if (c == ')' || c == ']' || c == '}') {
            if (depth == 0) {
                if (!spaced(current).empty()) { args.push_back(current); }
                return args;
            }
            depth -= 1;
            current.push_back(c);
            continue;
        }
        if (c == ',' && depth == 0) {
            args.push_back(current);
            current.clear();
            continue;
        }
        current.push_back(c);
    }
    return args;
}

// The function a byte offset sits in: the nearest 'function' keyword before it that is followed by a
// name. An arrow function carries no name of its own, so a read inside one belongs to the named
// function that owns it, which is the scope the container table below is written against. A 'function'
// in prose or as a typeof operand is followed by no name, so it is stepped over.
std::string enclosing_function(std::string_view source, std::size_t call) {
    for (std::size_t at = source.rfind("function", call); at != std::string_view::npos;
         at             = at == 0 ? std::string_view::npos : source.rfind("function", at - 1)) {
        std::size_t name = at + 8;
        while (name < source.size() && (source[name] == ' ' || source[name] == '\n' ||
                                        source[name] == '\t' || source[name] == '\r')) {
            name += 1;
        }
        std::size_t end = name;
        while (end < source.size() && word_char(source[end])) { end += 1; }
        if (end > name) { return std::string(source.substr(name, end - name)); }
    }
    return {};
}

// The ids the script writes into: node() and put() each name one, and a tile names three of its own
// because that is what tile() does with the single name it is handed.
std::vector<std::string> written_ids(std::string_view source) {
    std::vector<std::string> found;
    for (const std::string_view name : {"node", "put", "tile"}) {
        for (const std::size_t at : call_offsets(source, name)) {
            const std::vector<std::string> args = call_arguments(source, at + name.size());
            if (args.empty()) { continue; }
            const std::string first = spaced(args[0]);
            if (first.size() < 2 || first.front() != '"' || first.back() != '"') { continue; }
            const std::string base = first.substr(1, first.size() - 2);
            if (name == "tile") {
                found.emplace_back(base + "-value");
                found.emplace_back(base + "-note");
                found.emplace_back(base + "-spark");
            } else {
                found.push_back(base);
            }
        }
    }
    return found;
}

// One read the page makes of a JSON document: the object it reads from, as the script spells it, and
// the keys it names. A trail continued through a variable is kept to the literals it starts with;
// what those variables can name is spelled out in report_shapes() below.
struct ReadSite {
    std::string function;
    std::string root;
    std::vector<std::string> keys;
    bool literal = true;
};

std::vector<ReadSite> read_sites(std::string_view source) {
    std::vector<ReadSite> found;
    for (const std::string_view name : {"numberAt", "textAt", "listAt"}) {
        for (const std::size_t at : call_offsets(source, name)) {
            const std::vector<std::string> args = call_arguments(source, at + name.size());
            if (args.empty()) { continue; }
            ReadSite site;
            site.function = enclosing_function(source, at);
            // The definition of a reader reads like a call of itself: it says what the other rows
            // mean, it is not a read the page makes.
            if (site.function == std::string(name)) { continue; }
            site.root = spaced(args[0]);
            for (std::size_t i = 1; i < args.size(); i += 1) {
                const std::string key = spaced(args[i]);
                if (key.size() < 2 || key.front() != '"' || key.back() != '"') {
                    site.literal = false;
                    break;
                }
                site.keys.emplace_back(key.substr(1, key.size() - 2));
            }
            found.push_back(std::move(site));
        }
    }
    return found;
}

// Where the object a read names as its first argument lives among the server's answers. The page
// reaches the same report through several names: the report itself, a block pulled out of it, and one
// element of a list it was handed. A name that is not a row below is a container this test has never
// been shown, and a key check against a container nobody named proves nothing.
enum class Place { report, element, health, error_body };

struct Container {
    const char* function;
    const char* root;
    Place place;
    std::vector<std::string> path;
};

const std::vector<Container>& containers() {
    static const std::vector<Container> table = {
        {"startupNote", "stats", Place::report, {}},
        {"drawChart", "history", Place::report, {"history"}},
        {"drawChart", "times", Place::element, {"history", "t"}},
        {"renderThroughput", "history", Place::report, {"history"}},
        {"renderScheduler", "stats", Place::report, {}},
        {"renderScheduler", "history", Place::report, {"history"}},
        {"renderScheduler", "entry", Place::element, {"queue", "entries"}},
        {"transferRows", "stats", Place::report, {}},
        {"renderKv", "stats", Place::report, {}},
        {"renderSpeculation", "stats", Place::report, {}},
        {"renderSpeculation", "entry", Place::element, {"requests", "recent"}},
        {"renderDevices", "stats", Place::report, {}},
        {"renderDevices", "device", Place::element, {"hardware", "gpu"}},
        {"gpuCard", "device", Place::element, {"hardware", "gpu"}},
        {"gpuCard", "history", Place::element, {"history", "gpu"}},
        {"renderHost", "stats", Place::report, {}},
        {"renderHost", "history", Place::report, {"history"}},
        {"renderPressure", "stats", Place::report, {}},
        {"renderPressure", "entry", Place::element, {"requests", "recent"}},
        {"renderRequests", "stats", Place::report, {}},
        {"renderRequests", "entry", Place::element, {"requests", "recent"}},
        {"renderRequests", R"(pick(stats, ["history"]) || {})", Place::report, {"history"}},
        {"renderHeader", "stats", Place::report, {}},
        {"renderHeader", "health", Place::health, {}},
        {"stateOf", "healthResult.value", Place::health, {}},
        {"stateOf", "lastHealth", Place::health, {}},
        {"stateOf", "statsResult.value", Place::error_body, {}},
    };
    return table;
}

// The keys of the blocks the page indexes through a variable, as the script's own tables name them.
// Each is checked on both sides: the report has to emit the key, and the script has to still carry the
// literal it was built from, so neither side can rename a key in silence.
struct Shape {
    std::vector<std::string> path;
    std::vector<std::string> keys;
};

const std::vector<std::string>& pressure_keys() {
    static const std::vector<std::string> keys = {"private_owners_evicted",
                                                  "shared_owners_evicted",
                                                  "private_owners_demoted",
                                                  "private_owners_degraded",
                                                  "shared_owners_degraded",
                                                  "checkpoints_dropped",
                                                  "spill_pages",
                                                  "partial_tail_cow_pages",
                                                  "searches",
                                                  "search_budget_exhaustions",
                                                  "maximal_fallback_selections",
                                                  "historical_fork_hits"};
    return keys;
}

const std::vector<std::string>& selection_keys() {
    static const std::vector<std::string> keys = {"root",
                                                  "private_endpoint",
                                                  "private_turn_closure",
                                                  "private_response_replay",
                                                  "private_long_anchor",
                                                  "shared_stable_prefix"};
    return keys;
}

std::vector<Shape> report_shapes() {
    std::vector<Shape> shapes = {
        {{"throughput_tokens_per_second"}, {"decode", "prefill"}},
        {{"counters"}, {"committed_decode_tokens", "computed_prefill_tokens"}},
        {{"context_cache", "pressure"}, pressure_keys()},
        {{"context_cache", "selections"}, selection_keys()},
    };
    for (const char* block : {"main_kv_transfers", "backend_kv_transfers"}) {
        for (const char* direction : {"d2h", "h2d", "d2d"}) {
            shapes.push_back({{"context_cache", block, direction}, {"pages", "bytes", "seconds"}});
        }
    }
    for (const char* direction : {"d2h", "h2d", "d2d"}) {
        shapes.push_back({{"context_cache", "state_transfers", direction},
                          {"count", "bytes", "seconds"}});
    }
    return shapes;
}

// The keys /health answers with (http_server.cpp). That shape is the frozen contract of the route, so
// a page reading any other /health key is a page waiting for an answer the server never sends.
bool health_key(const std::string& key) {
    return key == "model" || key == "status" || key == "version";
}

// The keys of the 503 body a /stats poll gets back while the model loads: that shape belongs to the
// error routes and their own tests; this page only reads the code out of it.
bool error_body_key(const std::string& key) {
    return key == "error" || key == "code";
}

const Json* walk(const Json& node, const std::vector<std::string>& keys) {
    const Json* cursor = &node;
    for (const std::string& key : keys) {
        if (!cursor->is_object() || !cursor->contains(key)) { return nullptr; }
        cursor = &cursor->at(key);
    }
    return cursor;
}

std::string dotted(const std::vector<std::string>& parts) {
    std::string out;
    for (const std::string& part : parts) {
        if (!out.empty()) { out.push_back('.'); }
        out += part;
    }
    return out;
}

int complain(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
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

    // What the page writes into, and what it reads out. The page and the report are two files that
    // have to agree, and nothing in the build says so: an id the script writes into a page that never
    // declares it stays a dash forever, and a key the script reads that no producer emits is the same
    // defect one layer down. This page carried exactly that as its version fallback until now: a read
    // of /stats for a key only /health ever answered. Both sides are checked against the files this
    // build compiled in, not against a list of names copied here.
    if (page != nullptr && script != nullptr) {
        const std::string body = text(*page);
        const std::string code = text(*script);

        // An icon the page links and the build did not embed is a 404 in every tab that shows it.
        const WebUiAsset* icon = find_monitor_asset("favicon.svg", false);
        failures += check(icon != nullptr && starts_with(icon->content_type, "image/svg+xml"),
                          "the monitor page links an icon this build did not compile in");

        const std::vector<std::string> declared = references(body, "id");
        for (const std::string& written : written_ids(code)) {
            if (std::find(declared.begin(), declared.end(), written) == declared.end()) {
                failures += complain("the script writes into #" + written +
                                     ", which the page does not declare");
            }
        }

        // The report as one synthetic snapshot renders it: the same capacity, sample and monitor
        // facts test_load_report builds its value assertions from. What is checked here is only that
        // every key the page asks for is in the answer, never what the answer says, so a value that
        // turns into null where nothing was measured stays the producer's business.
        ninfer::EngineOptions engine;
        engine.max_concurrency                  = 4;
        engine.max_pending_requests             = 32;
        engine.context_cache.device_state_slots = 4;

        ninfer::MemorySummary memory;
        memory.max_context               = 65536;
        memory.kv_capacity               = 131072; // 2048 page groups of 64 tokens
        memory.kv_capacity_page_groups   = 2048;
        memory.host_state_capacity_slots = 24;
        memory.host_kv_capacity_bytes    = 16ULL << 30;
        const LoadCapacity capacity = make_load_capacity("qwen3.8-27b", engine, memory);

        LoadSample sample;
        sample.uptime_seconds                      = 120.0;
        sample.admitted_requests                   = 6;
        sample.peak_admitted_requests              = 6;
        sample.stats.running_requests              = 4;
        sample.stats.prefilling_requests           = 1;
        sample.stats.decode_ready_requests         = 3;
        // More requests waiting than the published list can carry: the page has to be able to say so.
        sample.stats.waiting_requests              = 40;
        sample.stats.materializing_requests        = 0;
        sample.stats.queue[0]                      = {.request_id = 41, .wait_seconds = 2.5};
        sample.stats.queue[1]                      = {.request_id = 43, .wait_seconds = 0.5};
        sample.stats.queue_entries                 = 2;
        sample.stats.device_main_kv_occupied_pages = 100;
        sample.stats.device_state_occupied_slots   = 5;
        sample.stats.host_state_occupied_slots     = 7;
        sample.stats.host_kv_occupied_bytes        = 1024;
        sample.stats.computed_prefill_tokens       = 4000000;
        sample.stats.committed_decode_tokens       = 987654321;
        sample.stats.reused_prompt_tokens          = 5555;
        sample.stats.decode_rounds                 = 42;
        sample.stats.decode_row_rounds             = 160;

        MonitorFacts monitor;
        monitor.sample_age_seconds = 0.4;
        ninfer::DeviceTelemetry loud;
        loud.index               = 0;
        loud.name                = "NVIDIA GeForce RTX 3090";
        loud.utilization_percent = 61.0;
        loud.memory_used_bytes   = 11000000000ULL;
        loud.memory_total_bytes  = 24998000000ULL;
        loud.temperature_celsius = 55.0;
        loud.power_watts         = 210.5;
        loud.pcie_link_generation     = 4;
        loud.pcie_link_width          = 16;
        loud.pcie_tx_bytes_per_second = 2.0e9;
        loud.pcie_rx_bytes_per_second = 1.0e9;
        loud.pcie_utilization_percent = 6.3;
        ninfer::DeviceTelemetry silent;
        silent.index = 1;
        monitor.devices            = {loud, silent};
        monitor.host.cpu_utilization_percent = 12.5;
        monitor.host.memory_used_bytes       = 8ULL << 30;
        monitor.host.memory_total_bytes      = 32ULL << 30;

        MonitorHistory window;
        window.t                        = {1000.0, 1001.0, 1002.0};
        window.cpu_utilization_percent  = {4.0, std::nullopt, 9.0};
        window.ram_used_bytes           = {1024ULL, std::nullopt, 2048ULL};
        window.decode_tokens_per_second = {120.0, 130.0, 140.0};
        window.prefill_tokens_per_second = {900.0, 910.0, std::nullopt};
        window.first_token_milliseconds  = {25.5, 30.0, 28.0};
        window.queue_depth               = {0, 2, 2};
        DeviceHistory device_window;
        device_window.index               = 0;
        device_window.utilization_percent = {10.0, std::nullopt, 30.0};
        device_window.temperature_celsius = {50.0, 51.0, std::nullopt};
        device_window.power_watts         = {200.0, std::nullopt, 220.0};
        device_window.memory_used_bytes   = {1ULL << 30, std::nullopt, 2ULL << 30};
        device_window.pcie_utilization_percent = {0.4, std::nullopt, 1.2};
        window.gpu                        = {device_window};
        monitor.history                   = window;

        RecentRequest drafted;
        drafted.request_id                    = 7;
        drafted.protocol                      = "openai_chat";
        drafted.model                         = "qwen3.8-27b";
        drafted.outcome                       = "done";
        drafted.finish                        = "stop_token";
        drafted.prompt_tokens                 = 120;
        drafted.completion_tokens             = 40;
        drafted.first_token_milliseconds      = 25.5;
        drafted.total_milliseconds            = 900.0;
        drafted.completion_tokens_per_second  = 44.4;
        drafted.prefix_cache_hit_tokens       = 32;
        drafted.draft_tokens                  = 12;
        drafted.draft_accepted_tokens         = 8;
        drafted.finished_at                   = 1002.0;
        // A finished request the drafts of were never measured: the null shape of the same row.
        RecentRequest plain;
        plain.request_id  = 9;
        plain.outcome     = "failed";
        plain.finished_at = 1001.0;
        monitor.recent = {drafted, plain};

        const Json stats = Json::parse(make_stats_report(capacity, sample, monitor));

        // Every read of the page, against the container it reached it from. A container this test does
        // not name is reported rather than passed over: that is where a passing key check would stop
        // meaning anything.
        for (const ReadSite& site : read_sites(code)) {
            const Container* place = nullptr;
            for (const Container& row : containers()) {
                if (row.function == site.function && row.root == site.root) {
                    place = &row;
                    break;
                }
            }
            if (place == nullptr) {
                failures += complain("the page reads from " + site.function + "/" + site.root +
                                     ", a container this test does not name");
                continue;
            }
            if (place->place == Place::report) {
                std::vector<std::string> full = place->path;
                full.insert(full.end(), site.keys.begin(), site.keys.end());
                if (walk(stats, full) == nullptr) {
                    failures += complain("the stats report never emits " + dotted(full) + ", which " +
                                         site.function + " reads");
                }
                continue;
            }
            if (place->place == Place::element) {
                const Json* list = walk(stats, place->path);
                if (list == nullptr || !list->is_array() || list->empty()) {
                    failures += complain("the snapshot leaves " + dotted(place->path) +
                                         " with nothing for " + site.function + " to read");
                    continue;
                }
                for (const Json& item : *list) {
                    if (walk(item, site.keys) == nullptr) {
                        failures += complain("an entry of " + dotted(place->path) + " carries no " +
                                             dotted(site.keys) + ", which " + site.function +
                                             " reads");
                        break;
                    }
                }
                continue;
            }
            if (place->place == Place::health) {
                for (const std::string& key : site.keys) {
                    if (!health_key(key)) {
                        failures += complain("the page reads /health " + key +
                                             ", which the /health contract does not carry");
                    }
                }
                continue;
            }
            for (const std::string& key : site.keys) {
                if (!error_body_key(key)) {
                    failures += complain("the page reads a loading-body key " + key +
                                         ", outside the shape the error routes answer with");
                }
            }
        }

        // The keys the page reaches through a variable, held to both sides at once: the report has to
        // answer each one, and the script has to still carry the literal it is read from.
        for (const Shape& shape : report_shapes()) {
            const Json* holder = walk(stats, shape.path);
            if (holder == nullptr) {
                failures += complain("the stats report has no " + dotted(shape.path) +
                                     " to read keys out of");
                continue;
            }
            for (const std::string& key : shape.keys) {
                if (!holder->is_object() || !holder->contains(key)) {
                    failures += complain("the stats report has no " + key + " in " +
                                         dotted(shape.path));
                }
                const std::string quoted = std::string(1, '"') + key + '"';
                if (code.find(quoted) == std::string::npos) {
                    failures += complain("the script no longer names " + key +
                                         ", which its own tables are indexed by");
                }
            }
        }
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
    // The set the build compiled in, printed so a new file shows up as evidence rather than as an
    // assumption about the glob.
    for (const WebUiAsset& asset : monitor_assets()) {
        std::cout << "  compiled in: " << asset.path << " as " << asset.content_type << ", "
                  << asset.bytes.size() << " B\n";
    }
    std::cout << "monitor assets are compiled in and looked up by name\n";
    return 0;
}
