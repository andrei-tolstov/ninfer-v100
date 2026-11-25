#include "serve/http_server.h"
#include "serve/monitor_routes.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <thread>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// Every answer the monitor routes owe, asked of one listener through the loopback. The routes are the
// product's own: `listener` gets register_monitor_routes exactly as HttpServer gives it to the main
// listener and, with --stats-port, to the pollers' one. Nothing here restates a route pattern, an
// entity tag or a content type, so what these checks see is what ninfer-serve answers, and changing
// the route changes the test rather than quietly leaving it green.
//
// The unrelated /stats route is not filler: without something a traversal could reach, a 404 from
// "/monitor/../stats" would only prove that nothing is listening.
int check_monitor_listener(httplib::Server& listener) {
    int failures = 0;
    ninfer::serve::register_monitor_routes(listener);
    listener.Get("/stats", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });
    const int port = listener.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        std::cerr << "monitor test listener could not bind a loopback port\n";
        return failures + 1;
    }
    std::thread running([&listener] { listener.listen_after_bind(); });
    listener.wait_until_ready();
    httplib::Client client("127.0.0.1", port);

    const auto status_of = [&client](const char* path) {
        const httplib::Result result = client.Get(path);
        return result ? result->status : -1;
    };
    // A named httplib::Headers: the same brace list would also build a Params map, and the overload
    // set would rather leave the call ambiguous than pick one.
    const auto revalidate = [&client](const std::string& tag) {
        const httplib::Headers condition{{"If-None-Match", tag}};
        const httplib::Result result = client.Get("/monitor", condition);
        return result ? result->status : -1;
    };

    failures += check(status_of("/stats") == 200,
                      "a route next to the monitor must answer or the traversal checks prove nothing");

    const httplib::Result page   = client.Get("/monitor");
    const httplib::Result script = client.Get("/monitor/monitor.js");
    const httplib::Result sheet  = client.Get("/monitor/monitor.css");
    failures += check(page && page->status == 200 && !page->body.empty() &&
                          page->get_header_value("Content-Type").starts_with("text/html"),
                      "GET /monitor must answer with the page compiled into the build, as HTML");
    failures += check(script && script->status == 200 && !script->body.empty() &&
                          script->get_header_value("Content-Type").starts_with("text/javascript"),
                      "GET /monitor/monitor.js must answer with the script and its own content type");
    failures += check(sheet && sheet->status == 200 && !sheet->body.empty() &&
                          sheet->get_header_value("Content-Type").starts_with("text/css"),
                      "GET /monitor/monitor.css must answer with the stylesheet and its own content type");

    // The page is polled, so it is revalidated rather than refetched: the tag that names this copy, the
    // rule that says to ask again, and the encoding the tag belongs to.
    const std::string etag = page ? page->get_header_value("ETag") : std::string();
    failures += check(!etag.empty() && etag.front() == '"' && etag.back() == '"',
                      "the page must be answered with a quoted entity tag a poll can send back");
    failures += check(page && page->get_header_value("Cache-Control") == "no-cache" &&
                          page->get_header_value("Vary") == "Accept-Encoding",
                      "a polled file must say to revalidate and what its tag varies by");

    // What a revalidating client really sends: the tag back verbatim, the same tag with its weak flag
    // (a conditional GET compares values, not flags: RFC 9110 8.8.3.2), the tag after another one in
    // the same header, or the wildcard. Each of those is a whole file the server must not send again.
    failures += check(revalidate(etag) == 304, "the page's own tag must answer 304");
    failures += check(revalidate("W/" + etag) == 304,
                      "a weak copy of the same tag must answer 304: the value decides, not the flag");
    failures += check(revalidate("\"0000000000000000\", " + etag) == 304,
                      "a tag after another tag in the same header must still be found");
    failures += check(revalidate("*") == 304, "If-None-Match: * covers the page that is being asked for");
    failures += check(revalidate("\"0000000000000000\"") == 200 &&
                          revalidate(etag.substr(1, etag.size() - 2)) == 200,
                      "a tag this server never sent, or one without its quotes, must not answer 304");

    // A 304 has to carry what the cache needs to keep its entry, and nothing else.
    const httplib::Headers same_tag{{"If-None-Match", etag}};
    const httplib::Result again = client.Get("/monitor", same_tag);
    failures += check(again && again->status == 304 && again->body.empty() &&
                          again->get_header_value("ETag") == etag &&
                          again->get_header_value("Cache-Control") == "no-cache" &&
                          again->get_header_value("Vary") == "Accept-Encoding",
                      "a 304 must keep the tag, the revalidation rule and the Vary of the answer");

    // One path segment, one name: that is what keeps the handler from ever being asked what a path
    // means. The encoded form is not a way round it, because cpp-httplib decodes the request target
    // before it routes, so "/monitor/%2e%2e%2fstats" is one path to the matcher, not three escapes.
    failures += check(status_of("/monitor/../stats") == 404 &&
                          status_of("/monitor/%2e%2e%2fstats") == 404 &&
                          status_of("/monitor/a/monitor.js") == 404 &&
                          status_of("/monitor/monitor.js/") == 404 &&
                          status_of("/monitoring") == 404,
                      "the asset route must name one path segment under /monitor/ and nothing else");

    listener.stop();
    running.join();
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    using ninfer::serve::api_route_pattern;
    using ninfer::serve::canonical_api_path;

    // An Anthropic SDK given a base URL ending in /v1 adds one more /v1; only that one is removed.
    failures += check(canonical_api_path("/v1/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/models/qwen") == "/v1/models/qwen",
                      "a doubled /v1 prefix must name the /v1 endpoint");
    failures += check(canonical_api_path("/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/v1/messages") == "/v1/v1/messages" &&
                          canonical_api_path("/v1/v1") == "/v1/v1" &&
                          canonical_api_path("/health") == "/health",
                      "only a single doubled /v1 prefix may be removed");

    // Errors on a doubled path keep the envelope and request-id header of the endpoint it names.
    ninfer::serve::ServeOptions options;
    httplib::Request missing_messages;
    missing_messages.path = "/v1/v1/messages/missing";
    httplib::Response missing_response;
    missing_response.status = 404;
    const auto missing_result =
        ninfer::serve::handle_unrendered_http_error(options, missing_messages, missing_response);
    failures += check(missing_result == httplib::Server::HandlerResponse::Handled &&
                          !missing_response.body.empty() &&
                          Json::parse(missing_response.body).at("type") == "error" &&
                          missing_response.has_header("request-id") &&
                          !missing_response.has_header("x-request-id"),
                      "a doubled Anthropic path must keep the Anthropic error envelope");
    httplib::Request oversized_responses;
    oversized_responses.path = "/v1/v1/responses";
    httplib::Response oversized_response;
    oversized_response.status = 413;
    const auto oversized_result = ninfer::serve::handle_unrendered_http_error(
        options, oversized_responses, oversized_response);
    failures += check(oversized_result == httplib::Server::HandlerResponse::Handled &&
                          Json::parse(oversized_response.body).at("error").at("code") ==
                              "request_too_large" &&
                          oversized_response.has_header("x-request-id"),
                      "a doubled OpenAI path must keep the OpenAI error envelope");

    // Route patterns reach the handler under either prefix and keep the endpoint's own captures.
    httplib::Server server;
    server.Post(api_route_pattern("/messages"),
                [](const httplib::Request&, httplib::Response& res) {
                    res.set_content("messages", "text/plain");
                });
    server.Get(api_route_pattern(R"(/models/(.+))"),
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   res.set_content(id, "text/plain");
               });
    const int port = server.bind_to_any_port("127.0.0.1");
    failures += check(port > 0, "test server could not bind a loopback port");
    if (port > 0) {
        std::thread listener([&server] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const auto post_status = [&client](const char* path) {
            const httplib::Result result = client.Post(path, "{}", "application/json");
            return result ? result->status : -1;
        };
        failures += check(post_status("/v1/messages") == 200 &&
                              post_status("/v1/v1/messages") == 200,
                          "the messages route must answer under /v1 and /v1/v1");
        failures += check(post_status("/messages") == 404 &&
                              post_status("/v1/v1/v1/messages") == 404 &&
                              post_status("/v2/v1/messages") == 404,
                          "only the /v1 and single doubled /v1 prefixes may reach a route");
        const httplib::Result model = client.Get("/v1/v1/models/qwen3.8-27b");
        failures += check(model && model->status == 200 && model->body == "qwen3.8-27b",
                          "a doubled prefix must not shift the route's capture groups");
        server.stop();
        listener.join();
    }

    // The monitor page is readable without a key while every number on it is not: the shell is
    // static and carries no information about the model, while /stats and /metrics are what would
    // leak it. A deployment that must not reveal that a monitor exists runs behind a proxy that
    // answers /monitor itself.
    const auto needs_key = [](const char* method, const char* path, bool webui) {
        httplib::Request request;
        request.method = method;
        request.path   = path;
        return ninfer::serve::requires_api_key("secret", webui, request);
    };
    failures += check(!needs_key("GET", "/monitor", false) &&
                          !needs_key("GET", "/monitor/monitor.js", false) &&
                          !needs_key("GET", "/monitor/monitor.css", true),
                      "the monitor page was put behind the API key");
    // Only a GET of the page or of one file under it is exempt: a trailing slash names no file, and no
    // method that could change anything reads a dashboard.
    failures += check(needs_key("GET", "/monitor/", false) && needs_key("POST", "/monitor", false) &&
                          needs_key("POST", "/monitor/monitor.js", false),
                      "the key exemption grew past a GET of the page or one of its files");
    failures += check(needs_key("POST", "/monitor", true) &&
                          needs_key("DELETE", "/monitor/monitor.js", true),
                      "reading the monitor page is not the only request exempt from the key");
    failures += check(needs_key("GET", "/stats", false) &&
                          needs_key("GET", "/metrics", false) &&
                          needs_key("GET", "/v1/models", true),
                      "a source of the monitor's numbers stopped requiring the key");
    failures += check(!needs_key("OPTIONS", "/v1/chat/completions", false),
                      "a CORS preflight was authenticated");
    // A path that only looks like a monitor path is not one: /monitoring is somebody else's route.
    failures += check(needs_key("GET", "/monitoring", false),
                      "a route next to the monitor inherited its exemption");

    // The same registration answers on both listeners, so a poller pointed at --stats-port sees the
    // page and its files by the same rules as one on the serving port.
    httplib::Server main_listener;
    httplib::Server poller_listener;
    failures += check_monitor_listener(main_listener);
    failures += check_monitor_listener(poller_listener);

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
