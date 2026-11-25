#include "serve/http_server.h"
#include "serve/monitor_routes.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <span>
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

    // What a monitor answer says about itself beyond what it carries: the file is its own type and
    // nothing but this build's own script, stylesheet and origin may run, be loaded or frame the
    // page. One registration answers on the serving port and on the pollers' one, so the same holds
    // on both. A wildcard source or an "unsafe-" escape would make a page that needs no credential
    // worth attacking, so neither belongs anywhere in the policy.
    const auto monitor_headers = [](const httplib::Result& answer) {
        if (!answer) { return false; }
        const std::string policy = answer->get_header_value("Content-Security-Policy");
        return answer->get_header_value("X-Content-Type-Options") == "nosniff" &&
               policy.find("default-src 'self'") != std::string::npos &&
               policy.find("script-src 'self'") != std::string::npos &&
               policy.find("style-src 'self'") != std::string::npos &&
               policy.find("img-src 'self'") != std::string::npos &&
               policy.find("font-src 'self'") != std::string::npos &&
               policy.find("connect-src 'self'") != std::string::npos &&
               policy.find("frame-ancestors 'none'") != std::string::npos &&
               policy.find("base-uri 'none'") != std::string::npos &&
               policy.find("object-src 'none'") != std::string::npos &&
               policy.find("unsafe-") == std::string::npos && policy.find('*') == std::string::npos;
    };
    failures += check(monitor_headers(page) && monitor_headers(script) && monitor_headers(sheet),
                      "a monitor answer must carry nosniff and a Content-Security-Policy with no "
                      "wildcard source and no unsafe- escape");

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

// The two answers one precompressed static file owes, asked of write_static_asset itself with no
// route and no transport in between: what a client that has never seen the file is told, and what
// the client that revalidates it is told. The WebUI's catch-all handler reaches this same function,
// so it is also where the monitor's own headers must not turn up.
int check_static_asset_encoding() {
    int failures = 0;
    const std::string payload = "the bytes a precompressed asset carries";
    ninfer::serve::WebUiAsset asset;
    asset.path         = "synthetic.gz";
    asset.content_type = "text/plain";
    asset.encoding     = "gzip";
    asset.etag         = "\"synthetic-1\"";
    asset.bytes        = std::span<const unsigned char>(
        reinterpret_cast<const unsigned char*>(payload.data()), payload.size());

    httplib::Request req;
    req.method = "GET";
    req.path   = "/synthetic.gz";
    httplib::Response served;
    ninfer::serve::write_static_asset(req, served, asset);
    // cpp-httplib fills in 200 after the handler returns when the handler left the status unset, so
    // the served case is "not the 304": what this function decides is which body and which headers.
    failures += check(served.body == payload &&
                          served.status != httplib::StatusCode::NotModified_304 &&
                          served.get_header_value("Content-Encoding") == "gzip" &&
                          served.get_header_value("ETag") == asset.etag &&
                          served.get_header_value("Vary") == "Accept-Encoding" &&
                          served.get_header_value("Cache-Control") == "no-cache",
                      "a precompressed asset must be answered with the encoding its bytes are in");
    // Those headers belong to the monitor's routes, not to the static writer the WebUI shares: put
    // them here and every WebUI answer changes under a task that did not ask for it.
    failures += check(!served.has_header("Content-Security-Policy") &&
                          !served.has_header("X-Content-Type-Options"),
                      "the monitor's headers must not reach the shared static-file writer");

    req.headers.emplace("If-None-Match", std::string(asset.etag));
    httplib::Response again;
    ninfer::serve::write_static_asset(req, again, asset);
    failures += check(again.status == httplib::StatusCode::NotModified_304 && again.body.empty() &&
                          !again.has_header("Content-Encoding"),
                      "a 304 must not carry a Content-Encoding for the body it does not have");
    failures += check(again.get_header_value("ETag") == asset.etag &&
                          again.get_header_value("Vary") == "Accept-Encoding" &&
                          again.get_header_value("Cache-Control") == "no-cache",
                      "a 304 must keep the headers its cache needs in order to revalidate");
    return failures;
}

// The step between stop() and the destruction of anything the accept loops read. stop() closes the
// listening sockets and stops the services without waiting; drain_listeners() is the waiting half,
// and apps/serve takes it before ModelRegistry goes away. This server never reaches attach() or
// listen(), so what is checked is what the pair leaves behind: no joinable startup listener, a
// second call with nothing left to do, and a destructor with nothing to join. A hang or a throw
// from the second call, or from ~HttpServer, fails the run the same way.
int check_listener_drain() {
    int failures = 0;
    int port     = 0;
    {
        httplib::Server probe;  // holds one free loopback port, released when the scope ends
        port = probe.bind_to_any_port("127.0.0.1");
    }
    if (port <= 0) {
        std::cerr << "the listener drain test could not bind a loopback port\n";
        return failures + 1;
    }
    ninfer::serve::ServeOptions options;
    options.host       = "127.0.0.1";
    options.port       = port;
    options.stats_port = 0;  // one accept loop: the startup listener
    // No registry is attached and no logger is given: nothing is ever routed, so neither the
    // readiness gate nor the request loggers run and the null logger is never dereferenced.
    ninfer::serve::HttpServer server(options, nullptr);
    failures += check(server.bind(), "the drain test server could not bind the port it was given");
    server.start_serving_during_startup();
    failures += check(server.serving_during_startup(), "the startup accept loop never started");
    // What the loop answers is not asked here. httplib listens with SO_REUSEPORT, so a test
    // beside this one can hold the same port and be handed the connection: a client of this
    // server would then wait for an answer that never arrives. The lifecycle of the loop is what
    // this test owns, and serving_during_startup() reports it without a socket: true while the
    // accept thread runs, false once drain_listeners() has joined it.
    server.stop();
    server.drain_listeners();
    failures += check(!server.serving_during_startup(),
                      "drain_listeners() must have joined the startup accept loop");
    server.drain_listeners();  // idempotent: nothing joinable is left to wait for
    failures += check(!server.serving_during_startup(),
                      "a second drain_listeners() must find no accept loop to join");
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
    failures += check_static_asset_encoding();
    failures += check_listener_drain();

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
