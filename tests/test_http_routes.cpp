#include "serve/http_server.h"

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

    // The asset route names one path segment: anything with a separator in it never reaches a
    // handler, so the handler is never asked to decide what a path means.
    httplib::Server monitor_server;
    monitor_server.Get("/monitor", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("page", "text/html");
    });
    monitor_server.Get(R"(/monitor/([A-Za-z0-9._-]+))", [](const httplib::Request& req, httplib::Response& res) {
        res.set_content(req.matches.size() > 1 ? req.matches[1].str() : "", "text/plain");
    });
    const int monitor_port = monitor_server.bind_to_any_port("127.0.0.1");
    failures += check(monitor_port > 0, "monitor test server could not bind a loopback port");
    if (monitor_port > 0) {
        std::thread monitor_listener([&monitor_server] { monitor_server.listen_after_bind(); });
        monitor_server.wait_until_ready();
        httplib::Client monitor_client("127.0.0.1", monitor_port);
        const auto monitor_get = [&monitor_client](const char* path) {
            const httplib::Result result = monitor_client.Get(path);
            return result ? result->status : -1;
        };
        const httplib::Result page = monitor_client.Get("/monitor");
        const httplib::Result asset = monitor_client.Get("/monitor/monitor.js");
        failures += check(page && page->status == 200 && page->body == "page",
                          "the monitor page route does not answer");
        failures += check(asset && asset->status == 200 && asset->body == "monitor.js",
                          "a monitor asset route lost the name it was given");
        failures += check(monitor_get("/monitor/a/b") == 404 &&
                              monitor_get("/monitor/monitor.js/") == 404 &&
                              monitor_get("/monitoring") == 404,
                          "the asset route accepted more than one path segment");
        monitor_server.stop();
        monitor_listener.join();
    }

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
