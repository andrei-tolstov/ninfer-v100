add_library(ninfer_serve STATIC
  http_transport.cpp
  console_log.cpp
  request_validation.cpp
  structured_output.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  text_completion.cpp
  rerank.cpp
  llamacpp_http.cpp
  openai_common.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  openai_responses_store.cpp
  translate.cpp
  generation_service.cpp
  request_events.cpp
  console_stats.cpp
  operational_log.cpp
  request_log.cpp
  http_server.cpp
  monitor_routes.cpp
  mcp_proxy.cpp
  load_report.cpp
  serve_metrics.cpp
  serve_telemetry.cpp
  openai_responses_http.cpp
  serve_options.cpp
  stop_control.cpp
  model_catalog.cpp
  model_registry.cpp
)
ninfer_internal_includes(ninfer_serve)
target_link_libraries(ninfer_serve
  PUBLIC ninfer_engine Threads::Threads ninfer::json ninfer::httplib
  PRIVATE ninfer_media_acquire ninfer_product_logging ninfer_product_prompt_input
          ${NINFER_CUDART_TARGET})

# Static files are generated at build time from files in the tree or from a named local directory;
# nothing is downloaded at configure time, so offline and hermetic builds are unaffected.
add_executable(ninfer_webui_embed webui/embed.cpp)

# The monitor page is in every build: GET /monitor is how the server documents its own state to be
# read, and an option that could drop it would leave that route unanswered. Its files are in the tree,
# so embedding them costs no configure option and no network.
file(GLOB NINFER_MONITOR_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/monitor_web/*")
set(NINFER_MONITOR_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/monitor_assets.cpp")
add_custom_command(
  OUTPUT "${NINFER_MONITOR_SOURCE}"
  COMMAND ninfer_webui_embed "${NINFER_MONITOR_SOURCE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/monitor_web" monitor monitor.html
  DEPENDS ninfer_webui_embed ${NINFER_MONITOR_FILES}
  COMMENT "Embedding the monitor page from monitor_web/"
  VERBATIM)
target_sources(ninfer_serve PRIVATE "${NINFER_MONITOR_SOURCE}")

# A WebUI is compiled in only from a local directory. scripts/fetch-webui.sh unpacks llama.cpp's
# released WebUI into such a directory.
set(NINFER_WEBUI_DIR "" CACHE PATH
    "Directory of built WebUI files (with index.html) to serve from ninfer-serve; empty embeds none")
if(NINFER_WEBUI_DIR)
  if(NOT EXISTS "${NINFER_WEBUI_DIR}/index.html" AND NOT EXISTS "${NINFER_WEBUI_DIR}/index.html.gz")
    message(FATAL_ERROR "NINFER_WEBUI_DIR has no index.html: ${NINFER_WEBUI_DIR}")
  endif()
  file(GLOB_RECURSE NINFER_WEBUI_FILES CONFIGURE_DEPENDS "${NINFER_WEBUI_DIR}/*")
  set(NINFER_WEBUI_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/webui_assets.cpp")
  add_custom_command(
    OUTPUT "${NINFER_WEBUI_SOURCE}"
    COMMAND ninfer_webui_embed "${NINFER_WEBUI_SOURCE}" "${NINFER_WEBUI_DIR}"
    DEPENDS ninfer_webui_embed ${NINFER_WEBUI_FILES}
    COMMENT "Embedding the WebUI from ${NINFER_WEBUI_DIR}"
    VERBATIM)
  target_sources(ninfer_serve PRIVATE "${NINFER_WEBUI_SOURCE}")
else()
  target_sources(ninfer_serve PRIVATE webui_none.cpp)
endif()
