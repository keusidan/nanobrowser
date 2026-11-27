mod acp;
mod clef;
mod openai;

use acp::AcpClient;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clef::{evaluate_gate, ClefConfig, ClefGateRequest};
use openai::{chat_completions_handler, list_models_handler, AppState, ChatCompletionRequest};
use serde_json::json;
use std::env;
use std::sync::Arc;

async fn cors_middleware(req: Request<Body>, next: Next) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let allowed = origin.as_deref().is_some_and(|o| {
        o.starts_with("chrome-extension://")
            || o.starts_with("http://localhost")
            || o.starts_with("http://127.0.0.1")
    });

    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(&mut resp, if allowed { origin.as_deref() } else { None });
        return resp;
    }

    let mut resp = next.run(req).await;
    apply_cors_headers(&mut resp, if allowed { origin.as_deref() } else { None });
    resp
}

fn apply_cors_headers(resp: &mut Response, origin: Option<&str>) {
    let headers = resp.headers_mut();
    if let Some(o) = origin {
        if let Ok(val) = HeaderValue::from_str(o) {
            headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, val);
        }
    } else {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type"),
    );
}

async fn health_handler() -> impl IntoResponse {
    Json(json!({ "ok": true, "service": "acp-bridge" }))
}

async fn models_route(State(state): State<Arc<AppState>>) -> Response {
    list_models_handler(state).await
}

async fn chat_route(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    chat_completions_handler(state, req).await
}

async fn clef_gate_route(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ClefGateRequest>,
) -> Response {
    match evaluate_gate(&state.http, &state.clef, &req).await {
        Ok(res) => (StatusCode::OK, Json(res)).into_response(),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": { "message": err } })),
        )
            .into_response(),
    }
}

#[tokio::main]
async fn main() {
    let bind_addr = env::var("ACP_BRIDGE_BIND").unwrap_or_else(|_| "127.0.0.1:11435".to_string());
    let agy_bin = env::var("AGY_BIN").unwrap_or_else(|_| "agy".to_string());
    let cwd = env::var("ACP_CWD")
        .ok()
        .or_else(|| env::current_dir().ok().map(|p| p.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "/tmp".to_string());
    let ollama_url = env::var("OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
    let clef_model = env::var("CLEF_MODEL").unwrap_or_else(|_| "clef-flash:9b-q8_0-4k".to_string());

    let state = Arc::new(AppState {
        acp: AcpClient::new(agy_bin, cwd),
        clef: ClefConfig {
            ollama_url,
            default_model: clef_model,
        },
        http: reqwest::Client::new(),
    });

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_route))
        .route("/v1/chat/completions", post(chat_route))
        .route("/v1/clef/gate", post(clef_gate_route))
        .with_state(state)
        .layer(middleware::from_fn(cors_middleware));

    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .expect("failed to bind ACP bridge listener");
    eprintln!("acp-bridge listening on http://{bind_addr}");
    axum::serve(listener, app).await.expect("server failed");
}

#[cfg(test)]
mod tests {
    use super::clef::{derive_input_text, parse_snapshot_refs};
    use super::openai::{extract_clef_context, parse_tool_or_content, ParsedModelReply};
    use serde_json::json;

    #[test]
    fn parses_fenced_tool_call_json() {
        let raw = "```json\n{\"tool_calls\":[{\"name\":\"report_status\",\"arguments\":{\"status\":\"ok\"}}]}\n```";
        match parse_tool_or_content(raw) {
            ParsedModelReply::ToolCalls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].0, "report_status");
                assert_eq!(calls[0].1["status"], "ok");
            }
            ParsedModelReply::Content(_) => panic!("expected tool call"),
        }
    }

    #[test]
    fn parses_snapshot_refs_and_input_roles() {
        let snap = "- [a1] link Home\n- [a2] searchbox Google Search\n- [a3] button Submit";
        let refs = parse_snapshot_refs(snap);
        assert_eq!(refs.len(), 3);
        assert!(!refs[0].is_input);
        assert!(refs[1].is_input);
        assert_eq!(refs[1].ref_id, "a2");
        assert!(!refs[2].is_input);
    }

    #[test]
    fn derives_japanese_search_query() {
        assert_eq!(derive_input_text("githubのarce.aiのページを開く"), "githubのarce.ai");
        assert_eq!(derive_input_text("rust tokio を検索する"), "rust tokio");
    }

    #[test]
    fn extracts_nanobrowser_browser_state_and_inlined_snapshot() {
        let messages = vec![json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "githubのarce.aiのページを開く" },
                {
                    "type": "text",
                    "text": "The text between the page-content markers comes from the web page.\n<<<page-content 000000000000 site=www.google.com>>>\n- [a1] searchbox 検索\n- [a2] button Google 検索\n<<<end-page-content 000000000000>>>"
                },
                {
                    "type": "text",
                    "text": "<browser-state>\ntime: 2026-11-28 03:27 (Asia/Tokyo) · mode: ask\nactive tab: [12] «Google» «https://www.google.com/» · rev 1\nother tabs: [15] «New Tab» «brave://newtab/»\n</browser-state>"
                }
            ]
        })];

        let (goal, url, snapshot) = extract_clef_context(&messages);
        assert_eq!(goal, "githubのarce.aiのページを開く");
        assert_eq!(url, "https://www.google.com/");
        let snap = snapshot.expect("inlined snapshot should be extracted");
        let refs = parse_snapshot_refs(&snap);
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].ref_id, "a1");
        assert!(refs[0].is_input);
        assert_eq!(refs[1].ref_id, "a2");
    }

    #[test]
    fn ignores_tab_headers_and_notes_in_snapshot_refs() {
        let snap = "active tab: [12] «Google» «https://www.google.com/» · rev 1\nother tabs: [15] «Docs» «https://example.com/»\n[Nanobrowser note: selection attached]\n- [b1] link Docs";
        let refs = parse_snapshot_refs(snap);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].ref_id, "b1");
    }
}
