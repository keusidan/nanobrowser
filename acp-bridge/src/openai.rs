use crate::acp::{AcpClient, AcpImage};
use crate::clef::{is_openrouter_jev_model, is_systemone_model, run_clef_agent_turn, ClefActionDecision, ClefConfig};
use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use uuid::Uuid;

pub struct AppState {
    pub acp: AcpClient,
    pub clef: ClefConfig,
    pub http: reqwest::Client,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub stream: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct ModelItem {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}

pub enum ParsedModelReply {
    ToolCalls(Vec<(String, Value)>),
    Content(String),
}

pub async fn list_models_handler(state: Arc<AppState>) -> Response {
    let mut ids = state.acp.list_models().await.unwrap_or_else(|_| {
        vec![
            "gemini-4-neon-high".to_string(),
            "gemini-4-neon-medium".to_string(),
            "gemini-3.8-flash-medium".to_string(),
            "claude-sonnet-5-5-medium".to_string(),
        ]
    });

    if !ids.iter().any(|m| m == &state.clef.default_model) {
        ids.push(state.clef.default_model.clone());
    }
    for jev_model in ["typesafe/jev-1.14", "~typesafe/jev-latest"] {
        if !ids.iter().any(|m| m == jev_model) {
            ids.push(jev_model.to_string());
        }
    }

    let data: Vec<ModelItem> = ids
        .into_iter()
        .map(|id| ModelItem {
            owned_by: if id.starts_with("clef-flash") {
                "ollama-systemone"
            } else if is_openrouter_jev_model(&id) {
                "openrouter-systemone"
            } else {
                "antigravity-acp"
            },
            id,
            object: "model",
        })
        .collect();

    (
        StatusCode::OK,
        axum::Json(json!({
            "object": "list",
            "data": data
        })),
    )
        .into_response()
}

pub async fn chat_completions_handler(
    state: Arc<AppState>,
    req: ChatCompletionRequest,
    auth_token: Option<String>,
) -> Response {
    let stream = req.stream.unwrap_or(false);
    let completion_id = format!("chatcmpl-{}", Uuid::new_v4());
    let tool_names = extract_tool_names(req.tools.as_deref().unwrap_or(&[]));

    if is_systemone_model(&req.model) {
        let (goal, url, snapshot) = extract_clef_context(&req.messages);
        match run_clef_agent_turn(
            &state.http,
            &state.clef,
            &req.model,
            &goal,
            &url,
            snapshot.as_deref(),
            &tool_names,
            auth_token.as_deref(),
        )
        .await
        {
            Ok(ClefActionDecision::ToolCall { name, arguments }) => {
                eprintln!(
                    "[acp-bridge] model={} url={} snapshot={} -> decision=tool:{name} args={arguments}",
                    req.model,
                    url,
                    snapshot.is_some()
                );
                let parsed = ParsedModelReply::ToolCalls(vec![(name, arguments)]);
                return build_completion_response(&completion_id, &req.model, parsed, None, stream);
            }
            Ok(ClefActionDecision::Text { content }) => {
                eprintln!(
                    "[acp-bridge] model={} url={} snapshot={} -> decision=text(len={})",
                    req.model,
                    url,
                    snapshot.is_some(),
                    content.len()
                );
                let parsed = ParsedModelReply::Content(content);
                return build_completion_response(&completion_id, &req.model, parsed, None, stream);
            }
            Err(err) => {
                eprintln!(
                    "[acp-bridge] model={} url={} snapshot={} -> error={err}",
                    req.model,
                    url,
                    snapshot.is_some()
                );
                return (
                    StatusCode::BAD_GATEWAY,
                    axum::Json(json!({ "error": { "message": err, "type": "clef_error" } })),
                )
                    .into_response();
            }
        }
    }

    let (_, url, _) = extract_clef_context(&req.messages);
    let (prompt_text, images) = build_acp_prompt(&req.messages, req.tools.as_deref().unwrap_or(&[]));
    match state.acp.prompt(&req.model, &prompt_text, &images).await {
        Ok(res) => {
            let parsed = if req.tools.as_ref().is_some_and(|t| !t.is_empty()) {
                parse_tool_or_content(&res.text)
            } else {
                ParsedModelReply::Content(res.text)
            };
            match &parsed {
                ParsedModelReply::ToolCalls(calls) => {
                    let names: Vec<&str> = calls.iter().map(|(n, _)| n.as_str()).collect();
                    eprintln!(
                        "[acp-bridge] model={} url={} -> decision=tool_calls:{:?}",
                        req.model, url, names
                    );
                }
                ParsedModelReply::Content(text) => {
                    eprintln!(
                        "[acp-bridge] model={} url={} -> decision=content(len={})",
                        req.model,
                        url,
                        text.len()
                    );
                }
            }
            let usage = res.usage.map(|u| (u.input_tokens, u.output_tokens, u.total_tokens));
            build_completion_response(&completion_id, &req.model, parsed, usage, stream)
        }
        Err(err) => {
            eprintln!("[acp-bridge] model={} url={} -> acp_error={err}", req.model, url);
            (
                StatusCode::BAD_GATEWAY,
                axum::Json(json!({ "error": { "message": err, "type": "acp_error" } })),
            )
                .into_response()
        }
    }
}

fn extract_tool_names(tools: &[Value]) -> Vec<String> {
    tools
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|s| s.to_string())
        })
        .collect()
}

pub fn extract_clef_context(messages: &[Value]) -> (String, String, Option<String>) {
    let mut goal = String::new();
    let mut url = String::new();
    let mut snapshot: Option<String> = None;

    for msg in messages {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let text = flatten_content(msg.get("content"));

        if role == "user" && !text.trim().is_empty() {
            if let Some(extracted_goal) = extract_goal_line(&text) {
                goal = extracted_goal;
            }
        }

        for line in text.lines() {
            if let Some(parsed_url) = parse_active_tab_url(line) {
                url = parsed_url;
            }
        }

        if role == "tool" {
            if let Some(block) = extract_latest_page_content(&text) {
                if block.contains('[') && block.contains(']') {
                    snapshot = Some(block);
                }
            } else if text.contains('[') && text.contains(']') {
                snapshot = Some(text);
            }
        } else if role == "user" {
            if let Some(block) = extract_latest_page_content(&text) {
                if block.contains('[') && block.contains(']') {
                    snapshot = Some(block);
                }
            }
        }
    }
    if goal.is_empty() {
        goal = "Complete the user task on the current page.".to_string();
    }
    (goal, url, snapshot)
}

fn extract_goal_line(text: &str) -> Option<String> {
    let mut in_browser_state = false;
    let mut in_page_content = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        let lower = line.to_ascii_lowercase();

        if lower.starts_with("<browser-state>") {
            in_browser_state = true;
            continue;
        }
        if lower.starts_with("</browser-state>") {
            in_browser_state = false;
            continue;
        }
        if lower.starts_with("<<<page-content") {
            in_page_content = true;
            continue;
        }
        if lower.starts_with("<<<end-page-content") {
            in_page_content = false;
            continue;
        }
        if in_browser_state || in_page_content || line.is_empty() {
            continue;
        }
        if line.starts_with('<')
            || lower.starts_with("the text between the page-content markers")
            || lower.starts_with("[nanobrowser note")
            || lower.starts_with("snapshot ·")
            || lower.starts_with("active tab:")
            || lower.starts_with("other tabs:")
            || lower.starts_with("time:")
        {
            continue;
        }
        return Some(line.to_string());
    }
    None
}

fn is_url_scheme(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("chrome://")
        || lower.starts_with("brave://")
        || lower.starts_with("edge://")
        || lower.starts_with("about:")
}

fn parse_active_tab_url(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let lower = trimmed.to_ascii_lowercase();
    if !lower.starts_with("active tab:") {
        return None;
    }
    let rest = trimmed["active tab:".len()..].trim();
    if rest.to_ascii_lowercase().starts_with("none") {
        return Some("none".to_string());
    }

    // Prefer guillemet-wrapped URLs: active tab: [12] «Title» «https://...» · rev 1
    let mut search = rest;
    while let Some(open) = search.find('«') {
        let after_open = &search[open + '«'.len_utf8()..];
        if let Some(close) = after_open.find('»') {
            let candidate = after_open[..close].trim();
            if is_url_scheme(candidate) {
                return Some(candidate.to_string());
            }
            search = &after_open[close + '»'.len_utf8()..];
        } else {
            break;
        }
    }

    // Fallback: raw URL token
    for token in rest.split_whitespace() {
        let cleaned = token.trim_matches(|c: char| matches!(c, '«' | '»' | '"' | '\'' | '(' | ')' | '<' | '>'));
        if is_url_scheme(cleaned) {
            return Some(cleaned.to_string());
        }
    }

    None
}

fn extract_latest_page_content(text: &str) -> Option<String> {
    let mut latest: Option<String> = None;
    let mut cursor = text;
    while let Some(start) = cursor.find("<<<page-content") {
        let after_start = &cursor[start..];
        let Some(header_end) = after_start.find(">>>") else {
            break;
        };
        let body_start = header_end + 3;
        let rest = &after_start[body_start..];
        if let Some(end_idx) = rest.find("<<<end-page-content") {
            latest = Some(rest[..end_idx].trim().to_string());
            cursor = &rest[end_idx + "<<<end-page-content".len()..];
        } else {
            latest = Some(rest.trim().to_string());
            break;
        }
    }
    latest
}

fn flatten_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    p.get("text").and_then(|v| v.as_str()).map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn build_acp_prompt(messages: &[Value], tools: &[Value]) -> (String, Vec<AcpImage>) {
    let mut lines = Vec::new();
    let mut images = Vec::new();

    if !tools.is_empty() {
        lines.push(
            "[BRIDGE INSTRUCTION]\nYou are operating as a browser agent model behind an OpenAI-compatible bridge. NEVER invoke your own host/CLI tools (no shell commands, no file operations, no host web search). Only select tools from [AVAILABLE TOOLS] below and respond solely with a single valid JSON object matching [OUTPUT FORMAT REQUIREMENT]."
                .to_string(),
        );
    }

    for msg in messages {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let mut text_parts = Vec::new();

        match msg.get("content") {
            Some(Value::String(s)) if !s.is_empty() => text_parts.push(s.clone()),
            Some(Value::Array(arr)) => {
                for part in arr {
                    let ptype = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    if ptype == "text" {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            text_parts.push(t.to_string());
                        }
                    } else if ptype == "image_url" {
                        if let Some(url) = part
                            .get("image_url")
                            .and_then(|u| u.get("url"))
                            .and_then(|v| v.as_str())
                        {
                            if let Some(img) = parse_data_url_image(url) {
                                images.push(img);
                                text_parts.push("[Attached image]".to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if let Some(tool_calls) = msg.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tool_calls {
                let name = tc
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let args = tc
                    .pointer("/function/arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                text_parts.push(format!("[Called tool `{name}` with args: {args}]"));
            }
        }

        if role == "tool" {
            let call_id = msg.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
            lines.push(format!("[TOOL RESULT ({call_id})]: {}", text_parts.join("\n")));
        } else {
            lines.push(format!("[{}]: {}", role.to_uppercase(), text_parts.join("\n")));
        }
    }

    if !tools.is_empty() {
        let tool_specs: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let f = t.get("function")?;
                Some(json!({
                    "name": f.get("name"),
                    "description": f.get("description"),
                    "parameters": f.get("parameters")
                }))
            })
            .collect();
        let tools_json = serde_json::to_string(&tool_specs).unwrap_or_else(|_| "[]".to_string());
        lines.push(format!(
            "\n[AVAILABLE TOOLS]\n{tools_json}\n\n[OUTPUT FORMAT REQUIREMENT]\nReply ONLY with a single valid JSON object (no markdown fences, no commentary):\n- To call one or more tools: {{\"tool_calls\":[{{\"name\":\"<tool_name>\",\"arguments\":{{...}}}}]}}\n- To reply to the user without a tool call: {{\"content\":\"<your reply>\"}}"
        ));
    }

    (lines.join("\n\n"), images)
}

fn parse_data_url_image(url: &str) -> Option<AcpImage> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(";base64,")?;
    Some(AcpImage {
        mime_type: if meta.is_empty() {
            "image/png".to_string()
        } else {
            meta.to_string()
        },
        data: data.to_string(),
    })
}

pub fn parse_tool_or_content(raw: &str) -> ParsedModelReply {
    let trimmed = raw.trim();
    let candidate = strip_code_fences(trimmed);

    if let Some(parsed) = try_parse_json_reply(candidate) {
        return parsed;
    }

    if let (Some(start), Some(end)) = (candidate.find('{'), candidate.rfind('}')) {
        if start < end {
            if let Some(parsed) = try_parse_json_reply(&candidate[start..=end]) {
                return parsed;
            }
        }
    }

    ParsedModelReply::Content(raw.to_string())
}

fn strip_code_fences(s: &str) -> &str {
    let s = s.trim();
    if let Some(after_open) = s.strip_prefix("```") {
        let after_lang = after_open
            .find('\n')
            .map(|idx| &after_open[idx + 1..])
            .unwrap_or(after_open);
        return after_lang.trim().strip_suffix("```").unwrap_or(after_lang).trim();
    }
    s
}

fn try_parse_json_reply(slice: &str) -> Option<ParsedModelReply> {
    let val: Value = serde_json::from_str(slice).ok()?;
    let obj = val.as_object()?;
    if let Some(calls) = obj.get("tool_calls").and_then(|v| v.as_array()) {
        let mut out = Vec::new();
        for c in calls {
            let name = c.get("name").and_then(|v| v.as_str())?.to_string();
            let args = c.get("arguments").cloned().unwrap_or_else(|| json!({}));
            out.push((name, args));
        }
        if !out.is_empty() {
            return Some(ParsedModelReply::ToolCalls(out));
        }
    }
    if let Some(content) = obj.get("content").and_then(|v| v.as_str()) {
        return Some(ParsedModelReply::Content(content.to_string()));
    }
    None
}

fn build_completion_response(
    id: &str,
    model: &str,
    parsed: ParsedModelReply,
    usage: Option<(u64, u64, u64)>,
    stream: bool,
) -> Response {
    let usage_json = usage.map(|(prompt_tokens, completion_tokens, total_tokens)| {
        json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens
        })
    });

    if !stream {
        let (message, finish_reason) = match parsed {
            ParsedModelReply::ToolCalls(calls) => {
                let tc: Vec<Value> = calls
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (name, args))| {
                        json!({
                            "id": format!("call_{}_{}", idx, Uuid::new_v4().simple()),
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string())
                            }
                        })
                    })
                    .collect();
                (
                    json!({ "role": "assistant", "content": null, "tool_calls": tc }),
                    "tool_calls",
                )
            }
            ParsedModelReply::Content(text) => (
                json!({ "role": "assistant", "content": text }),
                "stop",
            ),
        };

        let mut body = json!({
            "id": id,
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason
            }]
        });
        if let Some(u) = usage_json {
            body["usage"] = u;
        }
        return (StatusCode::OK, axum::Json(body)).into_response();
    }

    let mut sse = String::new();
    match parsed {
        ParsedModelReply::ToolCalls(calls) => {
            let delta_calls: Vec<Value> = calls
                .into_iter()
                .enumerate()
                .map(|(idx, (name, args))| {
                    json!({
                        "index": idx,
                        "id": format!("call_{}_{}", idx, Uuid::new_v4().simple()),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string())
                        }
                    })
                })
                .collect();
            let first = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant", "tool_calls": delta_calls },
                    "finish_reason": null
                }]
            });
            sse.push_str(&format!("data: {first}\n\n"));
            let done_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }],
                "usage": usage_json
            });
            sse.push_str(&format!("data: {done_chunk}\n\n"));
        }
        ParsedModelReply::Content(text) => {
            let first = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant", "content": text },
                    "finish_reason": null
                }]
            });
            sse.push_str(&format!("data: {first}\n\n"));
            let done_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                "usage": usage_json
            });
            sse.push_str(&format!("data: {done_chunk}\n\n"));
        }
    }
    sse.push_str("data: [DONE]\n\n");

    let mut response = Response::new(Body::from(sse));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    response
}
