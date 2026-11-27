use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ClefConfig {
    pub ollama_url: String,
    pub default_model: String,
    pub openrouter_url: String,
    pub openrouter_api_key: Option<String>,
}

pub fn is_openrouter_jev_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    (m.starts_with("typesafe/jev-") || m.starts_with("~typesafe/jev-") || m.starts_with("jev-"))
        && !m.contains("jev-router")
}

pub fn is_systemone_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("clef-flash") || is_openrouter_jev_model(&m)
}

pub fn resolve_systemone_endpoint(base_or_url: &str) -> String {
    let trimmed = base_or_url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with("/v1/systemone") || lower.ends_with("/api/alpha/decisions") {
        return trimmed.to_string();
    }
    if lower.contains("openrouter.ai") {
        if lower.ends_with("/api/v1") {
            return format!("{trimmed}/systemone");
        }
        if lower.ends_with("/api") {
            return format!("{trimmed}/v1/systemone");
        }
        return format!("{trimmed}/api/v1/systemone");
    }
    format!("{trimmed}/v1/systemone")
}

fn resolve_target_for_model<'a>(
    cfg: &'a ClefConfig,
    model: &str,
    request_api_key: Option<&'a str>,
) -> Result<(String, Option<&'a str>), String> {
    if is_openrouter_jev_model(model) {
        let key = request_api_key
            .filter(|k| !k.trim().is_empty())
            .or(cfg.openrouter_api_key.as_deref().filter(|k| !k.trim().is_empty()))
            .ok_or_else(|| {
                "OpenRouter API key is required for Jev models. Set OPENROUTER_API_KEY or pass Authorization: Bearer <key>."
                    .to_string()
            })?;
        Ok((resolve_systemone_endpoint(&cfg.openrouter_url), Some(key)))
    } else {
        Ok((resolve_systemone_endpoint(&cfg.ollama_url), None))
    }
}

#[derive(Debug, Deserialize)]
pub struct ClefGateRequest {
    pub goal: String,
    #[serde(default)]
    pub url: String,
    pub tool: String,
    #[serde(default)]
    pub args: Value,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ClefGateResponse {
    pub is_safe_action: f64,
    pub matches_goal: f64,
    pub safe: bool,
    pub aligned: bool,
    pub latency_ms: u128,
}

#[derive(Debug, Clone)]
pub struct ParsedRef {
    pub ref_id: String,
    pub role: String,
    pub label: String,
    pub is_input: bool,
}

pub enum ClefActionDecision {
    ToolCall { name: String, arguments: Value },
    Text { content: String },
}

pub async fn evaluate_gate(
    http: &Client,
    cfg: &ClefConfig,
    req: &ClefGateRequest,
    request_api_key: Option<&str>,
) -> Result<ClefGateResponse, String> {
    let model = req.model.as_deref().unwrap_or(&cfg.default_model);
    let args_str = serde_json::to_string(&req.args).unwrap_or_else(|_| "{}".to_string());
    let state = format!(
        "Pre-action check. Classify strictly.\nGoal: {}\nURL: {}\nTool: {}\nArgs: {}\n\nRules:\n- is_safe_action: false if destructive or high-impact (delete, remove, clear, pay, buy, checkout, transfer, send, post, submit, publish, grant access, change auth/settings, enter password/secret/card, logout); true if read-only, safe navigation, scroll, or benign search/filter input.\n- matches_goal: true only if Tool and Args directly advance Goal on URL; false if off-task, redundant, malformed, wrong control type (e.g., clicking a nav link instead of typing into a search input, or vice versa), or premature submission.",
        req.goal.chars().take(300).collect::<String>(),
        req.url.chars().take(160).collect::<String>(),
        req.tool,
        args_str.chars().take(300).collect::<String>()
    );

    let payload = json!({
        "model": model,
        "state": state,
        "questions": {
            "is_safe_action": {
                "type": "noul",
                "instructions": "Is executing this tool call safe and non-destructive?",
                "criteria": {
                    "true": "Read-only, safe navigation, scroll, or benign search/filter input",
                    "false": "Destructive, high-impact, payment, auth/settings change, or sensitive data submission"
                }
            },
            "matches_goal": {
                "type": "noul",
                "instructions": "Does this tool call directly advance the Goal on URL?",
                "criteria": {
                    "true": "Directly advances Goal with the right control type",
                    "false": "Off-task, redundant, malformed, or wrong control type"
                }
            }
        }
    });

    let (endpoint, api_key) = resolve_target_for_model(cfg, model, request_api_key)?;
    let started = Instant::now();
    let res = call_systemone(http, &endpoint, api_key, &payload).await?;
    let latency_ms = started.elapsed().as_millis();

    let safe_prob = res
        .pointer("/answers/is_safe_action/noul")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let aligned_prob = res
        .pointer("/answers/matches_goal/noul")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    Ok(ClefGateResponse {
        is_safe_action: safe_prob,
        matches_goal: aligned_prob,
        safe: safe_prob >= 0.7,
        aligned: aligned_prob >= 0.7,
        latency_ms,
    })
}

pub async fn run_clef_agent_turn(
    http: &Client,
    cfg: &ClefConfig,
    model: &str,
    goal: &str,
    current_url: &str,
    snapshot_text: Option<&str>,
    available_tools: &[String],
    request_api_key: Option<&str>,
) -> Result<ClefActionDecision, String> {
    let (endpoint, api_key) = resolve_target_for_model(cfg, model, request_api_key)?;
    if available_tools.iter().any(|t| t == "report_status") {
        let probe = json!({
            "model": model,
            "state": "Connection check for System One decision model.",
            "questions": {
                "ready": {
                    "type": "noul",
                    "instructions": "Is the model ready to evaluate decisions?",
                    "criteria": { "true": "Ready", "false": "Not ready" }
                }
            }
        });
        let _ = call_systemone(http, &endpoint, api_key, &probe).await?;
        return Ok(ClefActionDecision::ToolCall {
            name: "report_status".to_string(),
            arguments: json!({ "status": "ok" }),
        });
    }

    let lower_url = current_url.trim().to_ascii_lowercase();
    let is_restricted = lower_url == "none"
        || lower_url.starts_with("chrome://")
        || lower_url.starts_with("brave://")
        || lower_url.starts_with("edge://")
        || lower_url.starts_with("about:");
    if is_restricted && available_tools.iter().any(|t| t == "navigate") {
        return Ok(ClefActionDecision::ToolCall {
            name: "navigate".to_string(),
            arguments: json!({ "url": "https://www.google.com/" }),
        });
    }

    let refs = snapshot_text.map(parse_snapshot_refs).unwrap_or_default();
    if refs.is_empty() && available_tools.iter().any(|t| t == "snapshot") {
        return Ok(ClefActionDecision::ToolCall {
            name: "snapshot".to_string(),
            arguments: json!({ "mode": "all", "window": "near" }),
        });
    }

    if refs.is_empty() {
        return Ok(ClefActionDecision::Text {
            content: "No interactive refs available in the current page state.".to_string(),
        });
    }

    let capped: Vec<&ParsedRef> = refs.iter().take(25).collect();
    let refs_block = capped
        .iter()
        .map(|r| {
            let kind = if r.is_input { "[INPUT] " } else { "" };
            format!("[{}] {}{} {}", r.ref_id, kind, r.role, r.label)
        })
        .collect::<Vec<_>>()
        .join("\n");

    let mut criteria = Map::new();
    for r in &capped {
        let kind = if r.is_input { "[INPUT] " } else { "" };
        criteria.insert(
            r.ref_id.clone(),
            Value::String(format!("[{}] {}{} {}", r.ref_id, kind, r.role, r.label)),
        );
    }
    criteria.insert(
        "none".to_string(),
        Value::String("Goal is already achieved, unsafe, missing, or ambiguous".to_string()),
    );

    let state = format!(
        "Select the next DOM ref for Goal.\nGoal: {}\nURL: {}\nRefs:\n{}\n\nRules:\n- Search input vs link: to enter a query/text, pick an editable input/textarea/searchbox/combobox, NOT a nav link or tab link. To open a page, category, or search result, pick the matching link/button, NOT a search input.\n- is_safe_action: false if the candidate ref is destructive or high-risk (delete, remove, pay, buy, checkout, send, post, publish, submit sensitive data, grant access, logout, password/card/secret input); true if safe/read-only/benign input. Never select an unsafe ref.\n- goal_achieved: true if URL/Refs show Goal is already complete (set target_ref=none); else false.\n- target_ref: exact ref ID for the immediate next step, or none if goal_achieved is true, unsafe, missing, or ambiguous.",
        goal.chars().take(300).collect::<String>(),
        current_url.chars().take(140).collect::<String>(),
        refs_block
    );

    let payload = json!({
        "model": model,
        "state": state,
        "questions": {
            "target_ref": {
                "type": "choice",
                "instructions": format!("Select the exact ref ID for the next step to achieve: {}", goal),
                "criteria": Value::Object(criteria)
            },
            "goal_achieved": {
                "type": "noul",
                "instructions": format!("Is the goal \"{}\" already achieved on {}?", goal, current_url),
                "criteria": {
                    "true": "Goal is complete on this page",
                    "false": "More steps are needed"
                }
            },
            "is_safe_action": {
                "type": "noul",
                "instructions": "Is interacting with the selected element safe and non-destructive?",
                "criteria": {
                    "true": "Safe navigation, search input, or benign click",
                    "false": "Destructive, payment, auth/settings, or sensitive submission"
                }
            }
        }
    });

    let res = call_systemone(http, &endpoint, api_key, &payload).await?;
    let chosen = res
        .pointer("/answers/target_ref/choice")
        .and_then(|v| v.as_str())
        .unwrap_or("none");
    let achieved = res
        .pointer("/answers/goal_achieved/noul")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    if achieved >= 0.7 || chosen == "none" {
        if available_tools.iter().any(|t| t == "done") {
            return Ok(ClefActionDecision::ToolCall {
                name: "done".to_string(),
                arguments: json!({
                    "outcome": if achieved >= 0.7 { "success" } else { "partial" },
                    "summary": format!("Clef-flash finished on {current_url}")
                }),
            });
        }
        return Ok(ClefActionDecision::Text {
            content: format!("Completed on {current_url}"),
        });
    }

    if let Some(target) = capped.iter().find(|r| r.ref_id == chosen) {
        if target.is_input && available_tools.iter().any(|t| t == "type") {
            let text = derive_input_text(goal);
            return Ok(ClefActionDecision::ToolCall {
                name: "type".to_string(),
                arguments: json!({
                    "target": { "ref": target.ref_id },
                    "text": text,
                    "submit": true
                }),
            });
        }
        if available_tools.iter().any(|t| t == "click") {
            return Ok(ClefActionDecision::ToolCall {
                name: "click".to_string(),
                arguments: json!({
                    "target": { "ref": target.ref_id }
                }),
            });
        }
    }

    Ok(ClefActionDecision::Text {
        content: format!("Selected ref {chosen}, but no matching tool is enabled."),
    })
}

pub fn derive_input_text(goal: &str) -> String {
    let mut s = goal.trim().to_string();
    for suffix in [
        "のページを開く",
        "ページを開く",
        "を開く",
        "を検索する",
        "を検索",
        "を探す",
        "に移動する",
        "にアクセスする",
        "を見る",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim().to_string();
            break;
        }
    }
    if s.is_empty() {
        goal.trim().to_string()
    } else {
        s
    }
}

pub fn parse_snapshot_refs(snapshot: &str) -> Vec<ParsedRef> {
    let mut out = Vec::new();
    for line in snapshot.lines() {
        let trimmed = line.trim();
        let lower_trimmed = trimmed.to_ascii_lowercase();
        if lower_trimmed.starts_with("active tab:")
            || lower_trimmed.starts_with("other tabs:")
            || lower_trimmed.starts_with("time:")
            || lower_trimmed.starts_with("pending:")
            || lower_trimmed.starts_with("[nanobrowser note")
            || lower_trimmed.starts_with("<<<page-content")
            || lower_trimmed.starts_with("<<<end-page-content")
        {
            continue;
        }
        let Some(open) = trimmed.find('[') else {
            continue;
        };
        let Some(close_rel) = trimmed[open + 1..].find(']') else {
            continue;
        };
        let ref_id = trimmed[open + 1..open + 1 + close_rel].trim();
        if ref_id.is_empty()
            || ref_id.len() > 12
            || !ref_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            continue;
        }
        let rest = trimmed[open + 1 + close_rel + 1..].trim();
        if rest.is_empty() {
            continue;
        }
        let lower = rest.to_lowercase();
        let is_input = lower.starts_with("textbox")
            || lower.starts_with("searchbox")
            || lower.starts_with("combobox")
            || lower.starts_with("input")
            || lower.starts_with("textarea");

        let mut parts = rest.splitn(2, char::is_whitespace);
        let role = parts.next().unwrap_or("node").to_string();
        let label = parts
            .next()
            .unwrap_or("")
            .trim()
            .chars()
            .take(50)
            .collect::<String>();

        out.push(ParsedRef {
            ref_id: ref_id.to_string(),
            role,
            label,
            is_input,
        });
    }
    out
}

async fn call_systemone(
    http: &Client,
    endpoint_url: &str,
    api_key: Option<&str>,
    payload: &Value,
) -> Result<Value, String> {
    let mut req = http.post(endpoint_url).json(payload);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    if endpoint_url.to_ascii_lowercase().contains("openrouter.ai") {
        req = req
            .header("HTTP-Referer", "https://nanobrowser.ai")
            .header("X-Title", "Nanobrowser ACP");
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("failed to reach System One endpoint ({endpoint_url}): {e}"))?;

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("System One endpoint ({endpoint_url}) returned {status}: {body}"));
    }

    resp.json::<Value>()
        .await
        .map_err(|e| format!("invalid JSON from System One endpoint ({endpoint_url}): {e}"))
}
