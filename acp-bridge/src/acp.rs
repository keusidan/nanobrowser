use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub struct AcpImage {
    pub data: String,
    pub mime_type: String,
}

#[derive(Debug, Clone)]
pub struct AcpUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct AcpPromptResult {
    pub text: String,
    pub usage: Option<AcpUsage>,
}

struct AcpProcess {
    child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    available_models: Vec<String>,
    current_model_id: Option<String>,
}

pub struct AcpClient {
    agy_bin: String,
    cwd: String,
    next_id: AtomicU64,
    inner: Mutex<Option<AcpProcess>>,
}

impl AcpClient {
    pub fn new(agy_bin: String, cwd: String) -> Self {
        Self {
            agy_bin,
            cwd,
            next_id: AtomicU64::new(1),
            inner: Mutex::new(None),
        }
    }

    fn alloc_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    async fn spawn_and_init(&self) -> Result<AcpProcess, String> {
        let mut child = Command::new(&self.agy_bin)
            .args(["acp", "--stdio"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("failed to spawn {} acp --stdio: {e}", self.agy_bin))?;

        let stdin = child.stdin.take().ok_or("missing child stdin")?;
        let stdout = child.stdout.take().ok_or("missing child stdout")?;
        let lines = BufReader::new(stdout).lines();

        let mut proc = AcpProcess {
            child,
            stdin,
            lines,
            available_models: Vec::new(),
            current_model_id: None,
        };

        let init_id = self.alloc_id();
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {
                    "name": "nanobrowser-acp-bridge",
                    "version": "0.1.0"
                }
            }
        });
        Self::send_line(&mut proc.stdin, &init_req).await?;
        let init_res = Self::read_until_id(&mut proc, init_id, &mut Vec::new()).await?;
        if let Some(err) = init_res.get("error") {
            return Err(format!("ACP initialize failed: {err}"));
        }

        Ok(proc)
    }

    async fn send_line(stdin: &mut ChildStdin, payload: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(payload).map_err(|e| e.to_string())?;
        line.push('\n');
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("failed to write to ACP stdin: {e}"))?;
        stdin
            .flush()
            .await
            .map_err(|e| format!("failed to flush ACP stdin: {e}"))?;
        Ok(())
    }

    async fn read_until_id(
        proc: &mut AcpProcess,
        target_id: u64,
        chunks: &mut Vec<String>,
    ) -> Result<Value, String> {
        loop {
            let line = proc
                .lines
                .next_line()
                .await
                .map_err(|e| format!("failed reading ACP stdout: {e}"))?
                .ok_or_else(|| "ACP server closed stdout unexpectedly".to_string())?;

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };

            // Deny permission requests from the agent so it operates strictly as a browser LLM.
            if let (Some(req_id), Some(method)) = (msg.get("id"), msg.get("method").and_then(|m| m.as_str())) {
                if method == "session/request_permission" {
                    let reply = json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "outcome": { "outcome": "cancelled" }
                        }
                    });
                    let _ = Self::send_line(&mut proc.stdin, &reply).await;
                    continue;
                }
            }

            if msg.get("method").and_then(|m| m.as_str()) == Some("session/update") {
                if let Some(update) = msg.get("params").and_then(|p| p.get("update")) {
                    if update.get("sessionUpdate").and_then(|s| s.as_str()) == Some("agent_message_chunk") {
                        if let Some(content) = update.get("content") {
                            if content.get("type").and_then(|t| t.as_str()) == Some("text") {
                                if let Some(t) = content.get("text").and_then(|v| v.as_str()) {
                                    chunks.push(t.to_string());
                                }
                            }
                        }
                    }
                }
                continue;
            }

            if msg.get("id").and_then(|v| v.as_u64()) == Some(target_id) {
                return Ok(msg);
            }
        }
    }

    async fn ensure_process<'a>(&'a self, guard: &'a mut Option<AcpProcess>) -> Result<&'a mut AcpProcess, String> {
        let needs_spawn = match guard.as_mut() {
            Some(proc) => match proc.child.try_wait() {
                Ok(Some(_)) | Err(_) => true,
                Ok(None) => false,
            },
            None => true,
        };
        if needs_spawn {
            *guard = Some(self.spawn_and_init().await?);
        }
        Ok(guard.as_mut().expect("process initialized"))
    }

    async fn open_session(&self, proc: &mut AcpProcess) -> Result<String, String> {
        let sess_id = self.alloc_id();
        let req = json!({
            "jsonrpc": "2.0",
            "id": sess_id,
            "method": "session/new",
            "params": {
                "cwd": self.cwd,
                "mcpServers": []
            }
        });
        Self::send_line(&mut proc.stdin, &req).await?;
        let res = Self::read_until_id(proc, sess_id, &mut Vec::new()).await?;
        if let Some(err) = res.get("error") {
            return Err(format!("ACP session/new failed: {err}"));
        }

        let result = res.get("result").ok_or("missing result in session/new")?;
        if let Some(models) = result
            .get("models")
            .and_then(|m| m.get("availableModels"))
            .and_then(|a| a.as_array())
        {
            let ids: Vec<String> = models
                .iter()
                .filter_map(|m| m.get("modelId").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .collect();
            if !ids.is_empty() {
                proc.available_models = ids;
            }
        }
        if let Some(cur) = result
            .get("models")
            .and_then(|m| m.get("currentModelId"))
            .and_then(|v| v.as_str())
        {
            proc.current_model_id = Some(cur.to_string());
        }

        result
            .get("sessionId")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| "missing sessionId in session/new".to_string())
    }

    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        let mut guard = self.inner.lock().await;
        let proc = self.ensure_process(&mut guard).await?;
        if proc.available_models.is_empty() {
            let _ = self.open_session(proc).await?;
        }
        Ok(proc.available_models.clone())
    }

    pub async fn prompt(
        &self,
        model_id: &str,
        text_prompt: &str,
        images: &[AcpImage],
    ) -> Result<AcpPromptResult, String> {
        let mut guard = self.inner.lock().await;
        let proc = self.ensure_process(&mut guard).await?;

        let session_id = match self.open_session(proc).await {
            Ok(id) => id,
            Err(_) => {
                *guard = Some(self.spawn_and_init().await?);
                let fresh = guard.as_mut().expect("respawned");
                self.open_session(fresh).await?
            }
        };
        let proc = guard.as_mut().expect("active process");

        if !model_id.is_empty()
            && model_id != "agy-default"
            && proc.current_model_id.as_deref() != Some(model_id)
        {
            let set_id = self.alloc_id();
            let set_req = json!({
                "jsonrpc": "2.0",
                "id": set_id,
                "method": "session/set_model",
                "params": {
                    "sessionId": session_id,
                    "modelId": model_id
                }
            });
            if Self::send_line(&mut proc.stdin, &set_req).await.is_ok() {
                let _ = Self::read_until_id(proc, set_id, &mut Vec::new()).await;
            }
        }

        let mut prompt_blocks = vec![json!({
            "type": "text",
            "text": text_prompt
        })];
        for img in images {
            prompt_blocks.push(json!({
                "type": "image",
                "data": img.data,
                "mimeType": img.mime_type
            }));
        }

        let prompt_id = self.alloc_id();
        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": prompt_id,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": prompt_blocks
            }
        });
        Self::send_line(&mut proc.stdin, &prompt_req).await?;

        let mut chunks = Vec::new();
        let res = Self::read_until_id(proc, prompt_id, &mut chunks).await?;
        if let Some(err) = res.get("error") {
            return Err(format!("ACP session/prompt failed: {err}"));
        }

        let usage = res.get("result").and_then(|r| r.get("usage")).map(|u| AcpUsage {
            input_tokens: u.get("inputTokens").and_then(|v| v.as_u64()).unwrap_or(0),
            output_tokens: u.get("outputTokens").and_then(|v| v.as_u64()).unwrap_or(0),
            total_tokens: u.get("totalTokens").and_then(|v| v.as_u64()).unwrap_or(0),
        });

        Ok(AcpPromptResult {
            text: chunks.concat(),
            usage,
        })
    }
}
