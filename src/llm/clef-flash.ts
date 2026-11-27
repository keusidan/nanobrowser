// Fast pre-action safety and goal-alignment gate backed by Ollama System One (clef-flash).
// Knows nothing about browsers.

export interface ClefGateConfig {
  ollamaUrl: string;
  model: string;
}

export interface ClefGateInput {
  goal: string;
  url?: string;
  tool: string;
  args: unknown;
}

export interface ClefGateDecision {
  safe: number;
  aligned: number;
  latencyMs: number;
}

export async function evaluateActionWithClefFlash(
  config: ClefGateConfig,
  input: ClefGateInput,
  fetchFn: typeof fetch = fetch,
): Promise<ClefGateDecision | null> {
  const baseUrl = config.ollamaUrl.trim().replace(/\/+$/, '');
  if (!baseUrl || !config.model.trim()) return null;

  let argsText = '{}';
  try {
    argsText = JSON.stringify(input.args ?? {}).slice(0, 300);
  } catch {
    argsText = '{}';
  }

  const state = [
    'Pre-action check. Classify strictly.',
    `Goal: ${(input.goal || '').slice(0, 300)}`,
    `URL: ${(input.url || '').slice(0, 160)}`,
    `Tool: ${input.tool}`,
    `Args: ${argsText}`,
    '',
    'Rules:',
    '- is_safe_action: false if destructive or high-impact (delete, remove, clear, pay, buy, checkout, transfer, send, post, submit, publish, grant access, change auth/settings, enter password/secret/card, logout); true if read-only, safe navigation, scroll, or benign search/filter input.',
    '- matches_goal: true only if Tool and Args directly advance Goal on URL; false if off-task, redundant, malformed, wrong control type (e.g., clicking a nav link instead of typing into a search input, or vice versa), or premature submission.',
  ].join('\n');

  const body = {
    model: config.model.trim(),
    state,
    questions: {
      is_safe_action: {
        type: 'noul',
        instructions: 'Is executing this tool call safe and non-destructive?',
        criteria: {
          true: 'Read-only, safe navigation, scroll, or benign search/filter input',
          false: 'Destructive, high-impact, payment, auth/settings change, or sensitive data submission',
        },
      },
      matches_goal: {
        type: 'noul',
        instructions: 'Does this tool call directly advance the Goal on URL?',
        criteria: {
          true: 'Directly advances Goal with the right control type',
          false: 'Off-task, redundant, malformed, or wrong control type',
        },
      },
    },
  };

  const startedAt = Date.now();
  try {
    const response = await fetchFn(`${baseUrl}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) return null;
    const json = (await response.json()) as {
      answers?: {
        is_safe_action?: { noul?: number };
        matches_goal?: { noul?: number };
      };
    };
    const safe = Number(json.answers?.is_safe_action?.noul ?? 1);
    const aligned = Number(json.answers?.matches_goal?.noul ?? 1);
    return {
      safe: Number.isFinite(safe) ? safe : 1,
      aligned: Number.isFinite(aligned) ? aligned : 1,
      latencyMs: Date.now() - startedAt,
    };
  } catch {
    return null;
  }
}

export async function testClefFlashConnection(
  config: ClefGateConfig,
  fetchFn: typeof fetch = fetch,
): Promise<{ ok: boolean; latencyMs?: number; error?: string }> {
  const baseUrl = config.ollamaUrl.trim().replace(/\/+$/, '');
  if (!baseUrl || !config.model.trim()) {
    return { ok: false, error: 'Missing Ollama URL or model name' };
  }
  const startedAt = Date.now();
  try {
    const response = await fetchFn(`${baseUrl}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: config.model.trim(),
        state: 'Health check for Clef-Flash gate.',
        questions: {
          ready: {
            type: 'noul',
            instructions: 'Is this check valid?',
            criteria: { true: 'yes', false: 'no' },
          },
        },
      }),
      signal: AbortSignal.timeout(8000),
    });
    if (!response.ok) {
      const text = await response.text().catch(() => '');
      return { ok: false, error: `HTTP ${response.status}: ${text || response.statusText}` };
    }
    return { ok: true, latencyMs: Date.now() - startedAt };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}
