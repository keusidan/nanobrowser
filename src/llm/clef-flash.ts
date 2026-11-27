// Fast pre-action safety and goal-alignment gate backed by System One decision models
// (local Ollama clef-flash or OpenRouter official TypeSafe Jev).
// Knows nothing about browsers.

export const CLEF_FLASH_KEY_ID = '__clef_flash__';
export const OLLAMA_SYSTEMONE_URL = 'http://127.0.0.1:11434';
export const OLLAMA_CLEF_DEFAULT_MODEL = 'clef-flash:9b-q8_0-4k';
export const OPENROUTER_SYSTEMONE_URL = 'https://openrouter.ai/api/v1/systemone';
export const OPENROUTER_JEV_DEFAULT_MODEL = 'typesafe/jev-1.14';

export interface ClefGateConfig {
  ollamaUrl: string;
  model: string;
  apiKey?: string;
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

export function resolveSystemOneEndpoint(baseUrl: string): string {
  const trimmed = baseUrl.trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  const lower = trimmed.toLowerCase();
  if (lower.endsWith('/v1/systemone') || lower.endsWith('/api/alpha/decisions')) {
    return trimmed;
  }
  if (lower.includes('openrouter.ai')) {
    if (lower.endsWith('/api/v1')) return `${trimmed}/systemone`;
    if (lower.endsWith('/api')) return `${trimmed}/v1/systemone`;
    return `${trimmed}/api/v1/systemone`;
  }
  return `${trimmed}/v1/systemone`;
}

function buildSystemOneHeaders(endpoint: string, apiKey?: string): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const key = apiKey?.trim();
  if (key) {
    headers.Authorization = `Bearer ${key}`;
  }
  if (endpoint.toLowerCase().includes('openrouter.ai')) {
    headers['HTTP-Referer'] = 'https://nanobrowser.ai';
    headers['X-Title'] = 'Nanobrowser ACP';
  }
  return headers;
}

export async function evaluateActionWithClefFlash(
  config: ClefGateConfig,
  input: ClefGateInput,
  fetchFn: typeof fetch = fetch,
): Promise<ClefGateDecision | null> {
  const endpoint = resolveSystemOneEndpoint(config.ollamaUrl);
  if (!endpoint || !config.model.trim()) return null;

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
    const response = await fetchFn(endpoint, {
      method: 'POST',
      credentials: 'omit',
      headers: buildSystemOneHeaders(endpoint, config.apiKey),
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
  const endpoint = resolveSystemOneEndpoint(config.ollamaUrl);
  if (!endpoint || !config.model.trim()) {
    return { ok: false, error: 'Missing System One URL or model name' };
  }
  const startedAt = Date.now();
  try {
    const response = await fetchFn(endpoint, {
      method: 'POST',
      credentials: 'omit',
      headers: buildSystemOneHeaders(endpoint, config.apiKey),
      body: JSON.stringify({
        model: config.model.trim(),
        state: 'Health check for System One gate.',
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
