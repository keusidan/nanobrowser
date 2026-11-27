// Native System One LanguageModel adapter for TypeSafe Jev via OpenRouter (or TypeSafe official API).
// Allows adding Jev directly as a Nanobrowser provider card without running a local bridge.
import type { LanguageModel } from 'ai';
import { OPENROUTER_SYSTEMONE_URL, resolveSystemOneEndpoint } from './clef-flash';
import type { ChatModel, CreateModelOptions, ModelSpec } from './providers';

export interface ParsedJevRef {
  refId: string;
  role: string;
  label: string;
  isInput: boolean;
}

interface PromptMessage {
  role: string;
  content: unknown;
}

interface ToolDef {
  name: string;
  description?: string;
}

function flattenPromptContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  const parts: string[] = [];
  for (const item of content) {
    if (!item || typeof item !== 'object') continue;
    const part = item as Record<string, unknown>;
    if (part.type === 'text' && typeof part.text === 'string') {
      parts.push(part.text);
    } else if (part.type === 'tool-result') {
      if (typeof part.output === 'string') {
        parts.push(part.output);
      } else if (part.output && typeof part.output === 'object') {
        const out = part.output as Record<string, unknown>;
        if (typeof out.value === 'string') parts.push(out.value);
        else if (Array.isArray(out.value)) parts.push(flattenPromptContent(out.value));
      } else if (typeof part.result === 'string') {
        parts.push(part.result);
      }
    }
  }
  return parts.join('\n');
}

function isUrlScheme(s: string): boolean {
  const lower = s.toLowerCase();
  return (
    lower.startsWith('http://') ||
    lower.startsWith('https://') ||
    lower.startsWith('chrome://') ||
    lower.startsWith('brave://') ||
    lower.startsWith('edge://') ||
    lower.startsWith('about:')
  );
}

function parseActiveTabUrl(line: string): string | null {
  const trimmed = line.trim();
  if (!trimmed.toLowerCase().startsWith('active tab:')) return null;
  const rest = trimmed.slice('active tab:'.length).trim();
  if (rest.toLowerCase().startsWith('none')) return 'none';

  const guillemetMatches = rest.matchAll(/«([^»]+)»/g);
  for (const m of guillemetMatches) {
    const candidate = (m[1] ?? '').trim();
    if (isUrlScheme(candidate)) return candidate;
  }

  for (const token of rest.split(/\s+/)) {
    const cleaned = token.replace(/^[«»"'(<>]+|[«»"')<>]+$/g, '');
    if (isUrlScheme(cleaned)) return cleaned;
  }
  return null;
}

function extractGoalLine(text: string): string | null {
  let inBrowserState = false;
  let inPageContent = false;
  const kept: string[] = [];
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    const lower = line.toLowerCase();
    if (lower.startsWith('<browser-state>')) {
      inBrowserState = true;
      continue;
    }
    if (lower.startsWith('</browser-state>')) {
      inBrowserState = false;
      continue;
    }
    if (lower.startsWith('<<<page-content')) {
      inPageContent = true;
      continue;
    }
    if (lower.startsWith('<<<end-page-content')) {
      inPageContent = false;
      continue;
    }
    if (inBrowserState || inPageContent || !line) continue;
    if (
      line.startsWith('<') ||
      lower.startsWith('the text between the page-content markers') ||
      lower.startsWith('[nanobrowser note') ||
      lower.startsWith('snapshot ·') ||
      lower.startsWith('active tab:') ||
      lower.startsWith('other tabs:') ||
      lower.startsWith('time:')
    ) {
      continue;
    }
    kept.push(line);
  }
  if (kept.length === 0) return null;
  const joined = kept.join('\n');
  if (joined.length <= 1200) return joined;
  // Preserve both the beginning (items) and the end (instructions) for long multi-line prompts.
  return `${joined.slice(0, 600)}\n...\n${joined.slice(-550)}`;
}

function extractLatestPageContent(text: string): string | null {
  let latest: string | null = null;
  let idx = 0;
  while (true) {
    const start = text.indexOf('<<<page-content', idx);
    if (start === -1) break;
    const headerEnd = text.indexOf('>>>', start);
    if (headerEnd === -1) break;
    const bodyStart = headerEnd + 3;
    const endIdx = text.indexOf('<<<end-page-content', bodyStart);
    if (endIdx === -1) {
      latest = text.slice(bodyStart).trim();
      break;
    }
    latest = text.slice(bodyStart, endIdx).trim();
    idx = endIdx + '<<<end-page-content'.length;
  }
  return latest;
}

export function extractJevContext(prompt: PromptMessage[]): { goal: string; url: string; snapshot: string | null } {
  let goal = '';
  let url = '';
  let snapshot: string | null = null;

  for (const msg of prompt) {
    const text = flattenPromptContent(msg.content);
    if (msg.role === 'user' && text.trim()) {
      const foundGoal = extractGoalLine(text);
      if (foundGoal) goal = foundGoal;
    }
    for (const line of text.split('\n')) {
      const parsed = parseActiveTabUrl(line);
      if (parsed) url = parsed;
    }
    if (msg.role === 'tool') {
      const block = extractLatestPageContent(text);
      if (block && block.includes('[') && block.includes(']')) {
        snapshot = block;
      } else if (text.includes('[') && text.includes(']')) {
        snapshot = text;
      }
    } else if (msg.role === 'user') {
      const block = extractLatestPageContent(text);
      if (block && block.includes('[') && block.includes(']')) {
        snapshot = block;
      }
    }
  }

  return {
    goal: goal || 'Complete the user task on the current page.',
    url,
    snapshot,
  };
}

export function parseJevSnapshotRefs(snapshot: string): ParsedJevRef[] {
  const out: ParsedJevRef[] = [];
  for (const raw of snapshot.split('\n')) {
    const trimmed = raw.trim();
    const lower = trimmed.toLowerCase();
    if (
      lower.startsWith('active tab:') ||
      lower.startsWith('other tabs:') ||
      lower.startsWith('time:') ||
      lower.startsWith('pending:') ||
      lower.startsWith('[nanobrowser note') ||
      lower.startsWith('<<<page-content') ||
      lower.startsWith('<<<end-page-content')
    ) {
      continue;
    }
    const open = trimmed.indexOf('[');
    if (open === -1) continue;
    const close = trimmed.indexOf(']', open + 1);
    if (close === -1) continue;
    const refId = trimmed.slice(open + 1, close).trim();
    if (!refId || refId.length > 12 || !/^[a-zA-Z0-9_-]+$/.test(refId)) continue;
    const rest = trimmed.slice(close + 1).trim();
    if (!rest) continue;
    const restLower = rest.toLowerCase();
    const isInput =
      restLower.startsWith('textbox') ||
      restLower.startsWith('searchbox') ||
      restLower.startsWith('combobox') ||
      restLower.startsWith('input') ||
      restLower.startsWith('textarea');
    const [role, ...labelParts] = rest.split(/\s+/);
    out.push({
      refId,
      role: role || 'node',
      label: labelParts.join(' ').trim().slice(0, 50),
      isInput,
    });
  }
  return out;
}

export function deriveJevInputText(goal: string): string {
  let s = goal.trim();
  for (const suffix of [
    'のページを開く',
    'ページを開く',
    'を開く',
    'を検索する',
    'を検索',
    'を探す',
    'に移動する',
    'にアクセスする',
    'を見る',
  ]) {
    if (s.endsWith(suffix)) {
      s = s.slice(0, -suffix.length).trim();
      break;
    }
  }
  return s || goal.trim();
}

interface SystemOneResponse {
  answers?: Record<string, { noul?: number; choice?: string }>;
  usage?: { input_tokens?: number; prompt_tokens?: number; cost?: number };
}

export function normalizeJevRoute(
  endpoint: string,
  modelName: string,
  apiKey: string | undefined,
): { endpoint: string; modelName: string } {
  const key = apiKey?.trim() ?? '';
  const lowerEndpoint = endpoint.toLowerCase();
  // Auto-route TypeSafe direct keys (e.g., jv_live_..., jv_..., ts_...) to api.typesafe.ai
  const looksLikeTypeSafeDirectKey =
    (key.startsWith('apikey_') || key.startsWith('jv_') || key.startsWith('ts_')) && !key.startsWith('sk-or-');

  let finalEndpoint = endpoint;
  if (looksLikeTypeSafeDirectKey && lowerEndpoint.includes('openrouter.ai')) {
    finalEndpoint = 'https://api.typesafe.ai/v1/systemone';
  }

  let finalModel = modelName.trim();
  if (finalEndpoint.toLowerCase().includes('api.typesafe.ai')) {
    finalModel = finalModel.replace(/^~?typesafe\//i, '');
  }
  return { endpoint: finalEndpoint, modelName: finalModel };
}

async function callSystemOne(
  rawEndpoint: string,
  apiKey: string | undefined,
  payload: Record<string, unknown>,
  fetchFn: typeof fetch,
  signal?: AbortSignal,
): Promise<SystemOneResponse> {
  const key = apiKey?.trim();
  const routed = normalizeJevRoute(rawEndpoint, String(payload.model ?? ''), key);
  const endpoint = routed.endpoint;
  const finalPayload = { ...payload, model: routed.modelName };
  const lowerEndpoint = endpoint.toLowerCase();
  const isCloud = lowerEndpoint.includes('openrouter.ai') || lowerEndpoint.includes('api.typesafe.ai');

  if (isCloud && !key) {
    throw Object.assign(
      new Error(
        'API key is missing for Jev. Open Settings → Providers → Jev (OpenRouter / TypeSafe), paste your OpenRouter key (sk-or-v1-...) or TypeSafe key (jv_...), and click Save.',
      ),
      { statusCode: 401 },
    );
  }
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (key) headers.Authorization = `Bearer ${key}`;
  if (lowerEndpoint.includes('openrouter.ai')) {
    headers['HTTP-Referer'] = 'https://nanobrowser.ai';
    headers['X-Title'] = 'Nanobrowser ACP';
  }
  const response = await fetchFn(endpoint, {
    method: 'POST',
    credentials: 'omit',
    headers,
    body: JSON.stringify(finalPayload),
    signal,
  });
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    let msg = text || response.statusText;
    try {
      const parsed = JSON.parse(text) as {
        error?: { message?: string };
        detail?: { message?: string } | string;
      };
      if (parsed?.error?.message) msg = parsed.error.message;
      else if (typeof parsed?.detail === 'string') msg = parsed.detail;
      else if (parsed?.detail?.message) msg = parsed.detail.message;
    } catch {
      // keep raw text
    }
    if (response.status === 401 && lowerEndpoint.includes('openrouter.ai') && key && !key.startsWith('sk-or-')) {
      msg = `${msg} (OpenRouter requires an sk-or-v1-... API key; for a TypeSafe key, use https://api.typesafe.ai/v1/systemone)`;
    }
    throw Object.assign(new Error(`HTTP ${response.status}: ${msg}`), { statusCode: response.status });
  }
  return (await response.json()) as SystemOneResponse;
}

interface JevTurnOutcome {
  toolCall?: { name: string; input: Record<string, unknown> };
  text?: string;
  inputTokens: number;
  cost?: number;
}

async function runJevTurn(
  spec: ModelSpec,
  prompt: PromptMessage[],
  tools: ToolDef[],
  fetchFn: typeof fetch,
  signal?: AbortSignal,
): Promise<JevTurnOutcome> {
  const endpoint = resolveSystemOneEndpoint(spec.baseUrl?.trim() || OPENROUTER_SYSTEMONE_URL);
  const toolNames = new Set(tools.map(t => t.name));

  // Connection test probe
  if (toolNames.has('report_status')) {
    const res = await callSystemOne(
      endpoint,
      spec.apiKey,
      {
        model: spec.modelName,
        state: 'Connection check for Jev System One decision model.',
        questions: {
          ready: {
            type: 'noul',
            instructions: 'Is the model ready to evaluate decisions?',
            criteria: { true: 'Ready', false: 'Not ready' },
          },
        },
      },
      fetchFn,
      signal,
    );
    return {
      toolCall: { name: 'report_status', input: { status: 'ok' } },
      inputTokens: res.usage?.input_tokens ?? res.usage?.prompt_tokens ?? 10,
      cost: res.usage?.cost,
    };
  }

  const { goal, url, snapshot } = extractJevContext(prompt);
  const lowerUrl = url.trim().toLowerCase();
  const isRestricted =
    lowerUrl === 'none' ||
    lowerUrl.startsWith('chrome://') ||
    lowerUrl.startsWith('brave://') ||
    lowerUrl.startsWith('edge://') ||
    lowerUrl.startsWith('about:');

  if (isRestricted && toolNames.has('navigate')) {
    return {
      toolCall: { name: 'navigate', input: { url: 'https://www.google.com/' } },
      inputTokens: 0,
    };
  }

  const refs = snapshot ? parseJevSnapshotRefs(snapshot) : [];
  if (refs.length === 0 && toolNames.has('snapshot')) {
    return {
      toolCall: { name: 'snapshot', input: { mode: 'all', window: 'near' } },
      inputTokens: 0,
    };
  }

  if (refs.length === 0) {
    return {
      text: 'No interactive refs available in the current page state.',
      inputTokens: 0,
    };
  }

  const capped = refs.slice(0, 40);
  const refsBlock = capped
    .map(r => `[${r.refId}] ${r.isInput ? '[INPUT] ' : ''}${r.role} ${r.label}`.trim())
    .join('\n');
  const criteria: Record<string, string> = {};
  for (const r of capped) {
    criteria[r.refId] = `[${r.refId}] ${r.isInput ? '[INPUT] ' : ''}${r.role} ${r.label}`.trim();
  }
  criteria.none = 'Goal is already achieved, unsafe, missing, or ambiguous';

  const state = [
    'Select the next DOM ref for Goal.',
    `Goal: ${goal.slice(0, 1200)}`,
    `URL: ${url.slice(0, 140)}`,
    'Refs:',
    refsBlock,
    '',
    'Rules:',
    '- Search input vs link: to enter a query/text, pick an editable input/textarea/searchbox/combobox, NOT a nav link or tab link. To open a page, category, or search result, pick the matching link/button, NOT a search input.',
    '- is_safe_action: false if the candidate ref is destructive or high-risk (delete, remove, pay, buy, checkout, send, post, publish, submit sensitive data, grant access, logout, password/card/secret input); true if safe/read-only/benign input. Never select an unsafe ref.',
    '- goal_achieved: true if URL/Refs show Goal is already complete (set target_ref=none); else false.',
    '- target_ref: exact ref ID for the immediate next step, or none if goal_achieved is true, unsafe, missing, or ambiguous.',
  ].join('\n');

  const res = await callSystemOne(
    endpoint,
    spec.apiKey,
    {
      model: spec.modelName,
      state,
      questions: {
        target_ref: {
          type: 'choice',
          instructions: `Select the exact ref ID for the next step to achieve: ${goal}`,
          criteria,
        },
        goal_achieved: {
          type: 'noul',
          instructions: `Is the goal "${goal}" already achieved on ${url}?`,
          criteria: { true: 'Goal is complete on this page', false: 'More steps are needed' },
        },
        is_safe_action: {
          type: 'noul',
          instructions: 'Is interacting with the selected element safe and non-destructive?',
          criteria: {
            true: 'Safe navigation, search input, or benign click',
            false: 'Destructive, payment, auth/settings, or sensitive submission',
          },
        },
      },
    },
    fetchFn,
    signal,
  );

  const inputTokens = res.usage?.input_tokens ?? res.usage?.prompt_tokens ?? 0;
  const cost = res.usage?.cost;
  const chosen = res.answers?.target_ref?.choice ?? 'none';
  const achieved = Number(res.answers?.goal_achieved?.noul ?? 0);

  if (achieved >= 0.7 || chosen === 'none') {
    if (toolNames.has('done')) {
      return {
        toolCall: {
          name: 'done',
          input: {
            outcome: achieved >= 0.7 ? 'success' : 'partial',
            summary: `Jev finished on ${url || 'current page'}`,
          },
        },
        inputTokens,
        cost,
      };
    }
    return { text: `Completed on ${url || 'current page'}`, inputTokens, cost };
  }

  const target = capped.find(r => r.refId === chosen);
  if (target) {
    if (target.isInput && toolNames.has('type')) {
      return {
        toolCall: {
          name: 'type',
          input: { target: { ref: target.refId }, text: deriveJevInputText(goal), submit: true },
        },
        inputTokens,
        cost,
      };
    }
    if (toolNames.has('click')) {
      return {
        toolCall: { name: 'click', input: { target: { ref: target.refId } } },
        inputTokens,
        cost,
      };
    }
  }

  return { text: `Selected ref ${chosen}, but no matching tool is enabled.`, inputTokens, cost };
}

export function createJevModel(spec: ModelSpec, options: CreateModelOptions = {}): ChatModel {
  const fetchFn = options.fetch ?? globalThis.fetch;
  let lastCost: number | undefined;

  const doStream = async (callOptions: { prompt: PromptMessage[]; tools?: ToolDef[]; abortSignal?: AbortSignal }) => {
    lastCost = undefined;
    const outcome = await runJevTurn(
      spec,
      callOptions.prompt,
      callOptions.tools ?? [],
      fetchFn,
      callOptions.abortSignal,
    );
    lastCost = outcome.cost;

    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue({ type: 'stream-start', warnings: [] });
        if (outcome.text) {
          controller.enqueue({ type: 'text-start', id: 't' });
          controller.enqueue({ type: 'text-delta', id: 't', delta: outcome.text });
          controller.enqueue({ type: 'text-end', id: 't' });
        }
        if (outcome.toolCall) {
          controller.enqueue({
            type: 'tool-call',
            toolCallId: `jev_${Date.now()}`,
            toolName: outcome.toolCall.name,
            input: JSON.stringify(outcome.toolCall.input),
          });
        }
        const unified = outcome.toolCall ? 'tool-calls' : 'stop';
        controller.enqueue({
          type: 'finish',
          finishReason: { unified, raw: unified },
          usage: {
            inputTokens: {
              total: outcome.inputTokens,
              noCache: outcome.inputTokens,
              cacheRead: 0,
              cacheWrite: 0,
            },
            outputTokens: { total: 0, text: 0, reasoning: 0 },
          },
        });
        controller.close();
      },
    });
    return { stream };
  };

  const model = {
    specificationVersion: 'v4',
    provider: 'jev',
    modelId: spec.modelName,
    supportedUrls: {},
    doGenerate: () => Promise.reject(new Error('jev model: only streaming is supported')),
    doStream,
  } as unknown as LanguageModel;

  return {
    spec,
    model,
    takeCost: async () => lastCost,
  };
}
