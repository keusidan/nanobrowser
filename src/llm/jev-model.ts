// DOOM-JEV style System One browser controller for TypeSafe Jev (OpenRouter or TypeSafe official API).
// Architecture:
//   1. Code Controller (deterministic): parses multi-item queues, tracks progress/history, handles direct site
//      navigation, anti-stuck guards, and exact tool argument formatting.
//   2. Jev System One (probabilistic): evaluates 4 typed questions in parallel per turn (action_type, target_ref,
//      input_mode, is_safe_action) over a compact YAML situation report.
import type { LanguageModel } from 'ai';
import { OPENROUTER_SYSTEMONE_URL, resolveSystemOneEndpoint } from './clef-flash';
import type { ChatModel, CreateModelOptions, ModelSpec } from './providers';

export interface ParsedJevRef {
  refId: string;
  role: string;
  label: string;
  isInput: boolean;
}

export interface SiteTarget {
  name: string;
  hostMatch: string;
  homeUrl: string;
  searchUrl: (query: string) => string;
}

export interface TaskPlan {
  instruction: string;
  items: string[];
  site: SiteTarget | null;
  playlistName: string;
}

interface PromptMessage {
  role: string;
  content: unknown;
}

interface ToolDef {
  name: string;
  description?: string;
}

interface ActionRecord {
  name: string;
  summary: string;
  ref?: string;
  url?: string;
  scrollDir?: 'down' | 'top' | 'other';
}

const KNOWN_SITES: SiteTarget[] = [
  {
    name: 'soundcloud',
    hostMatch: 'soundcloud.com',
    homeUrl: 'https://soundcloud.com/',
    searchUrl: q => `https://soundcloud.com/search?q=${encodeURIComponent(q)}`,
  },
  {
    name: 'youtube',
    hostMatch: 'youtube.com',
    homeUrl: 'https://www.youtube.com/',
    searchUrl: q => `https://www.youtube.com/results?search_query=${encodeURIComponent(q)}`,
  },
  {
    name: 'spotify',
    hostMatch: 'open.spotify.com',
    homeUrl: 'https://open.spotify.com/',
    searchUrl: q => `https://open.spotify.com/search/${encodeURIComponent(q)}`,
  },
  {
    name: 'github',
    hostMatch: 'github.com',
    homeUrl: 'https://github.com/',
    searchUrl: q => `https://github.com/search?q=${encodeURIComponent(q)}`,
  },
  {
    name: 'amazon',
    hostMatch: 'amazon.',
    homeUrl: 'https://www.amazon.co.jp/',
    searchUrl: q => `https://www.amazon.co.jp/s?k=${encodeURIComponent(q)}`,
  },
];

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

function extractActionHistory(prompt: PromptMessage[]): ActionRecord[] {
  const actions: ActionRecord[] = [];
  for (const msg of prompt) {
    if (msg.role !== 'assistant' || !Array.isArray(msg.content)) continue;
    for (const item of msg.content) {
      if (!item || typeof item !== 'object') continue;
      const part = item as Record<string, unknown>;
      if (part.type !== 'tool-call' || typeof part.toolName !== 'string') continue;
      let inputObj: Record<string, unknown> = {};
      if (typeof part.input === 'string') {
        try {
          inputObj = JSON.parse(part.input) as Record<string, unknown>;
        } catch {
          inputObj = {};
        }
      } else if (part.input && typeof part.input === 'object') {
        inputObj = part.input as Record<string, unknown>;
      }
      const target = inputObj.target as { ref?: string } | undefined;
      const ref = typeof target?.ref === 'string' ? target.ref : undefined;
      const url = typeof inputObj.url === 'string' ? inputObj.url : undefined;
      const text = typeof inputObj.text === 'string' ? inputObj.text : undefined;
      const scrollDir: ActionRecord['scrollDir'] =
        part.toolName === 'scroll' ? (inputObj.to === 'top' ? 'top' : 'down') : undefined;
      const summary = url
        ? `${part.toolName}(${url.slice(0, 80)})`
        : text
          ? `${part.toolName}([${ref ?? '?'}], "${text.slice(0, 40)}")`
          : ref
            ? `${part.toolName}([${ref}])`
            : scrollDir
              ? `${part.toolName}(${scrollDir})`
              : `${part.toolName}()`;
      actions.push({ name: part.toolName, summary, ref, url, scrollDir });
    }
  }
  return actions;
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

function extractUserLines(text: string): string[] {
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
  return kept;
}

function looksLikeInstructionLine(line: string): boolean {
  const lower = line.toLowerCase();
  return (
    /(?:これら|すべて|全部|リスト|プレイリスト|playlist|してください|お願いします|作成し|追加し|探して|検索して|プライベート|private|open |find |add |create )/i.test(
      line,
    ) ||
    lower.startsWith('please ') ||
    lower.endsWith('ください') ||
    lower.endsWith('ます')
  );
}

function detectSiteTarget(text: string): SiteTarget | null {
  const lower = text.toLowerCase();
  for (const site of KNOWN_SITES) {
    if (lower.includes(site.name) || lower.includes(site.hostMatch)) {
      return site;
    }
  }
  const urlMatch = text.match(/https?:\/\/[^\s<>"]+/)?.[0];
  if (urlMatch) {
    try {
      const u = new URL(urlMatch);
      return {
        name: u.hostname,
        hostMatch: u.hostname,
        homeUrl: urlMatch,
        searchUrl: () => urlMatch,
      };
    } catch {
      return null;
    }
  }
  return null;
}

export function parseTaskPlan(goalText: string): TaskPlan {
  const lines = goalText
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean);
  const site = detectSiteTarget(goalText);

  if (lines.length < 3) {
    return {
      instruction: goalText.trim(),
      items: [],
      site,
      playlistName: 'My Playlist',
    };
  }

  const instructionLines: string[] = [];
  const itemLines: string[] = [];
  for (const line of lines) {
    if (looksLikeInstructionLine(line)) {
      instructionLines.push(line);
    } else {
      itemLines.push(line.replace(/^[-*•\d.)\s]+/, '').trim());
    }
  }

  const items = itemLines.length >= 2 ? itemLines.filter(Boolean) : [];
  const instruction =
    instructionLines.length > 0 ? instructionLines.join(' / ') : lines[lines.length - 1] || goalText.trim();

  return {
    instruction,
    items,
    site,
    playlistName: 'Jev Playlist',
  };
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

export function extractJevContext(prompt: PromptMessage[]): {
  goal: string;
  url: string;
  snapshot: string | null;
  actions: ActionRecord[];
  lastToolText: string;
} {
  let goal = '';
  let url = '';
  let snapshot: string | null = null;
  let lastToolText = '';

  for (const msg of prompt) {
    const text = flattenPromptContent(msg.content);
    if (msg.role === 'user' && text.trim()) {
      const lines = extractUserLines(text);
      if (lines.length > 0) {
        goal = lines.join('\n');
      }
    }
    for (const line of text.split('\n')) {
      const parsed = parseActiveTabUrl(line);
      if (parsed) url = parsed;
    }
    if (msg.role === 'tool') {
      lastToolText = text.trim();
      const block = extractLatestPageContent(text);
      if (block && block.includes('[') && block.includes(']')) {
        snapshot = block;
      } else if (
        text.includes('[') &&
        text.includes(']') &&
        !/^error\s+(?:TARGET_CHANGED|REF_NOT_PRESENTED|NOT_VISIBLE|STALE_REF)/i.test(text.trim())
      ) {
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
    actions: extractActionHistory(prompt),
    lastToolText,
  };
}

export function parseJevSnapshotRefs(snapshot: string): ParsedJevRef[] {
  const out: ParsedJevRef[] = [];
  const isDiffBlock = /^changes since rev\b/im.test(snapshot);
  for (const raw of snapshot.split('\n')) {
    const trimmed = raw.trim();
    // In Nanobrowser diff blocks (`changes since rev N`), lines starting with `-` are REMOVED refs.
    if (isDiffBlock && /^-(?:\s|$)/.test(trimmed)) continue;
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
      label: labelParts.join(' ').trim().slice(0, 60),
      isInput,
    });
  }
  return out;
}

function countTrailingDownScrolls(actions: ActionRecord[]): number {
  let count = 0;
  for (let i = actions.length - 1; i >= 0; i -= 1) {
    const a = actions[i]!;
    if (a.name === 'scroll' && a.scrollDir !== 'top') {
      count += 1;
    } else {
      break;
    }
  }
  return count;
}

export function selectPriorityRefs(refs: ParsedJevRef[], currentItem?: string, limit = 40): ParsedJevRef[] {
  if (refs.length <= limit) return refs;
  const itemTokens = (currentItem ?? '')
    .toLowerCase()
    .split(/[^a-z0-9\u3040-\u30ff\u4e00-\u9faf]+/i)
    .filter(t => t.length >= 2);

  const scored = refs.map((r, index) => {
    const labelLower = r.label.toLowerCase().trim();
    const roleLower = r.role.toLowerCase();
    let score = 0;

    if (r.isInput || roleLower === 'checkbox' || roleLower === 'radio' || roleLower === 'switch') {
      score += 90;
    }
    if (
      /\b(add to playlist|add to next up|create a playlist|create playlist|playlist|private|public|save|more|options|actions|menu|submit|confirm|close|done|search)\b/i.test(
        labelLower,
      ) ||
      labelLower === '...' ||
      labelLower === '⋯' ||
      labelLower === '•••' ||
      /(プレイリスト|追加|作成|非公開|プライベート|保存|その他|メニュー)/.test(r.label)
    ) {
      score += 120;
    }
    if (itemTokens.length > 0 && itemTokens.some(t => labelLower.includes(t))) {
      score += 80;
    }
    if (
      /^(reply|like|repost|share|copy link|follow|following|legal|privacy|cookie manager|imprint|copyright|charts|blog|creator resources|report|mute|play|pause|\d+)$/i.test(
        labelLower,
      ) ||
      labelLower.startsWith('language:')
    ) {
      score -= 60;
    }
    // Slight preference for top-of-page controls over deep comment sections
    if (index < 25) score += 15;
    return { r, index, score };
  });

  return scored
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .slice(0, limit)
    .sort((a, b) => a.index - b.index)
    .map(entry => entry.r);
}

export function deriveJevInputText(goal: string): string {
  const firstLine = goal.split('\n')[0] ?? goal;
  let s = firstLine.trim();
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
  return s || firstLine.trim();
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
        'API key is missing for Jev. Open Settings → Providers → Jev (OpenRouter / TypeSafe), paste your OpenRouter key (sk-or-v1-...) or TypeSafe key (apikey_...), and click Save.',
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

interface ControllerState {
  goalKey: string;
  itemIndex: number;
  lastUrl: string;
  scrollDownOnUrl: number;
}

function advanceOrFinish(
  plan: TaskPlan,
  state: ControllerState,
  toolNames: Set<string>,
  url: string,
  inputTokens: number,
  cost?: number,
): JevTurnOutcome {
  if (plan.items.length > 0 && state.itemIndex + 1 < plan.items.length) {
    state.itemIndex += 1;
    const nextItem = plan.items[state.itemIndex]!;
    if (plan.site && toolNames.has('navigate')) {
      return {
        toolCall: { name: 'navigate', input: { url: plan.site.searchUrl(nextItem) } },
        inputTokens,
        cost,
      };
    }
    if (toolNames.has('snapshot')) {
      return {
        toolCall: { name: 'snapshot', input: { mode: 'interactive', window: 'near' } },
        inputTokens,
        cost,
      };
    }
  }
  if (toolNames.has('done')) {
    return {
      toolCall: {
        name: 'done',
        input: {
          outcome: 'success',
          summary:
            plan.items.length > 0
              ? `Jev processed ${state.itemIndex + 1}/${plan.items.length} items on ${url || 'current page'}`
              : `Jev finished on ${url || 'current page'}`,
        },
      },
      inputTokens,
      cost,
    };
  }
  return { text: `Completed on ${url || 'current page'}`, inputTokens, cost };
}

async function runJevTurn(
  spec: ModelSpec,
  prompt: PromptMessage[],
  tools: ToolDef[],
  controller: ControllerState,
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

  const { goal, url, snapshot, actions, lastToolText } = extractJevContext(prompt);
  const plan = parseTaskPlan(goal);
  if (controller.goalKey !== goal) {
    controller.goalKey = goal;
    controller.itemIndex = 0;
    controller.lastUrl = '';
    controller.scrollDownOnUrl = 0;
  }
  if (url && controller.lastUrl !== url) {
    controller.lastUrl = url;
    controller.scrollDownOnUrl = 0;
  }

  const lowerUrl = url.trim().toLowerCase();
  const isRestricted =
    lowerUrl === 'none' ||
    lowerUrl.startsWith('chrome://') ||
    lowerUrl.startsWith('brave://') ||
    lowerUrl.startsWith('edge://') ||
    lowerUrl.startsWith('about:');

  // 1. Deterministic Site Navigation (like DOOM-JEV code controller handling macro routing)
  if (plan.site && !lowerUrl.includes(plan.site.hostMatch) && toolNames.has('navigate')) {
    const firstItem = plan.items[controller.itemIndex];
    const targetUrl = firstItem ? plan.site.searchUrl(firstItem) : plan.site.homeUrl;
    return {
      toolCall: { name: 'navigate', input: { url: targetUrl } },
      inputTokens: 0,
    };
  }

  if (isRestricted && toolNames.has('navigate')) {
    return {
      toolCall: { name: 'navigate', input: { url: plan.site?.homeUrl ?? 'https://www.google.com/' } },
      inputTokens: 0,
    };
  }

  // Auto-recover immediately when Nanobrowser tells us a ref went stale or changed row (e.g. SoundCloud dropdown overlay).
  const lastActionForSnap = actions[actions.length - 1];
  const needsFreshSnapshot =
    lastActionForSnap?.name !== 'snapshot' &&
    /(?:TARGET_CHANGED|REF_NOT_PRESENTED|Take a new snapshot)/i.test(lastToolText);
  if (needsFreshSnapshot && toolNames.has('snapshot')) {
    return {
      toolCall: { name: 'snapshot', input: { mode: 'interactive', window: 'near' } },
      inputTokens: 0,
    };
  }

  const refs = snapshot ? parseJevSnapshotRefs(snapshot) : [];
  if (refs.length === 0 && toolNames.has('snapshot')) {
    return {
      toolCall: { name: 'snapshot', input: { mode: 'interactive', window: 'near' } },
      inputTokens: 0,
    };
  }

  if (refs.length === 0) {
    return {
      text: 'No interactive refs available in the current page state.',
      inputTokens: 0,
    };
  }

  // 2. Structured YAML Situation Report (DOOM-JEV pattern)
  const currentItem = plan.items[controller.itemIndex];
  const capped = selectPriorityRefs(refs, currentItem, 40);
  const pageNotScrollable = /offset 0 → 0 px · (?:end|top) reached/i.test(lastToolText);
  const consecutiveDownScrolls = Math.max(
    countTrailingDownScrolls(actions),
    controller.scrollDownOnUrl,
    pageNotScrollable ? 2 : 0,
  );
  const refsBlock = capped
    .map(r => `  - [${r.refId}] ${r.isInput ? '[INPUT] ' : ''}${r.role} ${r.label}`.trimEnd())
    .join('\n');
  const recentBlock =
    actions.length > 0
      ? actions
          .slice(-5)
          .map(a => `  - ${a.summary}`)
          .join('\n')
      : '  - (none)';

  const progressLine =
    plan.items.length > 0
      ? `progress: ${controller.itemIndex + 1}/${plan.items.length} (remaining: ${plan.items.length - controller.itemIndex - 1})\ncurrent_item: ${currentItem}`
      : `progress: single_task`;

  const stateYaml = [
    '# Browser Situation Report',
    `instruction: ${plan.instruction.slice(0, 400)}`,
    progressLine,
    `playlist_name_candidate: ${plan.playlistName}`,
    `current_url: ${url.slice(0, 180)}`,
    `consecutive_scroll_down: ${consecutiveDownScrolls}`,
    `last_tool_feedback: ${lastToolText ? lastToolText.split('\n')[0]!.slice(0, 140) : '(none)'}`,
    'recent_actions:',
    recentBlock,
    'visible_refs:',
    refsBlock,
    '',
    'rules:',
    '  - On track/media pages (e.g. SoundCloud), "Add to playlist" is inside the "More" ("...") menu near the top of the page. Click "More" / "..." instead of scrolling into comments.',
    '  - NEVER scroll down into comment sections. If you only see comments/replies or scrolled down without finding the button, choose scroll_top.',
    '  - In a playlist dialog: type playlist_name into the title [INPUT], select Private if requested, and click Save/Create.',
    '  - Never repeat the exact same click if it already opened a menu or had no effect; pick the next menu item.',
    '  - For multi-item lists, choose advance_item ONLY after the current_item has been added/completed on the page.',
    '  - Choose done ONLY when the entire instruction (all items if multi-item) is complete.',
    '  - Choose type_ref only with an [INPUT] ref.',
  ].join('\n');

  // Browser-Use jev-ultrafast pattern: separate speculative target heads (click_target vs type_text_target)
  // in a single System One request so each head only evaluates compatible elements.
  const clickableRefs = capped.filter(r => !r.isInput);
  const inputRefs = capped.filter(r => r.isInput);

  const clickCriteria: Record<string, string> = {};
  for (const r of clickableRefs) {
    clickCriteria[r.refId] = `[${r.refId}] ${r.role} ${r.label}`.trim();
  }
  clickCriteria.none = 'No clickable element should be clicked';

  const typeCriteria: Record<string, string> = {};
  for (const r of inputRefs) {
    typeCriteria[r.refId] = `[${r.refId}] [INPUT] ${r.role} ${r.label}`.trim();
  }
  typeCriteria.none = 'No input field needs typing';

  const actionCriteria: Record<string, string> = {
    click_ref: 'Click the selected click_target (link, button, More/... menu, Add to playlist, Create, Private, Save)',
    wait: 'Page or modal is still loading; wait briefly',
    done: 'All tasks and all items are completely finished',
  };
  if (inputRefs.length > 0) {
    actionCriteria.type_ref = 'Type text into the selected type_text_target [INPUT] and submit';
  }
  if (consecutiveDownScrolls < 2) {
    actionCriteria.scroll_down = 'Target element is not visible yet; scroll down slightly (never scroll into comments)';
  }
  if (!pageNotScrollable && (consecutiveDownScrolls >= 1 || actions.some(a => a.name === 'scroll'))) {
    actionCriteria.scroll_top =
      'Scroll back to the top of the page where the main player, track controls, and More (...) menu live';
  }
  if (plan.items.length > 0) {
    actionCriteria.advance_item =
      'Current item is already added/processed; move on to search the next item in the queue';
  }

  const questions: Record<string, unknown> = {
    action_type: {
      type: 'choice',
      instructions: 'Choose the immediate next macro browser action for the current state.',
      criteria: actionCriteria,
    },
    click_target: {
      type: 'choice',
      instructions: currentItem
        ? `If clicking, select the exact clickable DOM ref for item "${currentItem}" (${plan.instruction.slice(0, 120)}).`
        : `If clicking, select the exact clickable DOM ref for: ${plan.instruction.slice(0, 160)}`,
      criteria: clickCriteria,
    },
    is_safe_action: {
      type: 'noul',
      instructions: 'Is the chosen action safe (non-destructive, no payment, no password/secret entry)?',
      criteria: {
        true: 'Safe navigation, search, scroll, or playlist/UI interaction',
        false: 'Destructive delete, payment/checkout, auth password, or account settings change',
      },
    },
  };
  if (inputRefs.length > 0) {
    questions.type_text_target = {
      type: 'choice',
      instructions: 'If typing, select the exact [INPUT] DOM ref to type into.',
      criteria: typeCriteria,
    };
    questions.input_mode = {
      type: 'choice',
      instructions: 'If typing into an input field, which prepared text should be entered?',
      criteria: {
        current_item: currentItem ? `Current queue item: ${currentItem}` : 'Current search subject',
        playlist_name: `New playlist or title name: ${plan.playlistName}`,
        goal_query: `Short query derived from task: ${deriveJevInputText(goal)}`,
      },
    };
  }

  // 3. Parallel Speculative Typed Decisions in a single System One API call
  const res = await callSystemOne(
    endpoint,
    spec.apiKey,
    {
      model: spec.modelName,
      state: stateYaml,
      questions,
    },
    fetchFn,
    signal,
  );

  const inputTokens = res.usage?.input_tokens ?? res.usage?.prompt_tokens ?? 0;
  const cost = res.usage?.cost;
  const actionType = res.answers?.action_type?.choice ?? 'click_ref';
  const chosenClickRef = res.answers?.click_target?.choice ?? res.answers?.target_ref?.choice ?? 'none';
  const chosenTypeRef = res.answers?.type_text_target?.choice ?? 'none';
  const chosenRef = actionType === 'type_ref' ? chosenTypeRef : chosenClickRef;
  const inputMode = res.answers?.input_mode?.choice ?? 'current_item';
  const safeProb = Number(res.answers?.is_safe_action?.noul ?? 1);

  // 4. Deterministic Actuation & Anti-Stuck Guards
  if (safeProb < 0.35) {
    return {
      text: `Paused: Jev flagged the next action as potentially unsafe (safe=${safeProb.toFixed(2)}).`,
      inputTokens,
      cost,
    };
  }

  if (actionType === 'advance_item') {
    return advanceOrFinish(plan, controller, toolNames, url, inputTokens, cost);
  }

  if (actionType === 'done') {
    // Guard: do not stop early if queued items still remain.
    if (plan.items.length > 0 && controller.itemIndex + 1 < plan.items.length) {
      return advanceOrFinish(plan, controller, toolNames, url, inputTokens, cost);
    }
    return advanceOrFinish(plan, controller, toolNames, url, inputTokens, cost);
  }

  const lastAction = actions[actions.length - 1];
  const justScrolledTop = lastAction?.name === 'scroll' && lastAction.scrollDir === 'top';
  const clickedRefs = new Set(actions.filter(a => a.name === 'click' && a.ref).map(a => a.ref!));
  const fallbackClickRef = capped.find(
    r =>
      !clickedRefs.has(r.refId) &&
      (/\b(add to playlist|create a playlist|create playlist|more|private|save|playlist)\b/i.test(r.label) ||
        r.label.trim() === '...' ||
        r.label.trim() === '⋯' ||
        r.label.trim() === '•••'),
  );

  if (actionType === 'scroll_top' && toolNames.has('scroll')) {
    if (justScrolledTop && fallbackClickRef && toolNames.has('click')) {
      return {
        toolCall: { name: 'click', input: { target: { ref: fallbackClickRef.refId } } },
        inputTokens,
        cost,
      };
    }
    return {
      toolCall: { name: 'scroll', input: { to: 'top' } },
      inputTokens,
      cost,
    };
  }

  if (actionType === 'scroll_down' && toolNames.has('scroll')) {
    if (consecutiveDownScrolls >= 2) {
      if (justScrolledTop && fallbackClickRef && toolNames.has('click')) {
        return {
          toolCall: { name: 'click', input: { target: { ref: fallbackClickRef.refId } } },
          inputTokens,
          cost,
        };
      }
      return {
        toolCall: { name: 'scroll', input: { to: 'top' } },
        inputTokens,
        cost,
      };
    }
    controller.scrollDownOnUrl = consecutiveDownScrolls + 1;
    return {
      toolCall: { name: 'scroll', input: { by: { pages: 0.8 } } },
      inputTokens,
      cost,
    };
  }

  if (actionType === 'wait' && toolNames.has('wait')) {
    return {
      toolCall: { name: 'wait', input: { ms: 1500 } },
      inputTokens,
      cost,
    };
  }

  const target = capped.find(r => r.refId === chosenRef);
  if (target) {
    // Anti-stuck: if the exact same ref was clicked twice in a row, return to top or try a bounded scroll.
    const lastTwo = actions.slice(-2);
    const stuckOnSameClick =
      actionType === 'click_ref' &&
      lastTwo.length === 2 &&
      lastTwo.every(a => a.name === 'click' && a.ref === target.refId);
    if (stuckOnSameClick && toolNames.has('scroll')) {
      if (consecutiveDownScrolls >= 1) {
        controller.scrollDownOnUrl = 0;
        return {
          toolCall: { name: 'scroll', input: { to: 'top' } },
          inputTokens,
          cost,
        };
      }
      controller.scrollDownOnUrl = consecutiveDownScrolls + 1;
      return {
        toolCall: { name: 'scroll', input: { by: { pages: 0.8 } } },
        inputTokens,
        cost,
      };
    }

    controller.scrollDownOnUrl = 0;
    if ((actionType === 'type_ref' || target.isInput) && toolNames.has('type')) {
      const text =
        inputMode === 'playlist_name'
          ? plan.playlistName
          : inputMode === 'current_item' && currentItem
            ? currentItem
            : deriveJevInputText(goal);
      return {
        toolCall: {
          name: 'type',
          input: { target: { ref: target.refId }, text, submit: true },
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

  // Safe fallback when Jev did not return a valid ref: prefer an unclicked action button, never scroll infinitely.
  if (fallbackClickRef && toolNames.has('click')) {
    controller.scrollDownOnUrl = 0;
    return {
      toolCall: { name: 'click', input: { target: { ref: fallbackClickRef.refId } } },
      inputTokens,
      cost,
    };
  }
  if (toolNames.has('scroll') && !justScrolledTop) {
    if (consecutiveDownScrolls >= 1) {
      return {
        toolCall: { name: 'scroll', input: { to: 'top' } },
        inputTokens,
        cost,
      };
    }
    controller.scrollDownOnUrl = consecutiveDownScrolls + 1;
    return {
      toolCall: { name: 'scroll', input: { by: { pages: 0.8 } } },
      inputTokens,
      cost,
    };
  }

  return {
    text: `Selected action=${actionType} ref=${chosenRef}, but no matching tool is enabled.`,
    inputTokens,
    cost,
  };
}

export function createJevModel(spec: ModelSpec, options: CreateModelOptions = {}): ChatModel {
  const fetchFn = options.fetch ?? globalThis.fetch;
  let lastCost: number | undefined;
  const controller: ControllerState = { goalKey: '', itemIndex: 0, lastUrl: '', scrollDownOnUrl: 0 };

  const doStream = async (callOptions: { prompt: PromptMessage[]; tools?: ToolDef[]; abortSignal?: AbortSignal }) => {
    lastCost = undefined;
    const outcome = await runJevTurn(
      spec,
      callOptions.prompt,
      callOptions.tools ?? [],
      controller,
      fetchFn,
      callOptions.abortSignal,
    );
    lastCost = outcome.cost;

    const stream = new ReadableStream({
      start(controllerStream) {
        controllerStream.enqueue({ type: 'stream-start', warnings: [] });
        if (outcome.text) {
          controllerStream.enqueue({ type: 'text-start', id: 't' });
          controllerStream.enqueue({ type: 'text-delta', id: 't', delta: outcome.text });
          controllerStream.enqueue({ type: 'text-end', id: 't' });
        }
        if (outcome.toolCall) {
          controllerStream.enqueue({
            type: 'tool-call',
            toolCallId: `jev_${Date.now()}`,
            toolName: outcome.toolCall.name,
            input: JSON.stringify(outcome.toolCall.input),
          });
        }
        const unified = outcome.toolCall ? 'tool-calls' : 'stop';
        controllerStream.enqueue({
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
        controllerStream.close();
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
