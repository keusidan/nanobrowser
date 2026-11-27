// Per-turn execution log and active-tab screenshot recorder.
// Saves turn-<NNN>.json and turn-<NNN>.png under Downloads/nanobrowser-logs/<runId>/ when the `downloads`
// permission is enabled, and always keeps a rolling log in chrome.storage.local (`nb.turnLogs`) + console.info.
import type { LayerPort } from '@src/agent/ports';
import type { TurnTraceInfo } from '@src/agent/loop';
import { canSaveFiles, saveDataUrl, saveText } from './downloads';

const STORAGE_KEY = 'nb.turnLogs';
const MAX_STORED_TURNS = 50;

export interface StoredTurnLog {
  timestamp: string;
  conversationId: string;
  runId: string;
  turn: number;
  model: string;
  tabId: number | null;
  url: string;
  title: string;
  finish: string;
  text: string;
  error?: string;
  toolCalls: Array<{
    toolName: string;
    input: unknown;
    isError: boolean;
    skipped?: boolean;
    text: string;
  }>;
  screenshotSaved: boolean;
  logSaved: boolean;
}

function sanitizeSegment(s: string): string {
  return s.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 64) || 'run';
}

async function captureActiveTabPng(
  layer: LayerPort,
  tabId: number | null,
  signal: AbortSignal,
): Promise<{ dataUrl: string; url?: string; title?: string } | null> {
  let url = '';
  let title = '';
  let resolvedTabId = tabId;
  try {
    const tabs = await layer.tabs();
    const active =
      (resolvedTabId !== null ? tabs.tabs.find(t => t.tabId === resolvedTabId) : undefined) ??
      tabs.tabs.find(t => t.tabId === tabs.activeTabId);
    if (active) {
      resolvedTabId = active.tabId;
      url = active.url;
      title = active.title;
    }
  } catch {
    // ignore tab lookup failure
  }

  // Primary: capture via browser-control layer (CDP screenshot; works even when tab is unfocused)
  if (resolvedTabId !== null) {
    try {
      const res = await layer.call('screenshot', { tabId: resolvedTabId }, signal);
      const data = res.data as { base64?: string; mimeType?: string } | undefined;
      if (res.ok && data?.base64) {
        const mime = data.mimeType || 'image/png';
        return { dataUrl: `data:${mime};base64,${data.base64}`, url, title };
      }
    } catch {
      // fall through to captureVisibleTab
    }
  }

  // Fallback: chrome.tabs.captureVisibleTab
  try {
    if (typeof globalThis.chrome?.tabs?.captureVisibleTab === 'function') {
      const dataUrl = await chrome.tabs.captureVisibleTab({ format: 'png' });
      if (dataUrl) return { dataUrl, url, title };
    }
  } catch {
    // ignore
  }
  return url || title ? { dataUrl: '', url, title } : null;
}

export async function recordTurnTrace(params: {
  layer: LayerPort;
  conversationId: string;
  runId: string;
  model: string;
  signal: AbortSignal;
  info: TurnTraceInfo;
}): Promise<void> {
  const { layer, conversationId, runId, model, signal, info } = params;
  const timestamp = new Date().toISOString();
  const captured = await captureActiveTabPng(layer, info.activeTabId, signal).catch(() => null);
  const url = captured?.url || info.activeUrl || '';
  const title = captured?.title || '';

  const toolCalls = info.outcomes.map(o => ({
    toolName: o.call.toolName,
    input: o.call.input,
    isError: o.isError,
    skipped: o.skipped,
    text: o.text.slice(0, 2000),
  }));

  const turnLabel = String(info.turn).padStart(3, '0');
  const folder = `nanobrowser-logs/${sanitizeSegment(runId)}`;
  let screenshotSaved = false;
  let logSaved = false;

  const entry: StoredTurnLog = {
    timestamp,
    conversationId,
    runId,
    turn: info.turn,
    model,
    tabId: info.activeTabId,
    url,
    title,
    finish: info.reply.finish,
    text: info.reply.text.slice(0, 2000),
    ...(info.reply.error ? { error: info.reply.error.message } : {}),
    toolCalls,
    screenshotSaved,
    logSaved,
  };

  if (await canSaveFiles()) {
    if (captured?.dataUrl) {
      try {
        const res = await saveDataUrl({
          filename: `${folder}/turn-${turnLabel}.png`,
          dataUrl: captured.dataUrl,
        });
        screenshotSaved = res.state === 'complete';
      } catch {
        // ignore download error
      }
    }
    entry.screenshotSaved = screenshotSaved;
    try {
      const res = await saveText({
        filename: `${folder}/turn-${turnLabel}.json`,
        content: JSON.stringify(entry, null, 2),
        mimeType: 'application/json',
      });
      logSaved = res.state === 'complete';
    } catch {
      // ignore download error
    }
    entry.logSaved = logSaved;
  }

  console.info(
    `[nanobrowser:turn ${turnLabel}]`,
    JSON.stringify({
      runId,
      model,
      url,
      tools: toolCalls.map(t => `${t.toolName}(${JSON.stringify(t.input).slice(0, 120)})`),
      screenshotSaved,
      logSaved,
    }),
  );

  try {
    if (globalThis.chrome?.storage?.local) {
      const existing = ((await chrome.storage.local.get(STORAGE_KEY))?.[STORAGE_KEY] ?? []) as StoredTurnLog[];
      const next = [...existing.slice(-(MAX_STORED_TURNS - 1)), entry];
      await chrome.storage.local.set({ [STORAGE_KEY]: next });
    }
  } catch {
    // ignore storage quota errors
  }
}
