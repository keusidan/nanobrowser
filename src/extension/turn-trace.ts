// Per-turn execution log and active-tab screenshot recorder.
// Saves silently in the background (no chrome.downloads UI/animations) to:
//   1. Local trace receiver (http://127.0.0.1:11436/trace -> ~/.local/state/nanobrowser/traces/<runId>/turn-<NNN>.{json,png})
//   2. Extension-private OPFS (navigator.storage.getDirectory() -> traces/<runId>/turn-<NNN>.{json,png})
//   3. Rolling summary in chrome.storage.local (`nb.turnLogs`) + Service Worker console.info.
import type { LayerPort } from '@src/agent/ports';
import type { TurnTraceInfo } from '@src/agent/loop';

const STORAGE_KEY = 'nb.turnLogs';
const MAX_STORED_TURNS = 50;
const LOCAL_TRACE_ENDPOINT = 'http://127.0.0.1:11436/trace';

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

async function saveToOpfs(runId: string, turnLabel: string, jsonText: string, dataUrl?: string): Promise<boolean> {
  try {
    const getDir = (
      globalThis.navigator?.storage as { getDirectory?: () => Promise<FileSystemDirectoryHandle> } | undefined
    )?.getDirectory;
    if (typeof getDir !== 'function') return false;
    const root = await getDir.call(globalThis.navigator.storage);
    const tracesDir = await root.getDirectoryHandle('traces', { create: true });
    const runDir = await tracesDir.getDirectoryHandle(sanitizeSegment(runId), { create: true });

    const jsonHandle = await runDir.getFileHandle(`turn-${turnLabel}.json`, { create: true });
    const jsonWritable = await jsonHandle.createWritable();
    await jsonWritable.write(jsonText);
    await jsonWritable.close();

    if (dataUrl && dataUrl.includes(',')) {
      const b64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      const pngHandle = await runDir.getFileHandle(`turn-${turnLabel}.png`, { create: true });
      const pngWritable = await pngHandle.createWritable();
      await pngWritable.write(bytes);
      await pngWritable.close();
    }
    return true;
  } catch {
    return false;
  }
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

  // 1. Silent POST to local dedicated trace receiver (~/.local/state/nanobrowser/traces/<runId>/)
  try {
    const res = await fetch(LOCAL_TRACE_ENDPOINT, {
      method: 'POST',
      credentials: 'omit',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...entry,
        ...(captured?.dataUrl ? { screenshotDataUrl: captured.dataUrl } : {}),
      }),
    });
    if (res.ok) {
      const data = (await res.json().catch(() => null)) as { screenshotSaved?: boolean } | null;
      logSaved = true;
      screenshotSaved = Boolean(data?.screenshotSaved);
      entry.logSaved = logSaved;
      entry.screenshotSaved = screenshotSaved;
    }
  } catch {
    // Local trace receiver is optional; OPFS & storage.local still record silently.
  }

  // 2. Always mirror silently into extension-private OPFS (zero browser download UI)
  const opfsOk = await saveToOpfs(runId, turnLabel, JSON.stringify(entry, null, 2), captured?.dataUrl);
  if (opfsOk) {
    entry.logSaved = true;
    if (captured?.dataUrl) entry.screenshotSaved = true;
  }

  console.info(
    `[nanobrowser:turn ${turnLabel}]`,
    JSON.stringify({
      runId,
      model,
      url,
      tools: toolCalls.map(t => `${t.toolName}(${JSON.stringify(t.input).slice(0, 120)})`),
      screenshotSaved: entry.screenshotSaved,
      logSaved: entry.logSaved,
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
