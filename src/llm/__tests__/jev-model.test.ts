import { describe, expect, it, vi } from 'vitest';
import { createModel } from '../providers';
import { listModels, testConnection } from '../connection';
import { extractJevContext, normalizeJevRoute, parseJevSnapshotRefs } from '../jev-model';

describe('jev provider', () => {
  it('lists OpenRouter Jev models by default and TypeSafe models for api.typesafe.ai', async () => {
    const orList = await listModels({ kind: 'jev', apiKey: 'sk-or-test' });
    expect(orList.models).toContain('typesafe/jev-1.14');
    expect(orList.models).toContain('~typesafe/jev-latest');

    const tsList = await listModels({
      kind: 'jev',
      apiKey: 'jv_test',
      baseUrl: 'https://api.typesafe.ai/v1/systemone',
    });
    expect(tsList.models).toContain('jev-latest');
    expect(tsList.models).toContain('jev-1.14');
  });

  it('passes testConnection probe against OpenRouter System One with Bearer key', async () => {
    let capturedUrl = '';
    let capturedHeaders: Record<string, string> = {};
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
      return new Response(
        JSON.stringify({
          answers: { ready: { type: 'noul', noul: 0.99 } },
          usage: { input_tokens: 12, cost: 0.000001 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    }) as unknown as typeof fetch;

    const result = await testConnection(
      { kind: 'jev', modelName: 'typesafe/jev-1.14', apiKey: 'sk-or-live-test' },
      { fetch: mockFetch },
    );

    expect(result.ok).toBe(true);
    expect(result.toolCalling).toBe(true);
    expect(capturedUrl).toBe('https://openrouter.ai/api/v1/systemone');
    expect(capturedHeaders.Authorization).toBe('Bearer sk-or-live-test');
  });

  it('extracts Nanobrowser browser-state URL and inlined snapshot refs', () => {
    const ctx = extractJevContext([
      {
        role: 'user',
        content: [
          { type: 'text', text: 'githubのarce.aiのページを開く' },
          {
            type: 'text',
            text: '<<<page-content 000000000000 site=www.google.com>>>\n- [a1] searchbox 検索\n- [a2] button 検索\n<<<end-page-content 000000000000>>>',
          },
          {
            type: 'text',
            text: '<browser-state>\nactive tab: [12] «Google» «https://www.google.com/» · rev 1\n</browser-state>',
          },
        ],
      },
    ]);
    expect(ctx.goal).toBe('githubのarce.aiのページを開く');
    expect(ctx.url).toBe('https://www.google.com/');
    const refs = parseJevSnapshotRefs(ctx.snapshot ?? '');
    expect(refs).toHaveLength(2);
    expect(refs[0]?.refId).toBe('a1');
    expect(refs[0]?.isInput).toBe(true);
  });

  it('creates a chat model handle for kind jev', () => {
    const chat = createModel({ kind: 'jev', modelName: 'typesafe/jev-1.14', apiKey: 'sk-or-test' });
    expect(chat.spec.kind).toBe('jev');
    expect(typeof chat.takeCost).toBe('function');
  });

  it('auto-routes TypeSafe jv_ keys to api.typesafe.ai and strips typesafe/ prefix', () => {
    expect(
      normalizeJevRoute('https://openrouter.ai/api/v1/systemone', 'typesafe/jev-1.14', 'apikey_2703ed92d'),
    ).toEqual({
      endpoint: 'https://api.typesafe.ai/v1/systemone',
      modelName: 'jev-1.14',
    });
    expect(normalizeJevRoute('https://openrouter.ai/api/v1/systemone', '~typesafe/jev-latest', 'sk-or-v1-abc')).toEqual(
      {
        endpoint: 'https://openrouter.ai/api/v1/systemone',
        modelName: '~typesafe/jev-latest',
      },
    );
  });
});
