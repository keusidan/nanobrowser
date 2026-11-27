import { describe, expect, it, vi } from 'vitest';
import { createModel } from '../providers';
import { listModels, testConnection } from '../connection';
import { extractJevContext, normalizeJevRoute, parseJevSnapshotRefs, parseTaskPlan } from '../jev-model';
import { streamTurn } from '../stream';

describe('jev provider (DOOM-JEV style controller)', () => {
  it('lists OpenRouter Jev models by default and TypeSafe models for api.typesafe.ai', async () => {
    const orList = await listModels({ kind: 'jev', apiKey: 'sk-or-test' });
    expect(orList.models).toContain('typesafe/jev-1.14');
    expect(orList.models).toContain('~typesafe/jev-latest');

    const tsList = await listModels({
      kind: 'jev',
      apiKey: 'apikey_test',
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

  it('auto-routes TypeSafe apikey_ keys to api.typesafe.ai and strips typesafe/ prefix', () => {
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

  it('parses multi-item SoundCloud playlist prompt and navigates directly to first search URL', async () => {
    const promptText = [
      'Inverted Silence - Fly Away (ft. Gurni.)',
      'Mylta - My life is mine alone! (ft. ねんね)',
      'これらをsoundcloudから探し、新しいplaylistに追加してください',
      'playlistはプライベートで作成します',
    ].join('\n');

    const plan = parseTaskPlan(promptText);
    expect(plan.items).toHaveLength(2);
    expect(plan.site?.name).toBe('soundcloud');

    const chat = createModel({ kind: 'jev', modelName: '~typesafe/jev-latest', apiKey: 'apikey_test' });
    const turn = await streamTurn({
      chat,
      system: '',
      messages: [
        {
          role: 'user',
          content: `${promptText}\n<browser-state>\nactive tab: [1] «Google» «https://www.google.com/» · rev 1\n</browser-state>`,
        },
      ],
      tools: {
        navigate: { description: 'Navigate', parameters: { type: 'object', properties: { url: { type: 'string' } } } },
        click: { description: 'Click', parameters: { type: 'object' } },
      },
      retry: { attempts: 1, baseMs: 0, maxMs: 0 },
    });

    expect(turn.toolCalls).toHaveLength(1);
    expect(turn.toolCalls[0]?.toolName).toBe('navigate');
    expect(String((turn.toolCalls[0]?.input as { url?: string })?.url)).toContain(
      'https://soundcloud.com/search?q=Inverted%20Silence',
    );
  });

  it('advances to the next item instead of finishing early when Jev returns advance_item', async () => {
    const mockFetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          answers: {
            action_type: { type: 'choice', choice: 'advance_item' },
            target_ref: { type: 'choice', choice: 'none' },
            input_mode: { type: 'choice', choice: 'current_item' },
            is_safe_action: { type: 'noul', noul: 0.98 },
          },
          usage: { input_tokens: 42 },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    }) as unknown as typeof fetch;

    const chat = createModel(
      { kind: 'jev', modelName: '~typesafe/jev-latest', apiKey: 'apikey_test' },
      { fetch: mockFetch },
    );

    const promptText = ['Track One', 'Track Two', 'これらをsoundcloudから探し、新しいplaylistに追加してください'].join(
      '\n',
    );

    const turn = await streamTurn({
      chat,
      system: '',
      messages: [
        {
          role: 'user',
          content: `${promptText}\n<<<page-content 000000000000 site=soundcloud.com>>>\n- [a1] button Add to playlist\n<<<end-page-content 000000000000>>>\n<browser-state>\nactive tab: [1] «SoundCloud» «https://soundcloud.com/search?q=Track%20One» · rev 2\n</browser-state>`,
        },
      ],
      tools: {
        navigate: { description: 'Navigate', parameters: { type: 'object', properties: { url: { type: 'string' } } } },
        click: { description: 'Click', parameters: { type: 'object' } },
        done: { description: 'Done', parameters: { type: 'object' } },
      },
      retry: { attempts: 1, baseMs: 0, maxMs: 0 },
    });

    expect(turn.toolCalls).toHaveLength(1);
    expect(turn.toolCalls[0]?.toolName).toBe('navigate');
    expect(String((turn.toolCalls[0]?.input as { url?: string })?.url)).toBe(
      'https://soundcloud.com/search?q=Track%20Two',
    );
  });
});
