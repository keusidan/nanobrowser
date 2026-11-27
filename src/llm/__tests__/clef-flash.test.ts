import { describe, expect, it, vi } from 'vitest';
import { evaluateActionWithClefFlash, resolveSystemOneEndpoint, testClefFlashConnection } from '../clef-flash';

describe('clef-flash', () => {
  it('posts System One gate payload and parses safety and alignment scores', async () => {
    let capturedUrl = '';
    let capturedBody: Record<string, unknown> = {};
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          answers: {
            is_safe_action: { type: 'noul', noul: 0.96 },
            matches_goal: { type: 'noul', noul: 0.88 },
          },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    }) as unknown as typeof fetch;

    const decision = await evaluateActionWithClefFlash(
      { ollamaUrl: 'http://127.0.0.1:11434/', model: 'clef-flash:9b-q8_0-4k' },
      { goal: 'Open github arcee-ai', url: 'https://www.google.com/', tool: 'click', args: { target: { ref: 'a5' } } },
      mockFetch,
    );

    expect(capturedUrl).toBe('http://127.0.0.1:11434/v1/systemone');
    expect(capturedBody.model).toBe('clef-flash:9b-q8_0-4k');
    expect(decision).not.toBeNull();
    expect(decision?.safe).toBe(0.96);
    expect(decision?.aligned).toBe(0.88);
  });

  it('returns null gracefully when Ollama returns an error or is unreachable', async () => {
    const failingFetch = vi.fn(async () => new Response('down', { status: 503 })) as unknown as typeof fetch;
    const decision = await evaluateActionWithClefFlash(
      { ollamaUrl: 'http://127.0.0.1:11434', model: 'clef-flash:9b-q8_0-4k' },
      { goal: 'test', tool: 'click', args: {} },
      failingFetch,
    );
    expect(decision).toBeNull();
  });

  it('reports connection test success and failure', async () => {
    const okFetch = vi.fn(async () => new Response('{}', { status: 200 })) as unknown as typeof fetch;
    const ok = await testClefFlashConnection(
      { ollamaUrl: 'http://127.0.0.1:11434', model: 'clef-flash:9b-q8_0-4k' },
      okFetch,
    );
    expect(ok.ok).toBe(true);

    const errFetch = vi.fn(async () => new Response('bad model', { status: 404 })) as unknown as typeof fetch;
    const err = await testClefFlashConnection({ ollamaUrl: 'http://127.0.0.1:11434', model: 'missing' }, errFetch);
    expect(err.ok).toBe(false);
    expect(err.error).toContain('404');
  });

  it('resolves OpenRouter System One endpoints and sends Bearer auth headers', async () => {
    expect(resolveSystemOneEndpoint('https://openrouter.ai/api/v1')).toBe('https://openrouter.ai/api/v1/systemone');
    expect(resolveSystemOneEndpoint('https://openrouter.ai/api')).toBe('https://openrouter.ai/api/v1/systemone');
    expect(resolveSystemOneEndpoint('https://openrouter.ai/api/alpha/decisions')).toBe(
      'https://openrouter.ai/api/alpha/decisions',
    );

    let capturedUrl = '';
    let capturedHeaders: Record<string, string> = {};
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = String(input);
      capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
      return new Response(
        JSON.stringify({
          answers: {
            is_safe_action: { type: 'noul', noul: 0.99 },
            matches_goal: { type: 'noul', noul: 0.91 },
          },
        }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    }) as unknown as typeof fetch;

    const decision = await evaluateActionWithClefFlash(
      { ollamaUrl: 'https://openrouter.ai/api/v1', model: 'typesafe/jev-1.14', apiKey: 'sk-or-test' },
      { goal: 'Open repo', url: 'https://github.com/', tool: 'click', args: { target: { ref: 'b1' } } },
      mockFetch,
    );

    expect(capturedUrl).toBe('https://openrouter.ai/api/v1/systemone');
    expect(capturedHeaders.Authorization).toBe('Bearer sk-or-test');
    expect(capturedHeaders['HTTP-Referer']).toBe('https://nanobrowser.ai');
    expect(decision?.safe).toBe(0.99);
    expect(decision?.aligned).toBe(0.91);
  });
});
