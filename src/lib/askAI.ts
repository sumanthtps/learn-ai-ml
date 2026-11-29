import type {AISettings} from './aiSettings';
import {generateWithAI, type GenerateOptions} from './gemini';

export function askAIConfigurationError(settings: AISettings): string {
  if (settings.askAIProvider === 'auto') {
    return settings.geminiApiKey.trim() || settings.groqApiKey.trim()
      ? '' : 'Add a Gemini or Groq key, or choose a CLI provider in AI settings.';
  }
  if (!settings.cliBridgeToken.trim()) return 'Add the local bridge token in AI settings.';
  try {
    const url = new URL(settings.cliBridgeUrl);
    if (url.protocol !== 'http:' || !['127.0.0.1', 'localhost'].includes(url.hostname)
      || url.username || url.password || url.search || url.hash || url.pathname !== '/') {
      return 'Use a local bridge address such as http://127.0.0.1:4318.';
    }
  } catch {
    return 'Use a local bridge address such as http://127.0.0.1:4318.';
  }
  return '';
}

export async function generateTutorAnswer(
  settings: AISettings,
  options: GenerateOptions,
  signal?: AbortSignal,
): Promise<{text: string; provider: string; fallbackReason?: string}> {
  const problem = askAIConfigurationError(settings);
  if (problem) throw new Error(problem);
  if (settings.askAIProvider === 'auto') return generateWithAI(settings, options, signal);

  const provider = settings.askAIProvider === 'codex-cli' ? 'Codex CLI' : 'Claude Code';
  let response: Response;
  try {
    response = await fetch(new URL('/ask', settings.cliBridgeUrl), {
      method: 'POST',
      signal,
      headers: {'Content-Type': 'application/json', 'X-AI-Bridge-Token': settings.cliBridgeToken.trim()},
      body: JSON.stringify({provider: settings.askAIProvider, options}),
    });
  } catch (error) {
    if (signal?.aborted || (error as Error).name === 'AbortError') throw error;
    throw new Error('Cannot reach the local AI bridge. Run npm run ai:bridge on this computer and allow local network access if your browser asks.');
  }
  const body = await response.json().catch(() => ({})) as {text?: string; error?: string};
  if (!response.ok) throw new Error(body.error || `Local AI bridge failed (${response.status}).`);
  if (typeof body.text !== 'string' || !body.text.trim()) throw new Error(`${provider} returned an empty answer.`);
  return {text: body.text.trim(), provider};
}
