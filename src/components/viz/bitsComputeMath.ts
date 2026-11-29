export type Rule = 'chinchilla' | 'kaplan' | 'gpt3' | 'llama';

export const C_CHINCHILLA = 6 * 70e9 * 1.4e12;

export const RULES: {id: Rule; label: string; ratio: number | null}[] = [
  {id: 'chinchilla', label: 'Chinchilla: 20 tokens per parameter', ratio: 20},
  {id: 'kaplan', label: 'Kaplan: N grows as C^0.73, D as C^0.27', ratio: null},
  {id: 'gpt3', label: 'GPT-3 ratio: 1.7 tokens per parameter', ratio: 1.7},
  {id: 'llama', label: 'Llama 3 8B ratio: 1,875 tokens per parameter', ratio: 1875},
];

export function budget(step: number): number {
  return C_CHINCHILLA * 10 ** (step / 4);
}

export function allocate(C: number, rule: Rule): {N: number; D: number} {
  if (rule === 'kaplan') {
    const k = C / C_CHINCHILLA;
    return {N: 70e9 * k ** 0.73, D: 1.4e12 * k ** 0.27};
  }
  const r = RULES.find((x) => x.id === rule)!.ratio as number;
  const N = Math.sqrt(C / (6 * r));
  return {N, D: r * N};
}
