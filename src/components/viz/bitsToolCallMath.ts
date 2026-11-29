export type ToolCase = {
  id: string;
  label: string;
  tool: string;
  args: Record<string, unknown>;
};

export const TOOL_CASES: ToolCase[] = [
  {id: 'valid', label: 'valid call', tool: 'calculate_emi', args: {principal: 4000000, annual_rate: 8.5, years: 20}},
  {id: 'missing', label: 'missing required field', tool: 'calculate_emi', args: {principal: 4000000, annual_rate: 8.5}},
  {id: 'type', label: 'wrong type', tool: 'calculate_emi', args: {principal: '40 lakh', annual_rate: 8.5, years: 20}},
  {id: 'fraction', label: 'years is not whole', tool: 'calculate_emi', args: {principal: 4000000, annual_rate: 8.5, years: 20.5}},
  {id: 'range', label: 'rate out of range', tool: 'calculate_emi', args: {principal: 4000000, annual_rate: 85, years: 20}},
  {id: 'unknown', label: 'tool not on the list', tool: 'get_current_weather', args: {city: 'Bengaluru'}},
];

export type Check = {ok: boolean; message: string};

const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

export function validateCall(tool: string, args: Record<string, unknown>): Check {
  if (tool !== 'calculate_emi') return {ok: false, message: `unknown tool '${tool}'; allowed: ['calculate_emi']`};
  for (const name of ['principal', 'annual_rate', 'years']) {
    if (!(name in args)) return {ok: false, message: `${name}: Field required`};
  }
  const {principal, annual_rate: rate, years} = args;
  if (!isNumber(principal)) return {ok: false, message: 'principal: Input should be a valid number'};
  if (principal <= 0) return {ok: false, message: 'principal: Input should be greater than 0'};
  if (principal > 100000000) return {ok: false, message: 'principal: Input should be less than or equal to 100000000'};
  if (!isNumber(rate)) return {ok: false, message: 'annual_rate: Input should be a valid number'};
  if (rate < 0) return {ok: false, message: 'annual_rate: Input should be greater than or equal to 0'};
  if (rate >= 30) return {ok: false, message: 'annual_rate: Input should be less than 30'};
  if (!isNumber(years) || !Number.isInteger(years)) return {ok: false, message: 'years: Input should be a valid integer'};
  if (years < 1) return {ok: false, message: 'years: Input should be greater than or equal to 1'};
  if (years > 40) return {ok: false, message: 'years: Input should be less than or equal to 40'};
  return {ok: true, message: 'arguments accepted'};
}

export function emi(principal: number, annualRate: number, years: number): number {
  const r = annualRate / 12 / 100;
  const n = years * 12;
  if (r === 0) return Math.round((principal / n) * 100) / 100;
  const growth = (1 + r) ** n;
  return Math.round(((principal * r * growth) / (growth - 1)) * 100) / 100;
}

export function formatRupees(value: number): string {
  return value.toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
}

export function sequentialMs(durations: number[]): number {
  return durations.reduce((a, b) => a + b, 0);
}

export function parallelMs(durations: number[]): number {
  return Math.max(...durations);
}
