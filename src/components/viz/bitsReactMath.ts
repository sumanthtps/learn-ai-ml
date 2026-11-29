export type ScenarioId = 'order' | 'oscars' | 'makeup' | 'stuck';

export type Call = {
  thought: string;
  tool?: string;
  action?: string;
  observation?: string;
  reply?: string;
  final?: boolean;
  seconds: number;
};

export type StopReason = 'answer' | 'max-iterations' | 'timeout';

export type RunResult = {
  executed: Call[];
  stop: StopReason;
  seconds: number;
  timedOutCall: boolean;
};

export type Row = {
  call: number;
  kind: 'Thought' | 'Action' | 'Observation' | 'Reply' | 'Answer' | 'Stop';
  text: string;
};

export const SCENARIOS: {id: ScenarioId; label: string}[] = [
  {id: 'order', label: 'Order status (3 iterations)'},
  {id: 'oscars', label: 'Best Picture director (2 iterations)'},
  {id: 'makeup', label: 'Makeup exam, two turns (4 iterations)'},
  {id: 'stuck', label: 'Failing rates tool (loops until a guard fires)'},
];

export const LIVE_SECONDS = 25;
export const FAST_SECONDS = 2;

export function buildTrace(id: ScenarioId, failLimit: number): Call[] {
  if (id === 'order') {
    return [
      {thought: 'I need the status of order A-1042.', tool: 'get_order', action: 'get_order("A-1042")',
        observation: '{"status": "packed"}', seconds: FAST_SECONDS},
      {thought: 'Packed. I still need the courier estimate.', tool: 'get_tracking', action: 'get_tracking("A-1042")',
        observation: '{"eta": "Tuesday"}', seconds: FAST_SECONDS},
      {thought: 'I have both facts.', reply: 'Your order is packed and arrives on Tuesday.', final: true, seconds: FAST_SECONDS},
    ];
  }
  if (id === 'oscars') {
    return [
      {thought: 'I need the 2024 Best Picture winner, then its director.', tool: 'search',
        action: 'search("Best Picture 2024 Oscars")',
        observation: 'Oppenheimer, directed by Christopher Nolan, won Best Picture.', seconds: FAST_SECONDS},
      {thought: 'The observation names the director.', reply: 'Christopher Nolan', final: true, seconds: FAST_SECONDS},
    ];
  }
  if (id === 'makeup') {
    return [
      {thought: 'I need the makeup date for this course and exam.', tool: 'get_exam_calendar',
        action: 'get_exam_calendar("AIMLCZG521", "mid-sem")',
        observation: '{"makeup_date": "2026-11-14", "open": true}', seconds: FAST_SECONDS},
      {thought: 'Registering changes records, so confirm first.',
        reply: 'Makeup is on 14 Nov. Shall I register you, and what is the reason?', seconds: FAST_SECONDS},
      {thought: 'The user said yes, reason medical.', tool: 'register_makeup',
        action: 'register_makeup("AIMLCZG521", "mid-sem", "2026-11-14", "medical")',
        observation: '{"status": "registered", "ref": "MK-1042"}', seconds: FAST_SECONDS},
      {thought: 'The record is saved.', reply: 'Done, registered for 14 Nov (ref MK-1042).', final: true, seconds: FAST_SECONDS},
    ];
  }
  const calls: Call[] = [];
  for (let i = 0; i < failLimit; i += 1) {
    calls.push({thought: 'I need today\'s rates.', tool: 'live_rates', action: 'live_rates()',
      observation: 'error: rates service unreachable', seconds: LIVE_SECONDS});
  }
  calls.push({thought: 'live_rates is dropped. Try the fallback tool.', tool: 'cached_rates', action: 'cached_rates()',
    observation: '{"Sahyadri Bank": 8.4, "as_of": "yesterday (cached)"}', seconds: FAST_SECONDS});
  calls.push({thought: 'I have rates, and I will say they are from yesterday.',
    reply: 'Sahyadri Bank is cheapest at 8.4 percent (yesterday\'s figures).', final: true, seconds: FAST_SECONDS});
  return calls;
}

export function runLoop(calls: Call[], maxIter: number, timeout: number): RunResult {
  const executed: Call[] = [];
  let seconds = 0;
  for (const call of calls) {
    if (executed.length >= maxIter) {
      return {executed, stop: 'max-iterations', seconds, timedOutCall: false};
    }
    if (seconds + call.seconds > timeout) {
      executed.push(call);
      return {executed, stop: 'timeout', seconds: timeout, timedOutCall: true};
    }
    executed.push(call);
    seconds += call.seconds;
    if (call.final) {
      return {executed, stop: 'answer', seconds, timedOutCall: false};
    }
  }
  return {executed, stop: 'max-iterations', seconds, timedOutCall: false};
}

export function flattenRows(result: RunResult): Row[] {
  const rows: Row[] = [];
  result.executed.forEach((call, i) => {
    const n = i + 1;
    rows.push({call: n, kind: 'Thought', text: call.thought});
    if (call.action) {
      rows.push({call: n, kind: 'Action', text: call.action});
      const last = i === result.executed.length - 1;
      if (last && result.timedOutCall) {
        rows.push({call: n, kind: 'Stop', text: 'no observation: the timeout fired while the tool was still running'});
      } else if (call.observation) {
        rows.push({call: n, kind: 'Observation', text: call.observation});
      }
    } else if (call.reply) {
      rows.push({call: n, kind: call.final ? 'Answer' : 'Reply', text: call.reply});
    }
  });
  if (result.stop === 'max-iterations') {
    rows.push({call: result.executed.length, kind: 'Stop', text: 'step limit reached: no final answer'});
  }
  return rows;
}

export function costPerCall(inputTokens = 500, outputTokens = 200, overhead = 1.1, priceIn = 2, priceOut = 10): number {
  return (inputTokens * overhead * priceIn + outputTokens * overhead * priceOut) / 1e6;
}

export function dailyCost(calls: number, conversations: number): number {
  return calls * conversations * costPerCall();
}
