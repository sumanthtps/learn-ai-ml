export type Phase = {name: string; streamUs: number; arithUs: number; ratio: number; bound: string};

export function phases(tokens: number, streamUs: number, arithPerTokenUs: number): Phase[] {
  const prefillStream = streamUs;
  const prefillArith = tokens * arithPerTokenUs;
  const decodeStream = tokens * streamUs;
  const decodeArith = tokens * arithPerTokenUs;
  const bound = (r: number) => (r >= 1 ? 'compute-bound' : 'memory-bandwidth-bound');
  return [
    {name: 'Prefill', streamUs: prefillStream, arithUs: prefillArith, ratio: prefillArith / prefillStream, bound: bound(prefillArith / prefillStream)},
    {name: 'Decode', streamUs: decodeStream, arithUs: decodeArith, ratio: decodeArith / decodeStream, bound: bound(decodeArith / decodeStream)},
  ];
}
