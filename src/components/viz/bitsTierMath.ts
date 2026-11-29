export const TIER_EASY_RIGHT = 0.95;
export const TIER_HARD_RIGHT = 0.4;
export const TIER_LARGE_RIGHT = 0.97;
export const TIER_QUERIES = 10;

export type TierInput = {easy: number; toSmall: number; priceRatio: number; catchRate: number};

export type TierResult = {cost: number; saving: number; quality: number; escalated: number};

export function tierResult(input: TierInput): TierResult {
  const {easy, toSmall, priceRatio, catchRate} = input;
  const easySent = Math.min(toSmall, easy);
  const hardSent = toSmall - easySent;
  const wrong = easySent * (1 - TIER_EASY_RIGHT) + hardSent * (1 - TIER_HARD_RIGHT);
  const escalated = wrong * catchRate;
  const cost = toSmall * priceRatio + escalated + (1 - toSmall);
  const quality =
    easySent * TIER_EASY_RIGHT + hardSent * TIER_HARD_RIGHT + escalated * TIER_LARGE_RIGHT + (1 - toSmall) * TIER_LARGE_RIGHT;
  return {cost, saving: 1 - cost, quality, escalated};
}

export type TierQuery = {id: number; easy: boolean; small: boolean; cost: number};

export function tierQueries(input: TierInput): TierQuery[] {
  const nEasy = Math.round(input.easy * TIER_QUERIES);
  const nSmall = Math.round(input.toSmall * TIER_QUERIES);
  const easyIds = new Set<number>();
  for (let i = 0; i < TIER_QUERIES && easyIds.size < nEasy; i += 1) {
    if (Math.floor(((i + 1) * nEasy) / TIER_QUERIES) > Math.floor((i * nEasy) / TIER_QUERIES)) easyIds.add(i);
  }
  const order = [
    ...Array.from({length: TIER_QUERIES}, (_, i) => i).filter((i) => easyIds.has(i)),
    ...Array.from({length: TIER_QUERIES}, (_, i) => i).filter((i) => !easyIds.has(i)),
  ];
  const smallIds = new Set(order.slice(0, nSmall));
  return Array.from({length: TIER_QUERIES}, (_, i) => {
    const easy = easyIds.has(i);
    const small = smallIds.has(i);
    const wrong = 1 - (easy ? TIER_EASY_RIGHT : TIER_HARD_RIGHT);
    const cost = small ? input.priceRatio + wrong * input.catchRate : 1;
    return {id: i + 1, easy, small, cost};
  });
}
