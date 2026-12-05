export const SLO_WINDOW_DAYS = 30;
export const SLO_WINDOW_MINUTES = SLO_WINDOW_DAYS * 24 * 60;
export const SLO_INCIDENTS: Array<[number, number]> = [
  [4, 20],
  [11, 45],
  [19, 90],
  [26, 30],
];

export function budgetMinutes(sloPct: number): number {
  return (SLO_WINDOW_MINUTES * (100 - sloPct)) / 100;
}

export function consumedMinutes(day: number, scale: number): number {
  return SLO_INCIDENTS.filter(([d]) => d <= day).reduce((sum, [, m]) => sum + m * scale, 0);
}

export function burnRate(day: number, sloPct: number, scale: number): number {
  if (day <= 0) return 0;
  const spent = consumedMinutes(day, scale) / budgetMinutes(sloPct);
  return spent / (day / SLO_WINDOW_DAYS);
}

export function exhaustedOn(sloPct: number, scale: number): number | null {
  for (let day = 1; day <= SLO_WINDOW_DAYS; day += 1) {
    if (consumedMinutes(day, scale) > budgetMinutes(sloPct)) return day;
  }
  return null;
}
