export function gpusFor(totalGb: number, gpuGb: number): number {
  return Math.ceil(totalGb / gpuGb);
}

export function weightsGb(paramsBillions: number, bytesPerParam: number): number {
  return paramsBillions * bytesPerParam;
}

export function kvTotalGb(users: number, gbPerUser: number): number {
  return users * gbPerUser;
}

export function amdahl(p: number, n: number): number {
  return 1 / (1 - p + p / n);
}

export function efficiency(p: number, n: number): number {
  return amdahl(p, n) / n;
}

export function ceiling(p: number): number {
  return p >= 1 ? Infinity : 1 / (1 - p);
}
