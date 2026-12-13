export function kaplan(compute: number) {
  const modelExp = Math.log10(5);
  const dataExp = Math.log10(2);
  return {model: Math.pow(compute, modelExp), data: Math.pow(compute, dataExp)};
}

export function chinchilla(compute: number) {
  const f = Math.sqrt(compute);
  return {model: f, data: f};
}

export function optimalTokensB(paramsB: number, tokensPerParam: number) {
  return paramsB * tokensPerParam;
}

export function overtrainRatio(trainedTokensB: number, optimalB: number) {
  return trainedTokensB / optimalB;
}
