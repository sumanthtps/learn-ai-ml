export type BitsReplayRun = {schedule: 'cosine' | 'flat'; peak: number; replay: number; oldPerBatch: number; lossA: number; lossB: number};

export const BITS_REPLAY_BEFORE = {lossA: 1.151, lossB: 7.932};

export const BITS_REPLAY_FLOORS = {bestA: 1.115, bestB: 1.21, uniform: 3.466};

export const BITS_REPLAY_RUNS: BitsReplayRun[] = [
  {schedule: 'cosine', peak: 0.003, replay: 0.0, oldPerBatch: 0, lossA: 4.856, lossB: 1.266},
  {schedule: 'cosine', peak: 0.003, replay: 0.02, oldPerBatch: 3, lossA: 1.622, lossB: 1.269},
  {schedule: 'cosine', peak: 0.003, replay: 0.05, oldPerBatch: 6, lossA: 1.41, lossB: 1.27},
  {schedule: 'cosine', peak: 0.003, replay: 0.1, oldPerBatch: 13, lossA: 1.278, lossB: 1.275},
  {schedule: 'cosine', peak: 0.003, replay: 0.25, oldPerBatch: 32, lossA: 1.2, lossB: 1.287},
  {schedule: 'cosine', peak: 0.003, replay: 0.5, oldPerBatch: 64, lossA: 1.172, lossB: 1.301},
  {schedule: 'cosine', peak: 0.0003, replay: 0.0, oldPerBatch: 0, lossA: 2.649, lossB: 1.467},
  {schedule: 'cosine', peak: 0.0003, replay: 0.02, oldPerBatch: 3, lossA: 2.023, lossB: 1.474},
  {schedule: 'cosine', peak: 0.0003, replay: 0.05, oldPerBatch: 6, lossA: 1.827, lossB: 1.481},
  {schedule: 'cosine', peak: 0.0003, replay: 0.1, oldPerBatch: 13, lossA: 1.629, lossB: 1.497},
  {schedule: 'cosine', peak: 0.0003, replay: 0.25, oldPerBatch: 32, lossA: 1.419, lossB: 1.549},
  {schedule: 'cosine', peak: 0.0003, replay: 0.5, oldPerBatch: 64, lossA: 1.283, lossB: 1.675},
  {schedule: 'flat', peak: 0.003, replay: 0.0, oldPerBatch: 0, lossA: 6.296, lossB: 1.282},
  {schedule: 'flat', peak: 0.003, replay: 0.02, oldPerBatch: 3, lossA: 1.503, lossB: 1.286},
  {schedule: 'flat', peak: 0.003, replay: 0.05, oldPerBatch: 6, lossA: 1.361, lossB: 1.288},
  {schedule: 'flat', peak: 0.003, replay: 0.1, oldPerBatch: 13, lossA: 1.263, lossB: 1.29},
  {schedule: 'flat', peak: 0.003, replay: 0.25, oldPerBatch: 32, lossA: 1.203, lossB: 1.292},
  {schedule: 'flat', peak: 0.003, replay: 0.5, oldPerBatch: 64, lossA: 1.189, lossB: 1.305},
  {schedule: 'flat', peak: 0.0003, replay: 0.0, oldPerBatch: 0, lossA: 3.463, lossB: 1.325},
  {schedule: 'flat', peak: 0.0003, replay: 0.02, oldPerBatch: 3, lossA: 2.036, lossB: 1.332},
  {schedule: 'flat', peak: 0.0003, replay: 0.05, oldPerBatch: 6, lossA: 1.78, lossB: 1.338},
  {schedule: 'flat', peak: 0.0003, replay: 0.1, oldPerBatch: 13, lossA: 1.533, lossB: 1.35},
  {schedule: 'flat', peak: 0.0003, replay: 0.25, oldPerBatch: 32, lossA: 1.325, lossB: 1.379},
  {schedule: 'flat', peak: 0.0003, replay: 0.5, oldPerBatch: 64, lossA: 1.235, lossB: 1.439},
];
