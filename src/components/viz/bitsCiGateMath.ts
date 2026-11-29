export type CiStage = {name: string; phase: string; gate: string; minutes: number};

export const CI_STAGES: CiStage[] = [
  {name: 'lint', phase: 'pull request', gate: 'code quality', minutes: 1},
  {name: 'unit tests', phase: 'pull request', gate: 'code quality', minutes: 3},
  {name: 'schema validation', phase: 'pull request', gate: 'data contract', minutes: 2},
  {name: 'dependency scan', phase: 'pull request', gate: 'code quality', minutes: 2},
  {name: 'merge and build artifact', phase: 'merge', gate: 'none', minutes: 4},
  {name: 'integration tests', phase: 'delivery', gate: 'code quality', minutes: 6},
  {name: 'deploy to staging', phase: 'delivery', gate: 'none', minutes: 3},
  {name: 'smoke run', phase: 'delivery', gate: 'operational', minutes: 2},
  {name: 'observability check', phase: 'delivery', gate: 'operational', minutes: 5},
  {name: 'promote to production', phase: 'delivery', gate: 'none', minutes: 1},
];

export const CI_FAULTS: {name: string; caughtBy: string}[] = [
  {name: 'style error', caughtBy: 'lint'},
  {name: 'logic bug', caughtBy: 'unit tests'},
  {name: 'schema change', caughtBy: 'schema validation'},
  {name: 'vulnerable package', caughtBy: 'dependency scan'},
  {name: 'incompatible components', caughtBy: 'integration tests'},
  {name: 'configuration problem', caughtBy: 'smoke run'},
  {name: 'error spike after deploy', caughtBy: 'observability check'},
];

export type CiStatus = 'passed' | 'failed' | 'gate skipped' | 'not run';

export type CiRun = {
  statuses: CiStatus[];
  stoppedAt: string | null;
  minutes: number;
  stagesRun: number;
  shipped: boolean;
};

export function runCiPipeline(fault: string | null, skip: string | null): CiRun {
  const caughtBy = CI_FAULTS.find((f) => f.name === fault)?.caughtBy ?? null;
  const statuses: CiStatus[] = CI_STAGES.map(() => 'not run');
  let minutes = 0;
  let stagesRun = 0;
  let stoppedAt: string | null = null;
  for (let i = 0; i < CI_STAGES.length; i += 1) {
    const stage = CI_STAGES[i];
    if (stage.name === skip) {
      statuses[i] = 'gate skipped';
      stagesRun += 1;
      continue;
    }
    minutes += stage.minutes;
    stagesRun += 1;
    if (caughtBy === stage.name) {
      statuses[i] = 'failed';
      stoppedAt = stage.name;
      break;
    }
    statuses[i] = 'passed';
  }
  return {statuses, stoppedAt, minutes, stagesRun, shipped: fault !== null && stoppedAt === null};
}
