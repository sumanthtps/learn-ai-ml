export type SetupPhase = 'portal' | 'volume' | 'server' | 'terminal' | 'environment' | 'token';

export type SetupStep = {
  phase: SetupPhase;
  title: string;
  doThis: string;
  expect: string;
  risk: string;
  waitMin: number;
  waitMax: number;
};

export type ProblemKind = 'block' | 'warn';

export type SetupProblem = {
  id: string;
  label: string;
  step: number;
  kind: ProblemKind;
  fix: string;
};

export const SETUP_STEPS: SetupStep[] = [
  {phase: 'portal', title: 'Log in to the portal with your course ID', doThis: 'Open the shared portal link and sign in with the course ID.', expect: 'The course Large Language Models for Generative AI is listed with a Book a slot option.', risk: 'Not enrolled or wrong ID: no course card appears.', waitMin: 0, waitMax: 0},
  {phase: 'portal', title: 'Book a slot', doThis: 'Choose Book a slot, pick a date and a two-hour window, then confirm booking.', expect: 'The booking appears under upcoming lab sessions and the count of remaining sessions drops by one from 10.', risk: 'Every window can be full; booking uses up one of the 10 sessions.', waitMin: 0, waitMax: 0},
  {phase: 'portal', title: 'Start the session at slot time', doThis: 'When the slot begins, click Start session, then open the lab environment.', expect: 'The Kubeflow home page opens with Home, Notebooks, TensorBoards and Volumes in the left menu.', risk: 'Start session stays disabled until the slot time arrives.', waitMin: 0, waitMax: 0},
  {phase: 'volume', title: 'Create the data volume', doThis: 'Volumes, New volume: name data, size 15 Gi, storage class NFS client, access mode read-write once, then Create.', expect: 'A volume called data appears in the list.', risk: 'A quota error blocks a second volume; a different name breaks the notebooks paths.', waitMin: 0, waitMax: 0},
  {phase: 'server', title: 'Fill in the notebook server form', doThis: 'Notebooks, New notebook: JupyterLab, a name, the course image, CPU 2 to 4, memory 4 to 8 Gi, 1 NVIDIA GPU, workspace 6 Gi, attach the data volume, toleration RTX 6000.', expect: 'No field shows a red or yellow mark and Launch is available.', risk: 'Forgetting to select the existing data volume gives an invalid field message.', waitMin: 0, waitMax: 0},
  {phase: 'server', title: 'Launch and wait for the server', doThis: 'Click Launch and wait on the notebooks list.', expect: 'The status turns ready and the Connect button becomes active, in one to two minutes.', risk: 'A yellow triangle while the pod starts is normal, not an error.', waitMin: 1, waitMax: 2},
  {phase: 'server', title: 'Open the JupyterLab launcher', doThis: 'Click Connect.', expect: 'The launcher shows Notebook, Console and Terminal tiles with Python 3.', risk: 'A server that is not ready yet shows a blank or error page: wait and retry.', waitMin: 0, waitMax: 0},
  {phase: 'terminal', title: 'Run the sanity checks in a terminal', doThis: 'File, New, Terminal. Run the Python version, df -h on the data folder, cd, pwd and ls -l.', expect: 'A Python version prints, df shows 15 G for the data volume, and ls -l shows total 0.', risk: 'A kernel dialog may appear; cancel it, because the course kernel does not exist yet.', waitMin: 0, waitMax: 0},
  {phase: 'environment', title: 'Upload the three files', doThis: 'In the data folder use Upload for check_env.py, setup_env.sh and labkit.py.', expect: 'ls -la lists the three files.', risk: 'Files uploaded to the home folder instead of data are not on the persistent volume.', waitMin: 0, waitMax: 0},
  {phase: 'environment', title: 'Run bash setup_env.sh', doThis: 'From the data folder run bash setup_env.sh.', expect: 'Five numbered stages print and the last says Setup complete.', risk: 'It takes minutes on the first run; do not interrupt it.', waitMin: 2, waitMax: 4},
  {phase: 'environment', title: 'Run check_env.py', doThis: 'Run the check script with the interpreter inside venv.', expect: 'Each package shows OK and the summary lists PASS lines.', risk: 'A MISMATCH or MISSING line means the install did not finish or used other versions.', waitMin: 0, waitMax: 0},
  {phase: 'environment', title: 'Select the course kernel', doThis: 'Open a notebook, Kernel, Change kernel, and pick the entry registered by the script.', expect: 'The kernel name shown at the top right changes to the course kernel.', risk: 'The entry is missing while set-up is still running or if it failed.', waitMin: 0, waitMax: 0},
  {phase: 'token', title: 'Create and store the Hugging Face token', doThis: 'Create a token on the Hugging Face site, then save it as HF_TOKEN in the terminal.', expect: 'The token is copied once and an HF_TOKEN line exists in the shell start-up file.', risk: 'A token pasted into a notebook cell can leak when the notebook is shared.', waitMin: 0, waitMax: 0},
  {phase: 'token', title: 'Run notebook 0', doThis: 'Open notebook 0 with the course kernel and run the cells.', expect: 'The cell prints that authentication succeeded and a small model loads.', risk: 'An empty HF_TOKEN raises an error asking you to set it.', waitMin: 0, waitMax: 0},
];

export const SETUP_PROBLEMS: SetupProblem[] = [
  {id: 'none', label: 'no problem', step: -1, kind: 'warn', fix: 'Every step completes.'},
  {id: 'slot', label: 'slot not open yet', step: 2, kind: 'block', fix: 'Wait for the slot time, or book a later window; slots reopen.'},
  {id: 'quota', label: 'volume quota reached', step: 3, kind: 'block', fix: 'Reuse the volume you already hold, or delete an unused one.'},
  {id: 'name', label: 'volume not named data', step: 3, kind: 'warn', fix: 'Name it data, or change the path constants in the notebooks.'},
  {id: 'attach', label: 'data volume not attached', step: 4, kind: 'block', fix: 'Open Attach existing volume and choose the volume you created.'},
  {id: 'starting', label: 'server still starting', step: 5, kind: 'warn', fix: 'Wait one to two minutes; the yellow triangle is not an error.'},
  {id: 'kernel', label: 'kernel missing', step: 11, kind: 'block', fix: 'Let set-up finish, or rerun bash setup_env.sh, which registers the kernel again.'},
];

export const GPU_WARNING = 'More than one GPU: the GPUs are shared, so ask for one.';

export type StepState = 'done' | 'running' | 'pending' | 'warn' | 'blocked';

export type SetupResult = {
  states: StepState[];
  done: number;
  warns: number;
  blocked: number;
  waitLow: number;
  waitHigh: number;
  note: string;
};

export function problemById(id: string): SetupProblem {
  return SETUP_PROBLEMS.find((p) => p.id === id) ?? SETUP_PROBLEMS[0];
}

export function simulateSetup(problemId: string, gpus: number, tick: number): SetupResult {
  const problem = problemById(problemId);
  const hasProblem = problem.id !== 'none';
  const blockAt = hasProblem && problem.kind === 'block' ? problem.step : -1;
  const warnAt = new Set<number>();
  if (hasProblem && problem.kind === 'warn') warnAt.add(problem.step);
  if (gpus !== 1) warnAt.add(4);

  const states: StepState[] = [];
  let done = 0;
  let warns = 0;
  let waitLow = 0;
  let waitHigh = 0;
  let blocked = -1;
  SETUP_STEPS.forEach((step, i) => {
    if (blocked >= 0) {
      states.push('pending');
      return;
    }
    if (i === blockAt && tick > i) {
      blocked = i;
      states.push('blocked');
      return;
    }
    if (i < tick && i !== blockAt) {
      done += 1;
      waitLow += step.waitMin;
      waitHigh += step.waitMax;
      if (warnAt.has(i)) {
        warns += 1;
        states.push('warn');
      } else {
        states.push('done');
      }
      return;
    }
    states.push(i === tick ? 'running' : 'pending');
  });

  let note = hasProblem ? problem.fix : 'Every step completes.';
  if (gpus !== 1 && !(blocked >= 0 && blocked <= 4)) note = hasProblem ? `${problem.fix} ${GPU_WARNING}` : GPU_WARNING;
  return {states, done, warns, blocked, waitLow, waitHigh, note};
}
