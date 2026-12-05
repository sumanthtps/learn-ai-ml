---
id: bits-llm-web1-environment-labkit
title: "Lab set-up, part 2: the three files, the Python environment, labkit and the Hugging Face token"
sidebar_label: "Webinar 1 · Environment, labkit and token"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/webinar/web1/environment-labkit
description: "Upload check_env.py, setup_env.sh and labkit.py, build the Python environment on the data volume, verify it, register the kernel and store a Hugging Face token safely, with each script built up in stages."
tags: [bits, llm, webinar]
---

**In one line.** You upload three files to the `data` volume, run one script to build a persistent Python environment, run one script to check it, and store your Hugging Face token as `HF_TOKEN`.

:::note Source and status
- This chapter follows the middle part of Webinar 1 of Large Language Models for Generative AI (S1-26_AIMLCZG536), held on 18 November 2026.
- It starts after the terminal checks of the previous chapter and ends where notebook 0 is opened.
- The lab files are `labkit.py`, `setup_env.sh` and `check_env.py`. They were read as data.
- `setup_env.sh` itself was not executed. Its five stages were rebuilt in a small script of our own and run on a laptop.
- `check_env.py` and `labkit.py` were run unmodified, but in a venv on a laptop with no CUDA GPU and no `bitsandbytes`. The output differs from the lab platform in those two ways.
- Package versions here are the ones pinned by the lab files, except torch (2.15.0) and numpy (2.5.5), which were not pinned.
- Pasted commands were not recorded. The commands below match what was said and what the lab files print.
- Portal screens were not captured.
- No real token appears in this chapter. The token in the examples is a placeholder.
:::

:::tip Before you start
- Do the previous chapter first: [Lab set-up, part 1](/docs/bits/llm-for-gen-ai/webinar/web1/lab-portal). You need a running JupyterLab server and an empty `data` folder.
- General background: a Python virtual environment is a private folder of packages. A shell script is a text file of commands.
- Reading time: about 45 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - upload the three files and say what each one does;
  - run the set-up script, read its five stages and verify the result;
  - pick the course kernel and store a token without pasting it into a notebook;
  - explain every function of `labkit.py`.
:::

## In 30 seconds

- Everyday example: moving into a new flat. You first bring three things: a key list, a toolbox and a checklist.
- The key list is `labkit.py`, which tells every notebook where things are.
- The toolbox is `setup_env.sh`, which installs the exact library versions the course needs.
- The checklist is `check_env.py`, which confirms nothing is missing.
- Analogy: the virtual environment is a separate toolbox for one project, so another project can use other versions.
- Your token is like a house key. Keep it out of notebooks, because notebooks get shared.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Virtual environment (venv) | A private folder of Python packages | `./venv` on the data volume |
| Shell script | A text file of terminal commands | `setup_env.sh` |
| Kernel | The Python process a notebook runs in | "Python (LLM venv)" |
| Pinned version | A package fixed to one exact version | `transformers==4.46.3` |
| Environment variable | A named value a program can read | `HF_TOKEN` |
| Access token | A secret string that proves who you are to Hugging Face | A read token |
| HF cache | The folder where downloaded models and data are stored | `hf-cache` on the volume |
| bfloat16 | A 16-bit number format that is safer than float16 for these models | The GPU default in `labkit.py` |

## The big picture

```mermaid
flowchart LR
  A["Upload 3 files<br/>to the data folder"] --> B["bash setup_env.sh<br/>builds venv and kernel"]
  B --> C["check_env.py<br/>verifies packages and GPU"]
  C --> D["Create HF token<br/>and store HF_TOKEN"]
  D --> E["Select kernel<br/>open notebook 0"]
```

- Caption: five steps in the order run, and each box has its own section below.
- `labkit.py` is not run by hand. Every notebook imports it.

## Upload the three files

- Three files are needed: `check_env.py`, `setup_env.sh` and `labkit.py`.
- They are in the chat and on the course portal.
- `setup_env.sh` is a shell script. It creates the Python environment.
- `check_env.py` is a Python verification script.
- `labkit.py` is a helper module for the course notebooks.

:::note Correction
- The spoken text calls them three notebooks at one point. They are one shell script and two Python files.
:::

### Steps

1. Download the three files from the chat or from the course portal to your computer.
   - You should see: one `.sh` file and two `.py` files.
2. In JupyterLab, open the file browser and go into the folder of your data volume.
   - You should see: the folder you created, called `data`.
   - It must be this folder. The files have to sit on the volume, so they survive restarts.
3. Click the Upload button and select the three files, then click Open.
   - You should see: the three files appear in the folder.
4. In the terminal, go to that folder and run `ls -la`.
   - You should see: `check_env.py`, `labkit.py` and `setup_env.sh`.
   - A used volume shows many more files. A fresh one shows only these three.

```mermaid
sequenceDiagram
  participant Y as You
  participant J as JupyterLab
  participant V as data volume
  Y->>Y: 1. Download 3 files
  Y->>J: 2. Open the data folder
  Y->>J: 3. Upload the 3 files
  J->>V: files stored on the volume
  Y->>J: 4. ls -la in the terminal
  J-->>Y: lists the 3 files
```

- Caption: the numbers match the steps above.

## What labkit.py does, at a glance

- `labkit.py` is a helper module for the course notebooks.
- It automatically detects the execution environment. Here that is Kubeflow.
- It also detects the GPUs.
- The notebooks need not detect any of this themselves. `labkit.py` handles it.
- The section "Build labkit.py in stages" later in this chapter walks through it function by function.

:::note Correction
- The spoken text says Hugging Face pods. The file says the two supported environments are Colab and Kubeflow.
:::

## Build the Python environment

- You are now in the data volume. The next step is the Python environment for the experiments.
- The command is `bash setup_env.sh`, run from the data folder.
- `bash` executes the shell script that sits in the current directory.
- The script creates a Python virtual environment from what is inside it. You then run the experiments in that environment.

### Why a virtual environment

- The course runs many experiments.
- Each experiment may need a different version of the same library.
- A virtual environment manages this. You use it independently for different experiments, without disturbing the base Python packages.
- The script pins exact versions because the GPUs on the platform, an RTX 6000 and an L40S, have compatibility issues with some versions.

### Steps

1. Open the terminal in the data folder.
2. Run `bash setup_env.sh`.
   - You should see: a banner with the working directory and the start time.
3. Watch the five numbered stages.
   - You should see: [1/5] a GPU and Python check, with the name of the GPU, for example NVIDIA RTX PRO 6000 Blackwell Server Edition.
   - You should see: [2/5] the virtual environment.
   - You should see: [3/5] the LLM baseline installing. This is the slow stage.
   - You should see: [4/5] the Jupyter kernel being registered.
   - You should see: [5/5] the versions being frozen to a file.
   - The script file states that the first run takes 2 to 4 minutes.
4. Wait for the line that says set-up is complete.
   - If a stage fails: read the last message, then run the script again. It is safe to repeat.
5. If the kernel is missing from the menu right away, wait. It appears when stage 4 is done.

```mermaid
flowchart TD
  S0["[0/5] Location check<br/>prints the folder"] --> S1["[1/5] GPU and Python check"]
  S1 --> S2["[2/5] Create ./venv<br/>with system site packages"]
  S2 --> S3["[3/5] pip install pinned libraries<br/>2 to 4 minutes"]
  S3 --> S4["[4/5] Register Jupyter kernel<br/>Python (LLM venv)"]
  S4 --> S5["[5/5] Freeze versions<br/>llm_baseline_requirements.txt"]
```

- Caption: the five numbered stages, preceded by a location check that prints the folder.

:::note Correction
- The kernel is registered under the display name Python (LLM venv) and the internal name `llm-venv`. The spoken text says Python MLM VNB.
- The script prints a location check before the five numbered stages, so six headings appear.
:::

## Check the environment

- The next step is to verify the environment.
- The command is `./venv/bin/python ./check_env.py`.
- It prints a title, then checks the interpreter, the package versions, the CUDA and GPU, a 4-bit test and a LoRA test.
- It detects CUDA and checks whether a GPU is available. These are sanity checks.

### Steps

1. Run `./venv/bin/python ./check_env.py` in the data folder.
2. Read the interpreter line.
   - You should see: a path that contains `venv`, and the words running inside the venv.
3. Read the package table.
   - You should see: every package with its version and `OK`.
4. Read the CUDA lines.
   - You should see: `torch.cuda.is_available(): True` and the GPU name on a GPU pod.
5. Read the summary.
   - You should see: `[PASS]` for every check and the line that all checks passed.
   - If a line shows `MISSING` or `MISMATCH`: the install did not finish or a version differs. Run `bash setup_env.sh` again.
6. A traceback is possible when the scripts were edited. A first run on a fresh volume normally runs through.

:::note Added for this site
- The script exits with code 0 when all checks pass and with code 1 when any fail.
:::

## The six notebooks

- Six notebooks are planned for the webinar.
- Their results are saved in them, so you can run them directly.
- Notebook 0 is first. It covers Hugging Face authentication.
- The next chapter covers notebooks 0 to 2.

## Create a Hugging Face account and token

- Notebook 0 needs a Hugging Face token.
- The course portal carries a notification with instructions for creating the account.

### Steps

1. Open the Hugging Face site and sign in. Create an account first if you have none.
   - A personal e-mail address is fine.
2. Open your account settings and click Access tokens.
   - You should see: the list of your tokens and a button to create a new token.
3. Click Create new token.
4. Choose the permission.
   - Read is enough. A fine-grained token with read-only access also works.
5. Give the token a name and click Create token.
   - You should see: the token string, shown once.
6. Copy it and keep it private.
   - Treat it as confidential. Keep it in the server environment, not in a notebook.
   - If creation is refused: you may be at the limit of tokens. Reuse or delete an old one.

:::note Added for this site
- The Hugging Face documentation, read on 1 December 2026, lists the roles `fine-grained`, `read` and `write`.
- A read token only reads repositories you could read. A write token also pushes.
- It advises one token per use, so you can cancel one without breaking the others.
- If a token leaks, delete or refresh it from the Access tokens page.
:::

## Select the kernel

- Notebooks use a kernel. You need the course kernel, not the default one.
- A running notebook cell uses whatever kernel is selected.

### Steps

1. Upload notebook 0 to the data folder and double-click it.
2. In the menu click Kernel, then Change kernel.
   - You should see: a list that includes Python (LLM venv).
3. Select it.
   - You should see: the kernel name at the top right changes.
   - If the entry is missing: set-up is still running, or stage 4 failed. Wait, or run `bash setup_env.sh` again. It registers the kernel quickly the second time.
4. Run the first cell. It installs the libraries.
   - You should see: the line that all packages were installed.
   - If you see that line, the set-up is done.
5. Notebook 0 shows three ways to supply the token. The next section covers the first.

## Store the token as an environment variable

- The first method is the recommended one for Kubeflow and for any organisation project.
- The terminal stores the key in your shell start-up file, so it is not typed into a notebook.

### Steps

1. Open the terminal you used earlier.
2. Run a line that echoes an `export HF_TOKEN="..."` statement into `~/.bashrc` and then runs `source ~/.bashrc`.
   - Put your own token inside the double quotes, replacing the placeholder.
   - Notebook 0 gives the form: `echo 'export HF_TOKEN=your_token_here' >> ~/.bashrc && source ~/.bashrc`.
3. Do not paste the token into a notebook cell, a chat or a file you share.
4. Go back to notebook 0. The next chapter runs it.

```mermaid
sequenceDiagram
  participant Y as You
  participant T as Terminal
  participant R as ~/.bashrc
  participant N as Notebook 0
  Y->>T: 2. echo export HF_TOKEN into bashrc
  T->>R: line appended
  Y->>T: source ~/.bashrc
  Y->>N: 4. run the cells
  N->>R: reads HF_TOKEN
  N-->>Y: authenticated
```

- Caption: the token travels from the terminal to the start-up file to the notebook, and never appears in a cell.

### Check it in code: why the start-up file matters

- A variable set in one terminal is seen by programs started from it, and not by a new shell.
- Writing it to the start-up file makes new shells see it, after the file is sourced.
- The block uses a placeholder token and prints only its length.

```bash
export HF_TOKEN="hf_example_placeholder_0000"
bash -c 'echo "child shell sees a token of length ${#HF_TOKEN}"'
unset HF_TOKEN
bash -c 'echo "after unset, length ${#HF_TOKEN}"'
echo 'export HF_TOKEN="hf_example_placeholder_0000"' >> ./bashrc_demo
bash -c 'echo "new shell without sourcing: length ${#HF_TOKEN}"'
bash -c 'source ./bashrc_demo && echo "after sourcing: length ${#HF_TOKEN}"'
```

**Reading the output.**

```text
child shell sees a token of length 27
after unset, length 0
new shell without sourcing: length 0
after sourcing: length 27
```

- The child shell sees a token of length 27 while the variable is exported.
- After `unset` the length is 0.
- A new shell does not read the file by itself, so its length is 0.
- After sourcing, the length is 27 again.

**Line by line.**

- `${#HF_TOKEN}` is the length of the variable. It avoids printing the secret.
- `>>` appends to the file and keeps older lines.

- Next, the Python side reads the variable and refuses to go on when it is empty.

```python
import os

token = os.environ.get("HF_TOKEN", "")
if not token:
    raise ValueError("HF_TOKEN environment variable is not set.")
print("token found, length", len(token), ", starts with hf_:", token.startswith("hf_"))
```

**Reading the output.**

```text
token found, length 27 , starts with hf_: True
```

- The program found a token of length 27 that starts with `hf_`.
- With the variable empty the `raise` fires, which is the safer failure.

**Line by line.**

- `os.environ.get("HF_TOKEN", "")` returns an empty string when the variable is missing, so the `if not token` test catches it.

:::warning What was not run
- The login call to Hugging Face needs a real token and the network. It was not run here.
:::

## Build setup_env.sh in stages

- Each stage below adds one idea and is run in an empty folder.
- The script is the lab's, shortened. Only a small baseline, `tqdm` and `ipykernel`, is installed here, because the real pins take minutes.
- Stage 1 leaves out the `nvidia-smi` GPU query, because this laptop has no NVIDIA GPU.
- `--prefix` is used for the kernel so the demo does not change this machine's own kernel list.
- `--disable-pip-version-check` hides a pip notice.

### Stage 1: the interpreter

- The smallest version prints the folder and picks an interpreter.

```bash
set -e

VENV_DIR="./venv"
KERNEL_NAME="llm-venv"
KERNEL_DISPLAY="Python (LLM venv)"

echo "--- [1/5] Python check ---"
echo "Working directory: $(pwd)"
if command -v python3.11 &> /dev/null; then
    PYBIN="python3.11"
else
    PYBIN="python3"
    echo "NOTE: python3.11 not found, falling back to: $($PYBIN --version 2>&1)"
fi
echo "Using interpreter: $($PYBIN --version 2>&1)"
```

**Reading the output.**

```text
--- [1/5] Python check ---
Working directory: <volume>
NOTE: python3.11 not found, falling back to: Python 3.12.4
Using interpreter: Python 3.12.4
```

- No `python3.11` exists here, so the script falls back to `python3` and prints a note.
- The folder is shown as `<volume>`.

**Line by line.**

- `command -v python3.11 &> /dev/null` tests whether the command exists, with no output.
- `$($PYBIN --version 2>&1)` runs the interpreter and captures its version text.
- `set -e` in the header stops the script on the first failing command.

### Stage 2: the virtual environment

- This stage adds lines that create `./venv`.

```bash
echo "--- [2/5] Virtual environment ---"
if [ -d "$VENV_DIR" ]; then
    echo "venv already exists at $VENV_DIR (reusing it)."
else
    echo "Creating venv at $VENV_DIR (with --system-site-packages)..."
    $PYBIN -m venv --system-site-packages "$VENV_DIR"
fi
PIP="$VENV_DIR/bin/pip"
PY="$VENV_DIR/bin/python"
grep include-system-site-packages "$VENV_DIR/pyvenv.cfg"
```

```text
--- [1/5] Python check ---
Working directory: <volume>
NOTE: python3.11 not found, falling back to: Python 3.12.4
Using interpreter: Python 3.12.4
--- [2/5] Virtual environment ---
Creating venv at ./venv (with --system-site-packages)...
include-system-site-packages = true
```

- The venv is created with `--system-site-packages`, and the file `pyvenv.cfg` records that.

**Line by line.**

- `--system-site-packages` lets the venv also import packages installed in the base Python.
- On the lab pod this means the working torch and CUDA of the image are reused, which saves about 3 GB of downloads, as the script header states.
- `[ -d "$VENV_DIR" ]` tests for the folder, so a second run reuses it.

- The next block shows the difference of the flag on the module search path.

```bash
python3 -m venv plain
python3 -m venv --system-site-packages inherit
for v in plain inherit; do
    ./$v/bin/python -c "import sys; print('$v', 'site-packages folders on the path:', sum('site-packages' in p for p in sys.path))"
done
grep include-system-site-packages plain/pyvenv.cfg inherit/pyvenv.cfg
```

**Reading the output.**

```text
plain site-packages folders on the path: 1
inherit site-packages folders on the path: 2
plain/pyvenv.cfg:include-system-site-packages = false
inherit/pyvenv.cfg:include-system-site-packages = true
```

- The plain venv has 1 `site-packages` folder on its path, its own.
- The venv with the flag has 2, its own and the base one.

### Stage 3: install the pinned packages

- This stage adds an install and a version check.

```bash
echo "--- [3/5] Installing a small baseline ---"
"$PIP" install --quiet --disable-pip-version-check "tqdm==4.67.0" "ipykernel"
"$PY" -c "import tqdm; print('tqdm', tqdm.__version__)"
```

```text
--- [1/5] Python check ---
Working directory: <volume>
NOTE: python3.11 not found, falling back to: Python 3.12.4
Using interpreter: Python 3.12.4
--- [2/5] Virtual environment ---
Creating venv at ./venv (with --system-site-packages)...
include-system-site-packages = true
--- [3/5] Installing a small baseline ---
tqdm 4.67.0
```

- The real script installs 23 pinned lines, among them `transformers==4.46.3`, `peft==0.13.2` and `numpy>=2.0,<3`.
- Here only `tqdm==4.67.0` and `ipykernel` are installed.

**Line by line.**

- `"$PIP" install --quiet` uses the pip of the venv, not the system pip.
- Pins with `==` fix one version. `>=2.0,<3` allows any 2.x release of numpy.

### Stage 4: register the kernel

- This stage adds the kernel registration.

```bash
echo "--- [4/5] Registering Jupyter kernel ---"
"$PY" -m ipykernel install --prefix ./jupyter --name "$KERNEL_NAME" --display-name "$KERNEL_DISPLAY"
echo "Registered kernel: $KERNEL_DISPLAY (name: $KERNEL_NAME)"
cat ./jupyter/share/jupyter/kernels/llm-venv/kernel.json
echo
```

```text
--- [1/5] Python check ---
Working directory: <volume>
NOTE: python3.11 not found, falling back to: Python 3.12.4
Using interpreter: Python 3.12.4
--- [2/5] Virtual environment ---
Creating venv at ./venv (with --system-site-packages)...
include-system-site-packages = true
--- [3/5] Installing a small baseline ---
tqdm 4.67.0
--- [4/5] Registering Jupyter kernel ---
Installed kernelspec llm-venv in <volume>/jupyter/share/jupyter/kernels/llm-venv
Registered kernel: Python (LLM venv) (name: llm-venv)
{
 "argv": [
  "<volume>/venv/bin/python",
  "-Xfrozen_modules=off",
  "-m",
  "ipykernel_launcher",
  "-f",
  "{connection_file}"
 ],
 "display_name": "Python (LLM venv)",
 "language": "python",
 "metadata": {
  "debugger": true,
  "supported_encryption": [
   "curve"
  ]
 },
 "kernel_protocol_version": "5.5"
}
```

- The kernel file names the interpreter inside `venv`, so selecting the kernel runs your venv.
- `display_name` is the text in the kernel menu.
- The real script uses `--user`, which writes to your home folder, so the entry is found with no extra step.

### Stage 5: freeze the versions

- The last stage saves the exact versions.

```bash
echo "--- [5/5] Freezing versions ---"
"$PIP" freeze > ./llm_baseline_requirements.txt
echo "Saved: $(pwd)/llm_baseline_requirements.txt"
grep -E "^(tqdm|ipykernel)==" ./llm_baseline_requirements.txt
echo "lines in the file: $(grep -c . ./llm_baseline_requirements.txt)"
```

```text
--- [1/5] Python check ---
Working directory: <volume>
NOTE: python3.11 not found, falling back to: Python 3.12.4
Using interpreter: Python 3.12.4
--- [2/5] Virtual environment ---
Creating venv at ./venv (with --system-site-packages)...
include-system-site-packages = true
--- [3/5] Installing a small baseline ---
tqdm 4.67.0
--- [4/5] Registering Jupyter kernel ---
Installed kernelspec llm-venv in <volume>/jupyter/share/jupyter/kernels/llm-venv
Registered kernel: Python (LLM venv) (name: llm-venv)
{
 "argv": [
  "<volume>/venv/bin/python",
  "-Xfrozen_modules=off",
  "-m",
  "ipykernel_launcher",
  "-f",
  "{connection_file}"
 ],
 "display_name": "Python (LLM venv)",
 "language": "python",
 "metadata": {
  "debugger": true,
  "supported_encryption": [
   "curve"
  ]
 },
 "kernel_protocol_version": "5.5"
}
--- [5/5] Freezing versions ---
Saved: <volume>/llm_baseline_requirements.txt
ipykernel==7.4.0
tqdm==4.67.0
lines in the file: 38
```

- The output file has 38 lines here, because ipykernel brings many dependencies.
- Each line is `name==version`, so the same set can be rebuilt.

**The whole script at this point**, equal to the lab script except for the pins, the quiet flag and the kernel prefix:

```bash
set -e

VENV_DIR="./venv"
KERNEL_NAME="llm-venv"
KERNEL_DISPLAY="Python (LLM venv)"

echo "--- [1/5] Python check ---"
echo "Working directory: $(pwd)"
if command -v python3.11 &> /dev/null; then
    PYBIN="python3.11"
else
    PYBIN="python3"
    echo "NOTE: python3.11 not found, falling back to: $($PYBIN --version 2>&1)"
fi
echo "Using interpreter: $($PYBIN --version 2>&1)"

echo "--- [2/5] Virtual environment ---"
if [ -d "$VENV_DIR" ]; then
    echo "venv already exists at $VENV_DIR (reusing it)."
else
    echo "Creating venv at $VENV_DIR (with --system-site-packages)..."
    $PYBIN -m venv --system-site-packages "$VENV_DIR"
fi
PIP="$VENV_DIR/bin/pip"
PY="$VENV_DIR/bin/python"
grep include-system-site-packages "$VENV_DIR/pyvenv.cfg"

echo "--- [3/5] Installing a small baseline ---"
"$PIP" install --quiet --disable-pip-version-check "tqdm==4.67.0" "ipykernel"
"$PY" -c "import tqdm; print('tqdm', tqdm.__version__)"

echo "--- [4/5] Registering Jupyter kernel ---"
"$PY" -m ipykernel install --prefix ./jupyter --name "$KERNEL_NAME" --display-name "$KERNEL_DISPLAY"
echo "Registered kernel: $KERNEL_DISPLAY (name: $KERNEL_NAME)"
cat ./jupyter/share/jupyter/kernels/llm-venv/kernel.json
echo

echo "--- [5/5] Freezing versions ---"
"$PIP" freeze > ./llm_baseline_requirements.txt
echo "Saved: $(pwd)/llm_baseline_requirements.txt"
grep -E "^(tqdm|ipykernel)==" ./llm_baseline_requirements.txt
echo "lines in the file: $(grep -c . ./llm_baseline_requirements.txt)"
```

## Build check_env.py in stages

- The lab's script checks 19 packages. We build the idea up on a few.

### Stage 1: import one package and print its version

```python
import importlib

module = importlib.import_module("numpy")
print("numpy", module.__version__)
```

```text
numpy 2.5.5
```

- `importlib.import_module` imports a package by its name as text.

### Stage 2: compare against an expected prefix

```python
import importlib

EXPECTED = {
    "numpy": "2.",
    "transformers": "4.46.3",
    "tokenizers": "0.20.3",
}

for name, prefix in EXPECTED.items():
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "(no __version__)")
    marker = "OK" if str(version).startswith(prefix) else f"MISMATCH (expected starts with {prefix})"
    print(f"  {name:<14} {version:<10} {marker}")
```

**Reading the output.**

```text
  numpy          2.5.5      OK
  transformers   4.46.3     OK
  tokenizers     0.20.3     OK
```

- Each line shows the name, the version and `OK`. A prefix such as `2.` accepts any 2.x version.
- A wrong version prints `MISMATCH`.

**Line by line.**

- `str(version).startswith(prefix)` is the whole test.
- `{name:<14}` pads the name so the columns line up.

### Stage 3: report a missing package

```python
import importlib

EXPECTED = {
    "numpy": "2.",
    "transformers": "4.46.3",
    "tokenizers": "0.20.3",
    "peft": "0.13.2",
    "bitsandbytes": "0.44.1",
}


def check_imports():
    ok = True
    for name, prefix in EXPECTED.items():
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "(no __version__)")
            marker = "OK"
            if prefix and not str(version).startswith(prefix):
                marker = f"MISMATCH (expected starts with {prefix})"
                ok = False
            print(f"  {name:<14} {version:<10} {marker}")
        except ImportError as err:
            print(f"  {name:<14} MISSING    ({err})")
            ok = False
    return ok


print("imports ok:", check_imports())
```

**Reading the output.**

```text
  numpy          2.5.5      OK
  transformers   4.46.3     OK
  tokenizers     0.20.3     OK
  peft           0.13.2     OK
  bitsandbytes   MISSING    (No module named 'bitsandbytes')
imports ok: False
```

- `bitsandbytes` is not installed here, so the line says `MISSING` and the function returns False.
- A missing package is caught with `except ImportError`, so the script goes on to the other checks.

### Stage 4: add a GPU check

```python
import importlib


def check_imports(expected):
    ok = True
    for name, prefix in expected.items():
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "(no __version__)")
            marker = "OK"
            if prefix and not str(version).startswith(prefix):
                marker = f"MISMATCH (expected starts with {prefix})"
                ok = False
            print(f"  {name:<14} {version:<10} {marker}")
        except ImportError as err:
            print(f"  {name:<14} MISSING    ({err})")
            ok = False
    return ok


def check_cuda():
    try:
        import torch

        available = torch.cuda.is_available()
        print("  torch.cuda.is_available():", available)
        if available:
            print("  GPU name:", torch.cuda.get_device_name(0))
            return True
        print("  WARNING: no CUDA, so 4-bit loading will not work")
        return False
    except Exception as err:
        print("  ERROR:", err)
        return False


print("imports ok:", check_imports({"numpy": "2.", "torch": "2."}))
print("cuda ok:", check_cuda())
```

**Reading the output.**

```text
  numpy          2.5.5      OK
  torch          2.15.0     OK
imports ok: True
  torch.cuda.is_available(): False
  WARNING: no CUDA, so 4-bit loading will not work
cuda ok: False
```

- This laptop has no CUDA, so the check prints a warning and returns False.
- The lab script adds a 4-bit layer test that runs only when CUDA exists.

### Stage 5: summary and exit code

```python
import importlib
import sys

EXPECTED = {
    "torch": "2.",
    "numpy": "2.",
    "transformers": "4.46.3",
    "tokenizers": "0.20.3",
    "peft": "0.13.2",
    "bitsandbytes": "0.44.1",
}


def check_imports():
    ok = True
    for name, prefix in EXPECTED.items():
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "(no __version__)")
            marker = "OK"
            if prefix and not str(version).startswith(prefix):
                marker = f"MISMATCH (expected starts with {prefix})"
                ok = False
            print(f"  {name:<14} {version:<10} {marker}")
        except ImportError as err:
            print(f"  {name:<14} MISSING    ({err})")
            ok = False
    return ok


def check_cuda():
    try:
        import torch

        available = torch.cuda.is_available()
        print("  torch.cuda.is_available():", available)
        if not available:
            print("  WARNING: no CUDA, so 4-bit loading will not work")
        return available
    except Exception as err:
        print("  ERROR:", err)
        return False


results = [("Package imports", check_imports()), ("CUDA / GPU", check_cuda())]
print("--- Summary ---")
for name, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
sys.exit(0 if all(ok for _, ok in results) else 1)
```

**Reading the output.**

```text
  torch          2.15.0     OK
  numpy          2.5.5      OK
  transformers   4.46.3     OK
  tokenizers     0.20.3     OK
  peft           0.13.2     OK
  bitsandbytes   MISSING    (No module named 'bitsandbytes')
  torch.cuda.is_available(): False
  WARNING: no CUDA, so 4-bit loading will not work
--- Summary ---
  [FAIL]  Package imports
  [FAIL]  CUDA / GPU
```

- Two checks fail here: the package check, because of `bitsandbytes`, and the GPU check.
- The script exits with 1 when anything fails, and with 0 when all pass.

**Line by line.**

- `sys.exit(0 if all(ok for _, ok in results) else 1)` turns the results into a shell exit code, so other scripts can test it.

### The lab's own file, run unmodified

- Below is the output of the lab's `check_env.py` in a venv built from its pinned list, without `bitsandbytes`.
- It is the same file, run as the instructions say.

```text
============================================================
 LLM Course Environment Verification (venv)
============================================================

--- Interpreter ---
------------------------------------------------------------
  python executable: <volume>/venv/bin/python
  OK: running inside the venv.

--- Package imports & versions ---
------------------------------------------------------------
  torch                    2.15.0          OK
  transformers             4.46.3          OK
  tokenizers               0.20.3          OK
  datasets                 3.1.0           OK
  accelerate               1.1.1           OK
  peft                     0.13.2          OK
  trl                      0.12.1          OK
  bitsandbytes             MISSING       (No module named 'bitsandbytes')
  safetensors              0.4.5           OK
  huggingface_hub          0.26.2          OK
  sentencepiece            0.2.0           OK
  evaluate                 0.4.3           OK
  sentence_transformers    3.3.1           OK
  faiss                    1.9.0           OK
  sklearn                  1.5.2           OK
  pandas                   2.2.3           OK
  numpy                    2.5.5           OK
  matplotlib               3.9.2           OK
  wandb                    0.18.7          OK

--- CUDA / GPU ---
------------------------------------------------------------
  torch.cuda.is_available(): False
  WARNING: No CUDA. LoRA on CPU works; QLoRA will not.

--- bitsandbytes 4-bit GPU test ---
------------------------------------------------------------
  FAILED: No module named 'bitsandbytes'
  Likely a CUDA / bitsandbytes version mismatch.

--- peft LoRA wiring test ---
------------------------------------------------------------
  LoraConfig built OK: r=4, alpha=8

--- Summary ---
------------------------------------------------------------
  [PASS]  Interpreter
  [FAIL]  Package imports
  [FAIL]  CUDA / GPU
  [FAIL]  bitsandbytes 4-bit on GPU
  [PASS]  peft LoRA

 Some checks failed. See messages above.
 Common fixes:
   - Did you select the 'Python (LLM venv)' kernel in the notebook?
   - Is your pod a GPU pod (L40S or A100) with the CUDA image?
   - Try re-running: bash ./setup_env.sh   (from your data volume dir)
```

- 18 of 19 packages pass. `bitsandbytes` is missing, so the package check fails.
- No CUDA exists on this laptop, so the GPU and 4-bit checks fail too.
- The LoRA wiring test passes, because it only builds a configuration.
- On the lab platform you expect `torch.cuda.is_available(): True` and the GPU name.
- The summary shows three FAIL lines for this laptop. On the pod all lines are PASS.

## Build labkit.py in stages

- `labkit.py` is one bootstrap that every notebook calls in its first cell.
- The standard first cell is: `import labkit`, then `L = labkit.setup()`, then `labkit.ensure(...)`.
- The stages below are our own short versions of its functions, run on the laptop.
- The last block runs the lab's real file.

### Stage 1: where are we running?

- The smallest version tests for Colab, then Kubeflow, then falls back to local.

```python
import importlib.util
import os


def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def detect_env():
    if has_module("google.colab"):
        return "colab"
    if "NB_PREFIX" in os.environ or "KUBERNETES_SERVICE_HOST" in os.environ or os.path.isdir("/home/jovyan/data"):
        return "kubeflow"
    return "local"


print("this machine:", detect_env())
os.environ["NB_PREFIX"] = "/notebook/user/server"
print("with NB_PREFIX set:", detect_env())
```

**Reading the output.**

```text
this machine: local
with NB_PREFIX set: kubeflow
```

- This laptop is local. After setting `NB_PREFIX`, which Kubeflow sets in a notebook pod, it counts as Kubeflow.
- The three Kubeflow signals are `NB_PREFIX`, `KUBERNETES_SERVICE_HOST` and the folder `/home/jovyan/data`.

**Line by line.**

- `has_module` wraps `find_spec` in a `try`. The lab's version calls `find_spec("google.colab")` directly, which raises an error on a machine that has no `google` package at all.
- On the pod the `google` package exists because protobuf is installed, so the lab's version works there.

:::note Correction
- On a machine with no `google` package, the lab's `detect_env` raises `ModuleNotFoundError`. The version above catches it.
:::

### Stage 2: pick the persistent folder

- The next idea is a list of places, tried in order. The first writable one wins.

```python
import os


def first_writable(paths):
    for path in paths:
        path = os.path.expanduser(path)
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, ".labkit_write_test")
            open(probe, "w").close()
            os.remove(probe)
            return path
        except Exception:
            continue
    return os.getcwd()


PERSIST_ROOTS = {
    "colab": ["/content"],
    "kubeflow": ["/home/jovyan/data"],
    "local": ["~/lab-data", os.getcwd()],
}

for env, roots in PERSIST_ROOTS.items():
    chosen = first_writable(roots)
    print(f"{env:9} preferred {roots[0]:20} chosen {os.path.relpath(chosen)}")
```

**Reading the output.**

```text
colab     preferred /content             chosen .
kubeflow  preferred /home/jovyan/data    chosen .
local     preferred ~/lab-data           chosen ../home/lab-data
```

- On this laptop `/content` and `/home/jovyan/data` cannot be written, so both fall back to the current folder, printed as a dot.
- The local list prefers `~/lab-data`, which is writable.

**Line by line.**

- The probe file `.labkit_write_test` proves a folder is really writable, then it is removed.
- `os.getcwd()` is the last resort and is always writable.

### Stage 3: set the cache and the device

- This stage points the Hugging Face cache at the chosen folder and reads the device.

```python
import os
from types import SimpleNamespace


def setup(env, root):
    cache_root = os.path.join(root, "hf-cache")
    os.environ["HF_HOME"] = cache_root
    os.environ["HF_DATASETS_CACHE"] = os.path.join(cache_root, "datasets")
    os.makedirs(os.environ["HF_DATASETS_CACHE"], exist_ok=True)

    device, dtype = "cpu", "float32"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        elif torch.backends.mps.is_available():
            device, dtype = "mps", "float16"
    except Exception:
        pass

    return SimpleNamespace(ENV=env, PERSIST_ROOT=root, CACHE_ROOT=cache_root,
                           WORK_DIR=os.path.join(root, "lab-work"),
                           DEVICE=device, DTYPE=dtype, IS_GPU=(device == "cuda"))


state = setup("local", os.getcwd())
print("env      :", state.ENV)
print("device   :", state.DEVICE, "dtype:", state.DTYPE, "IS_GPU:", state.IS_GPU)
print("HF_HOME  :", os.path.relpath(os.environ["HF_HOME"]))
print("work dir :", os.path.relpath(state.WORK_DIR))
```

**Reading the output.**

```text
env      : local
device   : mps dtype: float16 IS_GPU: False
HF_HOME  : hf-cache
work dir : lab-work
```

- This laptop reports device `mps` with `float16`, which is Apple's GPU. It is not CUDA, so `IS_GPU` is False.
- On a CUDA pod the device is `cuda`, and the dtype is `bfloat16` when supported.

**Line by line.**

- `HF_HOME` must be set before `transformers` is imported, because the library reads it at import time. That is why `setup()` is the first cell.
- `os.makedirs(..., exist_ok=True)` creates the dataset cache folder and does not complain when it exists.

- The lab's own saved output of notebook 1 on the platform reads: env kubeflow, device cuda, dtype bfloat16, GPU NVIDIA RTX PRO 6000 Blackwell Server Edition with 95.0 GiB, and persistent root `/home/jovyan/data`.
- The same notebook also saved a PyTorch warning that this GPU, with capability sm_120, is not compatible with the installed PyTorch build. This is the kind of version issue the pinned set-up is meant to avoid.

### Stage 4: install only what is missing

- `ensure` installs a package only when it cannot be imported, and never upgrades.

```python
import importlib.util


def missing_specs(packages):
    return [spec for module, spec in packages.items() if importlib.util.find_spec(module) is None]


wanted = {"json": "json", "tiktoken": "tiktoken", "trl": "trl==0.12.1"}
missing = missing_specs(wanted)
if not missing:
    print("deps: all present (no install needed)")
else:
    print("deps: would install", ", ".join(missing))
print("with only the standard library:", missing_specs({"json": "json", "os": "os"}))
```

**Reading the output.**

```text
deps: would install tiktoken
with only the standard library: []
```

- The standard library modules are always present, so the list is empty.
- A missing module is listed with its pip spec. The lab's version then runs `pip install`. Ours only prints.

### Stage 5: generation settings that stay quiet

- `gen_kwargs` builds the arguments for `model.generate`.

```python
from types import SimpleNamespace


def gen_kwargs(tokenizer, max_new_tokens=250, temperature=0.0, **extra):
    do_sample = temperature > 0
    kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=tokenizer.eos_token_id)
    if do_sample:
        kw["temperature"] = temperature
    else:
        kw.update(temperature=None, top_p=None, top_k=None)
    kw.update(extra)
    return kw


tok = SimpleNamespace(eos_token_id=50256)
print("greedy :", gen_kwargs(tok, 40, 0.0))
print("sampled:", gen_kwargs(tok, 40, 0.7))
print("extra  :", gen_kwargs(tok, 40, 0.7, top_p=0.9))
```

**Reading the output.**

```text
greedy : {'max_new_tokens': 40, 'do_sample': False, 'pad_token_id': 50256, 'temperature': None, 'top_p': None, 'top_k': None}
sampled: {'max_new_tokens': 40, 'do_sample': True, 'pad_token_id': 50256, 'temperature': 0.7}
extra  : {'max_new_tokens': 40, 'do_sample': True, 'pad_token_id': 50256, 'temperature': 0.7, 'top_p': 0.9}
```

- With temperature 0 it is greedy decoding, and the sampling settings are set to `None`.
- Setting them to `None` avoids warnings that a sampling setting is ignored.
- With temperature 0.7 it samples. Extra arguments such as `top_p` are passed through.

### Stage 6: watch the 15 GB budget

- The disk helpers add up the cache and the training output.

```python
import os
import tempfile

GiB = 2 ** 30


def dir_gib(path):
    total = 0
    for folder, _, files in os.walk(path):
        for name in files:
            full = os.path.join(folder, name)
            if not os.path.islink(full):
                total += os.path.getsize(full)
    return round(total / GiB, 2)


def make(path, gib):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(int(gib * GiB))


root = tempfile.mkdtemp()
hub = os.path.join(root, "hf-cache", "hub")
make(os.path.join(hub, "models--demo--small", "blobs", "w.bin"), 3.0)
make(os.path.join(hub, "models--demo--other", "blobs", "w.bin"), 1.5)
make(os.path.join(root, "lab-work", "run1", "checkpoint", "optimizer.pt"), 11.0)

cache, work = dir_gib(os.path.join(root, "hf-cache")), dir_gib(os.path.join(root, "lab-work"))
budget = 15.0
used = cache + work
print(f"cache {cache} GiB, work {work} GiB, used {used} GiB of {budget:.0f} ({100 * used / budget:.0f}%)")
if used > 0.9 * budget:
    print("over 90%:", "training output is the bulk" if work >= cache else "model cache is the bulk")
```

**Reading the output.**

```text
cache 4.5 GiB, work 11.0 GiB, used 15.5 GiB of 15 (103%)
over 90%: training output is the bulk
```

- 4.5 GiB of model cache plus 11.0 GiB of training output is 15.5 GiB, which is 103 percent of 15.
- The training output is the larger part, so the advice is to clear it.

**Line by line.**

- `os.path.islink` skips symbolic links, so a model in the cache is counted once. The cache stores the files once and links to them.
- The files are sparse, so the demo uses almost no real disk.

### Stage 7: load a model cache-first

- `load_model` tries the local cache first and downloads only on a miss.
- The block builds a tiny GPT-2 style model with 29,216 parameters, so no download is needed.

```python
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

folder = "tinymodel"
base = Tokenizer(models.BPE(unk_token="<unk>"))
base.pre_tokenizer = pre_tokenizers.Whitespace()
base.train_from_iterator(["machine learning is fun", "tokens are small pieces of text"] * 20,
                         trainers.BpeTrainer(vocab_size=80, special_tokens=["<unk>", "<eos>"]))
tok = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="<unk>", eos_token="<eos>")
cfg = GPT2Config(vocab_size=len(tok), n_embd=32, n_layer=2, n_head=2, n_positions=64)
torch_model = GPT2LMHeadModel(cfg)
tok.save_pretrained(folder)
torch_model.save_pretrained(folder)
print("saved a tiny model with", sum(p.numel() for p in torch_model.parameters()), "parameters")


def load_cache_first(name):
    try:
        AutoModelForCausalLM.from_pretrained(name, local_files_only=True)
        return "cache"
    except (OSError, ValueError):
        return "cache miss: would download"


print("local folder:", load_cache_first(folder))
print("unknown repo:", load_cache_first("demo/not-cached"))
```

**Reading the output.**

```text



saved a tiny model with 29216 parameters
local folder: cache
unknown repo: cache miss: would download
```

- A local folder loads from the cache.
- An unknown repo fails with a cache miss. The lab's function would download at this point.

### The lab's real file, run

- The last block runs the lab's own `labkit.py` on the tiny model.
- It copies the model into a cache layout, loads it, fills the disk with files, reads the report, cleans up and shows a cache miss.
- With `NB_PREFIX` set, the file believes it is on Kubeflow, but `/home/jovyan/data` cannot be written here, so the root falls back to the current folder.

```python
import os
import shutil
import sys

sys.path.insert(0, ".")
os.environ["NB_PREFIX"] = "/notebook/demo/server"
os.environ["HF_HUB_OFFLINE"] = "1"
import labkit

L = labkit.setup()
print("ENV:", L.ENV, "| DEVICE:", L.DEVICE, "| DTYPE:", L.DTYPE, "| IS_GPU:", L.IS_GPU)

labkit.ensure({"json": "json", "numpy": "numpy"})

repo = os.path.join(L.CACHE_ROOT, "hub", "models--demo--tiny")
shutil.copytree("tinymodel", os.path.join(repo, "snapshots", "abc123"))
os.makedirs(os.path.join(repo, "refs"), exist_ok=True)
with open(os.path.join(repo, "refs", "main"), "w") as f:
    f.write("abc123")

tok, model = labkit.load_model("demo/tiny")
inputs = tok("machine learning", return_tensors="pt").to(model.device)
out = model.generate(**inputs, **labkit.gen_kwargs(tok, 5, 0.0))
print("tokens in:", inputs["input_ids"].shape[1], "tokens out:", out.shape[1])

for name, gib in [("other", 3.0), ("small", 1.5)]:
    path = os.path.join(L.CACHE_ROOT, "hub", f"models--demo--{name}", "blobs", "w.bin")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(int(gib * 2 ** 30))
run = labkit.training_dir("run1")
with open(os.path.join(run, "optimizer.pt"), "wb") as f:
    f.truncate(11 * 2 ** 30)

labkit.disk_report()
labkit.cleanup()
labkit.remove_model("demo/other")
labkit.disk_report()

labkit.remove_model("demo/tiny")
try:
    labkit.load_model("demo/tiny")
except Exception as err:
    print("miss ends with:", type(err).__name__)
```

**Reading the output.**

```text
env=kubeflow  device=mps  dtype=float16  gpu=none
persistent root : <volume>
HF cache        : <volume>/hf-cache
ENV: kubeflow | DEVICE: mps | DTYPE: float16 | IS_GPU: False
deps: all present (no install needed)
demo/tiny: loaded from cache on mps:0 (float16)
tokens in: 2 tokens out: 7
labs usage vs 15 GB budget: 16.89 GiB  (113%)
  HF cache : 4.50 GiB   (<volume>/hf-cache)
        3.00  demo/other
        1.50  demo/small
        0.00  demo/tiny
  lab work : 11.00 GiB   (<volume>/lab-work)
  venv     : 1.39 GiB
  (filesystem free: 98.0 GiB — shared volume, info only)
  ⚠ over 90% of your 15 GB budget.
    Training output is the bulk -> run labkit.cleanup().
cleaned training output at <volume>/lab-work  (~11.00 GiB freed; model cache kept)
removed demo/other from cache (~3.00 GiB freed)
labs usage vs 15 GB budget: 2.89 GiB  (19%)
  HF cache : 1.50 GiB   (<volume>/hf-cache)
        1.50  demo/small
        0.00  demo/tiny
  lab work : 0.00 GiB   (<volume>/lab-work)
  venv     : 1.39 GiB
  (filesystem free: 98.0 GiB — shared volume, info only)
removed demo/tiny from cache (~0.00 GiB freed)
demo/tiny: not in cache — downloading to <volume>/hf-cache (first run only) ...
miss ends with: OSError
```

- The first lines report env kubeflow, device mps and the fallback root.
- `deps: all present (no install needed)` is the `ensure` result.
- The model loads from the cache on `mps:0` as float16. It produced 7 tokens from 2 input tokens, with random weights.
- The first report shows 16.89 GiB, which is 113 percent. It includes 1.39 GiB for the venv, because the volume folder holds one.
- `cleanup` freed 11.00 GiB of training output and kept the model cache. `remove_model` freed 3.00 GiB.
- The second report shows 2.89 GiB, or 19 percent.
- After the model is removed, `load_model` prints that it is not in cache, tries to download, and the offline setting ends it with an `OSError`.

**Line by line.**

- `labkit.training_dir("run1")` makes an output folder on the volume. The lab advises `save_total_limit=1` so old checkpoints do not pile up.
- `HF_HUB_OFFLINE=1` makes the miss fail at once, so no download is attempted.

:::warning What was not run
- The real model download branch was not run, because the network was switched off.
- Loading `Qwen/Qwen2.5-0.5B-Instruct` and the GPU path were not run. There is no GPU here.
:::

## Common mistakes

1. Running `setup_env.sh` from the home folder.
   - It feels natural to run it where the terminal opens.
   - The venv then lands off the volume and vanishes with the server. Run it inside the data folder.
2. Pasting the token into a notebook cell.
   - It feels quickest.
   - The notebook may be shared. Use the environment variable.
3. Stopping `setup_env.sh` because it is slow.
   - It looks stuck at stage 3.
   - It needs 2 to 4 minutes on the first run. Wait.
4. Forgetting to select the kernel.
   - The default kernel looks fine.
   - Libraries are missing there. Choose Python (LLM venv).
5. Importing `transformers` before `labkit.setup()`.
   - The order seems unimportant.
   - `HF_HOME` is read at import time, so the cache goes to the wrong place.

## Practice questions

:::note Added for this site
- The webinar had no quiz.
- These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What are the three files and what does each do?</summary>

- `setup_env.sh` builds the Python environment.
- `check_env.py` verifies it.
- `labkit.py` is the helper that every notebook imports.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is the virtual environment on the data volume?</summary>

- The volume persists across server restarts.
- A venv in the home folder of the server would be lost.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Which command runs the check, and what exit code means failure?</summary>

- `./venv/bin/python ./check_env.py`.
- Exit code 1 means a check failed. 0 means all passed.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What does `--system-site-packages` change, and why use it here?</summary>

- The venv can also import packages from the base Python.
- The pod image already has a working torch and CUDA, so they are reused.
- Only the LLM libraries are installed fresh.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> The kernel is missing from the menu. What do you check?</summary>

- Whether `setup_env.sh` is still running or failed at stage 4.
- Rerun it. It registers the kernel quickly the second time.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does notebook code read `HF_TOKEN` from the environment and not from a cell?</summary>

- A notebook is often shared or saved with its cells.
- An environment variable stays in the terminal setup.
- A leaked token must be deleted or refreshed.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The 15 GB budget report reads 113 percent. Which command do you try first and why?</summary>

- When the training output is larger than the cache, run `labkit.cleanup()`.
- It deletes only the training output and keeps the model cache, which is re-usable.
- If the cache is the bulk, use `labkit.remove_model` on a model you no longer need.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why must `labkit.setup()` run before `import transformers`?</summary>

- `setup()` sets `HF_HOME`.
- Hugging Face reads it when it is imported, so a late setting has no effect.

</details>

## Go deeper

Sources opened on 1 December 2026.

- [Python venv documentation](https://docs.python.org/3/library/venv.html): `--system-site-packages` lets the venv import packages of the base Python, and `pyvenv.cfg` records it as `include-system-site-packages`.
- [Hugging Face access tokens](https://huggingface.co/docs/hub/security-tokens): roles, one token per use and how to revoke a leaked token.
- [Kubernetes persistent volumes](https://kubernetes.io/docs/concepts/storage/persistent-volumes/): access modes of volumes.
- [Kubeflow Notebooks overview](https://www.kubeflow.org/docs/components/notebooks/overview/): the notebook server and the IDEs it supports.

## Check yourself

- I can upload the three files into the `data` folder and list them.
- I can run `bash setup_env.sh`, name its five stages and say which one is slow.
- I can run `check_env.py` and say what `MISSING` and `MISMATCH` mean.
- I can create a read token and store it as `HF_TOKEN` without pasting it into a notebook.
- I can select the course kernel.
- I can say what `detect_env`, `setup`, `ensure`, `load_model`, `disk_report` and `cleanup` do.

## Where to go next

- Next chapter: [First model load, tokenizers and data preparation](/docs/bits/llm-for-gen-ai/webinar/web1/tokenizers-data), where notebooks 0, 1 and 2 are run.
- Related class chapter: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).
- Previous chapter: [Lab set-up, part 1](/docs/bits/llm-for-gen-ai/webinar/web1/lab-portal).
