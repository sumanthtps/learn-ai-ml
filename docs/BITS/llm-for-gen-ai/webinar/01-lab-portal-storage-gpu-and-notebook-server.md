---
id: bits-llm-web1-lab-portal
title: "Lab set-up, part 1: booking a slot, the storage volume, the GPU and the notebook server"
sidebar_label: "Webinar 1 · Lab portal and notebook server"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/webinar/web1/lab-portal
description: "How to book a lab slot, create a persistent storage volume, choose the GPU and launch a JupyterLab notebook server on the course Kubeflow platform, with clear steps and checks."
tags: [bits, llm, webinar]
---

import BitsLabSetupLab from '@site/src/components/viz/BitsLabSetupLab';

**In one line.** Before any experiment you book a lab slot, create a 15 Gi storage volume called `data`, and launch a one-GPU JupyterLab server that mounts it.

:::note Source and status
- This chapter follows the first part of Webinar 1 of Large Language Models for Generative AI (S1-26_AIMLCZG536), held on 18 November 2026 (about 2 h 10 m).
- The webinar is a lab walk-through. It has no slide deck and no quiz.
- The portal screens were not captured. Every screen is described in words from the spoken walk-through, so labels may differ slightly on your screen.
- The commands were pasted in the chat during the webinar and are not in the recording. The commands below are the standard ones that match what was said.
- The Python and shell blocks were run on one Apple M3 Pro laptop, not on the lab platform.
- The notebook-server form, the Kubeflow pages and the GPU choice were not run here. They are described from the recording only.
- The chapter after this one continues with the three files, the Python environment and the Hugging Face token.
:::

:::tip Before you start
- General background: you should be able to type a command in a Linux terminal. No chapter of the course teaches this.
- General background: a Docker image is a ready-made, pre-configured software bundle. You do not need to build one.
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - book a lab slot and open the Kubeflow home page;
  - create the persistent volume and explain why it exists;
  - fill in the notebook-server form and launch it;
  - run the first sanity checks in a JupyterLab terminal.
:::

## In 30 seconds

- Everyday example: a lab at a university. You book a bench for two hours, store your samples in a locker, and borrow a machine with one GPU.
- Analogy: the booked slot is the bench. The persistent volume is the locker that keeps your things between visits.
- The notebook server is a temporary machine. When you stop it, the files stored inside it are lost.
- The volume survives. Everything you want to keep goes on the volume.
- Order matters: slot, then volume, then server.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Kubeflow | An open-source platform that runs ML work on Kubernetes | The page where you create volumes and notebook servers |
| Kubernetes | A system that manages containers and their compute, memory, storage and GPUs | It decides which machine gives you a GPU |
| Notebook server | A container that runs JupyterLab for you | The machine you launch for two hours |
| Persistent volume | Storage that outlives the server | The 15 Gi volume named `data` |
| Storage class | The kind of storage provisioner used to create a volume | NFS client |
| Access mode | Who may read and write the volume | Read-write once |
| Image | A pre-built software bundle the server starts from | The course PyTorch and CUDA image |
| Toleration group | The advanced option that picks which GPU type you may land on | RTX 6000 |
| Gi | Gibibyte, 2 to the power 30 bytes | 15 Gi is about 16.1 billion bytes |

## The big picture

- The set-up has three parts that you do in order.
- Each part feeds the next one.

```mermaid
flowchart LR
  A["1. Book a slot<br/>on the course portal"] --> B["2. Start the session<br/>Kubeflow home opens"]
  B --> C["3. Create the volume<br/>named data, 15 Gi"]
  C --> D["4. Launch the notebook server<br/>JupyterLab, 1 GPU"]
  D --> E["5. Terminal checks<br/>python, df, cd, pwd, ls"]
```

- Caption: five stages in order, and each box matches a section below.
- Stage 5 leads into the next chapter, where three files are uploaded.

## What this webinar is for

- The first webinar shows how to set up the lab environment.
- The goal is lots of experimentation in the upcoming webinars and in the live sessions with the professor.
- The set-up is done once. Later sessions only repeat the booking and the launch.

## Book a lab slot

- The portal is reached with a link shared in the chat. You sign in with your course (Taxila) ID.
- After sign-in the portal lists your course, Large Language Models for Generative AI.
- The course card has a Book a slot option.

### Steps

1. Open the shared portal link and sign in with your course ID.
   - You should see: your course, Large Language Models for Generative AI.
   - If it is missing: check that you used your course ID, and ask in the forum.
2. Click Book a slot on the course.
   - You should see: the total of 10 sessions given to you, how many remain and how many are completed.
3. Select the date you will use. You can view it as today.
   - You should see: a list of time windows for that date.
4. Choose a window.
   - Windows seen: 8 PM to 10 PM and 10 PM to 12 AM were available, and some people booked 6 PM to 8 PM.
   - If a window is not available: choose another, or come back, because slots reopen.
5. Click the time, then click Confirm booking.
   - You should see: your upcoming lab sessions list the booking.
6. At the slot time, click Start session.
   - If the button is not clickable: the slot time has not come. One attendee booked 8 PM and was told to wait about 20 more minutes.
7. Open the lab environment, then wait while the lab server is provisioned.
   - You should see: the Kubeflow home page.

```mermaid
sequenceDiagram
  participant S as You
  participant P as Course portal
  participant K as Kubeflow
  S->>P: 1. Sign in with course ID
  P-->>S: course card with Book a slot
  S->>P: 2 to 5. Pick date and window, confirm
  P-->>S: upcoming lab sessions shows the booking
  S->>P: 6. Start session at slot time
  P->>K: 7. Provision the lab server
  K-->>S: Kubeflow home page
```

- Caption: the numbers on the arrows are the steps above.

### Facts about the booking

- You have 10 sessions in total.
- Each booking uses one session, so your remaining total drops.
- A slot runs for a limited time, so the platform has restrictions on use.
- The portal showed windows starting at 6 PM and at 8 PM, and a start time near 7:30 was also mentioned. The 7:30 mention is unclear, so rely on the windows your portal shows.
- Slot not available means the window is full. Book a later one, because upcoming slots open again.
- If Start session is not available, read these steps first and start setting up when your slot opens.
- You need to stay inside this environment for the whole set-up.

### Check it in code: a booking ledger

- We build a small model of the 10-session budget, one idea at a time.
- Stage 1 is the smallest version: lab hours.

```python
sessions = 10
slot_hours = 2
slots = ["6 PM to 8 PM", "8 PM to 10 PM", "10 PM to 12 AM"]

print("lab hours in total:", sessions * slot_hours)
print("slot windows seen:", len(slots))
for slot in slots:
    print("  ", slot)
```

**Reading the output.**

```text
lab hours in total: 20
slot windows seen: 3
   6 PM to 8 PM
   8 PM to 10 PM
   10 PM to 12 AM
```

- 10 sessions of 2 hours give 20 lab hours in total.
- Three windows were seen on the portal.

**Line by line.**

- `sessions * slot_hours` is the whole lab allowance, in hours.

- Stage 2 adds a ledger that counts down and refuses a double booking.

```python
class Booking:
    def __init__(self, total=10):
        self.total = total
        self.booked = []

    def remaining(self):
        return self.total - len(self.booked)

    def book(self, day, slot):
        if self.remaining() == 0:
            raise ValueError("no sessions left")
        if (day, slot) in self.booked:
            raise ValueError("this slot is already booked")
        self.booked.append((day, slot))
        return self.remaining()


account = Booking()
print("before booking:", account.remaining(), "of", account.total)
print("after one booking:", account.book("today", "8 PM to 10 PM"))

try:
    account.book("today", "8 PM to 10 PM")
except ValueError as err:
    print("second try refused:", err)

for day in range(1, 10):
    account.book(f"day {day}", "6 PM to 8 PM")
print("after ten bookings:", account.remaining())

try:
    account.book("day 10", "6 PM to 8 PM")
except ValueError as err:
    print("eleventh refused:", err)
```

**Reading the output.**

```text
before booking: 10 of 10
after one booking: 9
second try refused: this slot is already booked
after ten bookings: 0
eleventh refused: no sessions left
```

- One booking leaves 9 of 10.
- Booking the same slot twice is refused.
- After ten bookings the next one is refused with no sessions left.

**Line by line.**

- `remaining()` is the total minus the number of bookings kept in the list.
- The two `raise` lines are the two refusals: no sessions left and a duplicate.

## What Kubeflow is, and why the course uses it

- A question opens this part: has anyone heard about Kubeflow?
- Kubeflow is an open-source platform that helps you run and manage machine learning and deep learning projects on Kubernetes.
- This course runs many experiments, and Kubeflow is where they run and are managed.
- You can think of Kubeflow as an online platform, but open source.
- Here you can create notebooks.
- Deep learning models, such as the LLMs of this course, need GPUs, and you reach them from Kubeflow.
- You can run the Python code that trains your models.
- You can manage your experiments. You do not need a different set-up for each experiment.
- It is easy to start many experiments, just by creating Python notebooks and accessing GPU resources.
- Importing and installing libraries is simple here.
- That is the purpose of using Kubeflow in this course.

:::note Correction
- The spoken text has MLM and LSTMs where LLMs is meant, and Jupiter where Jupyter is meant.
:::

### What Kubernetes does

- Kubernetes manages containers.
- It also manages compute resources such as GPU, memory and storage.
- Kubeflow uses Kubernetes to provide an environment.
- That environment is for development, for training and for deploying.
- Kubeflow also manages your machine learning models.
- Kubeflow is an MLOps platform built on top of Kubernetes. It helps you manage your ML workloads.

```mermaid
flowchart TB
  K8["Kubernetes<br/>manages containers, GPU, memory, storage"] --> KF["Kubeflow<br/>MLOps platform on top"]
  KF --> NB["Notebook server<br/>JupyterLab in a container"]
  KF --> VOL["Volumes<br/>persistent storage"]
  NB --- VOL
```

- Caption: Kubernetes at the bottom provides the resources, Kubeflow on top gives you notebooks and volumes.

### Kubeflow and MLflow

- Kubeflow and MLflow are not almost the same.
- Both belong to the MLOps ecosystem, but they serve different purposes.
- Kubeflow is primarily for orchestration and management.
- You can manage ML experiments and their lifecycle in Kubeflow.
- MLflow runs locally, on servers or on clouds.
- Kubeflow runs on Kubernetes, which is infrastructure. That is the difference.

:::note Correction
- MLM flow in the spoken text means MLflow.
- MLflow is a tool for tracking experiments and models.
- This description of MLflow is general knowledge and was not checked against a source today.
:::

### Common questions about the platform

- Does it work on every operating system? Yes. It is not restricted, because it runs on Kubernetes, which can be deployed on clusters. You can use it from Linux, Windows or macOS.
- Is it available all the time? No. It is for limited hours, so use the booked time slots. There are restrictions on use.
- Do I pay for Kubeflow? No. Kubeflow is open source, and the course provides the access. Stick to this platform for the course.
- This webinar is very important, because once this set-up is done the next steps are easy and you get compute for the experiments.
- If you joined late: sign in to the portal, open the course, click Book a slot, pick your timing, and click Start session. Then you land on the Kubeflow page.

## The storage volume

- After you click Start session, you land on the Kubeflow home page.
- It shows the components in your workspace.
- In the left menu you see Home, Notebooks, TensorBoards and Volumes.

### Why you need a persistent volume

- Volumes is where you manage storage.
- The volume is used with the notebooks you create or upload.
- For this webinar a few notebooks are shared and uploaded directly, but first you create a separate persistent volume.
- The volume stores datasets.
- You can create a Python environment there and download libraries.
- You can also manage your project files there.
- The notebook server has some storage of its own.
- That storage vanishes when the connection stops, when there is an issue, or when you stop the server.
- You cannot get anything back from it. That is why you create a volume.
- When you start or stop your server, whatever is on the volume stays.
- All LLM development needs storage: datasets, tokenisation outputs, model files and training checkpoints.
- Compare Google Colab. When the runtime crashes, all your files are gone within a second.

```mermaid
flowchart LR
  subgraph S["Notebook server (temporary)"]
    L["Local storage inside the container"]
  end
  subgraph V["Persistent volume data"]
    D["datasets, venv, models, checkpoints"]
  end
  S -->|"server stopped or crashed"| X["Local storage is lost"]
  V -->|"server stopped or crashed"| Y["Volume contents stay"]
```

- Caption: only the volume keeps your files when the server stops.

### Steps to create the volume

1. In the left menu click Volumes.
   - You should see: the list of volumes you hold.
2. Click New volume.
   - You should see: fields for name, volume size, storage class and access mode.
3. Set the name to `data`.
   - A name is free, but `data` is suggested.
   - The code files use a fixed folder location called `data`. A volume called `data0`, `data1` or `data2` forces you to change paths in your code, or you get an error that the path is not available.
   - If a volume called `data` already exists, you may give the new one another name, such as `data2`, and then change the paths.
4. Set the volume size to 15 Gi.
   - The default is 10. Change it to 15.
   - You need enough space for the Python virtual environment and the model files.
   - Do not request a very large size. A very large request throws an error at set-up time.
5. Set the storage class to NFS client.
   - This is the storage provisioner Kubeflow uses to create the volume.
6. Set the access mode to read-write once.
7. Click Create.
   - You should see: the volume appears with its size, access mode and storage class.
   - If the creation is forbidden: the message says the quota is exceeded. See the quota note below.

### Answers about the volume form

- What does Gi mean? It is a binary unit of digital data. It is the gibibyte, 2 to the power 30 bytes, so 15 Gi is 16,106,127,360 bytes.
- Can I edit a volume after creating it? The edit option is not available. To change anything, create a different volume.
- What is NFS? It is the network file system. It lets several machines, here containers, access files stored on a network storage system.
- What is Longhorn? It is distributed block storage designed for Kubernetes. Its architecture differs from NFS, which is a shared network file system.
- Which one do we use? NFS client, because it is file storage. The whole course uses NFS client.
- Does each user have a storage limit? Yes. The volume sizes are capped by a quota.

:::note Correction
- Gi is described as a gigabyte. It is the binary unit, the gibibyte.
- A gigabyte is 10 to the power 9 bytes. The two differ by about 7 percent.
:::

### If the volume is forbidden

- The message reads like: persistent volume data is forbidden, the quota is exceeded.
- It means you already hold the volumes you are allowed.
- Use the volume you already have, or delete one you no longer need and create it again.
- A volume that a running server uses cannot be deleted.
- Stop that server first, then delete the volume.

### Check it in code: the mount-path rule

- The notebooks look for the volume under one fixed folder, `/home/jovyan/data`.
- The saved output of the lab notebooks shows that the folder follows the volume name. A volume called `data` gives `/home/jovyan/data`, and a volume called `data1` gives `/home/jovyan/data1`.
- Stage 3 of the model compares the name against the folder the lab expects.

```python
EXPECTED_ROOT = "/home/jovyan/data"


def mount_path(volume_name):
    return "/home/jovyan/" + volume_name


def labkit_sees_the_volume(volume_name):
    return mount_path(volume_name) == EXPECTED_ROOT


for name in ["data", "data1", "data2"]:
    path = mount_path(name)
    ok = labkit_sees_the_volume(name)
    print(f"volume {name!r:9} mounts at {path:20} labkit root matches: {ok}")
```

**Reading the output.**

```text
volume 'data'    mounts at /home/jovyan/data    labkit root matches: True
volume 'data1'   mounts at /home/jovyan/data1   labkit root matches: False
volume 'data2'   mounts at /home/jovyan/data2   labkit root matches: False
```

- Only the volume named `data` matches. The others do not, so the notebooks would look in the wrong place.

**Line by line.**

- `mount_path` builds the folder from the volume name. This rule comes from the lab's saved outputs, not from the recording.

## What GPUs the platform offers

- The infrastructure support offers NVIDIA L40S and RTX 6000 GPUs.
- AMD and Intel GPUs are also available.
- What you get depends on what is provisioned, because many people use the platform at the same time.

## The notebook server

- The next step is to create the notebook server.
- It is the last set-up step. After it, you get the GPU the platform has available.
- With that support you can run your LLM experiments.

### What JupyterLab gives you

- The new-notebook page offers JupyterLab, Visual Studio Code and RStudio.
- You choose JupyterLab.
- JupyterLab is an interactive development environment. It works like the IPython notebooks you have used.
- You can write and run Python code, manage files and open terminals.
- You can work with your ML experiments there.

### Steps to launch the server

1. In the left menu click Notebooks, then click New notebook.
   - You should see: the notebook configuration screen with CPU, RAM, GPU, workspace volume and data volume fields.
2. Choose JupyterLab.
3. Enter a name for the server.
   - Any name works. It only identifies your server when you come back to it.
   - A name already in use cannot be reused. Add a number to make it unique.
4. Expand the custom notebook section. Do not use the default image.
   - Choose the course image, which is a PyTorch and CUDA image hosted in a private registry.
   - Its name was spoken as bits, sudo, jupyter, pytorch, cuda, full. Copy the exact string from the setup guide on the course portal, because the spoken form is not reliable.
   - The registry address and port 5000 appear in the image name.
5. Set the CPU and memory in the advanced options.
   - Minimum CPU 2, minimum memory 4 Gi.
   - Maximum CPU 4, maximum memory 8 Gi.
6. Set the number of GPUs to 1.
   - Do not select more. Many people share the GPUs, so more than one is a problem.
7. Set the GPU vendor to NVIDIA.
   - AMD and Intel Gaudi can be chosen, but small changes in the code are then needed.
8. Set the workspace volume size to 6 Gi.
   - The name is already filled in.
   - This volume is mounted in your home directory.
9. Under data volumes click Attach existing volume.
   - Open the drop-down and choose the `data` volume you created.
   - Do not create a new volume here.
   - You should see: its mount path, which is where your data and models will be stored.
10. Expand the advanced options and open the toleration group.
    - You should see: L40S and RTX 6000 entries.
    - Choose RTX 6000, if it is active for you.
11. Leave every other setting alone, including the one that allows access to Kubeflow Pipelines.
12. Click Launch.

```mermaid
stateDiagram-v2
  [*] --> FormFilled: steps 1 to 11
  FormFilled --> InvalidField: data volume not attached
  InvalidField --> FormFilled: choose the existing volume
  FormFilled --> Starting: 12. Launch
  Starting --> Ready: Connect becomes active
  Ready --> Stopped: you stop the server
  Stopped --> Starting: start again
  Stopped --> [*]: delete
```

- Caption: the server moves from the filled form to starting to ready, and the volume is the one thing that must be attached first.

### Why these choices

- Why JupyterLab? It gives the interactive notebook experience, the terminal and the file browser in one place.
- Why the course image? It is a Docker image. It is a pre-configured environment that already holds Python and the PyTorch dependencies for deep learning.
- You do not install everything again and again. You do not build anything from scratch.
- The image also holds TensorFlow-related dependencies and CUDA components. It is Python oriented, and everything is pre-loaded.
- The purpose is to understand LLMs for generative AI, not to worry about the environment.
- If everyone uses the same image, everyone is on the same page.
- Why RTX 6000? Code that ran on the L40S hit version-compatibility errors and needed changes. The lab code was fully tested on the NVIDIA RTX 6000 with its compatible versions.
- The L40S can still be used, with minor changes in your code.
- The setup document is on the course portal.

### Run the numbers: what the form asks for

- Stage 4 of the model checks a request against the choices above.

```python
RECOMMENDED = {
    "kind": "jupyterlab",
    "image": "course",
    "cpu_min": 2,
    "cpu_max": 4,
    "mem_min_gi": 4,
    "mem_max_gi": 8,
    "gpus": 1,
    "vendor": "nvidia",
    "toleration": "RTX 6000",
    "workspace_gi": 6,
    "data_volume": "data",
}


def check_request(req):
    found = []
    if req["kind"] != "jupyterlab":
        found.append(("warn", "the lab is written for JupyterLab"))
    if req["image"] != "course":
        found.append(("error", "use the course image, it holds the base packages"))
    if req["cpu_min"] > req["cpu_max"] or req["mem_min_gi"] > req["mem_max_gi"]:
        found.append(("error", "a minimum is above its maximum"))
    if req["gpus"] != 1:
        found.append(("warn", "ask for one GPU, the GPUs are shared"))
    if req["vendor"] != "nvidia":
        found.append(("warn", "AMD or Intel Gaudi need small code changes"))
    if req["toleration"] != "RTX 6000":
        found.append(("warn", "L40S needs small code changes and other versions"))
    if req["data_volume"] is None:
        found.append(("error", "invalid field: attach the existing data volume"))
    elif req["data_volume"] != "data":
        found.append(("warn", "notebooks look under the folder called data"))
    return found


cases = {
    "recommended": {},
    "two GPUs": {"gpus": 2},
    "no data volume": {"data_volume": None},
    "L40S and data1": {"toleration": "L40S", "data_volume": "data1"},
    "min above max": {"cpu_min": 6},
}
for name, change in cases.items():
    problems = check_request({**RECOMMENDED, **change})
    print(f"{name}: {len(problems)} finding(s)")
    for level, message in problems:
        print("  ", level, "-", message)
```

**Reading the output.**

```text
recommended: 0 finding(s)
two GPUs: 1 finding(s)
   warn - ask for one GPU, the GPUs are shared
no data volume: 1 finding(s)
   error - invalid field: attach the existing data volume
L40S and data1: 2 finding(s)
   warn - L40S needs small code changes and other versions
   warn - notebooks look under the folder called data
min above max: 1 finding(s)
   error - a minimum is above its maximum
```

- The recommended request has 0 findings.
- Two GPUs gives a warning. A missing data volume gives an error, which is the invalid-field message.
- The L40S request with a volume called `data1` gives two warnings.
- A minimum above a maximum is an error.

**Line by line.**

- `{**RECOMMENDED, **change}` copies the recommended request and overwrites only the field being tested.
- The rules mirror the choices above. The image check and the minimum-above-maximum check are common sense added for this site.

### After you click Launch

1. Wait. The notebook server was just created, so everything must be set up.
   - It can take less than a minute, and up to about two minutes.
2. A yellow triangle or a spinner on the list is normal. It is not an error.
3. When the status is ready, the Connect button becomes active.
4. If you see an invalid-field message before you launch, it is the attach-volume field.
   - Click Attach existing volume, open the drop-down, select your data volume, and check the mount path.
5. If Launch is refused as forbidden, your quota is used up.
6. Click Connect.
   - You should see: the JupyterLab launcher.

:::note Added for this site
- The default mount path of the data volume is the volume name under `/home/jovyan`. This comes from the lab files, not from the recording.
:::

## The JupyterLab launcher

- The launcher shows a Notebook tile with Python 3 and the IPython kernel, a console and other tiles.
- You can also use File, New, then Notebook.
- The setup guide and the files needed for the whole webinar are on the course portal.
- Do not use the notebook yet. First run some sanity checks.

## Sanity checks in a terminal

1. Click File, New, Terminal.
   - If a kernel dialog opens when you use a notebook, click Cancel. The course kernel is not created yet.
   - You should see: a terminal inside the browser.
2. Run the Python version command.
   - You should see: a Python version.
3. Check that the persistent volume is mounted by running `df -h` on the data folder.
   - `df` is disk free. `-h` is human readable, so sizes appear in GB or MB.
   - You should see: about 15 G for the volume you created, with the used amount and the percentage.
4. Change into the data folder with `cd`.
   - It changes the directory to where your 15 Gi volume is mounted.
5. Run `pwd`.
   - It prints the current working directory, so you know where you are.
6. Run `ls -l`.
   - You should see: total 0. The volume is empty, because nothing is loaded yet.
   - A volume that already holds files lists them. On a fresh volume, 0 is correct.

```mermaid
flowchart TD
  A["File, New, Terminal"] --> B["Python version"]
  B --> C["df -h data<br/>is the volume mounted?"]
  C --> D["cd data"]
  D --> E["pwd<br/>where am I?"]
  E --> F["ls -l<br/>total 0 on a fresh volume"]
```

- Caption: five checks in the order run, and the last one is empty for a new volume.

### Check it in code: the same commands, run here

- The block runs the same five commands in a folder that stands in for the pod home.
- The `df` line shows this laptop's disk, not the lab volume, and the layout of the columns differs on Linux.
- The temporary folder prefix has been removed from the paths.

```bash
python3 --version
df -h data
cd data
pwd
ls -l
```

**Reading the output.**

```text
Python 3.12.4
Filesystem      Size    Used   Avail Capacity iused ifree %iused  Mounted on
/dev/disk3s1   460Gi   309Gi    98Gi    76%    3.1M  1.0G    0%   /System/Volumes/Data
/home/jovyan/data
total 0
```

- The Python version is the one on this machine.
- `pwd` prints the folder we moved into.
- `total 0` shows an empty folder, as on your fresh volume.

**Line by line.**

- `df -h data` reports the disk that holds the folder `data`.
- The `cd` changes the directory for the commands after it.

## The full checklist as a lab

- Stage 5 puts the steps into one table, with the problems from the walk-through.
- The lab below walks the 14 steps of the set-up, including the next chapter's steps.
- The default run reproduces the numbers printed in the next block: 14 steps and 3 to 6 minutes of known waiting.

```python
STEPS = [
    ("portal", "Log in to the portal with your course ID", 0, 0),
    ("portal", "Book a slot", 0, 0),
    ("portal", "Start the session at slot time", 0, 0),
    ("volume", "Create the data volume", 0, 0),
    ("server", "Fill in the notebook server form", 0, 0),
    ("server", "Launch and wait for the server", 1, 2),
    ("server", "Open the JupyterLab launcher", 0, 0),
    ("terminal", "Run the sanity checks in a terminal", 0, 0),
    ("environment", "Upload the three files", 0, 0),
    ("environment", "Run bash setup_env.sh", 2, 4),
    ("environment", "Run check_env.py", 0, 0),
    ("environment", "Select the course kernel", 0, 0),
    ("token", "Create and store the Hugging Face token", 0, 0),
    ("token", "Run notebook 0", 0, 0),
]
PROBLEMS = {
    "none": None,
    "slot not open": (2, "block"),
    "volume quota": (3, "block"),
    "volume not named data": (3, "warn"),
    "no data volume attached": (4, "block"),
    "server still starting": (5, "warn"),
    "kernel missing": (11, "block"),
}


def run(problem):
    hit = PROBLEMS[problem]
    done, warns, blocked = 0, 0, None
    low = high = 0
    for i, (_, _, w_min, w_max) in enumerate(STEPS):
        if hit and hit[0] == i and hit[1] == "block":
            blocked = i
            break
        done += 1
        low += w_min
        high += w_max
        if hit and hit[0] == i and hit[1] == "warn":
            warns += 1
    return done, warns, blocked, low, high


print("steps:", len(STEPS))
phases = {}
for phase, _, _, _ in STEPS:
    phases[phase] = phases.get(phase, 0) + 1
print("per phase:", phases)
for problem in PROBLEMS:
    done, warns, blocked, low, high = run(problem)
    stop = "none" if blocked is None else f"step {blocked + 1}"
    print(f"{problem:24} done={done:2} warn={warns} blocked at {stop:8} waiting {low}-{high} min")
```

**Reading the output.**

```text
steps: 14
per phase: {'portal': 3, 'volume': 1, 'server': 3, 'terminal': 1, 'environment': 4, 'token': 2}
none                     done=14 warn=0 blocked at none     waiting 3-6 min
slot not open            done= 2 warn=0 blocked at step 3   waiting 0-0 min
volume quota             done= 3 warn=0 blocked at step 4   waiting 0-0 min
volume not named data    done=14 warn=1 blocked at none     waiting 3-6 min
no data volume attached  done= 4 warn=0 blocked at step 5   waiting 0-0 min
server still starting    done=14 warn=1 blocked at none     waiting 3-6 min
kernel missing           done=11 warn=0 blocked at step 12  waiting 3-6 min
```

- There are 14 steps in six phases.
- The only waits known are the server start of 1 to 2 minutes and the set-up script of 2 to 4 minutes. Together that is 3 to 6 minutes.
- A blocked problem stops the run at one step. For example the quota problem stops at step 4 with 3 steps done.
- A warning lets the run finish, but it is counted.

**Line by line.**

- `PROBLEMS` maps a problem to the step index it hits and whether it blocks or only warns.
- `run` stops adding steps when it meets a block. The waits add up only for completed steps.

<BitsLabSetupLab />

**What each control does.**

- problem: picks one of the failures described above and places it on its step.
- GPUs requested: set above 1 to see the warning about shared GPUs on step 5.
- inspect step: shows what to do, what you should see, and what can go wrong for that step.
- Play, Step and Reset: walk the steps one at a time or all at once.
- show data: lists all steps with their states and the known waits.

**Try it yourself.**

1. Set problem to volume quota reached and press Play.
   - The run stops with 3 of 14 steps done, and step 4 is blocked.
   - The fix says to reuse the volume you hold or delete an unused one.
2. Set problem to data volume not attached.
   - The run stops with 4 of 14 done, and step 5 is blocked.
   - It is the invalid-field case, and the fix is the Attach existing volume drop-down.
3. Set problem to no problem and GPUs requested to 2.
   - The run finishes with 14 of 14 done and one warning on step 5.
   - The known waiting stays at 3 to 6 minutes.

## Common mistakes

1. Naming the volume `data1` or `data2`.
   - It feels harmless, because any name is allowed.
   - The notebooks look for `data`. Name it `data`, or change the path constants.
2. Asking for more than one GPU.
   - It feels like more speed.
   - The GPUs are shared, so ask for one.
3. Treating the yellow triangle as a failure.
   - It looks like an error.
   - The server is still starting. Wait one to two minutes.
4. Saving work on the server and not on the volume.
   - It feels like the same disk.
   - Server storage vanishes when the server stops. Save under the data folder.
5. Requesting a very large volume.
   - It feels safer to have room.
   - A very large request throws a set-up error, and the volume cannot be edited later.

## Practice questions

:::note Added for this site
- The webinar had no quiz.
- These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why do you create a persistent volume before the notebook server?</summary>

- The server's own storage vanishes when it stops.
- The volume keeps datasets, the environment and checkpoints.
- The server then mounts the volume when it starts.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What volume name does the lab expect, and why?</summary>

- The name `data`.
- The notebooks and `labkit.py` use the folder `/home/jovyan/data`.
- Another name changes the mount folder and breaks those paths.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> How many sessions do you have, and what happens when you book one?</summary>

- You have 10 sessions.
- Each booking uses one, so the remaining count drops by one.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> The notebook form shows an invalid-field message. What is the usual cause and the fix?</summary>

- The data volume was not attached.
- Click Attach existing volume, open the drop-down and select the volume.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why is one GPU requested and not four?</summary>

- Many people use the platform at the same time.
- Asking for several GPUs causes problems for everyone.
- One is enough for the lab notebooks.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A 15 Gi volume holds how many bytes, and how does that differ from 15 GB?</summary>

- 15 Gi is 15 times 2 to the power 30, which is 16,106,127,360 bytes.
- 15 GB is 15,000,000,000 bytes.
- The difference is about 7 percent.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The lab uses NFS client and not Longhorn. What is the difference?</summary>

- NFS is a shared network file system. Several containers read the same files over the network.
- Longhorn is distributed block storage built for Kubernetes.
- The course uses the file storage, so NFS client is the choice.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> After a start, the server still shows a yellow triangle and the Connect button is greyed. What do you do, and when do you worry?</summary>

- Wait. A new server needs one to two minutes.
- If it never becomes ready, re-check the attach-volume field and your quota, and ask in the chat.

</details>

## Go deeper

Sources opened on 1 December 2026.

- [Python venv documentation](https://docs.python.org/3/library/venv.html): the `--system-site-packages` option, used in the next chapter.
- [Kubernetes persistent volumes](https://kubernetes.io/docs/concepts/storage/persistent-volumes/): access modes. Read-write once means one node mounts the volume read-write. The part on resizing was not read.
- [Kubeflow Notebooks overview](https://www.kubeflow.org/docs/components/notebooks/overview/): JupyterLab, RStudio and Visual Studio Code are supported. The page does not describe volumes.
- [Hugging Face access tokens](https://huggingface.co/docs/hub/security-tokens): the token types, used in the next chapter.

## Check yourself

- I can book a slot and say how many sessions I have.
- I can explain why files on the server vanish and files on the volume stay.
- I can create the `data` volume with 15 Gi, NFS client and read-write once.
- I can fill in the notebook form: JupyterLab, course image, CPU 2 to 4, memory 4 to 8 Gi, 1 NVIDIA GPU, workspace 6 Gi, attach `data`, toleration RTX 6000.
- I can run the five terminal checks and say what each one proves.

## Where to go next

- Next chapter: [Lab set-up, part 2: the three files, the Python environment and the token](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit).
- Related class chapter: [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging), where a GPU matters.
- Back to the [webinars overview](/docs/bits/llm-for-gen-ai/webinar/overview).
