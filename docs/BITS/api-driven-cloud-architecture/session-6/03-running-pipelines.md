---
id: bits-api-s6-running
title: "Running pipelines: cost, work pools, concurrency, events, parameters, secrets and the Prefect API"
sidebar_label: "3 · Running pipelines"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-6/running-pipelines
description: "The session 6 deck in order: optimising cost, choosing a work pool, controlling worker concurrency and back pressure, triggering workflows with events, separating parameters from configuration, protecting secrets and identity, and automating with the Prefect API."
tags: [bits, api, prefect, concurrency, security]
---

> **Source:** BITS S1-26_AIMLCZG549, class of 5 Dec 2026, Prof. Ankita Karmakar, and the course deck "Lecture 5 and 6".

:::note Source and status
- This chapter follows the class of 5 December 2026 (API Driven Cloud Native Solutions, contact session 6) and the deck "Lecture 5 and 6".
- **Headings are the slide titles, in deck order.** A title that appears twice in the deck (a short summary, then a longer treatment) is one section here, marked with both slide numbers, and holds what was said both times.
- The deck pages are text bullets with no figures, so every diagram was drawn for this site.
- The code ran with Python 3.12 and the libraries named in each block. It stands in for Prefect and real services and imitates their behaviour offline.
- There was no quiz. The practice questions are written for this site.
:::

**In one line.** Running a pipeline well means spending only what it needs, sending each kind of work to the right pool, limiting how much runs at once, starting it from the right trigger with the right parameters, keeping secrets out of sight, and letting other systems drive it through the API.

:::tip Before you start
- [Contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill) for idempotency, which safe event replay needs.
- [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) for flows, deployments, work pools and workers.
- Reading time about 45 minutes, plus 15 minutes for the code.
- After this chapter you can:
  - pick a concurrency limit and say when to scale out or up;
  - choose a work pool for a workload;
  - tell a parameter from a configuration value and a secret;
  - say what the Prefect API lets another application do.
:::

## In this chapter

| Section |
| --- |
| Optimize Cost Without Added Risk |
| Choose the Right Work Pool |
| Control Worker Concurrency |
| Trigger Workflows with Events |
| Separate Parameters and Config |
| Protect Secrets and Identity |
| Automate with the Prefect API |

## In 30 seconds

- A restaurant kitchen does not run every stove at full flame all night. It sizes the team to the orders, keeps the grill station for grilling, stops too many cooks crowding one fridge, and starts a dish when an order slip arrives.
- Each order slip carries its own details (parameters). The kitchen rules do not change per slip (configuration). The safe key stays locked (secret).

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Right-sizing | Choosing compute to match the real workload | 2 GB of work on a 4 GB machine, not 32 GB |
| Concurrency | How many tasks run at the same time | A limit of 10 on one database |
| Scale out and scale up | More workers, or a bigger worker | 4 workers, or 4 vCPUs to 8 |
| Work pool | A queue of work with its infrastructure settings | Process, Docker, Kubernetes |
| Back pressure | Downstream cannot keep up, so a backlog builds | 1000 in, 200 out per second |
| Deduplication | Ignoring an event that already arrived | The same event id twice |
| Parameter | A value that changes per run | A processing date |
| Secret | A credential that must stay hidden | An API key |


## Optimize Cost Without Added Risk

- Cloud resources cost money.
- DataOps should therefore use resources in an optimised way, without sacrificing reliability.
- **Right-sizing:** select the computing resources according to the actual workload requirements.
- Example: a pipeline uses 2 GB of RAM but runs on a 32 GB machine. The organisation pays unnecessarily.
- **Caching:** an expensive calculation that gives the same result for unchanged inputs is stored, and the stored result is reused.
- **Incremental processing:** process only the new or modified records, instead of scanning the entire data set.
- **Scheduling:** schedule non-urgent jobs for the periods when the resources are cheaper.
- Balance the savings against latency, recovery time and reliability.
- Caching is taught in full under [Cache with Clear Invalidation](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill), and incremental processing under [Process Data Incrementally](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).

### The second telling

- Cloud resources cost money, so DataOps should optimise resource use without losing reliability.
- Query time and execution time matter.
- Use right-sized workers, caching, deterministic outputs and incremental processing.
- This repeats the first mention above: right-sizing, caching, incremental processing, scheduling and the trade-off.

From the deck:

- Measure runtime, resource use, queue time and the data scanned.
- Prefer incremental processing to full refreshes, and schedule flexible work during lower-cost periods.
- Balance savings against latency and recovery goals.


## Choose the Right Work Pool

### What a work pool is

- Different workloads are separated into different **pools or queues**.
- CPU-heavy transformation runs on CPU workers.
- Machine learning training goes to GPU-enabled infrastructure.

### Process, Docker and Kubernetes pools

- A **work pool** links the orchestrator to the place where code runs.
- The orchestrator (Prefect Cloud or a Prefect server) decides **what needs to run and when**, and holds the deployment and schedule.
- A pool has its own worker.

```mermaid
flowchart TB
  S["Orchestrator<br/>(Prefect Cloud or server)<br/>deployments and schedules"] --> A["Work pool: process"]
  S --> B["Work pool: Docker"]
  S --> C["Work pool: Kubernetes"]
  A --> A1["Process worker<br/>local process"]
  B --> B1["Docker worker<br/>container"]
  C --> C1["Kubernetes worker<br/>Kubernetes job"]
```

- In a pool you define the **infrastructure configuration**.
- A worker-based pool receives scheduled runs.
- Each pool suits a different workload:

| Pool | Workload |
| --- | --- |
| Process | Local development |
| Docker | Containerised workflows |
| Kubernetes | Cloud-native execution |
| VM-based | A dedicated computing environment |

- You can have several pools.
- Example: an organisation with simple pipelines also has memory-heavy transformations and GPU training.
- One infrastructure may not suffice, so use pools with different CPU, memory and GPU.
- The deck adds:
  - define infrastructure defaults centrally;
  - override resources only when a deployment needs it;
  - restrict access to sensitive pools;
  - measure queue time and worker utilisation.

:::note Correction
The tool name was transcribed as "perfect". It is Prefect.
:::


## Control Worker Concurrency

### Control worker concurrency

- **Concurrency** is the number of tasks and flows executing at the same time.
- Example: 100 tasks all need the same database. If all run at once, the database is overloaded.
- So limit concurrency to a set value.
- The deck adds: match worker resources to CPU, memory and network demand, and test scale-up and scale-down under load.

### Scale out and scale up

- **Scaling out:** add more workers to run tasks in parallel.
- **Scaling up:** keep one worker and give it more CPU and memory.
- Scale out when tasks are independent and the dependencies allow it.

### Back pressure

- **Back pressure** appears when a downstream system cannot process data as fast as the upstream produces it.
- Example: a producer writes 1000 records a second. The consumer handles 200 a second.
- The backlog grows by 800 records a second.

```mermaid
flowchart LR
  P["Producer<br/>1000 per second"] --> Q["Queue<br/>backlog +800 per second"]
  Q --> C["Consumer<br/>200 per second"]
```

Reader question: how do you reduce back pressure? Is adding workers enough?

- The queue grows because less is consumed than produced.
- Raise the consumer's capacity: **scale out** the workers, so independent tasks run in parallel.
- Limit concurrency where a shared resource would be overloaded.
- Use **micro-batching** or **rate limiting**.
- The deck adds: apply back pressure when downstream systems slow down.

:::note Correction
Limiting concurrency protects a shared database. It does not drain a backlog. A backlog shrinks only when consumer capacity rises or the producer slows. The block below prints both effects.
:::

### Code: a concurrency limit and a backlog

The first half runs 100 tasks that each use a database connection for 10 ms, with a limit of 100, 10 and 5. The second half computes the backlog for 1, 3 and 5 consumers.

```python
import threading
import time

active = 0
peak = 0
lock = threading.Lock()

def task(gate):
    global active, peak
    with gate:
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1

def run(limit, tasks=100):
    global active, peak
    active = peak = 0
    gate = threading.Semaphore(limit)
    threads = [threading.Thread(target=task, args=(gate,)) for _ in range(tasks)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return peak, time.perf_counter() - start

for limit in (100, 10, 5):
    peak_now, seconds = run(limit)
    print(f"limit {limit:3d}: peak concurrent database users {peak_now:3d}, wall time about {seconds:.2f} s")

produced_per_second = 1000
for consumers, per_worker in ((1, 200), (3, 200), (5, 200)):
    capacity = consumers * per_worker
    backlog_rate = max(0, produced_per_second - capacity)
    print(f"{consumers} worker(s): capacity {capacity}/s, backlog grows {backlog_rate}/s, after 60 s: {backlog_rate * 60}")
```

Output:

```text
limit 100: peak concurrent database users 100, wall time about 0.01 s
limit  10: peak concurrent database users  10, wall time about 0.12 s
limit   5: peak concurrent database users   5, wall time about 0.25 s
1 worker(s): capacity 200/s, backlog grows 800/s, after 60 s: 48000
3 worker(s): capacity 600/s, backlog grows 400/s, after 60 s: 24000
5 worker(s): capacity 1000/s, backlog grows 0/s, after 60 s: 0
```

**Reading the output**

- With no limit, 100 tasks hit the database at once. With a limit of 5, never more than 5 do.
- The price is time: 0.01 s, 0.12 s and 0.25 s in this run. A lower limit protects the database and slows the batch.
- One consumer leaves an 800-per-second backlog, which is 48,000 records after a minute.
- Five consumers match the 1000-per-second producer, so the backlog stops growing.

**Line by line**

- `threading.Semaphore(limit)` is the concurrency limit: only `limit` threads may hold it.
- `peak` records the highest number of tasks inside the gate at once.

### Isolate workload classes

- Take two workflow types: reports need little memory, and machine learning training needs a GPU and a lot of memory.
- If both share a worker, a heavy training job delays the critical report.
- So isolate the **workload classes**.
- **Concurrency:** several tasks are in progress during the same period.
- **Parallelism:** several tasks execute at the same moment.

### Where are these settings made?

Reader question: which framework sets scaling and concurrency?

- There is no separate framework. These are a continuation of DataOps.
- You set the values on the cloud platform. On Azure that can be the portal, a template such as an ARM template, or the user interface.


## Trigger Workflows with Events

Two kinds of workflow:

- **Scheduled:** runs at a predefined time, for example at midnight.
- **Event-driven:** runs when something happens. Examples: a file upload, a file arriving in cloud storage, a message published to a queue.

Four more points:

1. **Deduplication.** A notification may arrive twice. The pipeline identifies the duplicate by the **event ID** and does not process it again.
2. **Metadata as parameters.** The file name and the event ID pass into the flow as flow parameters.
3. **Replay.** Processing earlier events again, usually for recovery. Replay must be safe and must not create duplicate output.
4. **Idempotency.** Messages can be delivered several times, so event systems need it.

Example: in an e-commerce platform a file is uploaded to cloud storage. The upload produces an event. The event triggers a Prefect deployment.

The deck adds:

- Handle events that arrive late or out of order.
- Use schedules when event infrastructure adds no value.


## Separate Parameters and Config

- A **parameter** controls a specific run: processing date, region, batch size.
- **Configuration** is about the environment and its behaviour: memory, storage location.
- Configuration is set per environment. Parameters are set per run.
- A third thing is **secrets**: authentication details such as API keys. They are kept apart from both.

:::note Correction
An API key is sometimes listed among the parameters. It is a secret, and it belongs in a secret manager, not in the parameters.
:::

- The deck adds:
  - validate parameter types and ranges;
  - provide safe defaults for local development;
  - record the effective values with the run metadata.

### Code: events, replay and parameters

The block handles three events (one repeated), replays the history, and then merges per-run parameters with per-environment config.

```python
processed = set()
outputs = {}

def handle(event):
    if event["id"] in processed:
        return "duplicate ignored"
    params = {"file_name": event["file"], "event_id": event["id"]}
    outputs[event["file"]] = f"loaded {params['file_name']}"
    processed.add(event["id"])
    return "processed"

events = [
    {"id": "e1", "file": "orders_0501.csv"},
    {"id": "e2", "file": "orders_0502.csv"},
    {"id": "e1", "file": "orders_0501.csv"},
]
for e in events:
    print(e["id"], handle(e))
print("outputs:", len(outputs), "processed ids:", sorted(processed))

def replay(history):
    before = dict(outputs)
    for e in history:
        outputs[e["file"]] = f"loaded {e['file']}"
    return before == outputs

print("replay changed nothing:", replay(events))

config = {"development": {"storage": "./local", "memory_mb": 512},
          "production": {"storage": "s3://prod-bucket", "memory_mb": 4096}}

def run_flow(env, date, region="south", batch_size=500):
    effective = {"env": env, "date": date, "region": region, "batch_size": batch_size, **config[env]}
    return effective

print(run_flow("development", "2026-12-01"))
print(run_flow("production", "2026-12-01", region="west", batch_size=2000))
```

Output:

```text
e1 processed
e2 processed
e1 duplicate ignored
outputs: 2 processed ids: ['e1', 'e2']
replay changed nothing: True
{'env': 'development', 'date': '2026-12-01', 'region': 'south', 'batch_size': 500, 'storage': './local', 'memory_mb': 512}
{'env': 'production', 'date': '2026-12-01', 'region': 'west', 'batch_size': 2000, 'storage': 's3://prod-bucket', 'memory_mb': 4096}
```

**Reading the output**

- The second `e1` is ignored, so 3 events give 2 outputs.
- Replaying the same history leaves the outputs unchanged because writes are keyed by file name.
- The same flow runs in both environments. Only the parameters (`date`, `region`, `batch_size`) and the config (`storage`, `memory_mb`) differ.

**Line by line**

- `processed` is a set of event IDs: the deduplication memory. In real systems it must survive a restart.
- `**config[env]` is the per-environment layer. The function arguments are the per-run layer.

This is an offline stand-in. It does not call Prefect or a real queue.


## Protect Secrets and Identity

- Secrets are sensitive credentials used to access applications: API keys, database passwords and access tokens.
- Do not hard-code them. A hard-coded secret can be exposed in Git repositories, logs or shared files.
- Supply them as environment variables, through a secret manager or a CI/CD mechanism.
- In GitHub Actions, use GitHub Actions secrets, so the value is not in the YAML file.
- Apply **least privilege**: grant only the permissions required to perform the task.
- Apply **credential rotation**: replace old credentials with new ones periodically.
- Revoke credentials that are unused.

:::note Correction
"Cert rotation" here means credential rotation.
:::

From the deck:

- Use short-lived workload identity where available.
- Prevent secrets from appearing in logs or artifacts.
- Audit access to production data and deployments.


## Automate with the Prefect API

- Prefect provides APIs that let external applications interact with the orchestration programmatically.
- Instead of opening the Prefect dashboard by hand, another application can retrieve information.
- Another application can also trigger workflows through the API.

From the deck:

- Query deployments, flow runs, states and durations.
- Trigger parameterised runs from another service.
- Pause schedules during maintenance windows.
- Build daily reliability and capacity reports.
- Connect failed-run metadata to incident tooling.
- Use scoped API credentials and protect them from logs.

A reader's question: for the course assignment, do we build a separate API, or is the Prefect API what is meant?

- You do not have to create a separate API to use Prefect. Prefect has built-in REST APIs.
- You can use those for the standard operations.
- If you want something custom, build your own API, for example with Flask. That gives you your own business logic and your own authentication.
- Callers of the Prefect API authenticate with an API key: see [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration), and the webinar chapter [Prefect flow, deployment and questions](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow).


## Common mistakes

1. **Limiting concurrency to clear a backlog.**
   - It feels like "control".
   - It protects the database but slows draining. Scale out the consumers instead.
2. **Giving every workload the same worker.**
   - It is simple to set up.
   - A heavy training job delays the critical report. Use separate pools.
3. **Hard-coding a secret in the workflow file.**
   - It feels right because the pipeline then just works.
   - Instead: use an environment variable supplied by a secret manager or GitHub Actions secrets, with least privilege and rotation.

## Practice questions

:::note Added for this site
The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Medium).</strong> A producer writes 1000 records a second and each worker consumes 200. How many workers stop the backlog growing?</summary>

Five workers give 1000 a second, which matches the producer.

With fewer workers the backlog grows by the difference each second.

</details>

<details>
<summary><strong>Q2 (Stretch).</strong> An event arrives twice and a replay runs next week. What two properties stop duplicate output?</summary>

Deduplication by event ID stops the second delivery.

Idempotent writes, keyed by a stable name, make the replay safe.

</details>


<details>
<summary><strong>Q3 (Easy).</strong> Match each workload to a work pool: a small daily report, a machine-learning training job, and code being developed on a laptop.</summary>

- The small report fits a CPU pool or a container pool with modest memory.
- The training job needs a pool with GPU workers and a lot of memory, kept apart so it does not delay the report.
- Code under development fits a process pool on the local machine.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> Sort into parameter, configuration or secret: the processing date, the storage location, the database password, the batch size.</summary>

- Parameters, which change per run: the processing date and the batch size.
- Configuration, which describes the environment: the storage location.
- Secret: the database password, which is stored apart from both.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A workflow file contains `API_KEY: abc123` written in the YAML. What is wrong and how do you fix it?</summary>

- A hard-coded secret can leak through the Git repository, logs and shared files.
- Store it as a GitHub Actions secret or in a secret manager and supply it as an environment variable.
- Apply least privilege to the key, rotate it periodically, and revoke it if it was ever committed.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> The same file-arrival event is delivered twice, and a replay runs next week. How do you avoid duplicate output?</summary>

- Deduplicate using the event id, so the second delivery is ignored.
- Make the processing idempotent, with a stable key and an upsert, so a replay writes the same result.
- Pass the file name and event id as flow parameters so the run is traceable.

</details>

## Go deeper

- The course deck "Lecture 5 and 6".
- [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) for flows, work pools and workers.
- No outside source was opened for this chapter.

## Check yourself

- I can list the four savings (right-size, cache, incremental, schedule) and the trade-off they must respect.
- I can name three pool types and say which workload each suits.
- I can limit concurrency to protect a database, and explain back pressure with a rate example.
- I can say when to scale out and when to scale up.
- I can trigger from an event, deduplicate it and replay it safely.
- I can tell a parameter, a configuration value and a secret apart.
- I can list what to do to protect secrets and identity.

## Where to go next

- Back: [Observing, responding and recovering](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).
- Next: [Models, environments, release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness).
