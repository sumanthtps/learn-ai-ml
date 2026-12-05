---
id: bits-api-s6-contracts-batch-backfill
title: "Data Contracts, Batch and Streaming, Incremental Loads and Backfills"
sidebar_label: "1 · Contracts, incremental loads, backfills"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill
description: "How data contracts, batch and micro-batch processing, watermarks, partitions, backfills and selective retries keep a production data pipeline reliable, with runnable stand-in code and a backfill lab."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';
import BitsBackfillLab from '@site/src/components/viz/BitsBackfillLab';

> **Source:** BITS S1-26_AIMLCZG549, class of 5 Dec 2026

:::note Source and status
- This chapter follows the first part of the class meeting of 5 December 2026, in the order of the meeting, and the course deck (Lecture 5 and 6, pages 42 to 45, 46 and 63 to 69).
- The deck pages are plain bullet lists with no figures, so every diagram here is drawn for this site (Mermaid).
- Schema evolution is not a separate topic in the meeting. The deck page on it supplies the section marked as added.
- Each deck bullet that is not part of the meeting is marked in the section that holds it.
- The Python code uses the standard library, numpy and pandas only. It stands in for Prefect and for a real database: it imitates the behaviour offline and is not the real service.
- Every printed number below comes from a run on 5 December 2026 with Python 3.12.4, numpy 2.5.5 and pandas 3.1.2.
- No Prefect, GitHub or cloud account was used. No external web page was opened for this chapter.
- There was no quiz. A remark about scheduling an online quiz is course logistics and is not part of the notes.
:::

**In one line.** A reliable production pipeline agrees on the shape of its data, reads only what is new, splits its work into partitions so one bad day can be redone alone, and retries only the failures that a retry can fix.

:::tip Before you start
- You know what a data pipeline and DataOps are: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).
- You know what a flow and a task are in Prefect: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- You know the parts of a GitHub Actions workflow: [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).
- Reading time about 35 minutes, plus 15 minutes for the code and the lab.
- After this chapter you can write a data contract and check a record against it.
- You can say when to use batch, micro-batch or streaming.
- You can load a table incrementally with a watermark and a stable key, and backfill one partition without duplicating rows.
- You can sort a failure into one that a retry can fix and one that needs an owner.
:::

## In 30 seconds

- Think of a restaurant kitchen that receives orders on printed slips.
- If the slip format changes without warning, the cook cannot read it. That is why the two sides sign a data contract.
- The kitchen does not recook yesterday's meals every night. It cooks only the new orders and writes down where it stopped. That is incremental processing with a watermark.
- If one day's meals were wrong, the kitchen redoes that day only, because the work is kept in daily trays. That is a partitioned backfill.
- If the oven tripped for a second, you try again. If the recipe is wrong, trying again changes nothing.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Data contract | An agreement between the producer and the consumer about the structure, quality and meaning of data | `age` is an integer from 0 to 100 |
| Batch | Data is collected over a period and processed together | A report built at midnight |
| Stream | Each event is processed as it arrives | A card payment checked for fraud |
| Micro-batch | A small group of events is processed every few seconds or minutes | A sales dashboard that refreshes each minute |
| Watermark | A marker for how far the pipeline has successfully processed the data | `2026-12-07 22:39:00` |
| Stable key | A value that identifies a record for good, so updates can be merged | `transaction_id` |
| Upsert | Update the record if it exists, insert it if it does not | Merge on `transaction_id` |
| Checkpoint | A record of the pipeline's progress | "Records up to 10,000 are done" |
| Partition | A logical section of a large dataset, for example one day | The rows of 6 November |
| Backfill | Processing or reprocessing historical data, for example after an error | Redo days 5, 6 and 7 |
| Transient failure | A temporary failure that can vanish without a code change | A rate limit, a network blip |

## The big picture

```mermaid
flowchart LR
  C["Data contract<br/>(agreed shape)"] --> M["Batch, micro-batch<br/>or stream"]
  M --> I["Incremental load<br/>(watermark, key, checkpoint)"]
  I --> P["Partitions<br/>(one day each)"]
  P --> B["Backfill<br/>(redo only bad days)"]
  I --> R["Retry<br/>(transient failures only)"]
```

- Read it left to right: the contract guards the data, the processing style sets the delay, and the load only reads what is new.
- Partitions make a redo small. Retries cover short failures during the load.

## The idea in plain words

- A pipeline in production runs again and again, often at night, with nobody watching.
- Four habits keep it reliable.
  1. Agree on the data shape first (the contract).
  2. Process only what is new (incremental).
  3. Keep work in small labelled pieces (partitions) so a fix touches little.
  4. Retry only what a retry can cure.
- The chapter follows the class order: the opening, a GitHub Actions recap, data contracts, batch against stream, incremental processing, partitions and backfills, retries, and two reader questions.

## Worked example, step by step

A shop loads 15 daily partitions. Day `d` holds `100 + 10 * ((3d) mod 7)` rows, a toy rule so the numbers are easy to check.

1. Day 5 holds 110 rows, day 6 holds 140 and day 7 holds 100. Days 5 to 7 hold 350 rows.
2. All 15 days hold 1950 rows. So a backfill of days 5 to 7 touches 350 of 1950 rows, which is 17.9% of the work.
3. The load of day 6 fails halfway and stores 70 of its 140 rows. The table now holds 1950 - 70 = 1880 rows.
4. Backfill with an overwrite by key. Days 5, 6 and 7 are replaced by 110, 140 and 100 rows, so the table holds 1950 rows again.
5. Backfill with an append instead. The 350 rows are added on top of 1880, so the table holds 2230 rows. That is 280 too many: 110 extra from day 5, 70 from day 6 and 100 from day 7.
6. In words: a redo is safe only if running it twice gives the same table as running it once. The code and the lab reproduce 350, 1950, 1880, 2230 and 280.

## The opening: where the course stands

- The previous class ended with GitHub Actions.
- This class covers how to deploy, manage, monitor and maintain reliable production data pipelines, using DataOps, Prefect and GitHub Actions.
- A reader may ask: was Prefect already covered? Yes, in part. The DataOps pipeline with Prefect was walked through in the first webinar: see [the webinar flow chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow).
- Prefect gets its own webinar.
- MLflow is covered in the second webinar. It is scheduled later in the same week as the class, and the exact day was not fixed.

:::note Correction
The transcript renders Prefect as "perfect", MLflow as "Ml flow", DataOps as "day tops" and data pipelines as "data grid pipelines". The notes use the correct names.
:::

## Recap: the parts of a GitHub Actions workflow

Full treatment: [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines). Here is the recap of the terms, in the order they were repeated.

- GitHub Actions is an automation and CI/CD platform that is integrated into GitHub.
- When a developer changes the code, GitHub Actions automatically tests the code, builds it, and deploys the application or the data pipeline.
- A **workflow** is an automated process with one or more jobs.
  - It is a YAML file stored under the workflows folder.
  - Example: a workflow tests your Python code each time someone pushes changes to GitHub.
- An **event** is an activity that triggers a workflow.
  - A developer pushing code is a push event.
  - Creating or updating a pull request is also an event.
  - A schedule is an event too: some work must run at a set time.
- A **job** is a collection of steps that performs one activity.
  - A CI/CD workflow may have a testing job, a build job and a deployment job.
  - Jobs run in parallel by default.
  - Deployment happens only when the other jobs succeed, which is stated with `needs`.
- A **runner** is the environment that executes a job.
  - Ubuntu, macOS and Windows are runners.
  - In the YAML file the runner is named in `runs-on`, for example Ubuntu latest or Windows latest.
- A **step** is an individual operation inside a job, for example `pip install pandas` or `python main.py`.
- An **action** is a reusable unit of automation code.

```mermaid
flowchart LR
  E["Event<br/>(push, pull request, schedule)"] --> W["Workflow<br/>(YAML file)"]
  W --> J1["Job: test"]
  W --> J2["Job: build"]
  J1 --> D["Job: deploy<br/>(needs test and build)"]
  J2 --> D
  D --> S["Steps<br/>(pip install, python main.py)"]
  S --> R["Runner<br/>(Ubuntu, macOS, Windows)"]
```

- Look at the two jobs that start side by side: they run in parallel.
- The deploy job waits for both, so a failed test stops the release.

## Data contracts

- A **data contract** is an agreement between a producer and a consumer about the structure, the quality and the meaning of data.
- Why it is needed: suppose a service produces JSON like this.
  - `customer_id` is 101.
  - `age` is 25.
  - `amount` is 5000.
- A machine learning model consumes that data.
- One day the producer changes the field name `customer_id` to `customer_ID`, or changes the type of `age` from integer to string.
- The ML pipeline fails, because it expects the original structure.
- The data contract prevents such unexpected changes.
- A contract holds these things.
  - Fields and their data types: integer, float, string.
  - Constraints: `customer_id` must not be null and must be unique, and `age` must lie between 0 and 100.
- There is a producer and a consumer.
  - The producer is the service that produces the JSON.
  - The contract is the set of rules (the schema) that goes with the producer's data.
- Validate the contract when data enters the pipeline (ingestion), and again before the data is made available to consumers.
- Version the contracts: version 1, version 2.
  - A breaking change has to be treated like a breaking API change.

```mermaid
flowchart LR
  P["Producer<br/>(service, JSON)"] --> V1["Validate<br/>at ingestion"]
  V1 --> PL["Pipeline"]
  PL --> V2["Validate before<br/>consumers"]
  V2 --> C["Consumer<br/>(ML model, report)"]
  K["Contract v1, v2<br/>(fields, types, constraints)"] -.-> V1
  K -.-> V2
```

- Look at the two validation boxes: the same versioned contract is checked at both boundaries.
- A failure at either one stops the data before a consumer sees it.

:::note Correction
The transcript renders the renamed key as "customer under score ID". The code below uses `customer_id` for the agreed name and `customer_ID` for the renamed one.
:::

:::note Added for this site
The deck holds more contract practice than the meeting covered. These bullets come from it.
- Define freshness (how recent the data must be) and the semantic meaning of each field, not only types.
- Name the producer and every critical consumer, and give each an owner.
- Notify both producers and consumers when validation fails.
:::

### Schema evolution

:::note Added for this site
A rename and a type change are the two examples of breakage above. The rules for changing a schema safely come from the deck page on schema evolution.
:::

- A schema changes over time, so plan for it.
- Add optional fields without breaking existing consumers.
- Never change the meaning of an existing field silently.
- Deprecate a field before you remove it.
- Keep compatibility rules for readers and writers.
- Test old and future schema versions.
- Record the schema version with every published dataset.
- The two examples above are both breaking: a rename removes the old name, and a type change breaks the consumer's parser.

## Batch processing and stream processing

- There are two main ways to process data: batch processing and stream processing.
- **Batch processing** collects data over a period and processes it together, in batches.
  - Example: an organisation collects all transactions of a day and generates a report at midnight.
  - It suits payroll, daily reports, monthly billing and periodic model training.
- **Stream processing** processes data continuously, as each event arrives.
  - Example: a bank analyses each credit card transaction to decide whether it is legitimate or fraudulent.
  - It suits IoT sensor monitoring and real-time recommendations.
- **Micro-batch** sits between batch and stream.
  - The system does not process every single event.
  - It processes a small group of events every few seconds or minutes.
  - Batches are of short intervals, for example a dashboard that shows data minute by minute.
- Latency, the delay before a result:
  - Batch has the highest latency.
  - Stream has the lowest, because events are processed as they arrive.
  - Micro-batch is in between.
- Whether to use batch, stream or micro-batch must be chosen from the business requirement.

```mermaid
flowchart LR
  E["Events arrive<br/>all day"] --> B["Batch<br/>one run per day<br/>(highest latency)"]
  E --> M["Micro-batch<br/>one run per minute<br/>(in between)"]
  E --> S["Stream<br/>one run per event<br/>(lowest latency)"]
```

- Each lane reads the same events. Only the size of the group that is processed together differs.

:::note Added for this site
The deck adds three points about the choice.
- Latency requirements should drive the architecture.
- Streaming adds state, ordering, replay and monitoring complexity.
- Use the simplest design that meets the business need.
:::

## Incremental processing

- **Incremental processing** processes only newly added or modified data, instead of the whole dataset each time.
- Example: there are 10,000 records and 10 of them are new. Only those 10 are processed.
- This reduces computation cost, execution time and unnecessary database scans.
- A **watermark** is a marker that shows how far the pipeline has successfully processed the data.
  - It is a timestamp such as year, month, day, hour, minute and second.
  - The next run retrieves only the records after the last processed timestamp.
- **Stable keys** identify existing records, for example a transaction ID.
  - Updates can then be merged without creating duplicates.
  - That operation is an **upsert**: update if the record exists, insert if it does not.
- A **checkpoint** records the progress of the pipeline.
  - Suppose the pipeline reads 10,000 records but crashes while writing them.
  - If the checkpoint was already updated, those records are skipped in the next execution.
  - So the checkpoint must be updated only after the processed data has been successfully published.
- **Late-arriving and corrected data** must be planned for.
  - A transaction generated yesterday may arrive today.
  - The pipeline should check a recent time window and also check for duplicate records using the stable keys.
- The flow of an incremental run is fixed.
  1. Read the new data.
  2. Process it.
  3. Publish it.
  4. Once publishing has succeeded, update the checkpoint.

```mermaid
flowchart LR
  R["1. Read new data<br/>(after the watermark)"] --> P["2. Process"]
  P --> U["3. Publish<br/>(upsert on stable key)"]
  U --> K["4. Update checkpoint<br/>(only after success)"]
  X["Crash before step 4"] -.-> R
```

- Look at the dotted arrow: a crash before the checkpoint moves means the next run starts from the old checkpoint and reads the same records again.
- That is safe only because step 3 is an upsert.

:::note Added for this site
The deck adds one point: test restart behaviour before production deployment. The code below does it with a crash at record 6000.
:::

## Partitions for safer backfills

- **Partitioning** divides a large dataset into smaller logical sections.
  - The split can be by a key, by date, by region or by department.
- Example: sales data for 15 days, the 1st to the 15th. Partition the data by date.
- **Backfilling** processes or reprocesses historical data.
  - Example: some calculation was wrong for the 5th, 6th and 7th.
  - Without partitioning the entire month's data has to be reprocessed.
  - With partitioning only those dates are processed.
- Advantages of partitioning:
  - Selective recovery: only the dates with errors are processed again.
  - Parallel processing.
  - Lower computational cost.
- Downstream transformations that depend on date-partitioned data should preserve those date boundaries.
- Do not make partitions very small: managing tiny files or partitions is an overhead.
- Incremental processing against backfilling:
  - Incremental processing handles new or changed data.
  - Backfilling handles missing or incorrect data.

```mermaid
flowchart LR
  subgraph Month["Sales data, days 1 to 15"]
    D1["Days 1 to 4<br/>(good)"] --> D2["Days 5, 6, 7<br/>(error)"] --> D3["Days 8 to 15<br/>(good)"]
  end
  D2 --> BF["Backfill<br/>only days 5 to 7"]
```

- Only the middle block is redone. The rest of the month is left alone.

:::note Added for this site
The deck adds these partition practices.
- Keep partition boundaries consistent across the pipeline stages.
- Run independent partitions in parallel when it is safe.
- Validate totals before you replace published outputs.
:::

## Retrying write failures

- A pipeline should not retry every type of failure automatically.
- Errors fall into groups.
  - **Transient**: a temporary network error, an API rate limit, a server that is briefly unavailable. Retrying makes the error go away.
  - **Data quality**: null values or an invalid schema. Validate and correct the data.
  - **Code defect**: for example a division by zero, a deterministic exception or an incorrect transformation. Fix the code.
  - **Capacity**: out-of-memory, when memory use is too high. Adjust the resources.
  - **Dependency**: for example an upstream dataset is missing, so the downstream pipelines fail. Investigate, and have alerts.
- Transient failures are temporary and may disappear without any change in the code.
- Permanent failures continue until something is corrected.
- Example: `result = 10 / 0` fails every time. Even ten retries will not solve it, so the code must be fixed.
- Retry the temporary failures. Escalate permanent failures to the responsible owner.

```mermaid
flowchart TD
  F["A task fails"] --> Q{"What kind<br/>of failure?"}
  Q -->|"transient"| T["Retry"]
  Q -->|"data quality"| D["Validate and correct data"]
  Q -->|"code defect"| C["Fix the code"]
  Q -->|"capacity"| A["Adjust resources"]
  Q -->|"dependency"| I["Investigate, alert"]
```

- Only the top branch loops back to run the task again. Every other branch ends with a person or a change.

:::note Added for this site
The deck page on retries in the expanded section adds: use exponential backoff and a maximum retry count, set timeouts, and capture the final error with run context. Those are taught with the retry lab in [the third chapter](/docs/bits/api-driven-cloud-architecture/session-6/idempotency-release).
:::

## Reader question: where in a pipeline does a retry apply?

The question, as a reader would ask it: which part of the course do retries and failure handling belong to?

- They belong to workflow orchestration in DataOps. This chapter treats them there.
- The same issues appear in a DataOps pipeline and in an MLflow pipeline.
- In Prefect you also configure failure handling and recovery.
- A data pipeline has these stages: ingestion, validation, transformation, analysis or ML, and publication.
- A retry can be set at any appropriate task, if the failure is temporary: a network error, an API rate limit, or a server that is briefly unavailable.
- So all five stages can use retry for transient failures.

## Reader question: a practical example of micro-batch

The question: can you give a practical use case for micro-batch?

- Take an e-commerce platform that receives 10,000 orders a minute.
- Management wants the sales revenue, the order count and the product demand every minute.
- Instead of processing every order alone, the system collects orders for 60 seconds and processes them as one micro-batch.
- Each window is a batch: for example batch 1 at 10:01, batch 2 at 10:02, batch 3 at 10:03.
- The windows may hold different counts, for example 1000, 800 and 2000 orders.
- Each micro-batch validates, cleans and aggregates its orders, then updates the sales dashboard.
- Why it is useful:
  - The result is very near to real time.
  - Immediate processing of every single event is not needed.
  - The overhead is lower, and the latency is low compared with batch processing.
- Other real uses: a stock market dashboard, IoT devices, smart city monitoring, and trending topics on social media.
- A stock view that summarises performance over 15 days, one month, three months, six months and one year is built by processing in batches.

:::note Correction
The question names "mixed chunking"; the topic is micro-batch. The counts in the example are per-window illustrations: they do not add up to 10,000 orders a minute, so read them as sample windows. The long-range stock summaries are windowed batch aggregates. The live minute-level dashboard is the micro-batch case.
:::

## Code you can run

Create a virtual environment, install `numpy` and `pandas`, and save each block as its own file. Every block is self-contained. None of them contacts a network or an account.

### Stage 1: a data contract in three steps

First the smallest version: check that each field exists and has the right type. The first record is good. The second has a renamed key and a string age.

```python
contract = {"customer_id": int, "age": int, "amount": int}

def check_types(rec, contract):
    problems = []
    for field, expected in contract.items():
        if field not in rec:
            problems.append(f"missing field {field}")
        elif not isinstance(rec[field], expected):
            problems.append(f"{field} should be {expected.__name__}, got {type(rec[field]).__name__}")
    return problems

print(check_types({"customer_id": 101, "age": 25, "amount": 5000}, contract))
print(check_types({"customer_ID": 101, "age": "25", "amount": 5000}, contract))
```

```text
[]
['missing field customer_id', 'age should be int, got str']
```

**Reading the output.**
- `[]` means no problems.
- The second list has two entries: the renamed key looks like a missing `customer_id`, and `age` arrived as text.
- A wrong value would show a longer list.

**Line by line.**
- `isinstance(rec[field], expected)` compares the value with the type named in the contract.
- `expected.__name__` turns the type `int` into the word `int` for the message.

Next add constraints: required, unique and a range. These are the constraints listed in the contract section: not null, unique, between 0 and 100.

```python
contract = {
    "customer_id": {"type": int, "required": True, "unique": True},
    "age": {"type": int, "required": True, "min": 0, "max": 100},
    "amount": {"type": int, "required": True, "min": 0},
}
batch = [
    {"customer_id": 101, "age": 25, "amount": 5000},
    {"customer_id": 102, "age": 130, "amount": 700},
    {"customer_id": None, "age": 41, "amount": 90},
    {"customer_id": 101, "age": 33, "amount": 120},
]

def validate(batch, contract):
    problems, seen = [], set()
    for i, rec in enumerate(batch):
        for field, rule in contract.items():
            value = rec.get(field)
            if value is None:
                if rule["required"]:
                    problems.append((i, field, "null"))
                continue
            if not isinstance(value, rule["type"]):
                problems.append((i, field, "wrong type"))
                continue
            if "min" in rule and value < rule["min"]:
                problems.append((i, field, "below min"))
            if "max" in rule and value > rule["max"]:
                problems.append((i, field, "above max"))
            if rule.get("unique"):
                if value in seen:
                    problems.append((i, field, "duplicate"))
                seen.add(value)
    return problems

for p in validate(batch, contract):
    print(p)
print(len(validate(batch, contract)), "violations in", len(batch), "records")
```

```text
(1, 'age', 'above max')
(2, 'customer_id', 'null')
(3, 'customer_id', 'duplicate')
3 violations in 4 records
```

**Reading the output.**
- Each tuple is record number, field and reason. Counting starts at 0.
- 3 violations in 4 records: age 130 is above 100, one id is null, and id 101 appears twice.
- A clean batch would print `0 violations in 4 records`.

**Line by line.**
- `rec.get(field)` returns `None` for a missing key, so a missing field and a null value are treated alike.
- `seen` collects ids already met, and that is how uniqueness is checked across the batch.

Last, version the contract and validate at two boundaries. The producer's renamed and retyped records are stopped at ingestion. A version 2 contract with a new required `country` field rejects data that was fine under version 1.

```python
contracts = {
    "v1": {"customer_id": int, "age": int, "amount": int},
    "v2": {"customer_id": int, "age": int, "amount": int, "country": str},
}

def validate(rec, version):
    contract = contracts[version]
    return [f for f, t in contract.items() if f not in rec or not isinstance(rec[f], t)]

def ingest(rec, version):
    bad = validate(rec, version)
    if bad:
        raise ValueError(f"rejected at ingestion, contract {version}: {bad}")
    return rec

def publish(rec, version):
    bad = validate(rec, version)
    if bad:
        raise ValueError(f"blocked before consumers, contract {version}: {bad}")
    return rec

good = {"customer_id": 101, "age": 25, "amount": 5000}
renamed = {"customer_ID": 101, "age": 25, "amount": 5000}
retyped = {"customer_id": 101, "age": "25", "amount": 5000}

for name, rec in [("good", good), ("renamed", renamed), ("retyped", retyped)]:
    try:
        publish(ingest(rec, "v1"), "v1")
        print(name, "-> passed both boundaries")
    except ValueError as e:
        print(name, "->", e)

try:
    ingest(good, "v2")
except ValueError as e:
    print("good under v2 ->", e)
```

```text
good -> passed both boundaries
renamed -> rejected at ingestion, contract v1: ['customer_id']
retyped -> rejected at ingestion, contract v1: ['age']
good under v2 -> rejected at ingestion, contract v2: ['country']
```

**Reading the output.**
- Only the first record passes both boundaries.
- The renamed record is rejected because `customer_id` is missing. The retyped record is rejected because `age` is text.
- The last line shows why a contract change is treated like an API change: adding a required field breaks old data.

**Line by line.**
- `ingest` and `publish` use the same `validate` function. The two boundaries share one set of rules.
- `contracts["v1"]` and `contracts["v2"]` hold two versions side by side.

### Stage 2: schema evolution, safe against breaking

This function labels each change from version 1 as compatible or breaking, using the rules in the schema evolution section.

```python
v1 = {"customer_id": ("int", True), "age": ("int", True), "amount": ("int", True)}

def classify(old, new):
    verdicts = []
    for field, (kind, required) in old.items():
        if field not in new:
            verdicts.append((field, "removed or renamed", "breaking"))
        elif new[field][0] != kind:
            verdicts.append((field, f"type {kind} -> {new[field][0]}", "breaking"))
    for field, (kind, required) in new.items():
        if field not in old:
            verdicts.append((field, "new required field" if required else "new optional field",
                             "breaking" if required else "compatible"))
    return verdicts

changes = {
    "add optional country": {**v1, "country": ("str", False)},
    "add required country": {**v1, "country": ("str", True)},
    "rename customer_id": {"customer_ID": ("int", True), "age": ("int", True), "amount": ("int", True)},
    "age int to str": {**v1, "age": ("str", True)},
}
for name, new in changes.items():
    print(name)
    for row in classify(v1, new):
        print("   ", row)
```

```text
add optional country
    ('country', 'new optional field', 'compatible')
add required country
    ('country', 'new required field', 'breaking')
rename customer_id
    ('customer_id', 'removed or renamed', 'breaking')
    ('customer_ID', 'new required field', 'breaking')
age int to str
    ('age', 'type int -> str', 'breaking')
```

**Reading the output.**
- An optional new field is the only compatible change.
- A new required field is breaking, because old records lack it.
- A rename shows up twice: the old name is gone and a new required name appeared.
- A type change is breaking.

**Line by line.**
- Each field maps to `(type, required)`. The `required` flag is what separates a safe addition from an unsafe one.
- `{**v1, "country": ...}` copies version 1 and adds one field.

### Stage 3: batch, micro-batch and stream, measured

This run sends 20,000 events at random moments through one day. The wait is the time from arrival until the group they belong to is processed. A seed of 7 makes it repeatable.

$$\bar w = \frac{W}{2}$$

In words: events arrive evenly through a window of length `W` seconds and are processed at its end, so on average an event waits half the window.

```python
import numpy as np

rng = np.random.default_rng(7)
window_seconds = {"daily batch": 86400, "micro-batch (60 s)": 60, "micro-batch (10 s)": 10}
arrivals = rng.uniform(0, 86400, size=20000)

for name, window in window_seconds.items():
    ready_at = (np.floor(arrivals / window) + 1) * window
    wait = ready_at - arrivals
    print(f"{name:20s} mean wait {wait.mean():9.2f} s   max wait {wait.max():9.2f} s")

print(f"{'stream':20s} mean wait {0.0:9.2f} s   max wait {0.0:9.2f} s  (processed on arrival)")
```

```text
daily batch          mean wait  43015.17 s   max wait  86392.56 s
micro-batch (60 s)   mean wait     30.10 s   max wait     59.99 s
micro-batch (10 s)   mean wait      5.00 s   max wait     10.00 s
stream               mean wait      0.00 s   max wait      0.00 s  (processed on arrival)
```

**Reading the output.**
- A daily batch makes an event wait 43,015.17 seconds on average. The formula predicts 43,200.
- A 60-second micro-batch cuts that to 30.10 seconds, and a 10-second one to 5.00.
- The stream is zero by construction. The price is the extra state and monitoring that the deck lists.

**Line by line.**
- `np.floor(arrivals / window) + 1` finds the window that the event falls in and takes its end time.
- `ready_at - arrivals` is the wait.

### Stage 4: incremental processing in four steps

Start with the example above: 10,000 old records and 10 new ones. A full reload reads everything. A watermark reads only the new rows.

```python
import pandas as pd

history = pd.DataFrame({
    "transaction_id": range(1, 10001),
    "created_at": pd.date_range("2026-12-01", periods=10000, freq="min"),
})
new = pd.DataFrame({
    "transaction_id": range(10001, 10011),
    "created_at": pd.date_range("2026-12-07 22:40", periods=10, freq="min"),
})
source = pd.concat([history, new], ignore_index=True)
print("source rows:", len(source), " newest:", source["created_at"].max())

full_read = source
print("full reload reads:", len(full_read), "rows")

watermark = history["created_at"].max()
print("watermark:", watermark)
incremental = source[source["created_at"] > watermark]
print("incremental reads:", len(incremental), "rows")
print("saved:", len(full_read) - len(incremental), "rows not scanned")
```

```text
source rows: 10010  newest: 2026-12-07 22:49:00
full reload reads: 10010 rows
watermark: 2026-12-07 22:39:00
incremental reads: 10 rows
saved: 10000 rows not scanned
```

**Reading the output.**
- The full reload scans 10,010 rows. The incremental read scans 10, so 10,000 rows are not scanned.
- That is 10 of 10,010, about 0.1% of the rows.
- The watermark is the latest timestamp already processed.

**Line by line.**
- `source["created_at"] > watermark` is the whole idea. A greater-than test keeps rows already processed out.

Now the stable key. Appending a corrected record creates a duplicate. An upsert on `transaction_id` updates it instead.

```python
import pandas as pd

target = pd.DataFrame({"transaction_id": [1, 2, 3], "amount": [100, 250, 80]}).set_index("transaction_id")
batch = pd.DataFrame({"transaction_id": [3, 4], "amount": [95, 60]}).set_index("transaction_id")

appended = pd.concat([target.reset_index(), batch.reset_index()], ignore_index=True)
print("append only:", len(appended), "rows, ids", appended["transaction_id"].tolist())

merged = batch.combine_first(target).astype(int).sort_index()
print("upsert on key:", len(merged), "rows")
print(merged["amount"].to_dict())
```

```text
append only: 5 rows, ids [1, 2, 3, 3, 4]
upsert on key: 4 rows
{1: 100, 2: 250, 3: 95, 4: 60}
```

**Reading the output.**
- Appending gives 5 rows and the id 3 twice.
- The upsert gives 4 rows, and id 3 now carries the corrected amount 95.

**Line by line.**
- `batch.combine_first(target)` takes the batch value where both have the key and the target value elsewhere.
- `.astype(int)` undoes the float conversion that missing values cause.

Now the checkpoint. A crash happens while record 6000 is written. The first run moves the checkpoint before publishing, the second after.

```python
records = list(range(1, 10001))

def run(checkpoint_first, crash_at):
    published, checkpoint = [], 0
    pending = [r for r in records if r > checkpoint]
    if checkpoint_first:
        checkpoint = pending[-1]
    try:
        for r in pending:
            if r == crash_at:
                raise RuntimeError("crash while writing")
            published.append(r)
        if not checkpoint_first:
            checkpoint = pending[-1]
    except RuntimeError:
        pass
    return published, checkpoint

for label, first in [("checkpoint before publish", True), ("checkpoint after publish", False)]:
    published, checkpoint = run(first, crash_at=6000)
    next_run = [r for r in records if r > checkpoint]
    print(f"{label}: published {len(published)}, checkpoint {checkpoint}, next run reads {len(next_run)}")
```

```text
checkpoint before publish: published 5999, checkpoint 10000, next run reads 0
checkpoint after publish: published 5999, checkpoint 0, next run reads 10000
```

**Reading the output.**
- Both runs publish 5,999 records before the crash.
- With the checkpoint moved first, it reads 10000 and the next run reads 0 records. The 4,001 unwritten records are lost without any error.
- With the checkpoint moved after publishing, it stays at 0. The next run reads all 10,000 again, which is wasteful but not lossy.

**Line by line.**
- `checkpoint_first` selects the order of the two steps. Nothing else differs between the runs.
- The last record, 10000, becomes the checkpoint through `pending[-1]`.

Finally the whole loop, with late data. The rule is read, process, publish, then move the checkpoint, and each run re-reads the last 24 hours so late records are caught. Duplicates are harmless because publishing is an upsert on the key.

```python
import pandas as pd

store = {}
state = {"checkpoint": pd.Timestamp("2026-12-07 00:00")}
LOOKBACK = pd.Timedelta(hours=24)

def read_new(source):
    since = state["checkpoint"] - LOOKBACK
    return source[source["created_at"] > since]

def process(df):
    out = df.copy()
    out["amount"] = out["amount"].clip(lower=0)
    return out

def publish(df):
    for row in df.itertuples():
        store[row.transaction_id] = row.amount

def run(source):
    df = process(read_new(source))
    publish(df)
    state["checkpoint"] = max(state["checkpoint"], source["created_at"].max())
    return len(df)

day1 = pd.DataFrame({"transaction_id": [1, 2], "amount": [100, 200],
                     "created_at": pd.to_datetime(["2026-12-07 09:00", "2026-12-07 10:00"])})
print("run 1 read", run(day1), "store", store, "checkpoint", state["checkpoint"])

late = pd.DataFrame({"transaction_id": [3], "amount": [75],
                     "created_at": pd.to_datetime(["2026-12-06 23:30"])})
day2 = pd.concat([day1, late, pd.DataFrame({"transaction_id": [4], "amount": [40],
                  "created_at": pd.to_datetime(["2026-12-08 08:00"])})])
print("run 2 read", run(day2), "store", store, "checkpoint", state["checkpoint"])
print("run 3 read", run(day2), "store", store)
```

```text
run 1 read 2 store {1: 100, 2: 200} checkpoint 2026-12-07 10:00:00
run 2 read 4 store {1: 100, 2: 200, 3: 75, 4: 40} checkpoint 2026-12-08 08:00:00
run 3 read 3 store {1: 100, 2: 200, 3: 75, 4: 40}
```

**Reading the output.**
- Run 1 reads 2 records. Run 2 reads 4: the late record 3 (stamped 23:30 on the previous day) and the new record 4 are both stored.
- Run 3 reads 3 records, because the look-back window re-reads records 1, 2 and 4. The store does not change.
- A run that did not use a stable key would have stored duplicates in runs 2 and 3.

**Line by line.**
- `LOOKBACK` is the window that catches late arrivals.
- `max(state["checkpoint"], ...)` stops the checkpoint from ever moving backwards.
- `store[row.transaction_id] = row.amount` is the upsert.

### Stage 5: partitions and backfills

First the cost. The rows per day follow the toy rule of the worked example. The code compares a redo of the whole month with a redo of days 5 to 7.

```python
import pandas as pd

days = pd.date_range("2026-11-01", periods=15, freq="D")
rows = {d.day: 100 + 10 * ((3 * d.day) % 7) for d in days}
total = sum(rows.values())
print("rows per day:", rows)
print("all 15 days:", total, "rows")

bad_days = [5, 6, 7]
without_partitions = total
with_partitions = sum(rows[d] for d in bad_days)
print("reprocess without partitions:", without_partitions)
print("reprocess partitions", bad_days, ":", with_partitions)
print(f"share of the work: {with_partitions / without_partitions:.1%}")
```

```text
rows per day: {1: 130, 2: 160, 3: 120, 4: 150, 5: 110, 6: 140, 7: 100, 8: 130, 9: 160, 10: 120, 11: 150, 12: 110, 13: 140, 14: 100, 15: 130}
all 15 days: 1950 rows
reprocess without partitions: 1950
reprocess partitions [5, 6, 7] : 350
share of the work: 17.9%
```

**Reading the output.**
- Reprocessing without partitions costs 1950 rows. Reprocessing the three partitions costs 350.
- The share is 17.9%, matching the worked example.

**Line by line.**
- The dictionary `rows` is the partition map: one entry per day.

Now the write mode. Day 6 fails halfway in the first run. The same backfill of days 5 to 7 is then run twice, once with append and once with overwrite by key.

```python
rows = {d: 100 + 10 * ((3 * d) % 7) for d in range(1, 16)}
expected = sum(rows.values())

def load_day(store, day, mode, fail=False):
    n = rows[day] // 2 if fail else rows[day]
    if mode == "append":
        store[day] = store.get(day, 0) + n
    else:
        store[day] = n

def first_run(mode, fail_day=6):
    store = {}
    for d in rows:
        load_day(store, d, mode, fail=(d == fail_day))
    return store

for mode in ["append", "overwrite"]:
    store = first_run(mode)
    print(mode, "first run: stored", sum(store.values()), "expected", expected)
    for d in [5, 6, 7]:
        load_day(store, d, mode)
    print(mode, "after backfill of 5-7: stored", sum(store.values()), "expected", expected,
          "diff", sum(store.values()) - expected)
```

```text
append first run: stored 1880 expected 1950
append after backfill of 5-7: stored 2230 expected 1950 diff 280
overwrite first run: stored 1880 expected 1950
overwrite after backfill of 5-7: stored 1950 expected 1950 diff 0
```

**Reading the output.**
- Both modes stored 1880 rows after the failed first run, 70 short.
- Overwrite ends at 1950, exactly the expected total.
- Append ends at 2230, which is 280 rows too many. A reader who sees a total larger than expected after a backfill should suspect non-idempotent writes.

**Line by line.**
- `load_day` writes `rows[day] // 2` rows when `fail=True`: a partial write.
- In `append` mode `store.get(day, 0) + n` adds to what is there. In the other mode the value is replaced.

Last, validate before you replace, and the cost of tiny partitions. The check refuses to swap in a rebuilt partition whose total is wrong.

```python
rows = {d: 100 + 10 * ((3 * d) % 7) for d in range(1, 16)}
published = dict(rows)
published[6] = rows[6] // 2

def rebuilt(days):
    return {d: rows[d] for d in days}

def swap_in(published, candidate):
    expected = sum(rows[d] for d in candidate)
    got = sum(candidate.values())
    if got != expected:
        raise ValueError(f"total mismatch {got} != {expected}, keep old output")
    return {**published, **candidate}

good = rebuilt([5, 6, 7])
after = swap_in(published, good)
print("published total after swap:", sum(after.values()), "expected", sum(rows.values()))

try:
    swap_in(published, {5: rows[5], 6: rows[6] // 2, 7: rows[7]})
except ValueError as e:
    print("blocked:", e)

overhead_s, rows_per_s = 2.0, 50
for parts in [15, 360]:
    work = sum(rows.values()) / rows_per_s
    print(f"{parts:4d} partitions: {work:.1f} s of work + {parts * overhead_s:.0f} s of per-partition overhead")
```

```text
published total after swap: 1950 expected 1950
blocked: total mismatch 280 != 350, keep old output
  15 partitions: 39.0 s of work + 30 s of per-partition overhead
 360 partitions: 39.0 s of work + 720 s of per-partition overhead
```

**Reading the output.**
- The good rebuild swaps in and the total is 1950 again.
- The faulty rebuild holds 280 rows instead of 350, so the swap is blocked and the old output stays.
- The 2-second overhead and 50 rows per second are assumed toy numbers, not measurements. They show the shape of the cost: 15 partitions add 30 seconds, 360 add 720.

**Line by line.**
- `{**published, **candidate}` keeps every old partition and replaces only the rebuilt ones.
- Raising `ValueError` before any change is what keeps the published table safe.

### Stage 6: retry only the right failures

A function sorts an error into a kind. Only transient errors are retried, up to a limit. The code also shows what a blind retry of `10 / 0` does.

```python
class Transient(Exception): pass
class Permanent(Exception): pass

def classify(exc):
    if isinstance(exc, (ConnectionError, TimeoutError, Transient)):
        return "transient"
    if isinstance(exc, ZeroDivisionError):
        return "code defect"
    if isinstance(exc, MemoryError):
        return "capacity"
    return "permanent"

def run_with_retry(task, max_retries=3):
    attempts = 0
    while True:
        attempts += 1
        try:
            return task(), attempts
        except Exception as exc:
            kind = classify(exc)
            if kind != "transient" or attempts > max_retries:
                return f"escalate ({kind}: {type(exc).__name__})", attempts

calls = {"n": 0}
def flaky_network():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError("network blip")
    return "ok"

def divide():
    return 10 / 0

print("flaky network:", run_with_retry(flaky_network))
print("10 / 0:", run_with_retry(divide, max_retries=10))

def blind_retry(task, times):
    failures = 0
    for _ in range(times):
        try:
            return task(), failures
        except Exception:
            failures += 1
    return None, failures

print("blind retry of 10 / 0:", blind_retry(divide, 10))
```

```text
flaky network: ('ok', 3)
10 / 0: ('escalate (code defect: ZeroDivisionError)', 1)
blind retry of 10 / 0: (None, 10)
```

**Reading the output.**
- The flaky network call succeeds on the third attempt, so the result is `ok` with 3 attempts.
- `10 / 0` is classified as a code defect and escalated after 1 attempt.
- The blind loop fails 10 times in 10 attempts: retrying a permanent failure only wastes time.

**Line by line.**
- `attempts > max_retries` makes the first run the attempt 1 and allows `max_retries` more.
- `classify` is a stand-in. A real pipeline would map its own exception types.

Finally the five stages of a pipeline, each retried on its own. A rate limit hits ingestion once and publication twice.

```python
STAGES = ["ingestion", "validation", "transformation", "analysis or ML", "publication"]

class RateLimit(Exception): pass

failures = {"ingestion": 1, "transformation": 0, "publication": 2}
seen = {}

def run_stage(name):
    seen[name] = seen.get(name, 0) + 1
    if seen[name] <= failures.get(name, 0):
        raise RateLimit(f"{name}: temporary failure {seen[name]}")
    return name

def run_pipeline(retries):
    log = []
    for stage in STAGES:
        for attempt in range(1, retries + 2):
            try:
                run_stage(stage)
                log.append(f"{stage} ok after {attempt}")
                break
            except RateLimit:
                if attempt == retries + 1:
                    log.append(f"{stage} gave up")
                    return log
    return log

for retries in [0, 2]:
    seen.clear()
    print(f"retries={retries}:", run_pipeline(retries))
```

```text
retries=0: ['ingestion gave up']
retries=2: ['ingestion ok after 2', 'validation ok after 1', 'transformation ok after 1', 'analysis or ML ok after 1', 'publication ok after 3']
```

**Reading the output.**
- With no retries the pipeline gives up at ingestion.
- With 2 retries ingestion succeeds on the second attempt and publication on the third. The other three stages needed one attempt.
- A retry is set per task, so a stage that never fails costs nothing extra.

**Line by line.**
- `range(1, retries + 2)` gives the first attempt plus `retries` more.
- `seen` counts calls per stage so the stand-in fails a fixed number of times, which keeps the run repeatable.

## Lab: partitioned loads, a failure and a backfill

<BitsBackfillLab />

Defaults reproduce the worked example: with a failure on day 6 the table stops at 1880 rows, and an overwrite backfill of days 5 to 7 brings it to 1950.

**What each control does.**
- Play, Step and Reset move through 15 daily loads and then through the backfill, one partition per step.
- Failing day picks the day whose load stops halfway. None gives a clean first run.
- Write mode chooses overwrite by key (idempotent) or append (naive).
- Checkpoint chooses whether the watermark moves after publish or before the write.
- Backfill from and backfill to set the range of days that are re-run.
- The table view lists expected rows, stored rows and status for each day.

**Try it yourself.**
1. Leave the defaults and press Play to the end. After day 15 the total is 1880, which is 70 short. After the backfill it is 1950, a difference of 0.
2. Switch the write mode to append and play again. The total ends at 2230, a difference of 280. Days 5 and 7 turn violet (duplicated) and day 6 holds 210 rows instead of 140.
3. Switch the checkpoint to before write and step to day 15. The watermark sits at day 15 and the next run starts at day 16, so an incremental run never revisits day 6. With after publish the watermark sits at day 5 and the next run starts at day 6.
4. Set the failing day to none, keep append, and backfill days 5 to 7. The total ends at 2300: the clean 1950 plus the 350 appended. Then set the range to 1 to 15 with overwrite: the backfill re-reads 1950 rows, the whole month, which is what no partitioning would cost.

## Common mistakes

1. **Updating the checkpoint before the write.**
   - It feels right because "we already read the data".
   - A crash then skips records for good. Move the checkpoint only after a successful publish.
2. **Backfilling by appending.**
   - It feels right because the backfill "adds the missing rows".
   - A rerun then duplicates rows. Write by a stable key or overwrite the partition.
3. **Retrying everything.**
   - It feels right because retrying is cheap.
   - A code defect or a bad schema fails every time. Retry only transient failures and escalate the rest.
4. **Making partitions very small.**
   - It feels right because smaller means safer.
   - Each partition has a fixed cost, so thousands of tiny ones can cost more than the work.
5. **Changing a field without telling the consumers.**
   - It feels right because the producer owns the field.
   - A rename or a type change breaks the consumer. Version the contract and treat it like an API change.

## Practice questions

:::note Added for this site
These questions were written for this site and were not part of the class meeting.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is a data contract, and where is it validated?</summary>

- It is an agreement between a producer and a consumer about the structure, quality and meaning of data.
- It is validated when data enters the pipeline and again before the data is available to consumers.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A bank checks each card payment as it happens. Is that batch, micro-batch or stream?</summary>

- It is stream processing, because each event is processed as it arrives.
- Fraud checks need the lowest latency.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A table has 20,000 records and 25 are new. How many rows does an incremental run read, and what marks where it starts?</summary>

- It reads 25 rows, which is 0.125% of 20,000.
- The watermark, the timestamp of the last successfully processed record, marks where it starts.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A pipeline reads 10,000 records, updates its checkpoint, then crashes at record 6000. What happens at the next run, and how do you prevent it?</summary>

- The checkpoint says all 10,000 are done, so the next run reads 0 records and 4,001 are lost.
- Update the checkpoint only after the processed data is published.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> With the lab rule, days 3, 4 and 9 need a backfill. How many rows does it touch against the whole month?</summary>

- Day 3 holds 120 rows, day 4 holds 150 and day 9 holds 160, so 430 rows.
- The month holds 1950 rows, so the backfill touches 22.1% of it (430 / 1950).

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why can an append-mode backfill leave the table with more rows than expected, and what fixes it?</summary>

- Appending adds rows to the ones already stored, so a partition that was already complete, or half complete, gets duplicated rows.
- In the lab the total ends at 2230 against 1950.
- Write by a stable key (upsert) or overwrite the partition, so a rerun gives the same result.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Sort these failures into retry or escalate: an API rate limit, a null in a required field, an out-of-memory error, a missing upstream dataset.</summary>

- The rate limit is transient, so retry.
- The null is a data quality failure, so validate and correct the data.
- The out-of-memory error is a capacity failure, so adjust the resources.
- The missing upstream dataset is a dependency failure, so investigate and alert the owner.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A micro-batch of one minute handles events that arrive evenly. What is the mean wait of an event, and what does it become with a 10-second window?</summary>

- The mean wait is half the window: 30 seconds for 60 seconds.
- With a 10-second window it is 5 seconds.
- The run printed 30.10 and 5.00 for 20,000 events.

</details>

## Go deeper

:::warning Not confirmed
No web page was opened for this chapter. The content comes from the class meeting and from the course deck (Lecture 5 and 6, read on 5 December 2026). Prefect's own retry settings were not checked here and no real Prefect run was made.
:::

- The course deck, pages 42 to 45, 46 and 63 to 69, read on 5 December 2026.
- [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth), for quality gates and the DataOps life cycle.
- [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration), for flows, tasks and retries in Prefect.
- [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines), for the workflow, events, jobs, runners and actions.

## Check yourself

- I can write a data contract with types and constraints, and validate a batch against it.
- I can say which schema changes are compatible and which are breaking.
- I can choose between batch, micro-batch and stream from a latency need.
- I can load incrementally with a watermark, a stable key and a checkpoint moved after publishing.
- I can backfill selected partitions without duplicating rows.
- I can sort a failure into one that deserves a retry and one that needs an owner.

## Where to go next

- Next: [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution), which covers incidents, error budgets, lineage, containers and work pools.
- After that: [Idempotency, retries, security and release](/docs/bits/api-driven-cloud-architecture/session-6/idempotency-release), which takes the retry remark here further with backoff and idempotent tasks.
- Related: [Before you start](/docs/bits/api-driven-cloud-architecture/session-6/before-you-start) lists what the session builds on.
- Back to earlier work: [session 4, DataOps introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction) and [session 5, pipeline project](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions).
