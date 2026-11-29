---
id: bits-api-s4-big-data-and-the-five-vs
title: "Big Data and the Five Vs"
sidebar_label: "1 · Big data and the five Vs"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs
description: "What the data deluge is, how big data analytics moves from collection to insight, and the five Vs (volume, velocity, variety, veracity, value) with runnable pandas demos."
tags: [bits, api, data-science, big-data]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Lecture 4 (big data and data science)

**In one line.** Big data is data so large, fast, varied and untidy that one machine and one pass of simple tools cannot handle it, and its worth comes from analytics, not from storage.

:::tip Before you start
- You should know what an API is and why services exchange data: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- You should know why cloud platforms scale storage and compute: [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes).
- Reading time about 15 minutes, plus 3 minutes for the demos.
- After this chapter you can describe the data deluge, list the four steps of the big data workflow, name the five Vs with an example each, and tell structured, semi-structured and unstructured data apart.
:::

## In 30 seconds

Every time you post a photo, pay a bill or wear a fitness band, you leave a trail of data. Add up millions of people and thousands of sensors and the pile grows faster than one computer can store or read it. Big data is the practice of collecting, storing, processing and analysing that pile. Think of a library that receives a lorry of books every minute: owning the books is not the point, finding what they tell you is.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Data deluge | Enormous, continuously growing data from many sources | Posts, photos, sensor readings |
| Big data analytics | Collection, storage, processing and analysis of massive data | A retailer studying seasonal demand |
| Volume | How much data exists | Terabytes or petabytes of transactions |
| Velocity | How fast data arrives and must be processed | A fraud check in milliseconds |
| Variety | The forms data comes in | Tables, JSON, images, audio |
| Veracity | How accurate and trustworthy the data is | Missing values, duplicates |
| Value | How useful the data is for a purpose | An hourly pollution average |
| Schema | The fixed layout of columns a table follows | A SQL table of orders |

## The big picture

```mermaid
flowchart LR
  S["Sources:<br/>apps, sensors,<br/>transactions"] --> C["1 Collection"]
  C --> T["2 Storage"]
  T --> P["3 Processing"]
  P --> A["4 Analysis"]
  A --> N["Analytics:<br/>decisions"]
```

## The idea in plain words

The challenge is not only producing or storing data. The challenge is processing and analysing a very large amount of it efficiently. Storing data creates no value. Analytics turns the stored information into useful insight. The rest of the chapter follows that thought from the sources of data to the five Vs that describe it.

## Worked example, step by step

A smart factory has 10,000 sensors, and each produces one reading every second.

1. Readings per second: $10{,}000 \times 1 = 10{,}000$.
2. Seconds in a day: $24 \times 60 \times 60 = 86{,}400$.
3. Readings per day: $10{,}000 \times 86{,}400 = 864{,}000{,}000$.

In words: one modest factory produces 864 million readings a day, which is far past "many millions" and why organisations need scalable data infrastructure. The code later reproduces this number.

## The data deluge

<Infographic src="/img/bits-api/s4-big-data-data-deluge.jpeg" alt="A crowd of icons for social media, photos and video, shopping, banking, hospitals and sensors, all pouring data into one cloud" caption="Look at how many different kinds of source feed the same cloud: social, shopping, devices and services." />

- A reader would ask: what does this picture show? It shows many kinds of data from many sources: social and web content, video, shopping, messages and more.
- **Data deluge** means the enormous and continuously increasing amount of data.
- Everyday digital systems generate it: Instagram, Facebook, e-commerce sites such as Amazon and Flipkart, LinkedIn and WhatsApp.
- Social media posts, photos and videos are one source.
- Smart devices and IoT (Internet of Things) sensors are another. They return near the end of this course.
- Online shopping transactions, and banking and financial systems, are others.
- Hospitals and medical devices, websites and mobile applications also generate data.
- Wearables such as Fitbit fitness bands generate data too.
- A smart factory may have 10,000 sensors, each producing one reading every second. The number of readings per day is very large, many millions (the demo below prints exactly 864 million).
- So organisations need scalable data infrastructure.
- The main challenge is not just generating or storing the data. It is how to process and analyse this large amount of data efficiently.
- That is where **big data analytics** comes in: it deals with the collection, storage, processing and analysis of massive-scale data.

## The big data workflow

These four activities form one complete workflow.

1. **Data collection.** Information is gathered from different sources: databases, APIs, websites, mobile applications and sensors. An online store, for example, collects customers' browsing and purchasing information.
2. **Data storage.** The collected data has to be stored reliably. Because the data sets are very large, cloud storage and distributed storage systems are used.
3. **Data processing.** Raw information is transformed into a format suitable for analysis. Duplicates are removed, missing information is handled, errors are corrected and formats are standardised. This is much like feature engineering (turning raw columns into inputs a model can use).
4. **Data analysis.** Statistical techniques and machine learning algorithms are applied to identify patterns. A retailer that wants to know the demand for a product in a particular season would use them.
5. **Analytics.** The results of the analysis are interpreted to support business decisions. The retailer may increase inventory before the expected seasonal demand.

The distinction: just storing the data does not create any value. Analytics converts the stored information into useful insight.

```mermaid
flowchart LR
  A["Collect:<br/>database, API, web,<br/>app, sensor"] --> B["Store:<br/>cloud and distributed"]
  B --> C["Process:<br/>dedupe, fill, fix,<br/>standardise"]
  C --> D["Analyse:<br/>statistics, ML<br/>find patterns"]
  D --> E["Analytics:<br/>stock up before<br/>the season"]
```

## The five Vs of big data

<Infographic src="/img/bits-api/s4-big-data-five-vs.png" alt="The five Vs of big data arranged around the word big data: volume, velocity, variety, veracity and value" caption="Count the five labels around the centre; each one is a different way data can be hard." />

### 1. Volume

- Volume is how much data exists: the quantity generated and stored.
- Large data sets may contain terabytes or petabytes, or more.
- An international e-commerce platform may have millions of transactions every day.
- Storing and analysing that on a single machine becomes difficult, so organisations use distributed storage systems and cloud computing platforms.
- Cloud infrastructure matters because it provides scalable storage and computing resources without the organisation buying the hardware itself.
- Course slide points: data from IT and IoT systems grows exponentially, falling storage and processing costs make this possible (thanks to the cloud), and there is a need to extract valuable insight to improve business processes, efficiency and service to consumers.

### 2. Velocity

- Velocity is the speed at which data is generated, received and sometimes needs to be processed.
- Stock markets generate transaction and price information continuously.
- A fraud detection system must analyse transactions every second or millisecond.
- If a bank waited several days before analysing a suspicious transaction, the information would arrive too late to prevent the fraud.
- High velocity makes the accumulated volume very large in a short span of time.

### 3. Variety

Variety means different forms of data.

- **Structured.** Organised into a fixed schema, as in SQL tables or transaction records, mainly rows and columns.
- **Semi-structured.** JSON and XML. They have some organisational structure but not fixed tables.
- **Unstructured.** No predefined tabular structure: images, audio, video, plain text.
- A hospital may store patient information in relational tables, while reports and scans are stored as text or image files, which is unstructured.

### 4. Veracity

- Veracity is the accuracy, trustworthiness and reliability of the data.
- Data may contain missing values, incorrect measurements or duplicate records.
- Cleaning and validating the data is therefore required.
- The slides add that the origin of the data (its provenance) should be considered, and that data must be cleaned to remove noise before value can be extracted.

### 5. Value

- Value is how useful the data is for a particular objective.
- A massive data set does not guarantee a useful insight.
- A city may collect air pollution measurements every second. Instead of examining every measurement, it calculates the hourly average, or compares levels across neighbourhoods, and those results support better decisions.
- Value depends on data quality, on processing speed, and on freshness: incorrect or outdated data leads to poor decisions.
- The slide asks whether data should be aggregated before processing, with IoT air pollutant sensors as the example. The demo below shows what that does.

To recap: volume is how much, velocity is how fast, variety is the different forms, veracity is accuracy and trustworthiness, and value is how useful the data is for the objective.

| V | Question it asks | Example from the lecture |
| --- | --- | --- |
| Volume | How much? | Millions of e-commerce transactions a day |
| Velocity | How fast? | Fraud check in milliseconds |
| Variety | What forms? | SQL rows, JSON, scans |
| Veracity | How trustworthy? | Missing or duplicate records |
| Value | How useful? | Hourly pollution average |

## Code you can run

The demos use Python 3 with pandas 2 and numpy. They print every number quoted below.

### Demo 1: how many readings does the factory make?

First we reproduce the hand arithmetic from the worked example.

```python
sensors = 10_000
readings_per_second = 1
seconds_per_day = 24 * 60 * 60
per_day = sensors * readings_per_second * seconds_per_day
print("readings per day:", per_day)
print("readings per year:", per_day * 365)
bytes_per_reading = 8
print("gigabytes per day at 8 bytes each:", per_day * bytes_per_reading / 1e9)
```

**Reading the output.** `864000000` matches the hand result of $10{,}000 \times 86{,}400$. A year is `315360000000` readings. The 8 bytes per reading is an assumption we chose for illustration (one number), so the 6.912 GB per day is a lower bound: real records add timestamps and sensor identifiers.

**Line by line.**
- `10_000` uses underscores only to make the number readable; Python ignores them.
- `seconds_per_day` multiplies the three unit conversions so no magic number such as 86400 appears.

### Demo 2: structured, semi-structured and unstructured data

Next we hold the same kind of patient data in three forms to see why variety is hard.

```python
import json
import pandas as pd

structured = pd.DataFrame(
    {"patient_id": [1, 2, 3], "age": [64, 71, 58], "surgery_minutes": [190, 245, 160]}
)
print(structured)
print(structured.dtypes.to_dict())

records = [
    '{"patient_id": 1, "vitals": {"bp": "130/85", "hr": 72}, "notes": ["smoker"]}',
    '{"patient_id": 2, "vitals": {"bp": "142/90"}}',
    '{"patient_id": 3, "vitals": {"bp": "118/76", "hr": 66}, "allergies": ["penicillin"]}',
]
parsed = [json.loads(r) for r in records]
print(sorted({key for row in parsed for key in row}))
flat = pd.json_normalize(parsed)
print(flat.columns.tolist())
print(flat[["patient_id", "vitals.hr"]])

report = "Patient 2 was discharged after five days. Mild chest pain reported on day two."
print(len(report.split()), "words, no columns to query")
print("chest" in report.lower())
```

**Reading the output.** The structured table has fixed columns with integer types. The JSON records have different keys: the union of top-level keys is `allergies`, `notes`, `patient_id`, `vitals`. After `json_normalize` the nested heart rate becomes `vitals.hr`, and patient 2, who has none, shows `NaN` (not a number, pandas' marker for missing). The free-text report is 14 words with no columns, so asking a question of it means searching text, not selecting a column.

**Line by line.**
- `json.loads` turns each text record into a Python dictionary.
- `{key for row in parsed for key in row}` collects every key that appears in any record, which is how you discover a semi-structured shape.
- `pd.json_normalize` flattens nested keys with dots, creating a table with gaps where records lack a field.

### Demo 3: per-second readings to hourly averages

Last, we aggregate three hours of per-second pollution readings and then show how dirty readings (veracity) distort the result.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
seconds = pd.date_range("2026-11-22 00:00:00", periods=3 * 3600, freq="s")
base = 40 + 10 * np.sin(np.linspace(0, 3, len(seconds)))
pm25 = base + rng.normal(0, 4, len(seconds))
raw = pd.DataFrame({"pm25": pm25}, index=seconds)
print("raw rows:", len(raw))
print(raw.head(3).round(2))

hourly = raw["pm25"].resample("h").mean()
print("hourly rows:", len(hourly))
print(hourly.round(2))

spikes = raw["pm25"].gt(60).sum()
print("seconds above 60:", int(spikes))
print("hourly maximum of the averages:", round(float(hourly.max()), 2))
print("noisiest single second:", round(float(raw["pm25"].max()), 2))

dirty = raw.copy()
dirty.iloc[100:130, 0] = np.nan
dirty.iloc[500, 0] = 900.0
print("missing:", int(dirty["pm25"].isna().sum()))
print("naive hour-0 mean:", round(float(dirty["pm25"].resample("h").mean().iloc[0]), 2))
clean = dirty["pm25"].where(dirty["pm25"].between(0, 200))
print("cleaned hour-0 mean:", round(float(clean.resample("h").mean().iloc[0]), 2))
print("true hour-0 mean:", round(float(hourly.iloc[0]), 2))
```

**Reading the output.** Three hours of per-second readings is 10,800 rows, and the hourly view has only 3. Hourly averages of about 44.53, 49.61 and 45.62 are easy to compare across hours, while the noisiest single second reached 63.9 and 24 seconds were above 60: single seconds are noise, not decisions. Then 30 missing readings and one impossible value of 900 were injected. The naive hour-0 mean was 44.81 against a true 44.53. Dropping values outside 0 to 200 gave 44.57, much closer. A wrong value would be a naive mean far from the cleaned one, which is the veracity problem in miniature. These readings are synthetic, generated with a fixed seed, not real air quality data.

**Line by line.**
- `resample("h").mean()` groups the time-indexed rows into hourly buckets and averages each.
- `.where(... .between(0, 200))` replaces out-of-range values with missing, so they are ignored by the mean.
- `default_rng(42)` makes the noise repeatable so the printed numbers do not change between runs.

## Common mistakes

1. **"We store everything, so we have value."** It feels right because data is expensive to collect. Storage alone creates nothing: define the question, then process and analyse.
2. **Treating big data as only a volume problem.** Volume is the famous V, but a small stream of dirty, fast, mixed-format data can be harder than a large clean table. Check all five.
3. **Calling JSON "unstructured".** JSON has keys and nesting, so it is semi-structured. Unstructured means no predefined tabular layout, such as images, audio, video and free text.
4. **Analysing every raw reading.** It feels thorough. Aggregating to hourly averages or neighbourhood comparisons usually gives the decision-ready view, as long as you clean first.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the four activities of the big data workflow in order.</summary>

Collection, storage, processing and analysis. Analytics then interprets the results to support decisions.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A bank checks each card payment within milliseconds. Which V is this?</summary>

Velocity. The data arrives fast and must be processed fast, or a fraud check would arrive too late to prevent the fraud.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A smart factory has 10,000 sensors with one reading per second. How many readings in 7 days?</summary>

Per day it is $10{,}000 \times 86{,}400 = 864{,}000{,}000$. For 7 days multiply by 7 to get 6,048,000,000 readings.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Classify: a SQL orders table, an XML invoice, a chest scan, a PDF report.</summary>

The table is structured. The XML invoice is semi-structured. The scan and the free-text report are unstructured.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A city has per-second pollution readings and wants a daily decision. Argue for aggregation and name its risk.</summary>

Hourly averages shrink the data by a factor of 3,600 and remove second-level noise, so comparing hours or neighbourhoods is practical. The risk is that averaging hides short dangerous spikes, and that dirty readings (veracity) distort the average if they are not cleaned first.

</details>

## Go deeper

- The data deluge picture and the five Vs come from the course lecture slides.
- The next chapter moves from the data to the discipline that makes use of it: [Data science and its relation to AI and ML](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai).

## Check yourself

- I can explain why storing data creates no value without analytics.
- I can list the workflow from collection to analytics with one example per step.
- I can compute readings per day from a sensor count and a rate.
- I can give a one-line example for each of the five Vs.
- I can sort a data set into structured, semi-structured and unstructured.

## Where to go next

Next: [Data science and its relation to AI and ML](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai). Related: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).
