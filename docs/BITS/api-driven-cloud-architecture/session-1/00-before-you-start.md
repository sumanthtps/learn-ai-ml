---
id: bits-api-s1-prereqs
title: "Before you start: APIs, HTTP, REST, GraphQL, gRPC and versioning"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-1/before-you-start
description: "Plain-language background on clients, servers, URLs, JSON, YAML, waiting, databases and binary data, so session 1 on APIs holds no surprises."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words and with small numbers, the everyday ideas that session 1 takes for granted, so you can read the API chapters without stopping to look things up.

:::tip Before you start
- Reading time: about 20 minutes. No earlier chapter is needed.
- After this page you can explain what a client and a server are, read a URL, a JSON object and a small YAML file, and say why waiting matters in software.
- After this page you can also say why a compact binary message is smaller than the same message written as text.
:::

:::note Added for this site
The background on this page is added to support the session. It is not class material, and the session chapters do not repeat it.
:::

## What the session builds on

Session 1 starts from the question "how does one program ask another for something?" Everything below is a small piece of that answer.

```mermaid
flowchart LR
  A["Client and server"] --> H["API basics<br/>and HTTP APIs"]
  B["URL"] --> H
  C["JSON and YAML"] --> H
  D["Interface or contract"] --> H
  E["Waiting and latency"] --> S["Sync and async<br/>APIs"]
  F["Database"] --> G["REST and GraphQL"]
  H --> G
  I["Text and binary data"] --> R["gRPC and<br/>versioning"]
  G --> R
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Client and server | One program asks, another answers | General background |
| URL | The address of a thing on the web | General background |
| JSON | A text format for structured data | General background |
| YAML | A text format that uses indentation | General background |
| Interface (contract) | The agreed shape of a request and a reply | General background |
| Database | A program that stores rows in tables | General background |
| Waiting and latency | Time spent before an answer arrives | General background |
| Text and binary data | Two ways of writing the same data as bytes | General background |

## Client and server

**In simple words.** Think of a restaurant. You are the customer and the waiter takes your order to a kitchen you never see. In software, the **client** is the program that asks, and the **server** is the program that answers. One program can be both, depending on the moment.

**A tiny example.** A phone app wants the balance of account 42.

1. The app (client) sends: "give me the balance of account 42".
2. The bank's program (server) looks it up and sends back: "balance is 1500".
3. One question and one answer make one **request** and one **response**.

**Why this session needs it.** Every chapter describes a client asking and a server answering, starting with [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).

**Check yourself.** When your browser opens a web page, which side is the client?

<details>
<summary><strong>Answer.</strong></summary>

The browser is the client. The machine that holds the page is the server.

</details>

## URL

**In simple words.** A URL is the address of something on the internet, like a postal address with a country, a street and a house number. Each part narrows down where to go. The server named in the address does the work.

**A tiny example.** Take this address.

```text
https://shop.example.com/products/10?lang=en
```

| Part | Value | Meaning |
| --- | --- | --- |
| Scheme | `https` | The way of talking, here secure HTTP |
| Host | `shop.example.com` | Which server to contact |
| Path | `/products/10` | Which thing on that server: product 10 |
| Query | `lang=en` | An extra option: language English |

**Why this session needs it.** An endpoint is a URL where an API can be reached, which is the heart of [HTTP APIs and the OpenAPI specification](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi), and REST names things by path.

**Check yourself.** In `https://shop.example.com/orders/5`, which part says which order?

<details>
<summary><strong>Answer.</strong></summary>

The path, `/orders/5`. The host `shop.example.com` only says which server.

</details>

## JSON

**In simple words.** JSON is a way of writing a small record as plain text, like filling in a form. Each line of the form has a name (the **key**) and a value. Curly brackets wrap one record, and square brackets wrap a list.

**A tiny example.** One book, then a list of two books.

```json
{"id": 10, "title": "Dune", "inStock": true}
```

```json
[{"id": 10, "title": "Dune"}, {"id": 11, "title": "Emma"}]
```

- The first record has 3 keys: `id`, `title` and `inStock`.
- Values can be numbers (`10`), text in double quotes (`"Dune"`) or true and false.
- The list has 2 records, so asking for `[0]` gives the book with id 10.

**Why this session needs it.** Most replies in [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi) and [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql) are JSON bodies.

**Check yourself.** How many records are in `[{"id": 1}, {"id": 2}, {"id": 3}]`?

<details>
<summary><strong>Answer.</strong></summary>

Three: one record per pair of curly brackets.

</details>

## YAML

**In simple words.** YAML says the same kind of thing as JSON but without brackets. It uses new lines and **indentation** (spaces at the start of a line) to show what belongs to what. Think of an outline in a school essay, where sub-points are pushed to the right.

**A tiny example.** The book record from above, written in YAML.

```yaml
id: 10
title: Dune
tags:
  - fiction
  - classic
```

- `id` and `title` sit at the left edge, so they are keys of the one record.
- `tags` has two items, written with a dash, indented under it.
- If you push a line too far left or right, the meaning changes.

**Why this session needs it.** An OpenAPI document is written in YAML, as shown in [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).

**Check yourself.** In the example, how many items does `tags` hold?

<details>
<summary><strong>Answer.</strong></summary>

Two: `fiction` and `classic`.

</details>

## Interface (contract)

**In simple words.** A wall socket is an agreement. It does not matter how power is made; if your plug has the right shape, power flows. An interface, or **contract**, is the agreed shape of what you send and what you get back. Each side can change its insides freely as long as the shape stays the same.

**A tiny example.** Suppose the contract for a calculator service is "send two whole numbers `a` and `b`, get back their sum".

| You send | You get back |
| --- | --- |
| `a = 2`, `b = 3` | `5` |
| `a = 10`, `b = 4` | `14` |

The server may add in any way it likes. If it starts to want three numbers instead of two, it has broken the contract and every caller fails.

**Why this session needs it.** An API is exactly such a contract, introduced in [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics). Changing it safely is the subject of [gRPC and versioning](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).

**Check yourself.** A server renames the field `title` to `name` in its replies. Who is hurt?

<details>
<summary><strong>Answer.</strong></summary>

Every client that still reads `title`, because the contract changed under them.

</details>

## Database

**In simple words.** A database is a program that keeps information in tables, like a spreadsheet that many programs can read and change at once. Each row is one thing, and each column is one fact about it. A server usually answers a request by reading from a database.

**A tiny example.** A table of books.

| id | title | author |
| --- | --- | --- |
| 10 | Dune | Herbert |
| 11 | Emma | Austen |

A request for book 11 means "find the row where `id` is 11", which gives Emma by Austen.

**Why this session needs it.** In [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), resolvers fetch field values from a database, and the N plus one problem is about how many such lookups a request causes.

**Check yourself.** In the table, which row do you get for `author` equal to `Herbert`?

<details>
<summary><strong>Answer.</strong></summary>

The row with id 10, the book Dune.

</details>

## Waiting and latency

**In simple words.** **Latency** is the time between asking and getting an answer. Think of a coffee shop. If you stand at the counter until your drink is ready, you are **blocked**. If you take a buzzer and read a book meanwhile, you did not wait idly. The first style is called synchronous, the second asynchronous.

**A tiny example.** A screen needs three data items, and each call takes 2 seconds.

| Style | How it runs | Total time |
| --- | --- | --- |
| One after another | $2 + 2 + 2$ | 6 seconds |
| All three together | the slowest of the three | 2 seconds |

Starting all three at once saves 4 seconds. If the calls depend on each other, you cannot start them together.

**Why this session needs it.** The whole of [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics) rests on this difference.

**Check yourself.** Four independent calls take 1, 3, 2 and 2 seconds. How long do they take one after another, and all together?

<details>
<summary><strong>Answer.</strong></summary>

One after another: $1 + 3 + 2 + 2 = 8$ seconds. Together: 3 seconds, the slowest call.

</details>

## Text and binary data

**In simple words.** A computer stores everything as **bytes**, small boxes that each hold a number from 0 to 255. Text formats such as JSON spend one byte on each character you can read. A **binary** format packs the same facts into fewer bytes, but a person cannot read it directly. It is like a printed letter against a short code that both sides have agreed on.

**A tiny example.** Send the number 1000000.

| Written as | Bytes used |
| --- | --- |
| Text, seven characters `1000000` | 7 |
| A 4-byte whole number | 4 |

The record `{"id":7}` is 8 characters, so 8 bytes as text, because the key and the brackets are sent every time. A binary format that both sides know can leave the key name out.

**Why this session needs it.** gRPC sends compact binary messages instead of text, which is part of [gRPC and versioning](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).

**Check yourself.** Why does text cost more bytes than binary for the same number?

<details>
<summary><strong>Answer.</strong></summary>

Text spends one byte per digit and also carries names and punctuation. A binary format uses a fixed small width and relies on an agreed layout.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| API | The agreed way for one program to ask another | A banking app asks for a balance |
| Synchronous | The caller waits for the reply | Standing at the counter |
| Asynchronous | The caller carries on and is told later | A buzzer for your order |
| Endpoint | The URL where one API capability is reached | `https://shop.example.com/products/10` |
| Status code | A number saying what happened | `404` means not found |
| OpenAPI | A standard file that describes an HTTP API | A YAML file listing `/books` |
| Resource | A thing the API exposes, named by a URI | `/students/123` |
| Resolver | A function that fetches the data for one field | Reads `title` from a database |
| Stub | Generated code that packs and unpacks a call | The client stub in gRPC |
| Breaking change | A change that makes existing clients fail | Renaming a field |
| Semantic versioning | Version numbers `X.Y.Z` with fixed meaning | 2.11.1 |

## Quick self-test

<details>
<summary><strong>Q1.</strong> In a request, who asks and who answers?</summary>

The client asks and the server answers.

</details>

<details>
<summary><strong>Q2.</strong> In `https://shop.example.com/products/10`, what is the path?</summary>

`/products/10`.

</details>

<details>
<summary><strong>Q3.</strong> What marks a record in JSON, and what marks a list?</summary>

Curly brackets mark a record, and square brackets mark a list.

</details>

<details>
<summary><strong>Q4.</strong> Why can a server change its internals but not its contract?</summary>

Clients depend only on the contract. Internals are hidden behind it.

</details>

<details>
<summary><strong>Q5.</strong> Three independent 2 second calls start together. How long until all finish?</summary>

About 2 seconds.

</details>

<details>
<summary><strong>Q6.</strong> What does a synchronous caller do while it waits?</summary>

It is blocked and does nothing else until the reply comes.

</details>

<details>
<summary><strong>Q7.</strong> Which is smaller for the number 1000000: seven text characters or a 4-byte whole number?</summary>

The 4-byte whole number, at 4 bytes against 7.

</details>

<details>
<summary><strong>Q8.</strong> What is a breaking change?</summary>

A change that makes existing clients fail, such as renaming a field they read.

</details>

## Start here

- First chapter: [What is an API: synchronous and asynchronous APIs](/docs/bits/api-driven-cloud-architecture/session-1/api-basics)
- One-page summary of the whole session: [Session 1 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-1/cheatsheet)
