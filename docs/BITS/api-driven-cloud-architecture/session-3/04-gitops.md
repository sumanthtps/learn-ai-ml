---
id: bits-api-s3-gitops
title: "GitOps: Git as the single source of truth for applications and infrastructure"
sidebar_label: "4 · GitOps"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-3/gitops
description: "What GitOps is, the four ideas inside its definition, desired state against actual state, configuration drift, why it helps, and the tools for each stage, with a runnable reconcile loop."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Cloud native applications

**In one line.** GitOps keeps the wanted state of an application and its infrastructure in Git, and a controller keeps the running system equal to what Git says.

:::tip Before you start
- You should know what a pipeline is and how continuous integration and delivery work: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).
- You should know what a container and a replica are, at least roughly. The next chapter teaches them properly: [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes).
- Reading time about 15 minutes, plus 5 minutes for the two demos.
- After this chapter you can define GitOps, explain its four key words with the three-replicas example, tell desired state from actual state, say what configuration drift is, and name a tool for each tooling type.
:::

## In 30 seconds

Imagine a restaurant with one master recipe book. Every cook follows the book. If a cook adds extra salt on his own, the head chef notices the dish no longer matches the book and corrects it. GitOps works the same way. The book is a Git repository. The cooks are your servers and containers. The head chef is a program called the GitOps controller.

You never fix the kitchen by hand. You edit the recipe, someone reviews the edit, and the controller changes the kitchen to match. Because every edit is in Git, you can see who changed what and go back to the old recipe at any time.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Git | A version control system that records every change to your files | The file history shows what changed and when |
| GitOps | Managing applications and infrastructure with Git as the single source of truth | Edit `replicas: 3` in a file, the cluster follows |
| Single source of truth | One place that holds the correct answer, so every other copy is checked against it | Git says 3 replicas, so 3 is correct |
| Declarative configuration | You state the result you want, not the steps to reach it | "I want three replicas running" |
| Desired state | What Git says the system should look like | 3 replicas |
| Actual state | What is running right now | 2 replicas |
| Configuration drift | The gap between the actual environment and the approved configuration | Someone scaled to 2 by hand |
| GitOps controller | The program that compares the two states and restores the desired one | ArgoCD or FluxCD |
| Infrastructure as code (IaC) | Servers, networks and settings described in files instead of clicked together | A Terraform or CloudFormation file |

## Big picture: from a change in Git to a matching system

```mermaid
flowchart LR
  A["Infrastructure as code"] --> G["Git<br/>source of truth"]
  B["Configuration<br/>management"] --> G
  C["Application code"] --> G
  G -->|"update triggers"| P["CI/CD pipeline"]
  P -->|"series of tasks"| E["Runtime environment<br/>made to match Git"]
```

- The three kinds of files on the left all live in Git.
- An update to the source triggers a pipeline.
- The pipeline runs a series of tasks, and the runtime environment is updated to match the source.

## The idea in plain words

- DevOps is the practice that improves collaboration between the people who build software and the people who run it, and automates software delivery. GitOps builds on that.
- **A reader would ask: what do I already know about GitOps from the name?** The first guess is usually right in part. GitOps is about Git, and Git is used for code versioning, so that the same piece of code can be worked on together. GitOps goes further: Git is the version control behind the whole delivery process, so you can say "DevOps at its best, with version control".
- **What does Git itself give us?** Git is a version control system. It tracks changes to your files. Say you modify a configuration, or change some code in your application. Git records what changes you made. In the file history you can check when you changed it and what the previous version of the file was.
- GitOps uses all of these capabilities to manage the deployed application and the infrastructure. That is GitOps.

## Worked example, step by step: the three replicas

A Kubernetes application must run with three replicas. A replica is one running copy of the application.

1. The YAML file (a text file of settings) has a `spec` section, and under it the line `replicas: 3`.
2. Git records that the desired number of replicas is 3. So desired state = 3.
3. Kubernetes starts the copies. Now actual state = 3. Desired equals actual, so the controller does nothing.
4. Someone changes the running system to use two replicas. Now actual state = 2.
5. The GitOps controller compares: desired 3, actual 2. The difference is 3 minus 2 = 1 missing replica.
6. The controller restores the desired state. Actual state goes back to 3.

In words: Git decides how many replicas there should be, and whatever anyone does to the running system, the controller returns it to Git's number. That is why Git is called the single source of truth.

```mermaid
flowchart TD
  S1["Git says replicas: 3"] --> S2["Kubernetes runs 3"]
  S2 --> S3["Someone changes the system to 2"]
  S3 --> S4["Controller compares:<br/>desired 3, actual 2"]
  S4 --> S5["Controller restores 3"]
  S5 --> S2
```

## Where the term comes from

- The term was coined in 2017, in a series of blogs by Alexis Richardson, co-founder and CEO of Weaveworks.
- It is used in the cloud-native community and the Kubernetes community.
- It was described as a set of principles and best practices for managing applications and infrastructure using Git.

## The definition

> GitOps is a set of best practices and principles for managing applications and infrastructure configurations, using Git as the single source of truth for declarative configuration and version control.

- GitOps gives a **developer-centric experience** for managing applications, with fully automated pipelines or workflows.
- A developer works with the tool they already use, which is Git: edit a file, open a request, get it reviewed, merge it.
- The definition has four key words. Each one is explained below.

### Key word 1: single source of truth

- The definition says Git is the single source of truth, so the desired configuration lives in Git and nowhere else.
- Take the three replicas again. The YAML file says `replicas: 3` under the spec. Git records that the desired number is 3.
- Now someone changes the system to use two replicas. The GitOps controller detects that difference and restores the desired state.
- That is why it is called Git as a single source of truth: the desired configuration is 3, and when someone makes it 2, the controller puts 3 back.

### Key word 2: declarative configuration

- Declarative configuration means you specify what the desired result should be.
- Writing `replicas: 3` means "I want three replicas running".
- You do not start each replica by hand. Kubernetes and the GitOps controller work together to reach that state.
- The opposite style describes every step needed to get there. Declarative says only the result.

| Style | You write | Example |
| --- | --- | --- |
| Imperative (steps) | Every step to reach the result | Start replica 1, start replica 2, start replica 3 |
| Declarative (result) | The result you want | `replicas: 3` |

### Key word 3: version control

- Your configuration is stored in Git, so changes can be reviewed.
- Previous versions can be restored.

### Key word 4: automated pipelines or workflows

- GitOps tools can automatically apply approved configuration changes to the target environment.
- Put the four together. GitOps uses Git as the source of truth for declarative configuration, including infrastructure configuration. It also enables automated and auditable deployment workflows. Auditable means you can look back and see who changed what, and when.

```mermaid
flowchart LR
  K1["Single source<br/>of truth"] --> GO["GitOps"]
  K2["Declarative<br/>configuration"] --> GO
  K3["Version<br/>control"] --> GO
  K4["Automated pipelines<br/>or workflows"] --> GO
```

- **Further viewing.** A recommended 10-minute video explains the idea: "What is GitOps and How it Works".

## Other definitions of GitOps

- **Atlassian** describes GitOps as "code-based infrastructure and operational procedures that rely on Git as a source control system".
  - In simple language: instead of configuring infrastructure by hand, the configuration is represented as code, and it is tracked in Git.
- **GitLab** describes it as an operational framework that takes DevOps best practices used for application development, such as version control, collaboration, compliance and CI/CD, and applies them to infrastructure automation.
- These are definitions to recognise, not to memorise word for word. All three say the same thing: Git plus DevOps practice, applied to infrastructure and deployment.

| Source | In one phrase |
| --- | --- |
| Original description (2017) | Best practices and principles, Git as the single source of truth for declarative configuration |
| Atlassian | Code-based infrastructure and operational procedures that rely on Git |
| GitLab | DevOps practices (version control, collaboration, compliance, CI/CD) applied to infrastructure automation |

## Why GitOps is useful

Because the configuration is stored in Git, and Git is the single source of truth:

- Changes are **traceable**: every change is a recorded edit.
- Teams can **review** the changes before deployment.
- **Rollbacks** are easier to manage, because the history is there.
- **Configuration drift** can be detected.

```mermaid
flowchart LR
  E["Edit file<br/>in a branch"] --> R["Review<br/>the change"]
  R --> M["Merge to main"]
  M --> D["Deploy automatically"]
  D --> H["History kept<br/>in Git"]
  H -->|"bad release"| RB["Roll back:<br/>restore the old version"]
  RB --> D
```

## The architecture of GitOps

<Infographic src="/img/bits-api/s2-devops-gitops-flow.png" alt="A GitOps flow: a branch with a pull or merge request, a CI pipeline, approval of changes, a CD pipeline, then deployment to an environment such as Kubernetes or AWS" caption="Follow the numbered boxes on the left: 1 create the request, 2 run CI, 3 approve, 4 run CD." />

- Reading the figure, in order:
  1. Create a pull or merge request against the main branch.
  2. Run the CI pipeline.
  3. Approve the changes.
  4. Run the CD pipeline.
  - The result is deployed to an environment, for example Kubernetes or AWS.

<Infographic src="/img/bits-api/s2-devops-gitops-nutshell.png" alt="GitOps in a nutshell: infrastructure code, configuration management and application code held in Git, which triggers a CI/CD pipeline that updates the runtime environment" caption="Git on the left is the source of truth; the runtime environment on the right is made to match it." />

- Reading the figure:
  - Infrastructure as code, configuration management and application code all sit in Git.
  - Git is the "source of truth" for declarative code.
  - An update to the code source triggers a pipeline.
  - The pipeline runs a series of tasks, and the runtime environment is updated to match the source.

### Desired state and actual state

- The **desired state** is what Git says the system should look like.
- The **actual state** is what is currently running in the infrastructure.
- Example: Git specifies that replicas is 3, but Kubernetes has only two replicas running. The GitOps controller identifies that mismatch, and it then works to bring the actual state back to 3 replicas.
- If someone changes the deployment manually, that change is also restored.
- This helps prevent **configuration drift**: a gap between the actual environment and the approved configuration.

```mermaid
flowchart LR
  G["Git<br/>desired state: 3 replicas"] --> C["GitOps controller<br/>compares states"]
  R["Cluster<br/>actual state: 2 replicas"] --> C
  C -->|"mismatch found"| F["Restore 3 replicas"]
  F --> R
  M["Manual change"] -.-> R
```

:::tip What is examined
Be ready to define GitOps in your own words and to name its key ideas: Git as the single source of truth, declarative configuration, version control and automated pipelines. Be ready to explain desired state, actual state and configuration drift with the three-replicas example, and to give an example tool for each tooling type.
:::

## GitOps tooling

Each stage of the GitOps flow has a family of tools.

| Tooling type | Example |
| --- | --- |
| Git code repository | Git |
| Git management tool | Bitbucket, GitHub, GitLab |
| Continuous integration tool | CircleCI, Jenkins, Jenkins X, GitHub Actions |
| Continuous delivery tool | ArgoCD, FluxCD, Spinnaker |
| Container registry | Docker Hub, AWS ECR, GHCR |
| Infrastructure provisioning | AWS CloudFormation, Pulumi, Terraform, AWS SAM |
| Configuration manager | Ansible, Chef, Puppet, Helm charts (configuration specific to Kubernetes) |
| Container orchestration | Kubernetes, Nomad |

- **Git** is the version control system. **Bitbucket, GitHub and GitLab** host the repositories.
- **Continuous integration tools** (Jenkins, CircleCI, GitHub Actions) help in building and testing the code.
- **Continuous delivery tools** (ArgoCD, FluxCD, Spinnaker) manage the delivery of the application.
- **Container registries** (Docker Hub, AWS ECR, GHCR) store your container images.
- **Infrastructure provisioning tools** (Terraform, CloudFormation, AWS SAM) define and provision the infrastructure.
- **Configuration managers** (Ansible, Chef, Puppet, Helm) manage the configuration and deployment.
- **Kubernetes** manages containers and workflows.

```mermaid
flowchart LR
  T1["Git<br/>GitHub, GitLab, Bitbucket"] --> T2["CI<br/>Jenkins, CircleCI,<br/>GitHub Actions"]
  T2 --> T3["Container registry<br/>Docker Hub, ECR, GHCR"]
  T3 --> T4["CD<br/>ArgoCD, FluxCD, Spinnaker"]
  T5["Provisioning<br/>Terraform, CloudFormation"] --> T6["Kubernetes<br/>orchestration"]
  T4 --> T6
```

:::note Added for this site
The arrows in the tool-chain figure are a teaching simplification. ArgoCD, FluxCD and Spinnaker deliver an application to the cluster, so they sit between the container registry and Kubernetes. A real setup can have more than one path.
:::

## Code you can run

Both demos need only the Python standard library. They run in under a second.

### Demo 1: the three replicas, by hand

We first reproduce the worked example exactly: desired 3, someone sets 2, someone sets 5. A function compares the two numbers and restores the desired one.

```python
desired = {"replicas": 3}
actual = {"replicas": 3}

def reconcile(desired, actual):
    want, have = desired["replicas"], actual["replicas"]
    if want == have:
        return "in sync at %d" % have
    actual["replicas"] = want
    return "drift found, %d restored to %d" % (have, want)

print("start:", reconcile(desired, actual))
actual["replicas"] = 2
print("someone sets 2:", reconcile(desired, actual))
actual["replicas"] = 5
print("someone sets 5:", reconcile(desired, actual))
print("again:", reconcile(desired, actual))
```

Output:

```text
start: in sync at 3
someone sets 2: drift found, 2 restored to 3
someone sets 5: drift found, 5 restored to 3
again: in sync at 3
```

**Reading the output**

- The first line is the starting position: desired 3, actual 3, nothing to do.
- Setting 2 reproduces step 4 and 6 of the worked example: 2 is restored to 3.
- Setting 5 shows that the rule is not "add replicas". The controller restores the desired number even when the system has too many.
- The last line shows that after a fix the system is in sync again. A wrong result here would be an "in sync at 2" after the manual change, which would mean the controller did not notice.

**Line by line**

- `want, have = desired["replicas"], actual["replicas"]` reads the two states once, so the comparison and the message use the same numbers.
- `actual["replicas"] = want` is the restore step. The desired state always overwrites the actual one, never the other way round.

### Demo 2: a reconcile loop over a whole system

A real system has many services, not one number. This loop compares two dictionaries, one for what Git declares and one for what runs. It finds services to create, update and delete, and fixes each. It runs three cycles, and at the end of cycle 2 someone changes the system by hand.

```python
desired = {"web": {"image": "shop:2.0", "replicas": 3},
           "api": {"image": "api:1.4", "replicas": 2},
           "cache": {"image": "redis:7", "replicas": 1}}

actual = {"web": {"image": "shop:1.9", "replicas": 3},
          "api": {"image": "api:1.4", "replicas": 1},
          "old-job": {"image": "job:0.1", "replicas": 1}}

def diff(desired, actual):
    changes = []
    for name in sorted(set(desired) | set(actual)):
        want, have = desired.get(name), actual.get(name)
        if want is None:
            changes.append(("delete", name, have, None))
        elif have is None:
            changes.append(("create", name, None, want))
        elif want != have:
            changes.append(("update", name, have, want))
    return changes

def apply(change, actual):
    kind, name, _, want = change
    if kind == "delete":
        del actual[name]
    else:
        actual[name] = dict(want)

for cycle in range(1, 4):
    changes = diff(desired, actual)
    print("cycle", cycle, "differences:", len(changes))
    for c in changes:
        print("  %-6s %-8s %s -> %s" % c)
        apply(c, actual)
    if cycle == 2:
        actual["api"]["replicas"] = 5
        print("  manual change: api replicas set to 5")
print("in sync:", actual == desired)
```

Output:

```text
cycle 1 differences: 4
  update api      {'image': 'api:1.4', 'replicas': 1} -> {'image': 'api:1.4', 'replicas': 2}
  create cache    None -> {'image': 'redis:7', 'replicas': 1}
  delete old-job  {'image': 'job:0.1', 'replicas': 1} -> None
  update web      {'image': 'shop:1.9', 'replicas': 3} -> {'image': 'shop:2.0', 'replicas': 3}
cycle 2 differences: 0
  manual change: api replicas set to 5
cycle 3 differences: 1
  update api      {'image': 'api:1.4', 'replicas': 5} -> {'image': 'api:1.4', 'replicas': 2}
in sync: True
```

**Reading the output**

- Cycle 1 finds four differences: the api has too few replicas, the cache is missing, a leftover job is running, and the web image is old. All four are fixed in that one cycle.
- Cycle 2 finds none, so the system is in sync.
- The manual change at the end of cycle 2 sets the api to 5 replicas. Cycle 3 finds that one difference and sets it back to 2, because Git says 2. This is configuration drift being detected and removed.
- A wrong value would be `in sync: False`, which would mean some difference was left behind.

**Line by line**

- `set(desired) | set(actual)` joins the names from both sides, so `diff` can find things to create, update and delete.
- `dict(want)` in `apply` copies the desired entry, so the two states never share one object. Without the copy, a later manual change would also edit the desired state and hide the drift.
- The loop is the whole idea: compare, act, repeat. ArgoCD and FluxCD run this loop continuously against a real cluster.

:::note Added for this site
The demos are a toy. A real controller reads the desired state from a Git repository and the actual state from the Kubernetes API, but the compare-act-repeat loop is the same. Nothing here was run against a real cluster.
:::

## Common mistakes

- **Fixing production by hand.** It feels faster, and the system looks fixed for a moment. The controller then reverts it to what Git says. Change the file in Git instead, and let the review and the pipeline carry it out.
- **Thinking GitOps is only "using Git".** Any team that stores code in Git is not doing GitOps. GitOps needs all four ideas: Git as the single source of truth, declarative configuration, version control and automated pipelines that apply approved changes.
- **Writing steps instead of the result.** Writing a script that starts three replicas one by one is imperative. The declarative file states `replicas: 3` and lets the tools reach it.
- **Believing a tool equals GitOps.** ArgoCD or Jenkins alone is not GitOps. The tools in each row of the tooling table work together around one source of truth.
- **Ignoring drift because the app still works.** A system with 2 replicas where Git says 3 may run fine today and fail under load tomorrow. Drift detection is a main reason to use GitOps.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Who coined the term GitOps, and in which year?</summary>

Alexis Richardson, co-founder and CEO of Weaveworks, in 2017, in a series of blogs.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does "Git as the single source of truth" mean?</summary>

Git holds the desired configuration, and it is the one place that decides what is correct. If the running system differs from Git, the system is wrong and is restored, not Git.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is declarative configuration? Give an example.</summary>

You specify what the desired result should be, not each step needed to reach it. Writing `replicas: 3` says "I want three replicas running", and the tools start them.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Git says 3 replicas and Kubernetes runs 2. What does a GitOps controller do, and what is the gap called?</summary>

It compares the desired state (3) with the actual state (2), finds the mismatch and brings the actual state back to 3. The gap between the actual environment and the approved configuration is configuration drift.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Give four reasons why GitOps is useful.</summary>

Changes are traceable, teams can review changes before deployment, rollbacks are easier because history exists in Git, and configuration drift can be detected.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Match each tool to its tooling type: Terraform, ArgoCD, Docker Hub, Helm, Jenkins, Kubernetes.</summary>

Terraform is infrastructure provisioning. ArgoCD is a continuous delivery tool. Docker Hub is a container registry. Helm is a configuration manager (charts specific to Kubernetes). Jenkins is a continuous integration tool. Kubernetes is container orchestration.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In demo 2, what would go wrong if `apply` stored `want` itself instead of `dict(want)`?</summary>

The actual and desired entries would then be the same object. The manual change in cycle 2 would edit the desired state as well, the two would still be equal, and the loop would report no difference. The drift would be hidden. The copy keeps the two states independent.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> How does GitOps differ from plain DevOps with CI/CD?</summary>

DevOps with CI/CD automates build, test and delivery. GitOps adds a rule about where the wanted state lives and who may change it: the wanted state is declared in Git, changes arrive by reviewed edits, and a controller keeps the running system equal to Git. It applies the DevOps practices (version control, collaboration, compliance, CI/CD) to infrastructure as well.

</details>

## Go deeper

- Alexis Richardson's 2017 blog series for the term (Weaveworks).
- "What is GitOps and How it Works", a recommended 10-minute video.
- Atlassian and GitLab pages on GitOps, for the two definitions above.
- The course material for the GitOps tooling table.

## Check yourself

- I can define GitOps and say who named it and when.
- I can explain the four key words in the definition with the three-replicas example.
- I can tell desired state from actual state and say what configuration drift is.
- I can give four reasons why GitOps is useful.
- I can name an example tool for each tooling type.
- I can read a reconcile loop and say what each cycle does.

## Where to go next

- Next: [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes), where the containers that GitOps deploys are explained.
- Previous: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).
- Related: the [course map](/docs/bits/api-driven-cloud-architecture/course-map) for the full order of chapters.
