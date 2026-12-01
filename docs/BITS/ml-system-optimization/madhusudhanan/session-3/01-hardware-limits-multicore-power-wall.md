---
id: bits-mlsom-s3-multicore
title: "Which hardware for which algorithm: multi-core CPUs and the power wall"
sidebar_label: "1 · Multi-core and the power wall"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-3/multicore-power-wall
description: "The three limits (compute, memory, communication), what a multi-core CPU is, why core counts replaced clock speed, and the cube law that makes many slow cores cheaper in power than one fast core."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A CPU stopped getting faster by raising its clock because power grows with the cube of the clock, so chips now gain speed by adding cores, and that only pays when the software is parallel.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Slides: the opening of the session deck `Ses-3.pptx` (16 slides, by Praveenkumar Gopagoni). The deck file holds only its first sixteen slides; the later slides (caches to resource management) were read from the text of a longer version of the same session deck.
- Every code block was run with Python 3 and numpy; every printed number is quoted from that run.
- The recording opens the hardware module; the course moves from hardware, to algorithms, and back to optimising both.
- Related notes of the other set: [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus).
:::

:::tip Before you start
- You should know speedup and Amdahl's law: see [Session 1](/docs/bits/mlso-madhusudhanan/session-1/before-you-start).
- You should know data-level and task-level parallelism: see [Session 2](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 25 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - name the three limits that every ML workload meets;
  - explain why clock speed stopped rising and cores multiplied;
  - use the cube law to compare one fast core with several slower cores;
  - say when extra cores stop paying.
:::

## In 30 seconds

- Every algorithm runs into three limits: how fast it can compute, how much memory it can hold, and how fast data can move.
- Everyday example: a restaurant kitchen with four cooks finishes four orders in the time one cook finishes one.
- Analogy: raising the clock is like asking one cook to chop faster; the knife gets hot and there is a limit. Hiring more cooks at a calm pace gives more food for less heat.
- The catch: four cooks only help when there are four independent orders.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Core | An independent processing unit inside a CPU | Each core can run a different application |
| Thread | The smallest unit of work a core runs | One core with two hyper-threads runs two |
| Clock frequency | Cycles per second the chip is driven at | 3 GHz is $3 \times 10^9$ cycles per second |
| Dynamic power | Power burned when the chip switches | Grows with the cube of the clock |
| Thermal management | Removing the heat the chip makes | Fans, heat sinks, liquid cooling |
| Throughput | Work finished per unit time | Four photos per 10 s |
| Power wall | The point where more clock gives too much heat | Reached at about 3 GHz |
| Heterogeneous cores | Different kinds of core on one chip | Neural core, low-power core, high-power core |

## The question the module starts from

- Given an application or algorithm, which hardware do I need?
  - Would a CPU do?
  - Would a GPU do?
  - Would a combination of GPU and CPU do?
- Three limits will be the challenges, and the course is about beating them:
  1. The compute limit.
  2. The memory limit.
  3. The communication limit.
- How each limit is attacked:
  - If communication is the bottleneck, how do I minimise it?
  - If memory is the bottleneck, how do I use the memory best?
  - If compute is the challenge, how do I build and distribute the algorithm?
- The course runs in this order: hardware first, then algorithms, then optimisation of both hardware and algorithms together.
- Session outline of the deck: multi-core CPUs (cores, caches, threads, pipelines, SIMD and MIMD), GPGPUs, CPU and GPU clusters, resource management.
- The big idea of the deck: data movement limits performance as much as arithmetic, so workloads run fast where their parallelism and memory traffic match the hardware.

## What a multi-core CPU is

- Today, when you buy a server or a high-end workstation, you look at how many cores it has.
- A multi-core CPU is a processor with two or more processing units, called cores, on a single chip.
- Inside the CPU, cores are organised so that each one works like a CPU of its own.
- "Independently" means each core can run a different application.
- Within a core there is again something called a thread; threads come up later in this chapter.
- The operating system schedules work across the available cores.
  - When more tasks are runnable than the CPU can run at once, they take turns.

### Core counts and their names

| Type | Physical cores | Example uses |
| --- | --- | --- |
| Dual-core | 2 | Browsing, office work, light multitasking (low-end laptops) |
| Quad-core | 4 | Programming, multimedia, general computing (decent laptops) |
| Hexa-core | 6 | Software development, content creation, data analysis |
| Octa-core | 8 | Video editing, virtualisation, scientific computing |
| Many-core | 16, 32, 64 and more | Cloud servers, large simulations, parallel ML workloads |

- Servers go much further: some have 96 cores, and these are not even high end; 192 cores also exist.
- Intel Xeon and hyper-threads:
  - each core can run two threads, so 96 cores give $96 \times 2 = 192$ threads;
  - Intel calls these hyper-threads.
- Each hardware component of this chip will be taken up one by one in the next chapters.

### What several cores give you

- Each core can run a separate application or task, which gives higher throughput.
- It is like having two laptops in one place.
- Better multitasking: a browser, a video call and a file download all make progress together.
- Faster responsiveness: you can scroll a document while a program compresses files.
- Better energy efficiency: a lot of hardware is built this way precisely to improve efficiency.
  - Several cores at moderate speed can use less energy for the same parallel job; the real figure depends on the processor and the workload.

### Worked example: four photos

- A program has four photos to resize, and each photo takes 10 seconds on one core.
- Dual-core: two cores resize two photos each, so the ideal time is $2 \times 10 = 20$ s.
- Quad-core: four cores resize one photo each, so the ideal time is 10 s.
- Single-core: one core does all four in sequence, 40 s.
- In words: with independent tasks the time shrinks with the number of cores, as long as there are enough tasks.
- Failure case: with only one photo, a quad-core machine still needs 10 s, and three cores sit idle.

## The clock hit a wall

- About ten years back, machines ran at 1 GHz or 800 MHz, and speed was the first thing you checked when buying a laptop or desktop.
  - A gigahertz is $10^9$ clock cycles per second.
- Then the clock reached a barrier at about 3 GHz, which is today's norm.
- As the frequency increases, energy consumption increases.
- More energy means a challenge in heat dissipation, also called thermal management.
- Power is dynamic: at rest there is little problem, but it climbs with activity.
- Approximately, power grows with the cube of the frequency.

$$
P_{\text{dyn}} = \alpha\, C\, V^{2} f \qquad\text{and, if } V \propto f:\qquad P \propto f^{3}
$$

- $\alpha$ is the activity factor, $C$ the switched capacitance, $V$ the supply voltage and $f$ the clock frequency.
- In words: raise the clock and the voltage has to rise with it, so power grows with the clock three times over.

### Worked example: a 20% slower clock

1. Relative clock: $0.8$.
2. Relative power: $0.8^{3} = 0.512$.
3. Saving: $1 - 0.512 = 0.488$, almost half.
- Dennard scaling had kept power density constant as transistors shrank; around 2005 the voltage stopped falling, which is why raising the clock started to cost so much.

### The other option: go horizontally

- Instead of one core at 1 GHz, use several cores at a lower clock: for example four 800 MHz cores.
- Mobile phones show this today: they advertise a neural core (extra multiply-accumulate units), low-power cores that run at lower frequency, and high-power cores that fire for intense work such as gaming or scientific simulation.
- The two cases, computed:

```python
photos = 4
seconds_per_photo = 10
for cores in (1, 2, 4):
    rounds = -(-photos // cores)
    print(f"{cores} core(s): {rounds * seconds_per_photo} s for {photos} photos")

for clock in (1.0, 0.8, 0.6):
    print(f"clock {clock:.1f} of full: power per core {clock ** 3:.3f}")

print()
print("cores  clock  throughput  total power")
for cores, clock in ((1, 1.0), (2, 0.8), (4, 0.6)):
    print(f"{cores:5d}  {clock:5.1f}  {cores * clock:10.2f}  {cores * clock ** 3:11.2f}")
```

**Reading the output**

- Photos: 40 s, 20 s, 10 s for one, two and four cores, as in the hand example.
- Power per core: $0.8^3 = 0.512$ and $0.6^3 = 0.216$.
- Same-power comparison:
  - one core at full clock gives throughput 1.00 for power 1.00;
  - two cores at $0.8$ give throughput 1.60 for power 1.02, roughly the same budget;
  - four cores at $0.6$ give throughput 2.40 for power 0.86, less than the budget.
- A wrong value would be a power that falls linearly: $0.8$ instead of $0.512$ would hide the whole benefit.

**Line by line**

- `-(-photos // cores)` is a ceiling division: the number of rounds needed.
- `clock ** 3` is the cube law; `cores * clock ** 3` assumes every core is busy.
- The table assumes fully parallel work; the next section removes that assumption.

<Infographic src="/img/bits-mlso-m/s3-power-same-budget.png" alt="Bar chart comparing relative throughput and relative dynamic power for 1 core at f, 2 cores at 0.8f and 4 cores at 0.6f" caption="Same power budget, more throughput: 1.00 throughput for 1.00 power, 1.60 for 1.02 and 2.40 for 0.86. Assumes V proportional to f and fully parallel work." />

## The second wall: Amdahl's law

- The clock is the first component; the second is Amdahl's law.
- After a certain stage you again may not see an advantage, unless each core has a specific task to do.
- Clock speed has already hit a power wall; we worry about cooling, and managing the thermals of GPUs is extremely challenging.

$$
S(P, N, r) = r \cdot \frac{1}{(1 - P) + P/N}
$$

- Here $P$ is the parallel fraction, $N$ the number of cores and $r$ the relative clock of each slower core.
- In words: slower cores multiply the Amdahl speedup by their clock ratio, so serial code pays twice.

### Worked example: P = 0.9, two cores at 0.8 clock

1. Amdahl speedup on two cores: $1/(0.1 + 0.9/2) = 1/0.55 = 1.818$.
2. Multiply by the clock ratio: $0.8 \times 1.818 = 1.455$.
3. A fully parallel program would have given $0.8 \times 2 = 1.6$.
- Multi-core pays only for parallel work.

```python
def amdahl(p, n):
    return 1 / ((1 - p) + p / n)

p = 0.9
one_fast = amdahl(p, 1)
two_slow = 0.8 * amdahl(p, 2)
print(f"one core at full clock: {one_fast:.2f}")
print(f"two cores at 0.8 clock: {two_slow:.3f}")
print(f"fully parallel work would give: {0.8 * 2:.2f}")

cores_per_chip = 48
chips = 2
threads_per_core = 2
total_cores = cores_per_chip * chips
print()
print("cores:", total_cores, "hardware threads:", total_cores * threads_per_core)
print("one chip, threads:", cores_per_chip * threads_per_core)
```

**Reading the output**

- One fast core: 1.00; two slow cores: 1.455, not 1.6.
- The 96-core, two-chip server: $48 \times 2 = 96$ cores and $96 \times 2 = 192$ hardware threads; one chip has 96 threads.
- If `two_slow` printed 1.6, the serial fraction would have been forgotten.

**Line by line**

- `0.8 * amdahl(p, 2)` applies the clock ratio after the Amdahl formula.
- `threads_per_core` is 2 only on chips with hyper-threading.

:::note Correction
- A gigahertz is $10^9$ cycles per second, not "$10^9$ clocks per cycle".
- Dropping the clock by 20% gives about 49% less power (0.512 of the original), usually rounded to "almost 50%".
:::

## Common mistakes

- Mistake: "More cores always means a faster program."
  - Why it feels right: the box says 96 cores.
  - Instead: check the parallel fraction; with $P = 0.9$ two slower cores gave 1.45 times, not 1.6.
- Mistake: "Power falls in proportion to the clock."
  - Why it feels right: a slower clock feels linearly cheaper.
  - Instead: power follows $f^3$; 20% slower is 49% less power.
- Mistake: "Cores and threads are the same."
  - Why it feels right: both appear in a core-count line.
  - Instead: a thread is a unit of work; 96 cores with hyper-threads give 192 threads.
- Mistake: "Only the compute limit matters."
  - Why it feels right: the clock is what is advertised.
  - Instead: memory and communication are the other two limits; the next chapters take them up.

## Practice questions

:::note Added for this site
The recording had no quiz; these questions were written for these notes.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the three limits the module sets out to beat.</summary>

- Compute, memory and communication.
- Each one has its own optimisation: distribute the algorithm, use memory better, minimise data movement.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A quad-core CPU resizes eight photos of 10 s each, ideally. How long does it take?</summary>

- Two rounds of four photos: $2 \times 10 = 20$ s.
- One core would need 80 s.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A core is slowed to 0.5 of its clock. What is its relative power?</summary>

- $0.5^3 = 0.125$, one eighth.
- Two such cores give throughput 1.0 for power 0.25.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does a program with $P = 0.9$ gain only 1.455 on two cores at 0.8 clock?</summary>

- The Amdahl speedup on two cores is 1.818.
- The clock ratio 0.8 multiplies it: 1.455.
- Serial code runs on slower hardware, so it hurts twice.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Four cores run at 0.6 of the clock. For which parallel fraction $P$ does this beat one core at full clock?</summary>

- Speedup is $0.6 \times 1/((1-P) + P/4)$; it must exceed 1.
- Set $(1-P) + P/4 < 0.6$, so $1 - 0.75P < 0.6$ and $P > 0.533$.
- Below $P \approx 0.53$ the single fast core wins.

</details>

## Go deeper

- Hennessy and Patterson, Computer Architecture: A Quantitative Approach, the course's second reference book (a course reference; not re-opened for these notes).
- Dennard scaling and the power wall are the topic of the deck's own references (not re-opened).
- See also the other set: [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus).

## Check yourself

- I can name the compute, memory and communication limits.
- I can explain why 96 cores with hyper-threads give 192 threads.
- I can compute the relative power of a slower clock with the cube law.
- I can say why two slower cores give 1.455, not 1.6, at $P = 0.9$.

## Where to go next

- Next: [Cores, caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
- Related: the overhead model of [Session 2](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
