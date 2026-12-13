---
id: bits-mlsom-s6-gradient-descent
title: "Gradient Descent and the Learning Rate"
sidebar_label: "4 · Gradient descent"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-6/gradient-descent-learning-rate
description: "The training objective, convex and non-convex losses, what a learning rate does to a step, the 2 over L rule, how many iterations a problem needs, and why a full gradient is heavy."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomLearningRateLab from '@site/src/components/viz/MlsomLearningRateLab';

**In one line.** Gradient descent walks downhill by a step that is the learning rate times the slope; the learning rate must stay below $2/L$, the number of iterations comes from the shape of the loss, and every iteration of the full version touches every sample.

:::tip Before you start
- Why a parallel step must be cheap compared with the step count: [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
- Reading time: about 35 minutes, plus 2 minutes to run the code. After this chapter you can:
  - write the gradient descent update and say when it converges, oscillates or diverges;
  - estimate the iterations needed from a condition number;
  - count the work of one full-gradient iteration.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 12 December 2026, with the deck `MLSO_Session_6.pptx`.
- Three code blocks were run with Python 3.9.6 and numpy 1.26.4. The lab was type-checked and checked against block 1.
- The recording's text for the learning-rate example is garbled; the deck's example ($J = \theta^{2}$) was used to restore it.
- There was no quiz.
:::

## In 30 seconds

- Training a model is finding the parameters with the lowest average error.
- Everyday example: walking down a hill in fog, feeling the slope under your feet. A small step is safe but slow. A huge step can carry you over to the other side of the valley.
- Analogy: the learning rate is the length of your stride.
- Result: below $2/L$ you reach the bottom. Above it you bounce further away each step.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Objective $J(\theta)$ | The average error over the training samples | Mean squared error |
| Gradient $\nabla J$ | The slope: the direction of steepest increase | $2\theta$ for $J = \theta^2$ |
| Learning rate $\eta$ | The step length multiplier | 0.1 |
| Convex | One valley only | Linear and logistic regression |
| Saddle point | Flat in one direction, curved in another | A mountain pass |
| Condition number $\kappa$ | Steepest curvature over shallowest | $\kappa = 1000$ |

## Training Is Optimisation

- Most neural networks are trained with gradient descent. The backpropagation algorithm is gradient descent.
- Common losses: squared error $(y - f)^2$ for regression, cross-entropy $-\log p_y$ for classification, and the hinge loss $\max(0, 1 - y f)$ for SVMs.
- Different versions have become popular: stochastic gradient descent, Adam and RMSprop, which have been very successful.
- The objective function is the average of the loss over the $N$ samples, where $N$ is the number of samples and $y$ is the output class label.

$$J(\theta) = \frac{1}{N} \sum_{i=1}^{N} L\big(f(x_i, \theta),\, y_i\big), \qquad \theta^{*} = \arg\min_{\theta} J(\theta)$$

- In words: $J$ is the average error of the model with parameters $\theta$, and $\theta^{*}$ is the parameter value that makes it smallest.
- For squared-error linear regression and for standard logistic regression, the objective is convex. Any local minimum is global.
- Neural networks generally do not have convex objectives. They have non-convex objectives.
  - They can have saddle points.
  - They can have flat regions.
  - They can have multiple minima.
- So with neural networks and gradient descent there is no guarantee of the global optimum.

<Infographic
  src="/img/bits-mlso-m/s6-descending-loss-curve.png"
  alt='A bowl-shaped loss curve with red points marching down the slope from the left towards the minimum, the steps shrinking as the curve flattens.'
  caption="Where to look: 1. each red point is one iterate. 2. steps shrink near the bottom where the slope flattens. 3. each step needs the gradient over all n samples."
/>

- How can this be parallelised? Before getting into that, understand the impact of the learning rate.

## The Learning Rate

- The learning rate can be as small as 0.0001, or smaller. It can be as large as 0.5 or 0.6.
- With a very low learning rate the updates are small, which leads to more iterations to converge.
- With a large learning rate the system oscillates.
- That is why newer algorithms such as Adam use an adaptive learning rate. They start with a high learning rate and then reduce it, so the system does not oscillate.

$$\theta_{t+1} = \theta_t - \eta\,\nabla J(\theta_t)$$

- In words: move the parameters against the slope by $\eta$ times the slope. $\nabla J$ is the computed gradient.

### Worked example, step by step

Take $J(\theta) = \theta^{2}$ and start at $\theta_0 = 1$. The gradient is $2\theta$, so each step multiplies $\theta$ by $(1 - 2\eta)$.

1. Learning rate $\eta = 0.1$. The factor is $1 - 0.2 = 0.8$.
2. After iteration 1 the value is $0.8$. After iteration 2 it is $0.64$. After iteration 3 it is $0.8 \times 0.64 = 0.512$.
3. The convergence is slow.
4. Increase the learning rate to 0.45. The factor is 0.1, and the value falls to 0.1, 0.01, 0.001: much faster.
5. At $\eta = 0.5$ the factor is 0 and gradient descent lands on the minimum in one step.
6. At $\eta = 0.95$ the factor is $-0.9$. The iterates flip sign each step but shrink: oscillation that still converges.
7. At $\eta = 1.05$ the factor is $-1.1$. Each overshoot is larger than the last: divergence.

$$\eta < \frac{2}{L}$$

- Why parallel computing cares: too small a $\eta$ wastes iterations, each paying an all-reduce, and a diverging $\eta$ wastes the whole run. In practice $\eta$ is tuned on a log grid, for example $10^{-4}$ to $10^{-1}$.
- In words: the learning rate must stay below 2 divided by $L$, where $L$ is the largest curvature of the problem. Even for a non-convex problem this is the golden rule. For $J = \theta^{2}$, $L = 2$, so $\eta < 1$.

```python
def run(eta, steps=5, theta=1.0):
    path = [theta]
    for _ in range(steps):
        theta = theta - eta * 2 * theta
        path.append(theta)
    return path


for eta in (0.1, 0.45, 0.5, 0.95, 1.05):
    p = run(eta)
    verdict = "converges" if abs(1 - 2 * eta) < 1 else "diverges"
    print(f"eta = {eta:<4} factor {1 - 2 * eta:+.2f}  theta after 1..5 steps: " + ", ".join(f"{v:.4f}" for v in p[1:]) + f"  {verdict}")
print("error factor 0.8 per step:", [round(0.8 ** t, 3) for t in range(1, 4)])
print("2 / L with L = 2 for J = theta^2:", 2 / 2)
```

Output:

```text
eta = 0.1  factor +0.80  theta after 1..5 steps: 0.8000, 0.6400, 0.5120, 0.4096, 0.3277  converges
eta = 0.45 factor +0.10  theta after 1..5 steps: 0.1000, 0.0100, 0.0010, 0.0001, 0.0000  converges
eta = 0.5  factor +0.00  theta after 1..5 steps: 0.0000, 0.0000, 0.0000, 0.0000, 0.0000  converges
eta = 0.95 factor -0.90  theta after 1..5 steps: -0.9000, 0.8100, -0.7290, 0.6561, -0.5905  converges
eta = 1.05 factor -1.10  theta after 1..5 steps: -1.1000, 1.2100, -1.3310, 1.4641, -1.6105  diverges
error factor 0.8 per step: [0.8, 0.64, 0.512]
2 / L with L = 2 for J = theta^2: 1.0
```

**Reading the output.**

- $\eta = 0.1$ gives 0.8, 0.64, 0.512, as worked by hand. $\eta = 0.45$ shrinks by 10 each step, and $\eta = 0.5$ lands on 0 at once.
- $\eta = 0.95$ alternates in sign but shrinks. $\eta = 1.05$ alternates and grows: it diverges.
- If a run grows while keeping the same sign, the cause is not the learning rate but the sign of the update.

**Line by line.**

- `theta - eta * 2 * theta` is the update with the gradient $2\theta$ written out.

<Infographic
  src="/img/bits-mlso-m/s6-four-learning-rates.png"
  alt='Log-scale plot of the absolute value of theta over 15 steps for four learning rates: 0.1 declines slowly, 0.45 plunges quickly, 0.95 declines very slowly with oscillation, and 1.05 rises.'
  caption="Where to look: 1. the steep dark line is eta 0.45, the fastest. 2. the two shallow lines (0.1 and 0.95) are slow. 3. the red line rises: divergence."
/>

<MlsomLearningRateLab />

**What each control does.**

- Play, Step and Reset: march the iterate down the parabola one step at a time.
- learning rate eta: 0.05 to 1.10. The readout shows the factor $1 - 2\eta$ and whether the run shrinks, oscillates or diverges.

**Try it yourself.**

1. With $\eta = 0.1$ press Step five times. The value is 0.328, as in the code: slow, steady progress.
2. Set $\eta = 0.5$ and Step once. The dot lands on the minimum at 0.
3. Set $\eta = 1.05$ and Play. The dots leap further out on alternate sides, and the readout says "diverges".

## Iterations to a Given Accuracy

- As the iterations increase, the accuracy systematically increases, and then it flattens out.
- Two models may have the same data set size, the same number of parameters and identical hardware, and still one converges faster than the other. Why?
- The cause is the geometry of the loss function.
- Gradient descent must use a learning rate that is safe for the steepest direction. Then progress in the flatter directions is very slow.

$$J(\theta_t) - J^{*} \le \Big(1 - \frac{\mu}{L}\Big)^{t}\,\big(J(\theta_0) - J^{*}\big), \qquad t \approx \kappa \ln\frac{1}{\varepsilon}, \quad \kappa = \frac{L}{\mu}$$

- In words: the error shrinks by a factor of $1 - 1/\kappa$ each iteration. $L$ is the largest curvature, $\mu$ the smallest, and $\kappa$ their ratio, the condition number.

### Worked example, step by step

1. $\kappa = 1000$ and the target accuracy $\varepsilon = 10^{-6}$.
2. $\ln(10^{6}) = 13.8$.
3. $t \approx 1000 \times 13.8 \approx 13{,}816$ iterations. That is the bound.
4. At 25 ms per iteration on 16 processors this takes $13{,}816 \times 0.025 = 345$ s.

<Infographic
  src="/img/bits-mlso-m/s6-error-vs-iterations.png"
  alt='Log-scale error ratio against iteration for condition numbers 10, 100 and 1000: three straight lines with steeper slopes for smaller condition numbers, the kappa 1000 line crossing 10 to the minus 6 near 14 thousand iterations.'
  caption="Where to look: 1. each line is a geometric decay, so it is straight on a log axis. 2. kappa 10 drops almost vertically. 3. kappa 1000 needs about 14 thousand iterations."
/>

```python
import math

eps = 1e-6
print(f"{'kappa':>6} {'bound k ln(1/eps)':>18} {'iterations needed':>18}")
for kappa in (1, 10, 100, 1000):
    L, mu = float(kappa), 1.0
    eta = 1 / L
    t, theta1, theta2 = 0, 1.0, 1.0
    j0 = 0.5 * (mu * theta1 ** 2 + L * theta2 ** 2)
    while 0.5 * (mu * theta1 ** 2 + L * theta2 ** 2) > eps * j0:
        theta1 -= eta * mu * theta1
        theta2 -= eta * L * theta2
        t += 1
    print(f"{kappa:>6} {kappa * math.log(1 / eps):>18,.0f} {t:>18,}")
print("at 25 ms per iteration, 13,816 iterations take", round(13816 * 0.025), "s")
```

Output:

```text
 kappa  bound k ln(1/eps)  iterations needed
     1                 14                  1
    10                138                 55
   100              1,382                458
  1000             13,816              3,452
at 25 ms per iteration, 13,816 iterations take 345 s
```

**Reading the output.**

- The bound grows with $\kappa$: 14, 138, 1,382 and 13,816. The actual count on this diagonal quadratic is 1, 55, 458 and 3,452.
- The bound is an upper bound, not an iteration count. The actual run needs about a quarter of it here.
- At $\kappa = 1$ one step with $\eta = 1/L$ lands on the minimum.
- The takeaway: parallel hardware shortens one iteration. Only scaling the features, which lowers $\kappa$, shortens the number of iterations.

**Line by line.**

- `eta = 1 / L` is the safe step for the steepest direction. The steepest coordinate then collapses in one step and the shallow one contracts by $1 - 1/\kappa$ each step.

<Infographic
  src="/img/bits-mlso-m/s6-gd-bowl-paths.png"
  alt='Four contour plots of the same elongated bowl with an orange path: a tiny step crawling, a good step, a step just below 2 over L zig-zagging but converging, and a step above 2 over L diverging with red lines flung across.'
  caption="Where to look: 1. the first panel crawls along the flat direction. 2. the third zig-zags but converges. 3. the fourth, beyond 2 over L, diverges."
/>

## Why Gradient Descent Is Computationally Heavy

- Full-batch gradient descent processes every example before each update. Every sample given for training is used.
- The error is computed. The gradient is computed. Then the parameters are updated.
- For a neural network every example needs a prediction, a loss calculation and back propagation.
- With millions of examples and billions of parameters, computing the gradient is extremely expensive.

$$\nabla J(\theta) = \frac{1}{n} \sum_{i=1}^{n} \nabla L_i(\theta), \qquad \nabla J = \frac{2}{n}\,X^{\top}(X\theta - y) \ \text{for linear regression}$$

- In words: the full gradient is the average of one gradient per sample. For linear regression $X$ is $n \times d$, so it is a matrix times a vector, twice.
- Like the support vector machine, at some point the cost becomes extremely high.
- Regular gradient descent may not be a win-win situation: with 1 million records, 1 million updates have to take place for each step.

### Worked example, step by step

1. $n = 10^{6}$ samples and $d = 10^{3}$ features.
2. $X\theta$ costs $2nd = 2 \times 10^{9}$ operations. $X^{\top} r$ costs another $2 \times 10^{9}$.
3. One iteration costs $4 \times 10^{9}$ operations.
4. 1,000 iterations cost $4 \times 10^{12}$.
5. For a neural network with forward cost $c_f$ and backward cost about $2c_f$ per sample, an iteration costs $n(c_f + c_b) \approx 3\,n\,c_f$.

```python
import numpy as np

rng = np.random.default_rng(0)
n, d = 2000, 8
x = rng.normal(size=(n, d))
theta_true = rng.normal(size=d)
y = x @ theta_true + 0.1 * rng.normal(size=n)
theta = rng.normal(size=d)


def loss(t):
    r = x @ t - y
    return (r @ r) / n


grad = (2 / n) * x.T @ (x @ theta - y)
numeric = np.array([(loss(theta + 1e-6 * e) - loss(theta - 1e-6 * e)) / 2e-6 for e in np.eye(d)])
print("analytic gradient equals numeric gradient:", bool(np.allclose(grad, numeric, atol=1e-5)))

for n_, d_ in [(10**6, 10**3)]:
    per_iter = 2 * n_ * d_ + 2 * n_ * d_
    print(f"n = {n_:,}, d = {d_:,}: {per_iter:.0e} operations per iteration, {1000 * per_iter:.0e} for 1,000 iterations")

theta = np.zeros(d)
eta = 0.1
for step in range(1, 51):
    theta -= eta * (2 / n) * x.T @ (x @ theta - y)
    if step in (1, 10, 50):
        print(f"step {step:>2}: loss {loss(theta):.5f}, distance to true weights {np.linalg.norm(theta - theta_true):.5f}")
```

Output:

```text
analytic gradient equals numeric gradient: True
n = 1,000,000, d = 1,000: 4e+09 operations per iteration, 4e+12 for 1,000 iterations
step  1: loss 2.23663, distance to true weights 1.51328
step 10: loss 0.05740, distance to true weights 0.22183
step 50: loss 0.00982, distance to true weights 0.00525
```

**Reading the output.**

- The analytic gradient $\frac{2}{n} X^{\top}(X\theta - y)$ matches the numerical gradient, so the formula is right.
- $4 \times 10^{9}$ operations per iteration and $4 \times 10^{12}$ for 1,000 iterations reproduce the worked example.
- Full-batch descent with $\eta = 0.1$ drops the loss from 2.24 to 0.057 in 10 steps and to 0.0098 in 50, a floor of about $0.1^{2} = 0.01$, the variance of the noise added to the targets.

**Line by line.**

- `np.allclose(grad, numeric, atol=1e-5)` compares the formula with a central finite difference, the standard way to check a gradient.


## Common mistakes

- **Raising the learning rate to go faster, past $2/L$.** It feels right because the first steps look faster. Past the limit the run diverges and the whole job is lost.
- **Adding GPUs to cure slow convergence.** More hardware shortens an iteration, not the number of iterations. Scale the features to lower $\kappa$.
- **Reading the bound as a count.** The bound $\kappa \ln(1/\varepsilon)$ was four times too high for the quadratic above.
- **Assuming the minimum found is global.** That holds for convex losses only. Neural networks can stop on a saddle or a local minimum.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> For $J = \theta^{2}$ with $\eta = 0.1$, what are $\theta_1$ to $\theta_3$ from $\theta_0 = 1$?</summary>

- The factor is $1 - 2 \times 0.1 = 0.8$.
- $\theta_1 = 0.8$, $\theta_2 = 0.64$, $\theta_3 = 0.512$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What happens to $J = \theta^2$ at $\eta = 1.05$?</summary>

- The factor is $-1.1$, with magnitude above 1, so every step overshoots further than the last. It diverges.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> State the golden rule for the learning rate.</summary>

- $\eta < 2/L$, where $L$ is the largest curvature of the loss.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> $\kappa = 1000$ and $\varepsilon = 10^{-6}$. How many iterations does the bound give, and how long at 25 ms each?</summary>

- $t \approx 1000 \times \ln(10^{6}) = 13{,}816$ iterations.
- $13{,}816 \times 0.025 \approx 345$ s.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why can two models with the same data, parameters and hardware converge at different speeds?</summary>

- The geometry of the loss differs. A very steep direction forces a small learning rate, which leaves the flatter directions slow.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> $n = 10^{6}$, $d = 10^{3}$. How many operations does one linear-regression gradient iteration cost?</summary>

- $X\theta$ costs $2nd = 2 \times 10^{9}$ and $X^{\top} r$ costs another $2 \times 10^{9}$.
- Total $4 \times 10^{9}$ operations per iteration.

</details>

## Go deeper

- Bottou, Curtis and Nocedal, "Optimization methods for large-scale machine learning", SIAM Review, 2018.

## Check yourself

- I can write the gradient descent update and the $2/L$ rule.
- I can say whether a given learning rate converges, oscillates or diverges.
- I can estimate iterations from the condition number.
- I can count the work of one full-gradient iteration.

## Where to go next

- Next: [Data-Parallel Gradients, All-Reduce and Synchronous SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
- Related: [SMO, caching and cascade](/docs/bits/mlso-madhusudhanan/session-6/smo-cache-cascade-features).
