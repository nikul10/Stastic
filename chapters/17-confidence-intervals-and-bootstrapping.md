# Chapter 17 · Confidence intervals and bootstrapping

## 1. Why it matters in AI

A support team uses a **classifier**, a program that assigns each new message to a category. A correct assignment sends the message to the right desk. Two candidate programs have been tested on separate random samples of messages. The team has checked the correct desk for every message.

| Program | Correct | Tested | Accuracy |
|:---|---:|---:|---:|
| A | 18 | 20 | 90% |
| B | 180 | 200 | 90% |

**Accuracy** is the fraction of assignments that are correct. The team wants to know whether each program can reliably route at least 80% of future messages correctly. Would you give the same recommendation for both programs?

A single number hides how much the result could move if another sample arrived. A **confidence interval** is a range calculated by a rule designed to include a fixed unknown quantity at a specified frequency over repeated samples. The **95% Wilson intervals** derived in this chapter are roughly **70% to 97%** for A and **85% to 93%** for B. It matters which messages the team sampled and whether it chose the programs before seeing these scores.

### A real example from machine translation

When people evaluate a translation program, a different collection of sentences could make the program look stronger or weaker. In [*Statistical Significance Tests for Machine Translation Evaluation*](https://aclanthology.org/W04-3250/) (2004), Philipp Koehn used **bootstrap resampling** to compare translation systems. The idea is to draw new collections from the available examples, allowing repeats, and recalculate the evaluation score. With two systems we can keep their translations of each sentence together.

This works even for a score whose uncertainty is hard to derive by hand. It also raises a practical question. If the test set contains eight recordings from each speaker, should we draw individual recordings or whole speakers? Our mini project will measure what happens under each choice.

> **Your goal.** Construct an interval, explain exactly what its percentage promises and test that promise in a simulation where you know the truth.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Decide what one observation represents

A **population** is the collection or process we want to describe. A **sampling unit** is one entity selected from that population. For now, independently select $n$ messages from the traffic the fixed program is expected to handle. Every message has the same chance of selection. A customer sending ten times as many messages contributes ten times as much traffic.

A **parameter** is a number describing the population. Let $p$ be the probability that the fixed program routes a randomly chosen message correctly. Before checking message $i$, write $X_i$ for its outcome. A correct routing gives 1 and an error gives 0. Write $x_i$ for the observed value.

Each $X_i$ is a **Bernoulli** variable with $\Pr(X_i=1)=p$ and $\Pr(X_i=0)=1-p$. We write $\Pr$ for probability. Suppose the trials are **independent and identically distributed** (iid). They share a distribution, and learning what happened on one trial gives no additional information about other trials at fixed $p$.

The random count $K=\sum_{i=1}^n X_i$ has a **binomial** distribution. The probability of $k$ successes is the probability of one order times the number of orders.

$$
\Pr_p(K=k)=\binom nk p^k(1-p)^{n-k},
\qquad \binom nk=\frac{n!}{k!(n-k)!}.
$$

The subscript $p$ specifies the true rate assumed in this calculation. Here $n!=1\cdot2\cdots n$ and $0!=1$. The count $k$ can run from 0 through $n$.

### From a rule to a number

A **statistic** is a calculation on a sample. An **estimator** is a statistic used to estimate a parameter. The sample average estimates $p$.

| Before seeing the sample | After observing program A |
|:---|:---|
| Outcomes $X_1,\ldots,X_n$ | A list of 18 ones and two zeros |
| Number correct $K$ | $k=18$ |
| Sample proportion $\widehat P=K/n$ | Estimate $\hat p=18/20=0.90$ |

This is the maximum likelihood rule from Chapter 15. Chapter 17 asks how far the random fraction might land from the fixed rate $p$.

<!-- page -->

### 2.2 Separate spread in the data from spread in an estimate

For numerical observations let $\mu=E[X_i]$ be their common **mean**, the probability-weighted average. Let $\sigma^2=E[(X_i-\mu)^2]$ be their **variance** and $\sigma$ its positive square root, the **standard deviation** (SD), assuming positive finite variance.

Write $\bar X=\sum_i X_i/n$ for the sample mean. By adding expectations and then using independence to add variances,

$$
\begin{aligned}
E[\bar X]&=\frac1n\sum_i E[X_i]=\frac{n\mu}n=\mu,\\
\operatorname{Var}(\bar X)
&=\frac1{n^2}\sum_i\operatorname{Var}(X_i)
=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n}.
\end{aligned}
$$

The **standard error** (SE) of an estimator is its standard deviation across repeated samples. Taking the square root gives $\operatorname{SE}(\bar X)=\sigma/\sqrt n$.

For example, a service might take a mean of 100 milliseconds (ms) to answer with an SD of 20 ms across requests. Across many independent samples of 25 requests each, the SD of the **sample averages** is $20/\sqrt{25}=4$ ms. Individual responses still have SD 20 ms.

### What if we do not know the spread?

For $n\ge2$, use the sample variance and its square root,

$$
S^2=\frac{\sum_i(X_i-\bar X)^2}{n-1},\qquad S=\sqrt{S^2}.
$$

Chapter 14 showed that $E[S^2]=\sigma^2$. After observing the data, use lowercase $s$ for the measured SD. A common estimate of the SE of the mean is $s/\sqrt n$.

For a Bernoulli outcome $X_i^2=X_i$, so $E[X_i^2]=p$ and $\operatorname{Var}(X_i)=p-p^2=p(1-p)$. The true SE of the fraction correct is therefore $\sqrt{p(1-p)/n}$. The unknown quantity $p$ occurs inside this formula as well as in the question we want to answer.

<!-- page -->

### 2.3 Read a probability cutoff

The **cumulative distribution function** (CDF) of a random variable $V$ is $F(t)=\Pr(V\le t)$. For $0<q<1$, its **$q$ quantile** is the smallest cutoff $t$ at which $F(t)$ reaches or exceeds $q$. A 95th percentile is a 0.95 quantile. The median is a 0.5 quantile.

A **standard normal** variable $Z$ has a Gaussian distribution with mean zero and variance one. Write $\Phi(z)=\Pr(Z\le z)$ for its CDF. The area under its density to the left of $z$ gives this probability. Write $z_q=\Phi^{-1}(q)$ for the input with area $q$ to its left. The superscript $-1$ here means to work backward from an area to a cutoff.

| $q$ | 0.025 | 0.05 | 0.50 | 0.95 | 0.975 | 0.995 |
|:---|---:|---:|---:|---:|---:|---:|
| $z_q$ | $-1.960$ | $-1.645$ | 0 | 1.645 | 1.960 | 2.576 |

By symmetry, the probability below $-1.96$ is the same as the probability above $1.96$. The middle area is approximately $0.975-0.025=0.95$. We use tables or software to obtain these cutoffs.

### Quantiles of a short list

For a list of $B$ equally weighted values, sort from smallest to largest. At rank $j$, counting from 1, at least $j/B$ of the list is at or below that value. The first rank whose fraction reaches or exceeds $q$ is

$$
j=\lceil Bq\rceil .
$$

The **ceiling** $\lceil u\rceil$ is the smallest integer at least $u$. For example, the sorted list $[2,2,4,6,9]$ has 0.75 quantile at rank $\lceil5(0.75)\rceil=4$, giving 6. Its 0.2 quantile is 2.

With ties, the CDF may jump past the desired area. We use this rank rule for all empirical quantiles in the chapter. Some software interpolates, meaning it returns a number between two neighboring values. Small samples make the difference visible.

<!-- page -->

### 2.4 What the central limit theorem gives us

To **standardize** a statistic, subtract its mean and divide by its standard deviation. Standardizing the sample mean gives

$$
Z_n=\frac{\bar X-\mu}{\sigma/\sqrt n}.
$$

The numerator and denominator have the same units, so $Z_n$ counts how many standard errors the sample mean lies above or below $\mu$. For instance, $\bar x=106$ ms with $\mu=100$ ms and SE 4 ms gives $(106-100)/4=1.5$.

**Exact Gaussian case.** Write $\mathcal N(\mu,\sigma^2)$ for a Gaussian with mean $\mu$ and variance $\sigma^2$. Chapter 12 showed that a weighted sum of independent Gaussian variables is Gaussian. If $X_i$ are iid Gaussian, then $\bar X\sim\mathcal N(\mu,\sigma^2/n)$, where $\sim$ means “has distribution.” Thus $Z_n$ is standard normal at every sample size.

**Large-sample approximation.** For iid observations with finite mean and positive finite variance, the central limit theorem (CLT) from Chapter 13 gives

$$
\Pr(Z_n\le t)\ \longrightarrow\ \Phi(t)
\quad\text{as }n\longrightarrow\infty
$$

for each fixed real cutoff $t$. The arrow means that the left side approaches the right side. How fast this happens depends on the population.

### A useful warning from rare errors

Imagine a model that makes an error independently with probability 0.01 on each request. For $n=50$ requests, the probability of seeing no errors is

$$
(1-0.01)^{50}=0.99^{50}\approx0.605 .
$$

The observed error rate equals zero in more than half of such samples. A continuous bell curve cannot put that much probability on one point. A sample of 50 can be large for one purpose and quite small for another.

> **Before using a normal cutoff.** Identify the statistic that should look Gaussian across repeated samples. Check the number of independent units and whether rare outcomes dominate the statistic. The CLT alone gives no universal sample size at which an interval becomes accurate.

<!-- page -->

## 3. Intuition in plain English

### 3.1 A fixed peg and a moving loop

Imagine a peg fixed to a wall behind a curtain. A measuring device gives a noisy estimate of its position. Each time you measure, you hang a loop of string centered at the reading. The loop catches the peg if it reaches far enough on both sides. You can make a loop that almost never misses by making it enormous, but that tells you very little about the peg's position.

In the simulation below, the peg is the true mean response time of 100 ms. Each row uses a fresh sample of 25 independent Gaussian measurements with SD 20 ms. Draw a horizontal interval extending about 7.84 ms to each side of the sample mean. We will derive that distance in Section 5.

![Each marker is a new sample mean. An interval succeeds when it crosses the blue line at the fixed mean. Rows 15 and 17 show the two ways an interval can miss.](figures/ch17-coverage.svg)

The first sample averaged 103.10 ms. Its interval from 95.26 to 110.94 ms contains 100. Row 15 ends at 97.91 ms, too low. Row 17 starts at 102.41 ms, too high.

The fraction of intervals that contain the true value measures **coverage** in this collection. Here it is $18/20=90\%$. We chose this illustrative run to show both kinds of miss. A rule with 95% long-run coverage can miss more than once in 20 attempts. Later we will check it with many fresh samples.

<!-- page -->

### 3.2 One sample and a bag of tickets

The first picture assumes access to a supply of fresh measurements. What if the service team has only one sample? Suppose three jobs took 2, 4 and 9 seconds. Their average is $(2+4+9)/3=5$ seconds.

Write each time on a ticket. Put all three in a bag. Draw one, copy its value and return it to the bag. Mix and draw again until you have three values. This is sampling **with replacement**. Each ticket remains available on every draw. The three copied values form a **bootstrap sample**, also called a **resample**.

![Three possible draws from the same bag. The first repeats 2 and omits 4. The second repeats 4 and omits 2. The last draws the 9 three times.](figures/ch17-redraw.svg)

Recalculate the mean after every resample. The resulting numbers, such as $13/3$, $17/3$ and 9, are **bootstrap replicates** of the mean. Their spread tells us how the sample mean would vary if the bag described the population.

Why return each ticket? Drawing all three without replacement only changes their order. Every mean would equal 5. Replacing the ticket allows the number of times a slow job appears to vary.

**Where the analogy breaks.** A bag containing only these tickets cannot generate a 60-second outage. If rare outages drive the real average, the bag may be a poor substitute for the service. We use three tickets to make every possible resample countable by hand.

<!-- page -->

### 3.3 There are two different repetitions

The word “repeat” can easily hide what we are doing. Imagine a teacher with a simulator and a student with one dataset.

**The student builds an interval.** The student receives one sample, puts its observations in a bag, draws many resamples and turns their statistics into two endpoints. The bag stays fixed. The student never sees the true population mean.

**The teacher checks the method.** The teacher knows the population because they programmed the simulator. They generate a fresh dataset for each student. Each student starts with a different bag and builds one interval. Now the teacher counts how many of those intervals contain the known truth.

| Question | What stays fixed? | What is drawn again? |
|:---|:---|:---|
| How variable is my bootstrap statistic? | This observed dataset | Samples from its bag |
| How often does my procedure cover? | The generating population and method | Entire new datasets |
| How wide is this interval? | Its two endpoints | Nothing |

We will call the number of resamples per dataset $B$ and the number of fresh datasets $R$. If the teacher makes $R=1{,}000$ datasets and each student draws $B=2{,}000$ resamples, the work involves two million resamples but only **1,000 intervals** for checking coverage.

### Three ways to spend a budget

- Increase the original sample size $n$ to collect information about the population.
- Increase $B$ to make the endpoints computed from one bag less sensitive to random draws from that bag.
- Increase $R$ to measure the procedure's coverage more precisely in a simulation.

If every original ticket says “correct,” every resampled fraction correct will equal 1. Taking $B$ from 1,000 to a million cannot introduce a missing error. A larger original test set might.

> **A useful diagnostic.** For each loop in a program, point to the line that creates its data. Ask whether those observations come from the population model or from the current bag. That distinction determines what the output can tell you.

<!-- page -->

## 4. Formal definitions

### 4.1 An interval is a rule applied to random data

Let $\theta$ (theta) denote the fixed quantity we want to learn, for example a mean time $\mu$ or accuracy $p$. Write $X=(X_1,\ldots,X_n)$ for the random sample and $x$ for its realized values. A **two-sided interval procedure** calculates a lower endpoint $L(X)$ and an upper endpoint $U(X)$ with $L(X)\le U(X)$.

$$
C(X)=[L(X),U(X)] .
$$

Square brackets include both ends. For an observed dataset $x$, the reported interval is $C(x)=[L(x),U(x)]$. Its **width** is $U(x)-L(x)$. For an interval written as estimate $\pm h$, $h$ is the **margin of error**, or half-width. An interval can also be asymmetric about the estimate.

The **coverage probability** is the probability that the rule catches the target when the entire sampling and analysis procedure is repeated.

$$
c(\theta)=\Pr_\theta\{\theta\in C(X)\}
=\Pr_\theta\{L(X)\le\theta\le U(X)\}.
$$

The symbol $\in$ means “belongs to.” The subscript fixes the true parameter value while the sample varies. When other population features affect coverage, such as the shape of waiting times, we must specify those too. If the method uses random resampling, its randomness is part of the full procedure.

### The number on the label

Choose a desired **confidence level** $1-\alpha$, where $0<\alpha<1$ is the allowed total miss probability. At 95% confidence, $1-\alpha=0.95$ and $\alpha=0.05$. This advertised target is called the **nominal** level.

A guarantee of at least 95% coverage requires $c(\theta)\ge0.95$ for every population covered by its assumptions. A procedure with exactly 95% coverage has equality. An **approximate** 95% interval aims for coverage near the target under suitable conditions. Its actual performance can be lower or higher.

An interval that always reports $[0,1]$ for accuracy covers every possible accuracy. It also rules out nothing. We care about both coverage and width.

<!-- page -->

### 4.2 What the 95% statement means

Before the sample arrives, the two endpoints are random. The parameter is fixed. For a procedure with exact 95% coverage, a fresh sample gives a 95% chance that its interval contains the target.

After collecting the data and completing any resampling, we have two numbers. Suppose the interval for a mean is $[95.26,110.94]$ ms. If the true mean is 100 ms, this particular interval covers it. If the true mean is 115 ms, it misses. The long-run coverage calculation does not put a probability distribution on those two possible means.

### Compare three different intervals

| Name | What should lie inside? | Where does the probability come from? |
|:---|:---|:---|
| Confidence interval | Fixed population parameter | Repetition of the sampling rule |
| Bayesian credible interval | Parameter treated as uncertain given the data | Posterior distribution from a prior and likelihood |
| Prediction interval | A future observation | Variation in future outcomes and uncertainty in prediction |

Chapter 16 supplies the ingredients for a **credible interval**. For a continuous parameter with posterior density $f(\theta\mid x)$, endpoints $a,b$ enclose 95% posterior probability if

$$
\Pr(a\le\Theta\le b\mid x)=\int_a^b f(t\mid x)\,dt=0.95.
$$

Here $\Theta$ stands for the uncertain parameter in the Bayesian model. The integral is the area under the posterior curve between $a$ and $b$. A particular confidence interval and credible interval can even share endpoints while relying on different probability statements.

### Keep the target in the sentence

A **prediction interval** for the next response time must allow for the variability of individual requests. The mean of a large sample can be estimated to within a fraction of a millisecond while single requests still vary by tens of milliseconds. Section 5 will derive both widths under a Gaussian model.

> **A defensible report.** “The estimated mean response time was 103.10 ms. Our 95% confidence interval for the population mean was 95.26 to 110.94 ms, assuming independent Gaussian times with known SD 20 ms.” The report identifies the target, the method's level and the conditions behind it.

<!-- page -->

### 4.3 Tools for constructing intervals

A **pivot** is a quantity built from observations and the unknown parameter whose distribution is known and does not depend on unknown parameters. Under the iid Gaussian model with known $\sigma$, $(\bar X-\mu)/(\sigma/\sqrt n)$ has the same standard normal distribution for every $\mu$. It is a pivot. We can put cutoffs around it and rearrange the inequalities to isolate $\mu$.

A **critical value** is a cutoff chosen to leave a specified amount of probability beyond it. In a symmetric, two-sided 95% interval we allocate $0.05/2=0.025$ to each **tail**, the region beyond a cutoff. A **one-sided upper bound** instead aims to satisfy $\Pr_\theta(\theta\le U(X))\ge1-\alpha$, placing the whole miss allowance on one side.

### Two reference distributions

To handle an unknown SD we need two more distributions. Let $Z_0,Z_1,\ldots,Z_\nu$ be independent standard normal variables. The symbol $\nu$ (nu) here counts a positive integer number of independent squared inputs, called **degrees of freedom**.

The **chi-square distribution** with $\nu$ degrees of freedom, written $\chi^2_\nu$, describes

$$
V=Z_1^2+\cdots+Z_\nu^2 .
$$

**Student's $t$ distribution** with $\nu$ degrees of freedom is the distribution of the ratio

$$
T=\frac{Z_0}{\sqrt{V/\nu}} .
$$

The numerator and denominator are independent. The denominator can be small, allowing large values of $|T|$. We write $t_{\nu,q}$ for the $q$ quantile. Some useful two-sided 95% cutoffs are

| Degrees of freedom $\nu$ | 2 | 4 | 9 | 19 | 49 |
|:---|---:|---:|---:|---:|---:|
| $t_{\nu,0.975}$ | 4.303 | 2.776 | 2.262 | 2.093 | 2.010 |

All exceed the standard normal cutoff 1.960. We will show why estimating the SD from $n$ independent Gaussian measurements leads to precisely this ratio with $\nu=n-1$.

<!-- page -->

### 4.4 Define the bootstrap distribution

Let $F$ denote the true distribution of one observation. Use $F(t)$ for its cumulative probability up to $t$. The **empirical distribution** $F_n$ assigns mass $1/n$ to each observed record. If several records have the same value, their masses add. Its CDF is

$$
F_n(t)=\frac1n\sum_{i=1}^n \mathbf 1\{x_i\le t\}.
$$

An **indicator** $\mathbf 1\{\text{condition}\}$ equals 1 if its condition holds and 0 otherwise. For the data $[2,4,9]$, the empirical CDF at 5 is $2/3$ because two observations are at most 5.

A **nonparametric bootstrap** replaces the unknown distribution by the empirical one. For iid data it generates a resample $X_1^*,\ldots,X_n^*$ by drawing $n$ times independently from $F_n$. Equivalently, draw indices $I_1,\ldots,I_n$ independently and uniformly from $1,\ldots,n$ and take $X_j^*=x_{I_j}$. The superscript star means resampled.

If the original statistic is $\hat\theta=T(x_1,\ldots,x_n)$, calculate it again on every resample.

$$
T^*=T(X_1^*,\ldots,X_n^*) .
$$

We use $\Pr_*$, $E_*$ and $\operatorname{Var}_*$ for probability, mean and variance over resampling **conditional on this original dataset**. The distribution of $T^*$ under those draws is its bootstrap distribution. We can sometimes compute it exactly. More often we approximate it using $B$ independent replicates $T_1^*,\ldots,T_B^*$.

### Another way to make new samples

A **parametric bootstrap** first fits a specified probability model to the observations. Each resample comes from that fitted model. For example, fit a Gaussian time model and draw fresh Gaussian times using the estimated mean and SD. This can produce values beyond the original range, at the cost of trusting the model shape.

Both approaches need a sampling mechanism that resembles the real study. Resampling separate messages is appropriate only if they behave like independent units. Speaker groups, repeated customers and ordered time series need additional care.

<!-- page -->

### 4.5 The approximation the bootstrap needs

Suppose the ordinary sample statistic $\widehat\theta=T(X)$ estimates a population parameter $\theta$, and the same calculation applied to the empirical distribution gives $\hat\theta=T(x)$. Our aim is to approximate the distribution of the unknown sampling error $\widehat\theta-\theta$. Inside the bootstrap world, the corresponding error is $T^*-\hat\theta$.

| Role | Population experiment | Bootstrap experiment |
|:---|:---|:---|
| Source | Unknown population $F$ | Observed bag $F_n$ |
| Target | $\theta$ | $\hat\theta$ |
| Sample | Fresh observations $X$ | Resample $X^*$ |
| Estimate | $\widehat\theta$ | $T^*$ |
| Error | $\widehat\theta-\theta$ | $T^*-\hat\theta$ |

For many statistics, such as an iid mean with finite positive variance, errors have a typical size proportional to $1/\sqrt n$. We compare the two distributions at the same scale. At a cutoff $t$ the approximation is

$$
\Pr_*\{\sqrt n(T^*-\hat\theta)\le t\}
\ \approx\
\Pr_F\{\sqrt n(\widehat\theta-\theta)\le t\}.
$$

The subscript $F$ refers to new samples from the actual population. The factor $\sqrt n$ keeps the errors from simply collapsing toward zero as $n$ grows. Multiplying both errors by that common positive number leaves their ordering unchanged.

### Two ways this can fail

**The bag misses important outcomes.** In the 50-request example from Section 2.4, an error-free sample is common. Its resamples contain no errors, even though new samples from the real population can contain several.

**The statistic depends on an extreme.** Suppose we use the largest observation to estimate an unknown upper endpoint, as in Chapter 15. The resampled maximum can never exceed the observed maximum. We will calculate the consequence of this restriction.

> **Check the premise.** A large $B$ approximates the resampling distribution accurately. Whether that distribution represents the population experiment depends on the original sample, the statistic and the way we draw new samples.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Choose the middle area

Start with independent Gaussian observations $X_i\sim\mathcal N(\mu,\sigma^2)$ and known $\sigma>0$. We want a two-sided interval for $\mu$ that misses with probability $\alpha$. For symmetry, allow $\alpha/2$ probability of a miss on either side.

The standardized mean $Z=(\bar X-\mu)/(\sigma/\sqrt n)$ has the standard normal distribution. Choose the upper cutoff $z=z_{1-\alpha/2}$. Then $\Pr(Z\le z)=1-\alpha/2$. The normal curve is symmetric about zero, so $\Pr(Z<-z)=\alpha/2$. Subtract the lower tail from everything up to the upper cutoff.

$$
\Pr(-z\le Z\le z)=1-\frac{\alpha}{2}-\frac{\alpha}{2}=1-\alpha.
$$

![The two shaded tails each contain 2.5% of the area. Keeping the middle 95% puts the positive cutoff at the 97.5th percentile.](figures/ch17-tails.svg)

For 95% confidence, $1-\alpha/2=1-0.05/2=0.975$. This gives $z=1.95996398\ldots$, usually rounded to 1.96. The area calculation uses the unrounded cutoff.

**Why not use the 95th percentile?** The positive cutoff 1.645 leaves 5% above it. Reflecting it to the left also leaves 5% below the lower cutoff. The two-sided middle area would then be $1-0.05-0.05=0.90$.

<!-- page -->

### 5.2 Turn a probability statement into endpoints

Let $e=\sigma/\sqrt n>0$. Substitute the standardized mean into the event from Section 5.1. Multiply all three parts by the positive number $e$.

$$
-z\le\frac{\bar X-\mu}{e}\le z
\quad\Longleftrightarrow\quad
-ze\le\bar X-\mu\le ze .
$$

The symbol $\Longleftrightarrow$ means that either statement implies the other. We want the unknown mean in the middle. Work on the two inequalities separately.

**Left part.** Add $\mu$ to both sides and then add $ze$.

$$
-ze\le\bar X-\mu
\ \Longleftrightarrow\ \mu-ze\le\bar X
\ \Longleftrightarrow\ \mu\le\bar X+ze .
$$

**Right part.** Add $\mu$ to both sides and subtract $ze$.

$$
\bar X-\mu\le ze
\ \Longleftrightarrow\ \bar X\le ze+\mu
\ \Longleftrightarrow\ \bar X-ze\le\mu .
$$

Combining both parts leaves precisely the same event as before. Its probability is therefore unchanged.

$$
\Pr_\mu\left(\bar X-z\frac{\sigma}{\sqrt n}
\le \mu\le
\bar X+z\frac{\sigma}{\sqrt n}\right)=1-\alpha .
$$

Once the sample arrives, the two-sided **$z$ interval** becomes

$$
\boxed{\left[\bar x-z\frac{\sigma}{\sqrt n},\
             \bar x+z\frac{\sigma}{\sqrt n}\right]} .
$$

For Figure 1 the SE is $20/\sqrt{25}=4$ ms. The half-width is $1.959964(4)=7.839856$ ms. No knowledge of the true mean is needed to construct the endpoints. We used 100 ms only to generate the data and to check coverage.

For non-Gaussian iid data with finite positive variance, using the CLT at the first step makes this an approximation. The rest of the algebra is unchanged.

<!-- page -->

### 5.3 Plan the sample size before collecting data

Suppose we can afford a margin of error no larger than $h>0$ in the known-SD interval. The half-width is $z\sigma/\sqrt n$. To choose $n$, multiply by $\sqrt n$, divide by $h$ and square both positive sides.

$$
\begin{aligned}
\frac{z\sigma}{\sqrt n}\le h
&\Longleftrightarrow z\sigma\le h\sqrt n\\
&\Longleftrightarrow \frac{z\sigma}{h}\le\sqrt n\\
&\Longleftrightarrow \left(\frac{z\sigma}{h}\right)^2\le n.
\end{aligned}
$$

The smallest whole number satisfying the inequality is

$$
n_{\min}=\left\lceil\left(\frac{z\sigma}{h}\right)^2\right\rceil .
$$

If a project specifies **full width** $w$, substitute $h=w/2$. If it halves the desired margin, the required sample size before rounding multiplies by $2^2=4$.

### What buying more data achieves

For the service with known SD 20 ms, use the 95% cutoff 1.96.

| Independent requests | SE in ms | Half-width in ms | Full width in ms |
|---:|---:|---:|---:|
| 25 | 4 | 7.84 | 15.68 |
| 100 | 2 | 3.92 | 7.84 |
| 400 | 1 | 1.96 | 3.92 |

A request for full width 10 ms means $h=5$ ms. The calculation gives $(1.96\cdot20/5)^2=7.84^2=61.4656$, so collect at least 62 independent requests under these assumptions.

A higher confidence level increases $z$. At fixed $n$ it widens the interval. Increasing $n$ at fixed confidence narrows it. Neither change repairs a study that systematically omits certain requests.

> **Planning caveat.** If the SD is a guess from a pilot study, the calculation gives a design target. A later interval using the actual sample SD has a random width that can exceed the planned width.

<!-- page -->

### 5.4 Why a Gaussian sample mean is independent of its spread

We want to replace the unknown $\sigma$ by $S$. To find the new distribution exactly, we need a property special to Gaussian samples. We will separate the average and the differences using only pairs of numbers.

The **covariance** of variables $A,B$ is $E[(A-E[A])(B-E[B])]$. For independent variables it is zero. Chapter 12 showed that for **jointly Gaussian** variables, meaning every weighted sum is Gaussian or constant, zero covariance also implies independence. This reverse implication can fail for other distributions.

Let $U,V$ be independent standard normals. Take fixed numbers $a,b$ satisfying $a^2+b^2=1$. Define a new pair

$$
M=aU+bV,\qquad D=bU-aV.
$$

Each has mean zero. The variances are $a^2+b^2=1$ and $b^2+a^2=1$. To find the covariance, expand the product. Use $E[U^2]=E[V^2]=1$ and $E[UV]=0$.

$$
\begin{aligned}
E[MD]&=E[abU^2-a^2UV+b^2UV-abV^2]\\
&=ab-0+0-ab=0.
\end{aligned}
$$

Every weighted sum of $M,D$ is a weighted sum of the original independent normals. They are jointly Gaussian. Therefore $M$ and $D$ are independent standard normals. Their squares obey one more useful identity.

$$
\begin{aligned}
M^2+D^2
&=a^2U^2+2abUV+b^2V^2\\
&\quad+b^2U^2-2abUV+a^2V^2\\
&=(a^2+b^2)(U^2+V^2)=U^2+V^2.
\end{aligned}
$$

For $a=b=1/\sqrt2$, $M=(U+V)/\sqrt2$ carries their average and $D=(U-V)/\sqrt2$ carries their difference. The sum of squares is preserved. We will apply the same calculation repeatedly, each time bringing in one more observation.

<!-- page -->

### 5.5 Separate one average and $n-1$ independent differences

For the proof, let $Z_i=(X_i-\mu)/\sigma$ be independent standard normals. Begin with $M_1=Z_1$. At stage $j$, suppose the standardized running mean is $M_j=(Z_1+\cdots+Z_j)/\sqrt j$. The next observation $Z_{j+1}$ is independent of all earlier ones.

Apply Section 5.4 with $U=M_j$, $V=Z_{j+1}$ and

$$
a=\sqrt{\frac{j}{j+1}},\qquad b=\frac1{\sqrt{j+1}}.
$$

Indeed $a^2+b^2=(j+1)/(j+1)=1$. The new standardized mean and difference are

$$
\begin{aligned}
M_{j+1}
&=\sqrt{\frac{j}{j+1}}\frac{Z_1+\cdots+Z_j}{\sqrt j}
+\frac{Z_{j+1}}{\sqrt{j+1}}\\
&=\frac{Z_1+\cdots+Z_j+Z_{j+1}}{\sqrt{j+1}},\\
D_j&=\frac{M_j}{\sqrt{j+1}}-\sqrt{\frac{j}{j+1}}Z_{j+1}.
\end{aligned}
$$

At the first step $M_2,D_1$ are independent standard normals. At each later step, the pair $(M_j,Z_{j+1})$ is independent of the earlier stored differences. Calculating two new numbers from just this pair preserves that independence. Section 5.4 also proves the two new numbers are independent of each other. Thus we finish with independent $M_n,D_1,\ldots,D_{n-1}$.

At each step $M_j^2+Z_{j+1}^2=M_{j+1}^2+D_j^2$. Start with $Z_1^2=M_1^2$ and replace one pair at a time.

$$
\begin{aligned}
Z_1^2+Z_2^2&=M_2^2+D_1^2,\\
Z_1^2+Z_2^2+Z_3^2&=M_3^2+D_2^2+D_1^2,\\
\sum_{i=1}^n Z_i^2&=M_n^2+\sum_{j=1}^{n-1}D_j^2 .
\end{aligned}
$$

One independent number carries the average. The other $n-1$ will account for the spread about that average.

<!-- page -->

### 5.6 Derive Student's $t$ interval

Write $\bar Z=\sum_i Z_i/n$. Then $M_n=\sqrt n\,\bar Z=\sqrt n(\bar X-\mu)/\sigma$. Expand the sum of squared deviations about $\bar Z$ and use $\sum_i Z_i=n\bar Z$.

$$
\begin{aligned}
\sum_i (Z_i-\bar Z)^2
&=\sum_i Z_i^2-2\bar Z\sum_i Z_i+n\bar Z^2\\
&=\sum_i Z_i^2-n\bar Z^2
=\sum_i Z_i^2-M_n^2=\sum_{j=1}^{n-1}D_j^2.
\end{aligned}
$$

Since $Z_i-\bar Z=(X_i-\bar X)/\sigma$, the same sum equals

$$
\frac{\sum_i(X_i-\bar X)^2}{\sigma^2}
=\frac{(n-1)S^2}{\sigma^2}=V .
$$

Thus $V$ has the $\chi^2_{n-1}$ distribution and is independent of $M_n$. Now substitute into the definition of Student's $t$ variable.

$$
\begin{aligned}
T&=\frac{M_n}{\sqrt{V/(n-1)}}
=\frac{(\bar X-\mu)/(\sigma/\sqrt n)}{\sqrt{S^2/\sigma^2}}\\
&=\frac{\bar X-\mu}{\sigma/\sqrt n}\frac{\sigma}{S}
=\frac{\bar X-\mu}{S/\sqrt n}.
\end{aligned}
$$

For iid Gaussian observations with positive variance and $n\ge2$, $S$ is positive with probability one. The ratio has a symmetric $t$ distribution with $n-1$ degrees of freedom. Let $c=t_{n-1,1-\alpha/2}$. Then $\Pr(-c\le T\le c)=1-\alpha$. Multiply by $S/\sqrt n$ and rearrange exactly as in Section 5.2. Report

$$
\boxed{\left[\bar x-c\frac{s}{\sqrt n},\
             \bar x+c\frac{s}{\sqrt n}\right].}
$$

This is an exact Gaussian result. For other iid populations with finite positive variance, large samples can justify an approximation as $S$ settles near $\sigma$. A small sample with a long tail has no such automatic protection.

<!-- page -->

### 5.7 Predict the next observation instead of the mean

Keep the iid Gaussian model and suppose $Y$ is one new observation, independent of the sample and drawn from the same population. We want an interval for $Y$. Our prediction is $\bar X$. The error $Y-\bar X$ is Gaussian because it is a weighted sum of independent Gaussian measurements.

$$
\begin{aligned}
E[Y-\bar X]&=E[Y]-E[\bar X]=\mu-\mu=0,\\
\operatorname{Var}(Y-\bar X)
&=\operatorname{Var}(Y)+(-1)^2\operatorname{Var}(\bar X)\\
&=\sigma^2+\frac{\sigma^2}{n}
=\sigma^2\left(1+\frac1n\right).
\end{aligned}
$$

The extra $\sigma^2$ accounts for the new measurement's own variation. With known $\sigma$, standardize and use the same normal cutoff $z$.

$$
-z\le\frac{Y-\bar X}{\sigma\sqrt{1+1/n}}\le z.
$$

Multiply by the positive denominator and add $\bar X$ throughout. This gives the prediction interval $\bar x\pm z\sigma\sqrt{1+1/n}$. Its coverage refers to collecting a new training sample and one new outcome.

With unknown $\sigma$, the standardized difference involves only $Y$ and $\bar X$. Both together are independent of the stored differences used to calculate $S$, by Section 5.5 and the independence of $Y$. Dividing by $S/\sigma$ therefore gives a $t$ variable with $n-1$ degrees of freedom. The prediction interval becomes

$$
\boxed{\bar x\ \pm\ t_{n-1,1-\alpha/2}\,s\sqrt{1+1/n}.}
$$

### Compare widths at the same confidence level

For either version, the ratio of the prediction half-width to the corresponding mean half-width is

$$
\frac{\sqrt{1+1/n}}{1/\sqrt n}=\sqrt{n(1+1/n)}=\sqrt{n+1}.
$$

At $n=25$ this is about 5.10. As $n$ grows, uncertainty about the population mean decreases, while the next request still has its own variability.

<!-- page -->

### 5.8 An interval for accuracy using the observed SE

For iid binary outcomes, the accuracy estimate is $\widehat P=K/n$. At a true rate $0<p<1$ its mean is $p$ and its standard error is $\sqrt{p(1-p)/n}$. The CLT suggests the approximation

$$
\frac{\widehat P-p}{\sqrt{p(1-p)/n}}\ \text{is approximately standard normal}.
$$

We cannot simply put this SE into an endpoint formula because it contains $p$. One solution replaces the unknown $p$ in the denominator by the observed fraction. This is a **plug-in** estimate. At fixed $0<p<1$, the sample fraction approaches $p$ in probability as $n$ grows, by the law of large numbers. The ratio of the estimated SE to the true SE then approaches one.

Using the plug-in SE as the scale gives the **Wald interval**. On a sample with both successes and failures, start with

$$
-z\le\frac{\widehat P-p}{\sqrt{\widehat P(1-\widehat P)/n}}\le z .
$$

Multiply by the positive denominator and rearrange as before. In terms of the observed fraction $\hat p$ the result is

$$
\boxed{\hat p\ \pm\ z\sqrt{\frac{\hat p(1-\hat p)}{n}}.}
$$

This interval is easy to compute. Two problems make it unreliable for small samples or rare outcomes.

**It can extend outside the possible range.** For 18 successes in 20, the upper endpoint is about 1.0315. One can **clip** the interval by replacing negative lower bounds by 0 and upper bounds above 1 by 1. For every possible $p$, membership in the interval is unchanged by this clipping. Thus clipping cannot improve coverage.

**It can collapse to one point.** At $\hat p=0$ or 1 the estimated SE is zero. The displayed ratio was undefined in those cases. Extending the endpoint formula to the boundary gives $[0,0]$ or $[1,1]$. For a true accuracy of 0.9 and $n=20$, a perfect record occurs with probability $0.9^{20}\approx0.1216$. This single event already makes 95% coverage impossible for that rule.

<!-- page -->

### 5.9 Keep the candidate rate inside its own SE

An alternative asks which proposed rates $p$ make the observed fraction compatible with a central normal range. Use the SE at each **candidate** rate. Keep rates satisfying

$$
|\hat p-p|\le z\sqrt{\frac{p(1-p)}{n}} .
$$

This undivided form also makes sense at 0 and 1. For example, $p=1$ is retained exactly when $\hat p=1$. The **Wilson score interval** is the set of retained rates. It still uses a normal approximation for binomial data.

**Step 1. Square the inequality.** Both sides are nonnegative. Multiplying by $n>0$ preserves the inequality.

$$
\begin{aligned}
(\hat p-p)^2&\le z^2p(1-p)/n\\
n(\hat p^2-2\hat p p+p^2)&\le z^2p-z^2p^2\\
(n+z^2)p^2-(2n\hat p+z^2)p+n\hat p^2&\le0.
\end{aligned}
$$

**Step 2. Isolate a square.** Put $d=n+z^2$ and $c=(n\hat p+z^2/2)/d$. Then $2dc=2n\hat p+z^2$. Divide the last inequality by $d>0$, move the constant to the right and add $c^2$ to both sides.

$$
\begin{aligned}
p^2-2cp+\frac{n\hat p^2}{d}&\le0\\
p^2-2cp&\le-\frac{n\hat p^2}{d}\\
(p-c)^2&\le c^2-\frac{n\hat p^2}{d}.
\end{aligned}
$$

The unknown rate is now the only variable on the left. The right depends entirely on the observed data and the chosen confidence level.

### Where is the interval centered?

Since $k=n\hat p$, the center can be written

$$
c=\frac{k+z^2/2}{n+z^2}
=\frac{n}{n+z^2}\hat p+\frac{z^2}{n+z^2}\frac12 .
$$

This pulls the center toward $1/2$. It resembles the shrinkage calculations of Chapter 16. Here it arose from solving an inequality for $p$.

<!-- page -->

### 5.10 Finish the Wilson formula and test the extremes

**Step 3. Simplify the right side.** Substitute the expressions for $c$ and $d$. Put both terms over $d^2$ and expand.

$$
\begin{aligned}
c^2-\frac{n\hat p^2}{d}
&=\frac{(n\hat p+z^2/2)^2-n\hat p^2(n+z^2)}{d^2}\\
&=\frac{n^2\hat p^2+n\hat p z^2+z^4/4-n^2\hat p^2-n\hat p^2z^2}{d^2}\\
&=\frac{z^2[n\hat p(1-\hat p)+z^2/4]}{d^2}.
\end{aligned}
$$

**Step 4. Take square roots.** The square root of $(p-c)^2$ is $|p-c|$. Since $d,z>0$, define

$$
h=\frac{z\sqrt{n\hat p(1-\hat p)+z^2/4}}{n+z^2}.
$$

Then $|p-c|\le h$ is equivalent to $-h\le p-c\le h$. Add $c$ to all sides to get $c-h\le p\le c+h$. Thus the interval is

$$
\boxed{\frac{n\hat p+z^2/2\ \pm\ z\sqrt{n\hat p(1-\hat p)+z^2/4}}{n+z^2}.}
$$

### No successes and all successes

At $k=0$ the center and half-width both equal $z^2/[2(n+z^2)]$. Their difference is zero and their sum is $z^2/(n+z^2)$. At $k=n$, the half-width is unchanged while the center is $(n+z^2/2)/(n+z^2)$. Thus

| Observed count | Wilson interval |
|:---|:---|
| $k=0$ | $[0,\ z^2/(n+z^2)]$ |
| $k=n$ | $[n/(n+z^2),\ 1]$ |

For any observed fraction the original squared inequality requires $p(1-p)\ge0$. Hence the interval cannot extend outside $[0,1]$. For $20/20$ correct, the lower endpoint is $20/(20+3.84146)\approx0.8389$. There is still uncertainty after a perfect run.

<!-- page -->

### 5.11 Compute coverage exactly for a binomial count

At fixed sample size $n$, a count-based procedure can return only $n+1$ intervals. Let $C(k)$ denote its interval after seeing $k$ successes. For any fixed $p$, add the probabilities of the counts whose intervals contain it.

$$
c(p)=\sum_{k=0}^n \mathbf 1\{p\in C(k)\}
        \binom nk p^k(1-p)^{n-k}.
$$

This is the law of total probability. Conditional on the count, a deterministic interval either covers or misses. We can calculate the coverage of an approximate method exactly, even when it falls short of the advertised level.

![Exact coverage of two nominal 95% methods with 20 observations. Each jump occurs when another possible count enters or leaves the set that covers the true rate. Markers at the jumps include the interval endpoints.](figures/ch17-accuracy.svg)

For $p=0.9$, the clipped Wald rule covers at counts 14 through 19, giving **87.60%**. The Wilson rule covers at counts 16 through 20, giving **95.68%**. We will add these probabilities by hand in Section 6.

In the graph, moving to the right changes the **true** accuracy while holding the study size fixed. The Wilson curve sometimes dips below 95%. It improves on the Wald interval near the extremes in this example, but it offers no universal 95% minimum.

<!-- page -->

### 5.12 An exact one-sided bound after zero failures

Suppose each independent audit case fails with unknown probability $p$. Here the count $K$ refers to **failures**. The team wants a 95% upper bound on $p$. A low failure count makes very large candidate rates difficult to explain.

With zero failures in $n$ fixed trials, $\Pr_p(K=0)=(1-p)^n$. Keep rates that give the observed low count probability at least $\alpha$. For $0\le p\le1$, the $n$th root preserves order.

$$
\begin{aligned}
(1-p)^n&\ge\alpha\\
1-p&\ge\alpha^{1/n}\\
-p&\ge\alpha^{1/n}-1\\
p&\le1-\alpha^{1/n}.
\end{aligned}
$$

Multiplying by $-1$ reversed the final inequality. With $n=40$ and $\alpha=0.05$ the upper bound is $1-0.05^{1/40}\approx0.07216$. A zero count still allows rates up to about 7.22% under this rule.

### Why the whole procedure has at least 95% coverage

Coverage concerns every possible count, including those we did not see. For a candidate $p$ define $F_p(k)=\Pr_p(K\le k)$. After observing $k$, keep all $p$ with $F_p(k)\ge\alpha$. The set runs from zero to an upper limit. To see why, take independent uniform draws $U_i$ on $[0,1)$, hold them fixed across candidate rates and write each failure as $\mathbf1\{U_i<p\}$. Increasing $p$ can only increase the count, so the chance of a low count can only decrease.

At the true $p$, a miss happens only if $F_p(K)<\alpha$. Since $F_p(k)$ increases or stays constant as $k$ increases, the offending counts are either empty or run from 0 up to some largest $k_0$. In the second case,

$$
\Pr_p(\text{miss})=\Pr_p(K\le k_0)=F_p(k_0)<\alpha .
$$

If the set is empty the miss probability is zero. Either way coverage is at least $1-\alpha$. This is an **exact binomial bound**, meaning the calculation uses the finite binomial distribution. Discrete counts can make it conservative, with coverage above the target.

<!-- page -->

### 5.13 How often does a record appear in a resample?

Return to the bag of $n$ observed records. Label each ticket separately, even if two values match. Let $N_i^*$ count how often ticket $i$ is drawn in a size-$n$ bootstrap sample. Each draw selects ticket $i$ with probability $1/n$. By independence of the draws,

$$
N_i^*\sim\operatorname{Binomial}(n,1/n).
$$

The expected multiplicity, or number of copies, is $n(1/n)=1$. Some records appear more often and others disappear. The chance that ticket $i$ is omitted on every draw is

$$
\Pr_*(N_i^*=0)=\left(1-\frac1n\right)^n.
$$

Write $D^*=\sum_i\mathbf1\{N_i^*>0\}$ for the number of distinct original records that appear at least once. Add the expectations of the indicators.

$$
\begin{aligned}
E_*[D^*]
&=\sum_{i=1}^n\Pr_*(N_i^*>0)\\
&=\sum_{i=1}^n\left[1-\left(1-\frac1n\right)^n\right]\\
&=n\left[1-\left(1-\frac1n\right)^n\right].
\end{aligned}
$$

These indicators need not be independent for expectations to add.

| Original size | Probability a specified ticket is omitted | Expected distinct tickets |
|---:|---:|---:|
| 3 | $(2/3)^3=8/27$ | $3(19/27)\approx2.11$ |
| 10 | $0.9^{10}\approx0.3487$ | 6.51 |
| 100 | $0.99^{100}\approx0.3660$ | 63.40 |

**Why about 63% for large bags?** The no-fault calculation in Chapter 9, with mean count one, gives the limit $(1-1/n)^n\to e^{-1}\approx0.36788$. Equivalently, take logs. The log is $n\ln(1-1/n)$. With $h=-1/n$, this equals $-[\ln(1+h)-\ln1]/h$, which tends to $-1$ by the derivative of $\ln$ at 1. Exponentiating gives $e^{-1}$. The expected distinct fraction therefore approaches $1-e^{-1}\approx0.63212$.

<!-- page -->

### 5.14 Derive the bootstrap standard error of a mean

Hold $x_1,\ldots,x_n$ fixed and assume $n\ge2$. One draw from the bag picks each ticket with probability $1/n$. Its expectation is the original sample mean. Its variance is the average squared distance from that mean.

$$
\begin{aligned}
E_*[X_1^*]&=\sum_{i=1}^n\frac1n x_i=\bar x,\\
\operatorname{Var}_*(X_1^*)&=\sum_{i=1}^n\frac1n(x_i-\bar x)^2
=\frac{n-1}{n}s^2.
\end{aligned}
$$

The last equality follows from $(n-1)s^2=\sum_i(x_i-\bar x)^2$. The bag is a fully specified distribution, so the variance of one draw uses divisor $n$.

Define the resampled mean $\bar X^*=(X_1^*+\cdots+X_n^*)/n$. Draws are independent conditional on the bag. Add expectations and variances.

$$
\begin{aligned}
E_*[\bar X^*]&=\frac{n\bar x}{n}=\bar x,\\
\operatorname{Var}_*(\bar X^*)
&=\frac1{n^2}\sum_{j=1}^n\operatorname{Var}_*(X_j^*)\\
&=\frac{n}{n^2}\frac{n-1}{n}s^2
=\frac{n-1}{n^2}s^2 .
\end{aligned}
$$

Taking the positive square root gives the **exact bootstrap SE** for this particular bag,

$$
\boxed{\operatorname{SE}_*(\bar X^*)=
\sqrt{\frac{n-1}{n}}\frac{s}{\sqrt n}.}
$$

Compare it with the familiar estimate $s/\sqrt n$. At $n=3$ the bootstrap value is only $\sqrt{2/3}\approx81.65\%$ as large. At $n=100$ the factor is $\sqrt{99/100}\approx0.995$. Taking more resamples cannot remove that finite-sample difference.

This calculation gives one reason the bootstrap can work for means. The bootstrap distribution has exactly the desired center $\bar x$, and its spread approaches the usual SE estimate in relative terms. Matching two moments alone does not guarantee accurate tail probabilities.

<!-- page -->

### 5.15 Estimate spread and bias from simulated replicates

For a statistic such as a median, finding the complete bootstrap distribution can require substantial counting. Draw $B\ge2$ independent resamples from the same bag and recompute the statistic each time. Write

$$
\bar T^*=\frac1B\sum_{b=1}^B T_b^*,\qquad
\widehat{\operatorname{SE}}_*=
\sqrt{\frac1{B-1}\sum_{b=1}^B(T_b^*-\bar T^*)^2}.
$$

The index $b$ labels a resample. We are estimating the SD of **one** replicate, the spread that stands in for the SE of the original estimator. The sample variance over $B$ independent replicates uses $B-1$ by Chapter 14. Dividing this SD by $\sqrt B$ would answer a different question about the precision of the simulated average $\bar T^*$.

### A small calculation

Suppose five resampled statistics are $3,4,4,6,8$. Their average is $25/5=5$. The squared deviations sum to

$$
(3-5)^2+(4-5)^2+(4-5)^2+(6-5)^2+(8-5)^2
=4+1+1+1+9=16.
$$

The estimated bootstrap SE is $\sqrt{16/(5-1)}=2$. If the original estimate was 4.5, the bootstrap average exceeds it by $5-4.5=0.5$.

### What does that difference estimate?

The **bias** of an estimator is $E_F[\widehat\theta]-\theta$. Replace the population by the bag and the target by the estimate. The analogous quantity is $E_*[T^*]-\hat\theta$. Approximating the expectation by the replicate average gives the **bootstrap bias estimate** $\bar T^*-\hat\theta$.

For the mean, Section 5.14 proves that the exact conditional difference is zero. A finite simulation may still show a small discrepancy. Other statistics can have a nonzero bootstrap bias estimate. Subtracting it mechanically from an estimate can also increase variability.

> **A first interval.** If the estimation error is nearly symmetric, approximately normal and has negligible bias relative to its SE, one option is $\hat\theta\pm z\widehat{\operatorname{SE}}_*$. A good estimate of spread alone cannot justify the shape assumption.

<!-- page -->

### 5.16 Use the bootstrap percentiles directly

Let $Q_q^*$ be the $q$ quantile of the bootstrap statistic. The **percentile interval** uses the two central cutoffs of the resampled estimates themselves.

$$
\boxed{[Q_{\alpha/2}^*,\ Q_{1-\alpha/2}^*].}
$$

For $B$ simulated values, sort them and take the entries at positions $\lceil B\alpha/2\rceil$ and $\lceil B(1-\alpha/2)\rceil$, counting from 1. At $B=2{,}000$ and $\alpha=0.05$ these are $\lceil50\rceil=50$ and $\lceil1{,}950\rceil=1{,}950$. Including both ranks gives $1{,}950-50+1=1{,}901$ values even without ties. Ties at the endpoints can add still more.

### Why might a percentile interval work?

Suppose the estimation error is approximately Gaussian with mean zero and standard deviation $e$, and the bootstrap reproduces that error distribution well. Then the bootstrap statistic is approximately $\hat\theta$ plus a centered Gaussian error of SD $e$. Its two quantiles are approximately

$$
\begin{aligned}
Q_{\alpha/2}^*&\approx\hat\theta+e z_{\alpha/2}
=\hat\theta-ez_{1-\alpha/2},\\
Q_{1-\alpha/2}^*&\approx\hat\theta+e z_{1-\alpha/2}.
\end{aligned}
$$

We recover the familiar interval under those conditions. The percentile recipe itself can give unequal distances on either side of $\hat\theta$. This flexibility is useful, but an asymmetric bootstrap distribution alone does not prove the endpoints have good coverage.

### A helpful feature

If we express seconds in milliseconds, every positive time is multiplied by 1,000 and the order of all replicates is unchanged. More generally, applying a strictly increasing function $g$ to every replicate preserves its rank. Under our rank convention the transformed percentile interval is exactly

$$
[g(Q_{\alpha/2}^*),\ g(Q_{1-\alpha/2}^*)].
$$

This reasoning also explains why a percentile interval for a proportion stays between 0 and 1. Every replicate lies there. It does not explain how often that interval covers the population proportion. We must examine that separately.

<!-- page -->

### 5.17 Invert the estimated error to obtain the basic interval

Suppose the sampling error is continuous and we know cutoffs $a$ and $b$ leaving probability $\alpha/2$ in each tail. Then

$$
\Pr_\theta(a\le\widehat\theta-\theta\le b)=1-\alpha .
$$

The right inequality gives $\widehat\theta-b\le\theta$. The left gives $\theta\le\widehat\theta-a$. Thus the same event can be written

$$
\widehat\theta-b\le\theta\le\widehat\theta-a .
$$

Usually those error cutoffs are unknown. Approximate them by quantiles of $T^*-\hat\theta$. Subtracting a fixed number shifts every quantile by that number. This gives

$$
a\approx Q_{\alpha/2}^*-\hat\theta,\qquad
b\approx Q_{1-\alpha/2}^*-\hat\theta.
$$

Plug the approximations into the rearranged endpoints. The **basic bootstrap interval** is

$$
\begin{aligned}
L&=\hat\theta-(Q_{1-\alpha/2}^*-\hat\theta)
=2\hat\theta-Q_{1-\alpha/2}^*,\\
U&=\hat\theta-(Q_{\alpha/2}^*-\hat\theta)
=2\hat\theta-Q_{\alpha/2}^* .
\end{aligned}
$$

The higher error cutoff supplies the lower endpoint. A large positive error means the estimator landed well above the target. To allow for that possibility we reach down below the observed estimate.

### Compare the two choices

Suppose $\hat\theta=10$ and the bootstrap cutoffs are 8 and 15. Estimated errors at those ranks are $8-10=-2$ and $15-10=5$.

| Rule | Calculation | Interval |
|:---|:---|:---|
| Percentile | Read the original cutoffs | $[8,15]$ |
| Basic | $[10-5,\ 10-(-2)]$ | $[5,12]$ |

The two intervals have the same width. Their positions differ because the cutoffs are asymmetric around 10. They agree if $Q_{\alpha/2}^*+Q_{1-\alpha/2}^*=2\hat\theta$. For a bounded parameter the reflected endpoints can even extend beyond the feasible range.

<!-- page -->

### 5.18 Let each resample estimate its own scale

Sometimes estimates farther from the target also have different standard errors. **Studentizing** means dividing an estimation error by an estimated standard error. Student's $t$ statistic is an example. Let $\hat e$ be the estimated SE from the original data and $\hat e_b^*$ the corresponding estimate from resample $b$.

If these are positive, calculate

$$
R_b^*=\frac{T_b^*-\hat\theta}{\hat e_b^*}.
$$

For a sample mean, $T_b^*$ is the resample mean and $\hat e_b^*=s_b^*/\sqrt n$, with $s_b^*$ the SD of the $n$ observations inside that resample. This differs from the SD across the $B$ resampled means.

Use the lower and upper bootstrap quantiles of the ratios, $r_L$ and $r_U$, to approximate cutoffs for the original standardized error. Multiply the proposed inequality by the positive $\hat e$ and rearrange.

$$
\begin{aligned}
r_L\le \frac{\hat\theta-\theta}{\hat e}\le r_U
&\ \Longleftrightarrow\
r_L\hat e\le\hat\theta-\theta\le r_U\hat e\\
&\ \Longleftrightarrow\
\hat\theta-r_U\hat e\le\theta\le\hat\theta-r_L\hat e.
\end{aligned}
$$

This is the **bootstrap $t$ interval**. Its critical values come from resampling. There is no requirement that the two cutoffs be negatives of one another.

### Where this recipe can break

In the three-ticket example $[2,4,9]$, drawing the same ticket three times gives $s_b^*=0$. There are $3^3=27$ equally likely ordered draws. Three of them are constant. The ratio is undefined with probability $3/27=1/9$.

Silently removing those draws changes the resampling distribution. Report the problem and choose a method appropriate to the sample size and statistic. For a small iid Gaussian sample mean, the exact $t$ interval from Section 5.6 needs no resampling at all.

For a more complicated statistic, estimating each $\hat e_b^*$ may itself require a second round of resampling. This additional cost is another reason to decide which error distribution we need before starting a computation.

<!-- page -->

### 5.19 Find the complete bootstrap distribution for accuracy

An important shortcut lets us study bootstrap coverage without any simulation noise. A bag from an accuracy study contains $k$ ones and $n-k$ zeros. Each redraw has probability $k/n$ of being a one. Conditional on this bag the redraws are independent, so their count $K^*$ satisfies

$$
K^*\mid k\sim\operatorname{Binomial}(n,k/n),
\qquad T^*=K^*/n.
$$

For any integer $j$ from 0 through $n$,

$$
\Pr_*(T^*\le j/n)
=\sum_{i=0}^j\binom ni (k/n)^i(1-k/n)^{n-i}.
$$

With all zeros or all ones use the corresponding constant count directly. Otherwise increase $j$ until the sum reaches the desired quantile level. The first such $j$ gives cutoff $j/n$.

### Check program A

For $k=18$ out of $n=20$, use a binomial distribution with success probability 0.9 **inside this bag**. Some CDF values are

| $j$ | 14 | 15 | 19 | 20 |
|---:|---:|---:|---:|---:|
| $\Pr_*(K^*\le j)$ | 0.01125 | 0.04317 | 0.87842 | 1 |

The lower 0.025 cutoff is reached at 15 and the upper 0.975 cutoff at 20. The exact bootstrap percentile endpoints are $15/20=0.75$ and $20/20=1$. They could also be estimated by drawing many resamples.

For **population coverage**, repeat this calculation for each possible original count $k$ and call the resulting interval $C^*(k)$. Then apply the formula of Section 5.11 using the true population $p$.

$$
c_{\rm pct}(p)=\sum_{k=0}^n\mathbf 1\{p\in C^*(k)\}
\binom nk p^k(1-p)^{n-k}.
$$

The inner probability uses $k/n$. The outer probability uses $p$. Computing the bootstrap distribution exactly removes numerical uncertainty about its cutoffs. It cannot make an unreliable statistical approximation exact.

<!-- page -->

### 5.20 A statistic for which the ordinary bootstrap fails

Suppose $X_1,\ldots,X_n$ are iid uniform on $[0,b]$ with unknown upper endpoint $b>0$. Chapter 15 estimated $b$ by $M=\max_i X_i$ using a closed endpoint convention. The true probability of hitting exactly $b$ is zero, so $M<b$ with probability one.

Hold the observed sample fixed and call its maximum $m$. With probability one all continuous measurements are distinct. Every bootstrap sample contains only observed values. Thus $M^*\le m$. In fact, it equals $m$ whenever we draw the largest ticket at least once.

$$
\Pr_*(M^*=m)=1-\left(1-\frac1n\right)^n\longrightarrow1-e^{-1}.
$$

The original maximum never equals the population endpoint with positive probability, yet about 63% of large bootstrap samples reach the bag's endpoint exactly.

### What happens to percentile coverage?

Both percentile cutoffs are at most $m$. Since $m<b$ almost surely, even the upper cutoff misses $b$. The ordinary percentile interval for this target has **zero coverage** at every finite sample size. Extra resamples cannot fix the missing range.

### A model-based repair

Under the uniform model, for $0\le t\le1$,

$$
\Pr_b(M/b\le t)
=\Pr_b(X_1\le bt,\ldots,X_n\le bt)
=\left(\frac{bt}{b}\right)^n=t^n .
$$

Let $a=\alpha^{1/n}$. The continuous ratio $M/b$ lies between $a$ and 1 with probability $1-a^n=1-\alpha$. Multiply $a\le M/b\le1$ by $b>0$ to get $ab\le M\le b$. Dividing $ab\le M$ by $a>0$ and combining the two inequalities yields

$$
\boxed{M\le b\le M/\alpha^{1/n}} .
$$

This is an exact confidence procedure under the assumed uniform population. Its upper endpoint can exceed the largest observation. The extra information comes from specifying the shape of the population up to its edge.

<!-- page -->

### 5.21 Keep paired predictions together

Suppose two fixed models process the **same** $n$ independently sampled requests. Let $A_i$ and $B_i$ be their times for request $i$. We want the mean saving $\theta=E[A_i-B_i]$. Set $D_i=A_i-B_i$. The estimate is

$$
\bar D=\frac1n\sum_i(A_i-B_i)=\bar A-\bar B .
$$

Define $\mu_A=E[A_i]$ and $\mu_B=E[B_i]$. To see why pairing matters, expand the variance of one difference.

$$
\begin{aligned}
\operatorname{Var}(D_i)
&=E\left[\{(A_i-\mu_A)-(B_i-\mu_B)\}^2\right]\\
&=E[(A_i-\mu_A)^2]+E[(B_i-\mu_B)^2]\\
&\quad-2E[(A_i-\mu_A)(B_i-\mu_B)]\\
&=\operatorname{Var}(A_i)+\operatorname{Var}(B_i)
-2\operatorname{Cov}(A_i,B_i).
\end{aligned}
$$

For iid pairs, the variance of $\bar D$ is this result divided by $n$. Difficult requests often slow both models down, giving positive covariance. Resampling the columns independently removes that term and can exaggerate the uncertainty in the saving. With negative covariance the error goes the other way.

**Paired bootstrap.** Draw one list of $n$ row indices with replacement. Use it for both columns. For the mean saving this is exactly equivalent to resampling the list of differences.

### From pairs to groups

A **cluster** is a group of related observations, such as all recordings from one speaker. If the study sampled independent speakers, a **cluster bootstrap** redraws speakers and carries each selected speaker's full set of recordings along. A speaker drawn twice contributes the whole group twice.

With equally many recordings per speaker, the average of speaker-specific error rates equals the fraction of errors across recordings. With unequal group sizes, these targets can differ. Decide whether the question concerns a random speaker or a random recording before choosing the statistic and the resampling rule.

<!-- page -->

### 5.22 Measure uncertainty in a coverage experiment

Suppose a simulator tells us the true $\theta$. For each of $R$ fresh independent datasets, build an interval $[L_r,U_r]$ by the same procedure. If it uses a random bootstrap, generate fresh random draws inside each run.

Define $H_r=\mathbf 1\{L_r\le\theta\le U_r\}$. The two summaries we want are

$$
\hat c=\frac1R\sum_{r=1}^R H_r,\qquad
\bar w=\frac1R\sum_{r=1}^R(U_r-L_r).
$$

The first estimates coverage. The second estimates mean width. If the true coverage of the procedure is $c$, each indicator is Bernoulli with mean $c$ and variance $c(1-c)$. Independence across runs gives

$$
E[\hat c]=\frac{Rc}R=c,\qquad
\operatorname{Var}(\hat c)=\frac{R c(1-c)}{R^2}
=\frac{c(1-c)}R .
$$

The **Monte Carlo standard error** measures variation caused by simulating a finite number of runs. For the estimated coverage we usually report $\sqrt{\hat c(1-\hat c)/R}$ as an estimate. At $c=0.95$ and $R=2{,}000$ the true value is

$$
\sqrt{\frac{0.95(0.05)}{2{,}000}}\approx0.00487,
$$

about 0.49 percentage points. An observed 94.9% would be close to 95% on this scale. An observed 70% would demand an explanation.

### What does increasing $B$ improve?

At a fixed threshold $t$, the fraction of bootstrap replicates at or below $t$ is another average of indicators. If its conditional probability is $q$, that fraction has SE $\sqrt{q(1-q)/B}$. At $q=0.025$ and $B=1{,}000$, this is about 0.00494. Multiplying $B$ by four halves the SE of that fraction.

The endpoint itself can jump when a quantile crosses a gap between observed values. Check endpoint stability with independent resampling runs. Record $B$, the quantile convention and the seed, the number used to initialize the random number generator.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · A service average and the next request

A service team samples 25 requests. Their average response time is 103.10 ms. Assume independent Gaussian times with a known SD of 20 ms. Find a 95% confidence interval for the population mean and a 95% prediction interval for one more independent request.

**Step 1. Pick the critical value.** A 95% two-sided interval leaves $(1-0.95)/2=0.025$ on each side. The 0.975 standard normal quantile rounds to 1.96.

**Step 2. Estimate the mean.** Its SE is $20/\sqrt{25}=20/5=4$ ms. Multiply by the cutoff to get a margin of $1.96(4)=7.84$ ms.

$$
\begin{aligned}
L&=103.10-7.84=95.26,\\
U&=103.10+7.84=110.94 .
\end{aligned}
$$

The 95% confidence interval for the **mean** is $[95.26,110.94]$ ms.

**Step 3. Predict a new request.** The variance of the prediction error is the sum of the individual variance and the variance of the sample mean.

$$
\begin{aligned}
20^2+4^2&=400+16=416\ \text{ms}^2,\\
\sqrt{416}&\approx20.3961\ \text{ms},\\
1.96(20.3961)&\approx39.98\ \text{ms}.
\end{aligned}
$$

The 95% prediction interval for **one more time** is approximately

$$
[103.10-39.98,\ 103.10+39.98]=[63.12,143.08]\ \text{ms}.
$$

**Step 4. Answer the right question.** A manager asks whether a request taking 130 ms contradicts our report. It falls inside the prediction interval. The estimate of a mean near 103 ms allows considerable variation among requests. Even an observation outside the prediction interval is possible.

If the service occasionally stalls for several seconds, the assumed Gaussian model for individual observations deserves checking. A CLT approximation for averages would not by itself justify a Gaussian prediction interval for a single time.

<!-- page -->

### Example 2 · Easy · How much time does the new model save?

A team runs two programs on the same six randomly chosen inputs. Record times in milliseconds. Let a positive saving mean the new program is faster.

| Input | 1 | 2 | 3 | 4 | 5 | 6 |
|:---|---:|---:|---:|---:|---:|---:|
| Old program | 22 | 31 | 27 | 54 | 75 | 66 |
| New program | 21 | 30 | 25 | 51 | 70 | 60 |
| Old minus new | 1 | 1 | 2 | 3 | 5 | 6 |

Assume the six paired differences are iid Gaussian with unknown variance. The target is the mean saving on another input from the same population.

**Step 1. Reduce the pairs to differences.** The sum is $1+1+2+3+5+6=18$, so $\bar d=18/6=3$ ms.

**Step 2. Find the sample SD.** Subtract 3 from each saving and square.

$$
\begin{aligned}
\sum_i(d_i-3)^2
&=(-2)^2+(-2)^2+(-1)^2+0^2+2^2+3^2\\
&=4+4+1+0+4+9=22,\\
s_D^2&=22/(6-1)=4.4,\qquad s_D=\sqrt{4.4}\approx2.0976 .
\end{aligned}
$$

**Step 3. Estimate the SE and choose the cutoff.** There are six independent pairs, hence five degrees of freedom.

$$
\widehat{\operatorname{SE}}(\bar D)=\sqrt{4.4/6}\approx0.85635,
\qquad t_{5,0.975}\approx2.57058 .
$$

**Step 4. Calculate the endpoints.** The margin is approximately $2.57058(0.85635)=2.2013$ ms. Our interval is

$$
[3-2.2013,\ 3+2.2013]=[0.7987,\ 5.2013]\ \text{ms}.
$$

The entire interval is positive under this model. The data support a positive average saving, although they leave considerable uncertainty about its size. Treating the twelve times as independent would ignore the common difficulty of each input. In a real deployment we should also check whether six differences support a Gaussian assumption.

<!-- page -->

### Example 3 · Medium · Compare two 90% routing scores

For each program assume a fixed classifier, independent test cases and a common probability of a correct assignment within its target population. Use individual two-sided 95% intervals. Set $z=1.959964$, so $z^2\approx3.84146$ and $z^2/4\approx0.96036$.

**Step 1. Check the simple formula on program A.** With $k=18$ and $n=20$, the estimated proportion is 0.9. Its plug-in SE is $\sqrt{0.9(0.1)/20}=\sqrt{0.0045}\approx0.06708$. The Wald margin is $1.959964\sqrt{0.0045}\approx0.13148$. Its upper endpoint is $0.9+0.13148=1.03148$, outside the possible range.

**Step 2. Find the Wilson interval for A.** The center uses $k$ and the denominator $n+z^2$. The half-width also needs $n\hat p(1-\hat p)=20(0.9)(0.1)=1.8$.

$$
\begin{aligned}
c_A&=\frac{18+1.92073}{20+3.84146}
=\frac{19.92073}{23.84146}\approx0.83555,\\
h_A&=\frac{1.959964\sqrt{1.8+0.96036}}{23.84146}
\approx\frac{3.25635}{23.84146}\approx0.13658.
\end{aligned}
$$

Subtract and add to obtain approximately $[0.69897,0.97213]$.

**Step 3. Repeat for B.** Now $k=180$ and $n=200$, so $n\hat p(1-\hat p)=18$. Using the same critical value,

$$
c_B=\frac{181.92073}{203.84146}\approx0.89246,\qquad
h_B=\frac{1.959964\sqrt{18.96036}}{203.84146}\approx0.04187 .
$$

The interval is approximately $[0.85059,0.93433]$.

**Step 4. Report the distinction.** Only B's lower limit exceeds the requested 80% threshold. A's data still allow lower rates. These separate intervals describe uncertainty in each accuracy. A direct comparison of the two programs would need an interval for their difference, with the sampling design taken into account.

<!-- page -->

### Example 4 · Medium · Count all the ways a method can cover

To audit the two rules, suppose we know the true accuracy is $p=0.9$ and test $n=20$ times. We are now evaluating the procedure over possible datasets. Neither method gets to use the true rate when calculating endpoints.

**Step 1. Identify the counts that cover.** For Wilson, substitute $p=0.9$ into the inequality of Section 5.9. Multiply both sides by 20.

$$
|k-18|\le1.959964\sqrt{20(0.9)(0.1)}
\approx2.630 .
$$

Thus $15.370\le k\le20.630$. The possible integer counts are 16 through 20. For Wald, counts at most 13 have upper endpoint at most $13/20+1.96\sqrt{0.25/20}<0.87$, since $\hat p(1-\hat p)\le1/4$. Check the other counts by substitution.

| $k$ | Clipped Wald interval | Covers 0.9? | $\Pr_{0.9}(K=k)$ |
|---:|:---|:---:|---:|
| 14 | $[0.4992,0.9008]$ | Yes | 0.008867 |
| 15 | $[0.5602,0.9398]$ | Yes | 0.031921 |
| 16 | $[0.6247,0.9753]$ | Yes | 0.089779 |
| 17 | $[0.6935,1]$ | Yes | 0.190120 |
| 18 | $[0.7685,1]$ | Yes | 0.285180 |
| 19 | $[0.8545,1]$ | Yes | 0.270170 |
| 20 | $[1,1]$ | No | 0.121577 |

**Step 2. Calculate the probabilities.** For example, exactly 19 successes means choosing one of 20 positions for the failure. Its probability is $20(0.9)^{19}(0.1)\approx0.270170$. Use $\binom{20}k(0.9)^k(0.1)^{20-k}$ for each row.

**Step 3. Add the relevant rows.** Counts 16 through 19 contribute $0.089779+0.190120+0.285180+0.270170=0.835249$. Wald also includes 14 and 15, giving $0.835249+0.008867+0.031921=0.876037$. Wilson also includes 20, giving $0.835249+0.121577=0.956826$.

The biggest difference comes from the perfect records. They occur often enough here to change the answer substantially.

<!-- page -->

### Example 5 · Hard · Enumerate every bootstrap mean

Take the times $[2,4,9]$ seconds. Let A, B and C denote the corresponding tickets. Each ordered resample of length three has probability $(1/3)^3=1/27$. Group orders that differ only by rearranging the same tickets.

**Step 1. Count the orders.** Three identical tickets give one order. For a repeated ticket plus a different one, choose the position of the single ticket in three ways. For three different tickets there are $3!=6$ orders.

| Tickets | Sum | Mean | Orders | Cumulative orders |
|:---|---:|---:|---:|---:|
| AAA | 6 | 2 | 1 | 1 |
| AAB | 8 | $8/3$ | 3 | 4 |
| ABB | 10 | $10/3$ | 3 | 7 |
| BBB | 12 | 4 | 1 | 8 |
| AAC | 13 | $13/3$ | 3 | 11 |
| ABC | 15 | 5 | 6 | 17 |
| BBC | 17 | $17/3$ | 3 | 20 |
| ACC | 20 | $20/3$ | 3 | 23 |
| BCC | 22 | $22/3$ | 3 | 26 |
| CCC | 27 | 9 | 1 | 27 |

**Step 2. Find the SE.** The original mean is 5. The sum of squared deviations is $(-3)^2+(-1)^2+4^2=26$. The variance of a single draw from the bag is $26/3$. Averaging three independent draws gives variance $(26/3)/3=26/9$ and bootstrap SE $\sqrt{26}/3\approx1.6997$ seconds.

**Step 3. Read the 95% cutoffs.** The lower rank is $\lceil27(0.025)\rceil=1$ and the upper rank is $\lceil27(0.975)\rceil=27$. The percentile interval is $[2,9]$. For the basic interval, reflect about the observed mean 5 to get $[2(5)-9,2(5)-2]=[1,8]$.

**Step 4. Check the label.** All 27 means lie between 2 and 9, so the percentile interval contains 100% of this discrete resampling distribution. That fact gives no guarantee about its population coverage. We could enumerate these same 27 possibilities all day and still have only three real measurements.

<!-- page -->

### Example 6 · Hard · Reconcile two upper limits after 40 misses

The lesson from Chapter 16 received no clicks in 40 independent impressions. Let $p$ be its unknown click chance. We want an upper limit. A colleague suggests that any upper limit called “95%” must have 95% posterior probability below it. Check this claim.

**Step 1. Find a one-sided confidence bound.** Following Section 5.12 with a click as the counted event, solve $(1-p)^{40}=0.05$. The resulting upper limit is

$$
u=1-0.05^{1/40}
=1-\exp\left(\frac{\ln0.05}{40}\right)
\approx0.072158.
$$

This bound belongs to a procedure with at least 95% coverage under the binomial model. It requires no prior.

**Step 2. State a Bayesian model.** For comparison, use the same $\operatorname{Beta}(2,6)$ prior as Chapter 16. Add zero clicks and 40 misses to get the posterior $\operatorname{Beta}(2,46)$. Its density is $46(47)p(1-p)^{45}$ for $0<p<1$, using $\mathrm B(2,46)=1/[46(47)]$.

**Step 3. Calculate the posterior area up to $u$.** It is easier to integrate the area above $u$. Use $t=1-p$, so $dp=-dt$. Reversing the limits removes the minus sign.

$$
\begin{aligned}
\Pr(P>u\mid x)
&=46(47)\int_0^{1-u}(1-t)t^{45}\,dt\\
&=46(47)\left[\frac{t^{46}}{46}-\frac{t^{47}}{47}\right]_0^{1-u}\\
&=(1-u)^{46}[47-46(1-u)]\\
&=(1-u)^{46}(1+46u)\approx0.13779 .
\end{aligned}
$$

The brackets mean to evaluate at the upper endpoint and subtract the value at zero. Thus $\Pr(P\le u\mid x)\approx1-0.13779=0.86221$. Here $P$ is the uncertain click rate in that Bayesian model.

**Step 4. Interpret.** The confidence limit 0.07216 encloses only about 86.22% of this posterior. Solving $(1-u)^{46}(1+46u)=0.05$ numerically gives a 95% posterior upper limit near 0.09700. Their definitions ask different questions, so the difference is expected.

<!-- page -->

### Example 7 · Hard · Resample a ratio without changing the target

An evaluator counts incorrectly transcribed words in three independent recordings. Assume every reference word is classified as correct or incorrect, with no extra words inserted.

| Recording | Incorrect words | Reference words | Incorrect fraction |
|:---|---:|---:|---:|
| A | 1 | 2 | $1/2$ |
| B | 1 | 8 | $1/8$ |
| C | 0 | 10 | $0/10$ |

**Step 1. Choose the target.** Let $D_i$ and $W_i$ be the error count and word count of a recording. For the long-run fraction of incorrect words in a stream of recordings, estimate the ratio of population means $E[D_i]/E[W_i]$ by the ratio of sample totals.

$$
\hat\theta=\frac{1+1+0}{2+8+10}=\frac2{20}=0.10.
$$

The average of the three individual fractions is $(1/2+1/8+0)/3=5/24\approx0.2083$. That gives equal weight to each recording. Our target gives equal weight to each word.

**Step 2. Resample whole records.** Suppose the draw is A, A, C. Recalculate the two totals, keeping each error count with its word count.

$$
T^*=\frac{1+1+0}{2+2+10}=\frac2{14}=\frac17.
$$

Dividing by the original denominator 20 would incorrectly return 0.10. The total number of words changes when the mix of recordings changes.

**Step 3. Find the extreme replicates.** Each new ratio is a weighted average of the selected recording fractions, with weights proportional to their lengths. It lies between 0 and $1/2$. Drawing C three times gives 0. Drawing A three times gives $1/2$. Each has probability $1/27$, greater than 0.025. The exact 95% percentile endpoints are therefore 0 and $1/2$.

**Step 4. Explain the limitation.** Computing the metric correctly on three recordings gives an extremely coarse bootstrap distribution. An evaluator needs more independent recordings to learn how much the mix of lengths and difficulty varies. Resampling 20 isolated words would lose the link between words in the same recording.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Reproduce all 27 resamples in NumPy

Run the blocks in order or use the companion Python file. Install the dependencies with `python -m pip install numpy scipy`. We used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. First we will build the calculations ourselves. We will compare with library routines starting in Section 7.9.

For 95% intervals the quantile levels are $0.025=1/40$ and $0.975=39/40$. For a positive integer $m$, the ceiling of $m/40$ is the integer quotient of $(m+39)/40$. For example, $m=40$ gives quotient 1, while $m=41$ gives 2. This trick computes the ranks without rounding a decimal probability.

```python
import numpy as np

def percentile_bounds(values):
    v = np.sort(np.asarray(values, dtype=float), axis=-1)
    B = v.shape[-1]
    if B < 1:
        raise ValueError("Need at least one replicate")
    low_rank = (B + 39) // 40
    high_rank = (39 * B + 39) // 40
    return v[..., low_rank - 1], v[..., high_rank - 1]

times = np.array([2., 4., 9.])
means = []
for i in range(3):
    for j in range(3):
        for k in range(3):
            total = times[i] + times[j] + times[k]
            means.append(total / 3)
means = np.array(means)
lo, hi = percentile_bounds(means)
print("Exact", means.mean(), means.std(), lo, hi)
print("Basic", 2 * times.mean() - hi, 2 * times.mean() - lo)
assert np.isclose(means.var(), 26/9)
```

`//` takes the whole-number quotient for positive integers. The last axis, `axis=-1`, contains the replicates. The dots in `v[..., j]` select position `j` along that axis for every preceding index. Subtract one from each rank because Python starts at zero.

The nested loops choose three tickets in order, allowing repeated indices. Every possible draw appears once. The mean of the 27 values is 5 and their SD is 1.69967. The percentile endpoints are 2 and 9. The basic endpoints are 1 and 8. The variance check uses the entire bootstrap distribution, so `var()` divides by 27.

<!-- page -->

### 7.2 Estimate an interval from random resamples

Consider twelve independent jobs measured in seconds. Their sum is 144 and their average is 12. There are $12^{12}$ ordered resamples, over eight trillion. Instead of listing them all, we draw 19,999 independently from the bag.

```python
def bootstrap_means(data, draws, rng):
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or draws < 2:
        raise ValueError("Check the data and draw count")
    index = rng.integers(0, x.size, size=(draws, x.size))
    return x[index].sum(axis=1) / x.size

jobs = np.array([4., 5., 7., 8., 10., 10.,
                 12., 13., 15., 17., 19., 24.])
draws = 19_999
boot = bootstrap_means(jobs, draws,
                       np.random.default_rng(1701))
center = boot.sum() / draws
boot_se = np.sqrt(((boot - center)**2).sum() / (draws-1))
left, right = percentile_bounds(boot)
print("Times", jobs.mean(), center, boot_se, left, right)
print("Basic", 2*jobs.mean()-right, 2*jobs.mean()-left)
exact_se = jobs.std(ddof=0) / np.sqrt(jobs.size)
print("Exact bootstrap SE", exact_se)
assert abs(boot_se / exact_se - 1) < 0.03
```

The integer array `index` has 19,999 rows of 12 indices each. Each entry is uniform from 0 through 11. Indexing `x[index]` makes a table of resampled times. Summing across columns and dividing by 12 gives one mean per row. The seed 1701 reproduces this set of draws.

| Quantity | Result in seconds |
|:---|---:|
| Original mean | 12.0000 |
| Mean across bootstrap replicates | 11.9822 |
| Estimated bootstrap SE | 1.6525 |
| Percentile interval | $[8.8333,15.3333]$ |
| Basic interval | $[8.6667,15.1667]$ |

The sum of squared deviations from 12 is 390. The exact variance of one bag draw is $390/12$. The exact bootstrap SE of the mean is $\sqrt{390/12}/\sqrt{12}\approx1.64570$. The option `ddof=0` uses divisor 12 in that calculation. The simulated SE uses divisor $19{,}999-1$ to estimate the variance from the replicates before taking its square root.

<!-- page -->

### 7.3 Check three mean intervals on fresh experiments

We can test a confidence procedure when we know the truth. Generate $R=50{,}000$ independent experiments, each with 25 Gaussian observations of mean 100 ms and SD 20 ms. Compare three approaches on the **same** experiments.

```python
z95 = 1.959963984540054

def summarize(lower, upper, target):
    covered = (lower <= target) & (target <= upper)
    rate = covered.mean()
    mcse = np.sqrt(rate * (1-rate) / covered.size)
    width = (upper - lower).mean()
    return np.array([rate, mcse, width])

rng = np.random.default_rng(1702)
R = 50_000
normal_data = rng.normal(100, 20, size=(R, 25))
avg = normal_data.sum(axis=1) / 25
sq = ((normal_data - avg[:, None])**2).sum(axis=1)
sd = np.sqrt(sq / 24)
for name, h in [("Known", z95*20/5),
                ("Use z with s", z95*sd/5),
                ("Use t with s", 2.06389856*sd/5)]:
    result = summarize(avg-h, avg+h, 100)
    print(name, result)
```

The function `summarize` checks each interval against the fixed target. `&` requires both inequalities. A true value contributes one to the average and a false value contributes zero. The function returns coverage, its estimated simulation SE and the mean interval width.

To calculate a separate SD in each row, `avg[:, None]` turns the list of row averages into a column. Subtracting it removes each row's own mean. The sum of squared deviations in that row has divisor $25-1=24$.

| Method | Coverage | Simulation SE | Mean width in ms |
|:---|---:|---:|---:|
| Known $\sigma$, normal cutoff | 0.95116 | 0.00096 | 15.680 |
| Estimated $s$, normal cutoff | 0.93842 | 0.00108 | 15.512 |
| Estimated $s$, $t$ cutoff | 0.95012 | 0.00097 | 16.335 |

The middle method falls about $(0.95-0.93842)/0.00108\approx10.7$ simulation standard errors below the target. It often chooses too narrow a range because the cutoff does not account for estimating the scale. Student's cutoff is about 2.064 at 24 degrees of freedom. It restores the intended coverage under this model.

<!-- page -->

### 7.4 Program the two accuracy intervals

The next function takes a count or array of counts and a common positive sample size. Supply whole counts between zero and $n$. We use the unrounded critical value stored in `z95`. The two methods share the fraction $r=k/n$.

```python
def proportions(k, n):
    k = np.asarray(k, dtype=float)
    if n <= 0 or np.any((k < 0) | (k > n)):
        raise ValueError("Check the sample and count")
    r = k / n
    h = z95 * np.sqrt(r * (1-r) / n)
    wald = (np.maximum(0, r-h), np.minimum(1, r+h))
    d = n + z95**2
    c = (k + z95**2/2) / d
    h = z95 * np.sqrt(n*r*(1-r) + z95**2/4) / d
    lower = np.where(k == 0, 0., c-h)
    upper = np.where(k == n, 1., c+h)
    return wald, (lower, upper)

for k, n in [(18, 20), (180, 200), (20, 20), (0, 40)]:
    wald, wilson = proportions(k, n)
    print(k, n, np.array(wald), np.array(wilson))
```

`maximum` and `minimum` clip the Wald endpoints to the unit interval. In Wilson's formula, `d` is the common denominator $n+z^2$, `c` is the center and `h` is the half-width. At the extreme counts the mathematical endpoints are exact. `where` assigns those values explicitly so that tiny rounding differences cannot exclude zero or one.

| Count | Clipped Wald | Wilson |
|:---|:---|:---|
| 18 of 20 | $[0.7685,1]$ | $[0.6990,0.9721]$ |
| 180 of 200 | $[0.8584,0.9416]$ | $[0.8506,0.9343]$ |
| 20 of 20 | $[1,1]$ | $[0.8389,1]$ |
| 0 of 40 | $[0,0]$ | $[0,0.0876]$ |

### A useful check on what we asked for

The last Wilson upper limit is 8.76%. Example 6 found 7.22% for the same observed count. That example asked for an exact **one-sided** binomial limit. This row gives a **two-sided** Wilson interval. Both the method and the allocation of tail probability differ. A comparison of numbers alone cannot tell whether the software gave the requested interval.

<!-- page -->

### 7.5 Calculate binomial coverage with no resampling noise

Build a table of probabilities by adding one trial at a time. Before any trials, the probability of zero successes is 1. If $a_j$ is the chance of $j$ successes so far, the next chance of $j$ successes is

$$
(1-p)a_j+p\,a_{j-1}.
$$

The first route keeps the count at $j$ through a miss. The second moves from $j-1$ to $j$ through a success. Take $a_{-1}=0$. The two routes are mutually exclusive.

```python
def binomial_table(n, p):
    prob = np.zeros(n + 1)
    prob[0] = 1.
    for _ in range(n):
        misses = (1-p) * prob
        hits = p * prob[:-1]
        prob = misses
        prob[1:] += hits
    return prob

def ideal_percentile(k, n):
    pmf = binomial_table(n, k/n)
    cdf = pmf.cumsum()
    ranks = np.searchsorted(cdf, [0.025, 0.975])
    return ranks / n

counts = np.arange(21)
pairs = np.array([ideal_percentile(k, 20) for k in counts])
wald, wilson = proportions(counts, 20)
rules = {"Wald": wald, "Wilson": wilson,
         "Percentile": (pairs[:, 0], pairs[:, 1])}

for p in (0.5, 0.9, 0.99):
    pmf = binomial_table(20, p)
    for label, (lower, upper) in rules.items():
        inside = (lower <= p) & (p <= upper)
        print(p, label, pmf[inside].sum(),
              (pmf * (upper - lower)).sum())
```

`prob[1:]` receives the success contributions shifted one position to the right. In `ideal_percentile`, `cumsum` turns the mass table into the CDF. `searchsorted` finds the first index reaching each requested probability. The index itself is a count because the table starts at count zero.

The resulting arrays contain a pair of endpoints for every possible observed count, including 0 and 20. The final loop weights each pair by the probability of its count under a proposed **true** $p$. This exactly evaluates the finite sums of Sections 5.11 and 5.19 up to computer rounding.

<!-- page -->

### 7.6 Repeat the accuracy studies from the population

Here are the coverage and width calculations from Section 7.5. The percentile column uses exact quantiles of the bootstrap distribution for each bag. Widths use fractions, so 0.20 means 20 percentage points.

| True $p$ | Rule | Coverage | Average width |
|---:|:---|---:|---:|
| 0.50 | Clipped Wald | 0.9586 | 0.4268 |
| 0.50 | Wilson | 0.9586 | 0.3927 |
| 0.50 | Percentile | 0.9586 | 0.3978 |
| 0.90 | Clipped Wald | 0.8760 | 0.2118 |
| 0.90 | Wilson | 0.9568 | 0.2632 |
| 0.90 | Percentile | 0.8760 | 0.2160 |
| 0.99 | Clipped Wald | 0.1821 | 0.0280 |
| 0.99 | Wilson | 0.9831 | 0.1740 |
| 0.99 | Percentile | 0.1821 | 0.0291 |

At $p=0.99$, a perfect sample occurs with probability $0.99^{20}\approx0.8179$. Whenever this happens the Wald and ordinary percentile rules both report $[1,1]$. Their narrow widths are a consequence of the failure to allow for unseen errors.

Now generate 50,000 new datasets at $p=0.9$. A uniform draw between zero and one falls below 0.9 with probability 0.9. Indexing each endpoint array by the resulting count retrieves the appropriate interval for each row.

```python
rng = np.random.default_rng(1703)
records = rng.random((R, 20)) < 0.9
totals = records.sum(axis=1)
for name, (lower, upper) in rules.items():
    stats_row = summarize(lower[totals], upper[totals], 0.9)
    print(name, stats_row)
    truth = binomial_table(20, 0.9)
    hit = (lower <= 0.9) & (0.9 <= upper)
    exact = truth[hit].sum()
    se = np.sqrt(exact * (1-exact) / R)
    assert abs(stats_row[0] - exact) < 5 * se
```

The simulated coverages are 0.87416, 0.95634 and 0.87416 in table order. The first and third rules happen to cover for the same counts at this true rate. Each check allows five simulation standard errors relative to the exact calculation. These tests concern this sample size and these settings.

<!-- page -->

### 7.7 Run both loops, including the bootstrap

An analyst usually draws a finite number of resamples. Let us check that exact workflow. The next function makes a different bag of twenty cases in every outer iteration. Inside it, `bootstrap_means` resamples the current bag and calculates the fraction correct for each redraw.

```python
def nested_bootstrap(repeats, draws, seed):
    rng = np.random.default_rng(seed)
    data = rng.random((repeats, 20)) < 0.9
    bounds = np.empty((repeats, 2))
    for i in range(repeats):
        means = bootstrap_means(data[i], draws, rng)
        bounds[i] = percentile_bounds(means)
    return summarize(bounds[:, 0], bounds[:, 1], 0.9)

nested = nested_bootstrap(5_000, 999, 1704)
print("Simulated percentile", nested)
```

We generated 5,000 original test sets and $5{,}000(999)=4{,}995{,}000$ resamples. Each original test set supplied one interval. Keeping only the endpoints after each iteration avoids storing millions of resampled datasets at once.

| Procedure at $p=0.9$ | Coverage | Mean width |
|:---|---:|---:|
| Full bootstrap distribution, exact population sum | 0.87604 | 0.21595 |
| 999 redraws per bag, 5,000 fresh test sets | 0.87840 | 0.21952 |

The estimated simulation SE of 0.87840 is

$$
\sqrt{\frac{0.8784(1-0.8784)}{5{,}000}}\approx0.00462 .
$$

Two effects can explain differences between the rows. The second row approximates coverage from a finite collection of studies. It also evaluates a slightly different rule because its random endpoints use 999 draws. In a discrete distribution, the selected rank can move to the next possible value.

### What conclusion survives these details?

The observed coverage is about $0.95-0.8784=0.0716$ below the nominal target. This is over 15 estimated simulation standard errors. The calculation using the whole bootstrap distribution also gives low coverage. For twenty binary test cases at this rate, simply drawing many more resamples will not deliver 95% coverage.

<!-- page -->

### 7.8 Keep the recording intact

In Example 7 the word count and error count belong to the same recording. Draw one index table and use it twice. A selected recording contributes both counts every time it appears.

```python
wrong = np.array([1., 1., 0.])
words = np.array([2., 8., 10.])
rng = np.random.default_rng(1705)
indices = rng.integers(0, 3, size=(draws, 3))
ratios = (wrong[indices].sum(axis=1)
          / words[indices].sum(axis=1))
print("Ratio", wrong.sum()/words.sum(),
      percentile_bounds(ratios), ratios.std(ddof=1))

rng = np.random.default_rng(1706)
u = rng.random((R, 10)) * 8
sample_max = u.max(axis=1)
upper_max = sample_max / 0.05**(1/10)
print("Maximum", summarize(sample_max, upper_max, 8))
assert np.all(sample_max < 8)
```

The ratio of original totals is $2/20=0.10$. The simulated percentile interval is $[0,0.5]$, as predicted by the three-ticket calculation. The simulated SE of the ratio is 0.09892. Here `ddof=1` divides the sum of squared deviations by the number of simulated replicates minus one.

### Check the upper-endpoint counterexample

The second part of the code draws 50,000 samples of size ten from a uniform population with upper endpoint 8. In every row, the largest observation falls below 8. For the ordinary percentile bootstrap the upper endpoint cannot exceed this row maximum, so we can certify every miss without actually resampling.

The repaired interval from Section 5.20 runs from the sample maximum to that maximum divided by $0.05^{1/10}$. We obtained coverage 0.94960, simulation SE 0.00098 and mean width 2.5404.

### Why does the repair work?

A maximum close to 8 already places a useful lower bound on the endpoint. To check how much higher the endpoint might be, the model tells us the chance of seeing ten observations all below a proposed fraction of that endpoint. For a fraction $a$, this probability is $a^{10}$. The chosen $a=0.05^{1/10}$ makes that probability exactly 5%.

<!-- page -->

### 7.9 Check the formulas with SciPy

The library routine `ppf` takes a probability and returns the corresponding quantile. It lets us verify the normal and Student cutoffs we used in Section 7.3. The function `sem` calculates the estimated standard error of a mean using the sample SD with divisor $n-1$ by default.

```python
from scipy import stats

z = stats.norm.ppf(0.975)
tc = stats.t.ppf(0.975, df=24)
print("Critical values", z, tc)
np.testing.assert_allclose([z, tc], [z95, 2.06389856])

savings = np.array([1., 1., 2., 3., 5., 6.])
saving_ci = stats.t.interval(
    0.95, df=5, loc=savings.mean(), scale=stats.sem(savings)
)
print("Mean saving", saving_ci)

for k, n in [(18, 20), (180, 200), (0, 40), (20, 20)]:
    ci = stats.binomtest(k, n).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    np.testing.assert_allclose(proportions(k, n)[1], ci,
                               atol=1e-12)
for k in counts:
    exact_counts = stats.binom.ppf([0.025, 0.975], 20, k/20)
    np.testing.assert_allclose(pairs[k], exact_counts / 20)
```

`t.interval` centers the reference interval at the value supplied as `loc` and multiplies the cutoffs by `scale`. For the six savings in Example 2 we get $[0.798685,5.201315]$ ms, agreeing with the hand calculation. The argument `df=5` is the number of independent pairs minus one.

The object returned by `binomtest` also computes intervals for a binomial probability. Specify `method="wilson"` to check that particular formula. The last loop asks for quantiles under each bag's fitted probability $k/20$. It verifies the exact percentile endpoints for **all 21** possible original counts.

The function `assert_allclose` stops an ordinary run if two answers differ by more than a small tolerance. A code comparison checks our implementation. The coverage calculations address a separate question about the statistical performance of that implementation.

<!-- page -->

### 7.10 Check a one-sided bound and a percentile convention

For zero clicks in 40 impressions choose the direction `"less"` to request an upper limit. We will also calculate the posterior area below that limit under the $\operatorname{Beta}(2,46)$ posterior in Example 6.

```python
bound = stats.binomtest(0, 40, alternative="less")
upper = bound.proportion_ci(
    confidence_level=0.95, method="exact"
).high
posterior = stats.beta(2, 46)
print("Upper confidence bound", upper)
print("Posterior area", posterior.cdf(upper))
print("Upper credible bound", posterior.ppf(0.95))
assert np.isclose(upper, 1 - 0.05**(1/40))

job_fit = stats.bootstrap(
    (jobs,), np.mean, confidence_level=0.95,
    n_resamples=draws, method="percentile",
    rng=np.random.default_rng(1701)
)
print("Library", job_fit.confidence_interval,
      job_fit.standard_error)
print("Rank cutoffs", percentile_bounds(
    job_fit.bootstrap_distribution
))
```

The exact binomial upper confidence limit is 0.072158. The posterior CDF there is 0.862208. The 95th posterior percentile is 0.097001. The two upper limits agree with our earlier calculations.

### Why one endpoint differs from our program

The library bootstrap uses a tuple of input arrays, so even a single array needs the comma in `(jobs,)`. We specify the percentile method explicitly. With the same seed in this run, both programs produced SE 1.65246. Our lower endpoint was 8.83333 seconds. SciPy returned 8.91250.

Our one-based rank is $\lceil19{,}999(0.025)\rceil=500$. The library's linear interpolation here uses position $1+(19{,}999-1)(0.025)=500.95$. In the sorted replicates, values 500 and 501 are $106/12$ and $107/12$ seconds. Move 95% of the way between them.

$$
\frac{106}{12}+0.95\left(\frac{107}{12}-\frac{106}{12}\right)
=\frac{106.95}{12}=8.9125 .
$$

Applying our rank rule to the library's own replicates recovers 8.83333. Both upper endpoints are 15.33333 because the neighboring values there coincide.

<!-- page -->

### 7.11 Verify paired resampling and the rank rule

For the ratio in Example 7, `paired=True` tells SciPy to reuse the sampled indices for both arrays. The function `error_fraction` sums errors and words separately along the requested axis before dividing, so it can process a table of resamples in one call.

```python
def error_fraction(e, w, axis=-1):
    return e.sum(axis=axis) / w.sum(axis=axis)

ratio_fit = stats.bootstrap(
    (wrong, words), error_fraction, paired=True,
    confidence_level=0.95, n_resamples=draws,
    method="percentile", rng=np.random.default_rng(1705)
)
print("Paired", ratio_fit.confidence_interval,
      ratio_fit.standard_error)
np.testing.assert_allclose(ratio_fit.confidence_interval,
                           [0, 0.5])

def rank_check(values):
    ours = percentile_bounds(values)
    reference = np.quantile(values, [0.025, 0.975],
                            method="inverted_cdf")
    np.testing.assert_allclose(ours, reference)

for sample in (means, boot, ratios, np.arange(40)):
    rank_check(sample)
```

The paired library calculation gives the same endpoints $[0,0.5]$ and standard error 0.09892 in this run. Creating a fresh random number generator with the same seed allows the comparison here. Implementations and versions can consume random numbers differently. Check that they implement the same method even when individual resamples differ.

The NumPy option `method="inverted_cdf"` selects our quantile convention. The last loop checks a complete enumeration, two simulated distributions and a list of 40 consecutive integers. The last case tests a rank exactly on the boundary.

### Check that final case mentally

`np.arange(40)` contains the integers from 0 through 39. The lower rank is $40(0.025)=1$ and the upper rank is $40(0.975)=39$. At those one-based positions the values are **0 and 38**. Choosing indices 1 and 39 instead would return 1 and 39. A one-position error can matter when only a few observations determine a tail.

> **Reproducibility checklist.** Save the original unit of analysis, the statistic, the resampling rule, the interval method, the number of replicates, the quantile convention and the random seed. State whether model training was repeated or held fixed.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Interpreting a confidence statement

**“There is a 95% chance that the mean is inside these two numbers.”** In a confidence calculation the unknown mean is fixed. The probability belongs to the procedure over new samples. A probability about the mean conditional on this record requires a model for uncertainty about the parameter. Example 6 found an 86.22% posterior area below a one-sided 95% confidence limit.

**“About 95% of requests should fall inside the confidence interval.”** The interval for a mean describes the uncertainty in an average. In Example 1 the confidence half-width was 7.84 ms, while the prediction half-width for one future request was nearly 40 ms. Name the quantity that must fall inside before choosing the formula.

**“A narrower interval proves a model is better.”** A model can have a narrow interval around poor accuracy. Worse, the Wald interval after a perfect test has width zero. Compare intervals for the same target at a specified confidence level and check the coverage properties of the rules before interpreting width as precision.

**“If two 95% intervals overlap, the programs must perform equally.”** The question concerns a difference. With paired observations, shared effects can make the difference much more precise than either individual estimate. Calculate an interval directly for that difference. To claim that a difference is small enough to ignore, state how small it would have to be.

**“A 95% method must catch the truth exactly 95 times in 100 attempts.”** For 100 independent attempts with true coverage 0.95, the number of hits is binomial with mean $100(0.95)=95$ and SD $\sqrt{100(0.95)(0.05)}\approx2.18$. Results vary around 95. An exact confidence level describes the probability on each attempt under the assumptions.

**“We can check the result every day and stop as soon as the lower limit passes 80%.”** The calculations here assume a sample size chosen independently of the observed performance. Repeatedly checking and stopping on a favorable day changes which interval gets reported. Choose a fixed evaluation plan in advance or use a method designed for repeated monitoring.

> **Watch the number of claims.** Reporting 95% intervals for ten languages separately leaves room for at least one miss. Exercise 10 constructs intervals for a claim about all ten languages together.

<!-- page -->

### 8.2 Debugging a resampling analysis

**“Replace each selected ticket after drawing the sample.”** In the ordinary iid bootstrap, replace it after **each draw**. Removing tickets until the sample is complete gives a shuffled copy of the original data. The mean and every other statistic that ignores order stay unchanged.

**“A million replicates give me a million independent customers.”** The bag still describes only the original customers. More draws reduce numerical variation in the endpoints. Recruiting new customers is what adds information about customer-to-customer variation.

**“The SD of my bootstrap means is 2, so the SE is $2/\sqrt B$.”** The SD across those means already estimates the sampling SE of the original estimator. Dividing by $\sqrt B$ estimates the simulation error of the average of those replicates. As $B$ increases, the latter approaches zero even when the original estimate remains uncertain.

**“Any row can be resampled independently.”** For two systems evaluated on the same messages, resample the message identifier once and take both predictions. For repeated recordings, ask what was recruited independently. For an ordered series with neighboring measurements that move together, drawing isolated times destroys that dependence. Methods that redraw consecutive blocks can help when the series has suitable stability over time.

**“The evaluation includes uncertainty about training.”** Resampling a test set while keeping the model fixed measures variation from the test cases. If the goal is to evaluate the whole training procedure, new training samples, fitting and model selection may all need to be repeated with separate evaluation data. State which steps you repeated.

**“The test set was useful for selecting the best model, so we can use it again for the final interval.”** Selecting the best performer from many candidates can select unusually favorable noise. Use fresh evaluation data for the selected model. Resampling only the winner's old scores misses the selection step.

**“The bootstrap can infer how often a rare failure happens, even if I have never seen one.”** For an error-free sample every empirical bootstrap error rate is zero. For independent binary measurements, use the exact upper-bound calculation when the question is how large the failure probability could be. If related cases can fail together, revisit the sampling model first.

<!-- page -->

## 9. Exercises and full solutions

Unless stated otherwise, use independent observations drawn from the same distribution, a fixed sample size and a two-sided 95% confidence level. Use $z=1.96$ for the standard normal critical value at that level. Keep extra digits until the last step.

### Easy

**1. Read a performance report.** For a speech model, the signed error in locating the start of a word is the predicted time minus the actual time. Assume these errors are Gaussian with known standard deviation 12 milliseconds. For 36 recordings from different speakers, the mean error is 68 milliseconds.

Find the interval for the population mean and its full width. A colleague writes, “There is a 95% probability that the next error lands in this interval.” Explain what the interval actually says.

**2. Budget a follow-up study.** Under the same assumptions as Exercise 1, plan an independent study. What is the smallest sample size that ensures a full interval width of at most 4 milliseconds? Check your choice against the next smaller integer. What width would four times the original 36 recordings give?

**3. Estimate an offset.** A camera's signed horizontal errors on five independent scenes are $-2,0,1,2,4$ pixels. Model the errors as Gaussian with both mean and variance unknown. Use the Student $t$ critical value 2.776 for four degrees of freedom to find a confidence interval for the mean. Compare it with the interval obtained by substituting 1.96 for 2.776.

### Medium

**4. Report a rare error.** A translation system reverses the meaning of one of ten independently sampled sentences. Treat each outcome as a Bernoulli trial with the same error probability. Compute the Wald and Wilson intervals for that probability. Does cutting the Wald interval off at zero produce the Wilson interval?

**5. Plan for no failures.** A scanner fails to detect a document with unknown probability $p$ on each independent scan. A team wants a **one-sided 95% upper confidence bound** of at most 1% if it sees zero failures. Use the exact binomial calculation to choose the smallest number of scans in advance. Why would an ordinary percentile bootstrap of an all-success record be misleading here?

<!-- page -->

### Medium, continued

**6. Enumerate a bootstrap.** Three search requests required $0,0,3$ retries. For the mean number of retries, enumerate the probabilities of all possible bootstrap means when drawing three observations with replacement. Find the exact bootstrap standard error and the 95% percentile and basic intervals. Use the smallest value whose cumulative probability reaches the desired quantile level.

**7. Keep a pair together.** Two programs process the same three files. The old program takes 10, 20 and 30 seconds. The new one takes 9, 19 and 26 seconds, in the same file order. Files are sampled independently. Estimate the mean saving, old time minus new time. Compare the exact bootstrap standard error from resampling files with the one from resampling the two time lists independently. Explain the difference.

### Hard

**8. Check a confidence label.** A classifier is correct with probability $p=1/2$ on each of two independent test cases. For each possible count of correct predictions, decide whether the ordinary 95% Wald interval and the 95% Wilson interval contain $1/2$. What is the actual coverage of each rule here? If you check Wald coverage by simulating 10,000 independent test sets of size two, what is the standard error of the simulated coverage fraction?

**9. Cover a median.** Suppose response times have a continuous distribution with a unique median $m$. The nine sorted observations in seconds are $1,2,4,5,7,9,11,14,24$. Consider the rule that uses the second smallest and second largest times as endpoints. Find the observed interval and its exact coverage. Start by counting how many of the nine fall below $m$. Would moving both endpoints one position inward still give at least 95% coverage?

**10. Report ten means together.** A team reports a mean score for each of ten languages. Each language has a Gaussian sample with known population standard deviation. The team wants at least 95% probability that **all ten** intervals cover their own means. First calculate this probability for ten independent 95% intervals. Then design a rule that meets the goal even if estimates for different languages are dependent.

Use the **union bound**, which says the chance of at least one miss cannot exceed the sum of the individual miss probabilities. You may use 2.80704 as the standard normal quantile at 0.9975, rounded upward. Compare the new widths with the original ones.

<!-- page -->

### Solution 1 · Locate the source of the 95%

**1. Read a performance report.** Let $\mu$ denote the population mean signed error, in milliseconds. The observations are independent and Gaussian, with known standard deviation $\sigma=12$. Positive values mean that the program located the start of a word too late.

**Step 1. Find the standard error.** Averaging $n=36$ independent errors gives a sample mean $\bar X$ with variance

$$
\operatorname{Var}(\bar X)
=\frac{1}{36^2}(36\cdot12^2)=\frac{144}{36}=4.
$$

Its standard error is $\sqrt4=2$ milliseconds. The central 95% of a standard normal distribution lies approximately between $-1.96$ and $1.96$. Multiply the critical value by this standard error to obtain the margin of error, $1.96(2)=3.92$ milliseconds.

**Step 2. Calculate both endpoints.** The observed mean is $\bar x=68$. Subtract the margin from the mean and add it to the mean.

$$
\begin{aligned}
L&=68-3.92=64.08,\\
U&=68+3.92=71.92,\\
U-L&=71.92-64.08=7.84.
\end{aligned}
$$

The confidence interval for the **mean** is **$[64.08,71.92]$ milliseconds**. Its full width is twice the margin of error.

**Step 3. Replace the colleague's statement.** If we repeatedly sampled 36 recordings in this way and used this rule each time, about 95% of the resulting intervals would contain the same fixed population mean. Once the interval has been calculated, both endpoints and the population mean are fixed. A probability statement about the mean conditional on these recordings would need a model for uncertainty about $\mu$, such as a prior and posterior from Chapter 16.

A new recording has an error with standard deviation 12 milliseconds. The value 2 measures the spread of averages of 36 recordings. To forecast a single future error, we would need a prediction interval that accounts for the variation between recordings as well as uncertainty in the estimated mean.

<!-- page -->

### Solution 2 · Keep track of full width and half-width

**2. Budget a follow-up study.** The sample size $n$ must be a positive integer. The known standard deviation stays at 12 milliseconds. The width is determined by $n$, the critical value and this standard deviation. The observed mean shifts the interval left or right without changing its width.

**Step 1. Translate the requirement.** The endpoints of the interval are $\bar X-1.96(12)/\sqrt n$ and $\bar X+1.96(12)/\sqrt n$. Subtracting them cancels $\bar X$ and gives a full width of

$$
W(n)=2\frac{1.96(12)}{\sqrt n}=\frac{47.04}{\sqrt n}.
$$

A full width of at most 4 permits a margin of error of at most $4/2=2$ milliseconds on each side.

**Step 2. Solve the inequality.** Since $\sqrt n$ is positive, multiplying both sides by it preserves the direction of the inequality. Both sides are nonnegative when we square them.

$$
\begin{aligned}
\frac{47.04}{\sqrt n}\le4
&\iff 47.04\le4\sqrt n\\
&\iff 11.76\le\sqrt n\\
&\iff 11.76^2\le n\\
&\iff 138.2976\le n .
\end{aligned}
$$

Round up to **139 recordings**. Rounding to the nearest integer would yield 138, which falls below the minimum.

**Step 3. Check the boundary.**

| Recordings | Width calculation | Width in milliseconds |
|---:|:---|---:|
| 138 | $47.04/\sqrt{138}$ | 4.0043 |
| 139 | $47.04/\sqrt{139}$ | 3.9899 |
| $4(36)=144$ | $47.04/12$ | 3.9200 |

Taking four times as many recordings doubles the square root in the denominator. This halves the original width of 7.84 to 3.92 milliseconds. The result depends on continuing to sample independent recordings under the same conditions.

<!-- page -->

### Solution 3 · Allow for estimating the spread

**3. Estimate an offset.** There are $n=5$ camera errors. The Gaussian model permits a Student $t$ interval for the mean when the population standard deviation is unknown.

**Step 1. Find the sample mean and deviations.**

$$
\bar x=\frac{-2+0+1+2+4}{5}=\frac55=1\ \text{pixel}.
$$

| Quantity | Scene 1 | Scene 2 | Scene 3 | Scene 4 | Scene 5 |
|:---|---:|---:|---:|---:|---:|
| Error $x_i$ | $-2$ | 0 | 1 | 2 | 4 |
| $x_i-\bar x$ | $-3$ | $-1$ | 0 | 1 | 3 |
| $(x_i-\bar x)^2$ | 9 | 1 | 0 | 1 | 9 |

The deviations sum to $-3-1+0+1+3=0$. Once any four are known, the remaining deviation is fixed by this constraint. That leaves $5-1=4$ degrees of freedom.

**Step 2. Estimate the standard error.** The sample variance uses divisor $n-1=4$. The sample standard deviation $s$ is the positive square root of that variance.

$$
s^2=\frac{9+1+0+1+9}{4}=5,\qquad
s=\sqrt5,\qquad \frac{s}{\sqrt n}=\frac{\sqrt5}{\sqrt5}=1.
$$

The estimated standard error is 1 pixel. The variance has units of pixels squared.

**Step 3. Use the two critical values.** For four degrees of freedom, the central 95% of a Student $t$ distribution lies approximately between $-2.776$ and $2.776$. The requested interval is

$$
[1-2.776(1),1+2.776(1)]=[-1.776,3.776]\ \text{pixels}.
$$

Substituting 1.96 gives $[1-1.96,1+1.96]=[-0.96,2.96]$. Its width is 3.92 pixels compared with $2(2.776)=5.552$ pixels for the $t$ interval. Estimating the spread from just five readings makes the denominator of the standardized mean uncertain. The larger $t$ critical value accounts for this source of variation under the Gaussian model.

<!-- page -->

### Solution 4 · Examine both ends of a proportion interval

**4. Report a rare error.** With $k=1$ reversal in $n=10$ sentences, the sample fraction is $\hat p=k/n=0.1$. The parameter $p$ is the probability of a reversal on an independently sampled sentence from the same population.

**Step 1. Compute the Wald interval.** The estimated standard error and the resulting margin are

$$
\sqrt{\frac{\hat p(1-\hat p)}n}
=\sqrt{\frac{0.1(0.9)}{10}}
=\sqrt{0.009}\approx0.09487,
\qquad
1.96\sqrt{0.009}\approx0.18594.
$$

The Wald interval is approximately $[0.1-0.18594,0.1+0.18594]=[-0.08594,0.28594]$. A negative error probability is impossible. Cutting the interval off at zero gives $[0,0.28594]$.

**Step 2. Compute the Wilson interval.** With $z=1.96$, let $D$ be the common denominator, $C$ the central term in the numerator and $R$ the quantity added and subtracted in the numerator. First square $z$ to obtain $1.96^2=3.8416$.

$$
\begin{aligned}
D&=1+z^2/n=1+3.8416/10=1.38416,\\
C&=\hat p+z^2/(2n)=0.1+3.8416/20=0.29208,\\
R&=z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}\\
&=1.96\sqrt{0.009+3.8416/400}\\
&=1.96\sqrt{0.018604}\approx0.26734.
\end{aligned}
$$

The endpoints are $(C-R)/D$ and $(C+R)/D$. Using unrounded values gives approximately **$[0.01788,0.40416]$**.

**Step 3. Compare.** The Wilson center is $C/D\approx0.21102$ and its half-width is $R/D\approx0.19314$. Clipping the Wald interval moves only its lower endpoint here. It leaves zero in the interval even though $p=0$ would make the observed reversal impossible. Wilson excludes zero and allows considerably larger positive rates at the other end. These procedures have different coverage properties in small samples.

<!-- page -->

### Solution 5 · Decide how much a clean run can establish

**5. Plan for no failures.** For $n$ independent scans at failure probability $p$, the chance of seeing no failures is $(1-p)^n$. This probability decreases as $p$ increases.

**Step 1. Use one tail.** The one-sided procedure places the whole allowed miss probability $1-0.95=0.05$ in one tail. At the upper bound $U$ for a record with zero failures, the chance of such a clean record is 0.05. Solve for $U$.

$$
(1-U)^n=0.05
\iff 1-U=0.05^{1/n}
\iff U=1-0.05^{1/n}.
$$

For any larger failure probability, observing zero failures would be even less likely. A two-sided equal-tail interval would use 0.025 in this calculation and give a different endpoint.

**Step 2. Set the design target.** We need $U\le0.01$. Rearrange the inequality and raise both sides to the positive integer power $n$.

$$
1-0.05^{1/n}\le0.01
\iff 0.05^{1/n}\ge0.99
\iff 0.05\ge0.99^n.
$$

Taking natural logarithms preserves the inequality. Dividing by the negative number $\ln0.99$ then reverses it.

$$
\ln0.05\ge n\ln0.99
\iff n\ge\frac{\ln0.05}{\ln0.99}
\approx\frac{-2.995732}{-0.0100503}\approx298.073 .
$$

**Step 3. Check the integer choice.** Use **299 scans**. The probability of zero failures at $p=0.01$ is $0.99^{298}\approx0.05004$ for 298 scans and $0.99^{299}\approx0.04954$ for 299. With 299 clean scans the upper bound is $1-0.05^{1/299}\approx0.009969$, just below 1%.

**Step 4. Inspect the bootstrap.** Every observed failure indicator is zero. Every sample drawn from those indicators has a zero mean. All bootstrap percentiles therefore equal zero. The resulting interval $[0,0]$ misses every positive failure rate whenever this record occurs. Additional resamples cannot create an unobserved failure.

<!-- page -->

### Solution 6 · Compute a bootstrap distribution exactly

**6. Enumerate a bootstrap.** The observed mean is $\bar x=(0+0+3)/3=1$ retry. Label the two zero entries separately. Each draw selects one of the three entries with equal probability, so the chance of a 3 is $1/3$ and the chance of a 0 is $2/3$.

**Step 1. Count the ordered resamples.** Drawing three times with replacement gives $3^3=27$ equally likely index lists. Let $j$ count how often the 3 appears. Then the sum is $3j$, giving bootstrap mean $3j/3=j$. Choose the $j$ positions for the 3 in $\binom3j$ ways. Each remaining position can take either zero entry. This gives $\binom3j 2^{3-j}$ index lists.

| Mean $j$ | Lists | Probability | Cumulative probability |
|---:|---:|---:|---:|
| 0 | $1(8)=8$ | $8/27$ | $8/27$ |
| 1 | $3(4)=12$ | $12/27$ | $20/27$ |
| 2 | $3(2)=6$ | $6/27$ | $26/27$ |
| 3 | $1(1)=1$ | $1/27$ | $27/27$ |

**Step 2. Measure spread.** The mean of these bootstrap means is $(0+12+12+3)/27=1$. Their exact variance given the observed sample is

$$
\frac{8(0-1)^2+12(1-1)^2+6(2-1)^2+1(3-1)^2}{27}
=\frac{8+0+6+4}{27}=\frac23 .
$$

The bootstrap standard error is **$\sqrt{2/3}\approx0.8165$ retries**. We divided by 27 because we enumerated the whole conditional distribution.

**Step 3. Locate the quantiles.** For 0.025, the first cumulative probability $8/27$ is already large enough. For 0.975, $26/27\approx0.963$ falls short, so take the last value. The percentile interval is **$[0,3]$**. Reflect the endpoints about $\bar x=1$ and reverse their order to obtain the basic interval,

$$
[2(1)-3,2(1)-0]=[-1,2].
$$

The negative endpoint is outside the possible range for a mean retry count. Exact enumeration removes simulation error. With only three observations, it cannot guarantee 95% population coverage.

<!-- page -->

### Solution 7 · Match resampling to the sampling unit

**7. Keep a pair together.** Let $A_i$ and $B_i$ be the old and new times on file $i$. A file, with both its measurements, is the unit sampled independently. Its saving is $D_i=A_i-B_i$.

| Time in seconds | File 1 | File 2 | File 3 | Mean |
|:---|---:|---:|---:|---:|
| Old | 10 | 20 | 30 | 20 |
| New | 9 | 19 | 26 | 18 |
| Saving | 1 | 1 | 4 | 2 |

**Step 1. Resample files.** The estimated saving is $(1+1+4)/3=2$ seconds. A single bootstrap draw of a file selects a saving of 1, 1 or 4 with equal probabilities for the three positions. Its variance is

$$
\frac{(1-2)^2+(1-2)^2+(4-2)^2}{3}
=\frac{1+1+4}{3}=2 .
$$

The three file draws in a resample are independent given the original data. Their mean has variance $3(2)/3^2=2/3$. The paired bootstrap standard error is **$\sqrt{2/3}\approx0.8165$ seconds**.

**Step 2. Break the pairs.** If the two lists are resampled independently, a draw from the old list and a draw from the new list have variances

$$
\begin{aligned}
v_A&=\frac{(10-20)^2+(20-20)^2+(30-20)^2}{3}
=\frac{200}{3},\\
v_B&=\frac{(9-18)^2+(19-18)^2+(26-18)^2}{3}
=\frac{146}{3}.
\end{aligned}
$$

A mean of three draws divides each variance by 3. Independent means have zero covariance, so the variance of their difference is $v_A/3+v_B/3=(200+146)/9=346/9$. The resulting standard error is **$\sqrt{346/9}\approx6.2004$ seconds**.

**Step 3. Explain the gap.** Large files take longer with both programs. Subtracting within a file cancels much of that variation. Independent resampling can pair 10 seconds on one file with 26 seconds on a different file and suggest a saving of $-16$ seconds. Keeping the pairs together preserves the comparison the experiment made.

<!-- page -->

### Solution 8 · Measure coverage without a simulation first

**8. Check a confidence label.** Let $K$ count the correct predictions. The two cases are independent and $p=1/2$, so all four sequences $00,01,10,11$ have probability $1/4$ each. For $K=0,1,2$ the probabilities are $1/4,1/2,1/4$, respectively. The sample accuracy is $\hat p=K/2$.

**Step 1. Inspect Wald.** When $\hat p=0$ or 1, the estimated standard error is zero. The resulting intervals $[0,0]$ and $[1,1]$ both miss $1/2$. For $K=1$, the interval is centered at $1/2$ and contains it.

**Step 2. Inspect Wilson.** To check inclusion of a proposed $p$, use the inequality that defines the Wilson interval,

$$
n(\hat p-p)^2\le z^2p(1-p).
$$

At $p=1/2$, the right side is $1.96^2(1/2)(1/2)=3.8416/4=0.9604$. For either extreme, the left side is $2(1/2)^2=0.5$ and for the middle count it is zero.

| $K$ | Probability | Wald covers? | Wilson left side | Wilson covers? |
|---:|---:|:---:|---:|:---:|
| 0 | $1/4$ | No | 0.5 | Yes |
| 1 | $1/2$ | Yes | 0 | Yes |
| 2 | $1/4$ | No | 0.5 | Yes |

Weight the yes entries by their probabilities. The coverages at this $p$ and $n$ are **$1/2$ for Wald** and **$1/4+1/2+1/4=1$ for Wilson**. Neither procedure achieves exactly 0.95 here. Other true rates can give different results.

**Step 3. Quantify simulation noise.** Each simulated test set gives a 1 if its Wald interval covers and 0 otherwise. This indicator has success probability $c=1/2$. The mean of 10,000 independent indicators has standard error

$$
\sqrt{\frac{c(1-c)}{10{,}000}}
=\frac{\sqrt{1/4}}{100}=0.005.
$$

This is half a percentage point. Simulating more test sets estimates the 50% coverage more precisely. Improving the interval itself requires changing the procedure or the data available to it.

<!-- page -->

### Solution 9 · Use ranks to cover a median

**9. Cover a median.** Write $X_{(j)}$ for the $j$th smallest of the nine times. The observed interval is **$[2,14]$ seconds**, using positions 2 and 8. The population median $m$ is unknown.

**Step 1. Count observations below the target.** By continuity and the median definition, a time equals $m$ with probability zero and falls below $m$ with probability $1/2$. Let $K$ be the number below $m$. Since the times are independent, $K$ has a binomial distribution with 9 trials and probability $1/2$. Its probabilities are

$$
\Pr(K=k)=\binom9k(1/2)^k(1/2)^{9-k}
=\frac{\binom9k}{2^9}=\frac{\binom9k}{512}.
$$

**Step 2. List the misses.** A miss below the interval means $m<X_{(2)}$, so at most one observation is below $m$. A miss above the interval means $m>X_{(8)}$, so at least eight observations are below $m$. These cases cannot occur together. Their combined probability is

$$
\begin{aligned}
\Pr(K=0)+\Pr(K=1)+\Pr(K=8)+\Pr(K=9)
&=\frac{1+9+9+1}{512}\\
&=\frac{20}{512}.
\end{aligned}
$$

The coverage is therefore $1-20/512=492/512\approx0.96094$, or **96.09%**. This calculation needs no assumption about the shape or spread of the continuous distribution.

**Step 3. Move both endpoints inward.** The observed interval becomes $[4,11]$ using positions 3 and 7. Coverage now requires $3\le K\le6$. Two additional counts, $K=2$ and $K=7$, are misses. Each has probability

$$
\frac{\binom92}{512}=\frac{9\cdot8}{2\cdot512}=\frac{36}{512}.
$$

Subtract both from the previous coverage. The result is $(492-36-36)/512=420/512\approx82.03\%$. The shorter interval misses the target of at least 95% coverage. The size of the drop reflects the limited number of ranks available with only nine observations.

<!-- page -->

### Solution 10 · Protect a whole set of intervals

**10. Report ten means together.** A report succeeds only when every one of its ten intervals covers its own population mean. This event is called **simultaneous coverage**.

**Step 1. Assume independence across languages.** With the exact 95% critical value for each interval, the probability of ten successes is the product of the ten coverage probabilities.

$$
\Pr(\text{all ten cover})=(0.95)^{10}\approx0.59874.
$$

The chance of at least one miss is $1-0.59874\approx0.40126$. About four reports in ten would miss one or more language means.

**Step 2. Protect against dependence.** Write $M_j$ for the event that interval $j$ misses, for $j=1,\ldots,10$. The total number of misses is at least one whenever any miss occurs. Adding the ten individual miss probabilities therefore provides an upper bound on the chance of at least one miss. Counting a report with several misses several times can only increase that sum.

Give each interval a miss probability of at most $0.05/10=0.005$. Then

$$
\begin{aligned}
\Pr(\text{at least one miss})
&\le\sum_{j=1}^{10}\Pr(M_j)\le10(0.005)=0.05,\\
\Pr(\text{all ten cover})&\ge1-0.05=0.95.
\end{aligned}
$$

This equal division of the total error allowance is the **Bonferroni adjustment**. It does not require independence across languages.

**Step 3. Construct the intervals.** Each two-sided interval assigns $0.005/2=0.0025$ to each tail. Its upper critical point is the standard normal quantile at $1-0.0025=0.9975$. For language $j$, use the sample mean $\bar X_j$, known standard deviation $\sigma_j$ and sample size $n_j$ to form

$$
\bar X_j\ \pm\ 2.80704\frac{\sigma_j}{\sqrt{n_j}}.
$$

With the data unchanged, both the old and new widths contain the same factor $2\sigma_j/\sqrt{n_j}$. Divide the critical values to get a width ratio of about $2.80704/1.96\approx1.432$. Each interval is about **43.2% wider**. The extra width buys a coverage guarantee for the entire report.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Build an interval and check its coverage

**Define the target and the independent unit.** Hold the population parameter $\theta$ fixed. A procedure returns $C(X)=[L(X),U(X)]$ from a random sample. Its coverage is $\Pr_\theta(L(X)\le\theta\le U(X))$. The nominal confidence level $1-\alpha$ is the target. An approximate rule can miss that target.

**Choose the interval for the question.** Let $n$ be the number of independent observations, $z=z_{1-\alpha/2}$ and $t=t_{n-1,1-\alpha/2}$. At 95% confidence $z\approx1.96$.

| Target and model | Interval or bound |
|:---|:---|
| Gaussian mean, known $\sigma$ | $\bar x\pm z\sigma/\sqrt n$ |
| Gaussian mean, unknown $\sigma$ | $\bar x\pm ts/\sqrt n$ |
| One future iid Gaussian value, unknown $\sigma$ | $\bar x\pm ts\sqrt{1+1/n}$ |
| One-sided upper failure bound after zero failures | $1-\alpha^{1/n}$ for iid binary trials |

For a binary fraction $\hat p=k/n$, the approximate Wilson interval is

$$
\frac{k+z^2/2\ \pm\ z\sqrt{n\hat p(1-\hat p)+z^2/4}}{n+z^2}.
$$

**Resample.** For iid data draw $n$ indices with replacement and recompute the entire statistic. Keep paired measurements together. For independent groups with related rows, resample groups. Repeat $B$ times. The SD of the replicates estimates the SE. Use one-based ranks $\lceil Bq\rceil$ for empirical quantiles.

| Interval | Endpoints using the lower and upper quantiles $l,u$ |
|:---|:---|
| Percentile | $[l,u]$ from the resampled statistics |
| Basic | $[2\hat\theta-u,\ 2\hat\theta-l]$ from the same quantiles |

**Check.** Simulate $R$ independent datasets from a known population. Build one interval per dataset. Record the fraction $\hat c$ containing the truth, the estimated simulation SE $\sqrt{\hat c(1-\hat c)/R}$ and the average width. Increasing $B$ improves numerical precision within a bag. Increasing $R$ improves the coverage check. Increasing $n$ supplies more observations.

**Report** the target, sample size, interval, method, sampling unit, assumptions and any model selection or retraining. Use posterior areas for credible intervals and future outcomes for prediction intervals.

<!-- page -->

### Mini project · How many voices did the model hear?

A voice assistant sometimes misunderstands a spoken command. The team freezes the recognizer, meaning that its behavior stays fixed throughout evaluation. It recruits 60 speakers independently from its intended audience. Each speaker records eight short clips. A reviewer checks whether the assistant misunderstood each command.

**What should we resample to get a 95% confidence interval for the error rate?** The spreadsheet contains 480 clips but only 60 speakers. Our target is the chance of a mistake on a fresh clip from a randomly selected speaker. We will see how often each resampling method covers that target.

### Step 1. Make a test set with a known answer

Use a synthetic population. Speaker $i$ has a personal error probability $P_i$ that equals 0.10 or 0.70 with equal chances. This large difference makes the dependence easy to see. Given $P_i$, errors on that speaker's clips occur independently with probability $P_i$. Different speakers and their clips are independent. Averaging over speakers gives the target

$$
p=\tfrac12(0.10)+\tfrac12(0.70)=0.05+0.35=0.40 .
$$

```python
import numpy as np

def collect(rng, speakers, m):
    high = rng.random(speakers) < 0.5
    rates = np.where(high, 0.70, 0.10)
    return rng.binomial(m, rates)

one_rng = np.random.default_rng(1721)
mistakes = collect(one_rng, 60, 8)
print("Counts", np.bincount(mistakes, minlength=9))
print("Overall", mistakes.sum(), mistakes.mean() / 8)
```

The array `high` marks speakers assigned the higher rate. The function `where` looks up each rate. The function `binomial` then draws one count of mistakes for each speaker's $m$ clips. The array `mistakes` contains those 60 counts. The seed 1721 was chosen to illustrate a sample where the intervals disagree. Later we will keep every sample from a fresh experiment.

| Mistakes per speaker | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Number of speakers | 17 | 11 | 6 | 2 | 4 | 6 | 8 | 5 | 1 |

Multiply each count by the number of speakers in its column and add. This gives $0+11+12+6+16+30+48+35+8=166$ mistakes. The observed error rate is $166/(60\cdot8)\approx0.34583$.

<!-- page -->

### Step 2. Build two percentile intervals from the same sample

Write $g$ for the number of speakers, $m$ for the clips per speaker and $n=gm$ for the number of clips. Let $K_i$ count recognition errors on speaker $i$’s clips. Write $\widehat P=\sum_i K_i/n$ for the estimator and $\hat p$ for its observed value.

**Resample individual clips.** Each independent draw from the 480 observed outcomes has chance $\hat p$ of selecting a mistake. The number of mistakes in $n$ draws with replacement therefore follows a binomial distribution with parameters $n,\hat p$. We can draw this total directly. The shortcut reproduces the result of resampling individual binary outcomes for a sample proportion.

**Resample speakers.** Each speaker is a **cluster**, a group of observations that belong together. Select $g$ speakers with replacement and keep all $m$ recordings each time a speaker is selected. For our statistic, taking each selected speaker's count gives exactly the same result as copying every clip in the group.

```python
def intervals(rng, counts, m, B):
    g = counts.size
    n = g * m
    observed = counts.sum() / n
    clip_totals = rng.binomial(n, observed, size=B)
    rows = rng.integers(g, size=(B, g))
    speaker_totals = counts[rows].sum(axis=1)
    totals = np.stack([clip_totals, speaker_totals])
    return np.quantile(totals / n, [0.025, 0.975],
                       axis=1, method="inverted_cdf")
```

In `rows`, each of the $B$ rows lists the indices of one bootstrap sample of speakers. Choosing speaker 7 twice contributes that speaker's count twice. Each row of `counts[rows]` sums to one total. Dividing by $n$ gives the rate.

`stack` puts clip totals in the first row and speaker totals in the second. The quantiles run across the $B$ replicates in each row. The returned array has two rows, lower then upper, and two columns, clips then speakers. For probability $q$, `inverted_cdf` selects the value with one-based sorted rank $\lceil qB\rceil$.

> **Why keep counts?** The order of errors within a speaker cannot change the overall fraction. A question about consecutive errors would require the original sequences.

<!-- page -->

### Step 3. Inspect one report before simulating coverage

For this single sample use $B=19{,}999$ resamples per method. The lower and upper ranks are $\lceil0.025(19{,}999)\rceil=500$ and $\lceil0.975(19{,}999)\rceil=19{,}500$.

```python
single = intervals(one_rng, mistakes, 8, 19_999)
lo, hi = single
print("Lower, upper, width")
print(np.column_stack([lo, hi, hi-lo]))
print("SE from speaker rates",
      (mistakes/8).std(ddof=1) / np.sqrt(60))
```

| Resampling unit | Lower | Upper | Width | Covers 0.40? |
|:---|---:|---:|---:|:---:|
| One clip | 0.30417 | 0.38958 | 0.08542 | No |
| One speaker | 0.26458 | 0.42917 | 0.16458 | Yes |

Both intervals describe the same observed error rate of 34.58%. The interval that resamples whole speakers is almost twice as wide. We can check its scale without bootstrapping.

### A check based on the speaker rates

The 60 speaker rates $K_i/8$ are independent and receive equal weight. Their average equals $\hat p$ because each speaker supplied the same number of clips. For the count table in Step 1,

$$
\begin{aligned}
\sum_i K_i^2
&=11+4(6)+9(2)+16(4)+25(6)\\
&\quad+36(8)+49(5)+64=864.
\end{aligned}
$$

Write $\bar K=166/60$. Expanding the sum of squared deviations gives $\sum_i(K_i-\bar K)^2=\sum_i K_i^2-60\bar K^2$. Divide by $8^2$ to convert the count deviations to squared rate deviations, by 59 for the sample variance and by 60 for the variance of the mean.

$$
\widehat{\operatorname{SE}}(\widehat P)=
\sqrt{\frac{864-166^2/60}{8^2\cdot59\cdot60}}
\approx0.04227 .
$$

A normal approximation suggests a full width of $2(1.96)(0.04227)\approx0.1657$, close to the speaker bootstrap width. One interval hitting the target does not establish the method's coverage. We need repeated samples for that.

<!-- page -->

### Step 4. Calculate the missing variation

Write $X_{ij}=1$ for a mistake on clip $j$ from speaker $i$ and 0 otherwise. For one clip the mean is 0.40 and the variance is $0.40(0.60)=0.24$. For two different clips from the same speaker, both can be mistakes. Given the speaker's rate $P_i$, this event has probability $P_i^2$. Average over the two possible rates.

$$
\begin{aligned}
E[X_{i1}X_{i2}]&=\tfrac12(0.10)^2+\tfrac12(0.70)^2=0.25,\\
\operatorname{Cov}(X_{i1},X_{i2})&=0.25-(0.40)(0.40)=0.09 .
\end{aligned}
$$

Each speaker contributes $m$ variance terms. There are $m(m-1)/2$ distinct pairs of clips per speaker, and each covariance enters twice in the variance of a sum. Other speakers contribute zero covariance. Since the overall error fraction divides the total by $gm$, its variance is

$$
\begin{aligned}
\operatorname{Var}(\widehat P)
&=\frac{g[m(0.24)+2\cdot m(m-1)(0.09)/2]}{(gm)^2}\\
&=\frac{0.24+(m-1)(0.09)}{gm}.
\end{aligned}
$$

```python
def model_errors(g, m):
    separate = np.sqrt(0.24 / (g*m))
    together = np.sqrt((0.24 + (m-1)*0.09) / (g*m))
    return separate, together

for m in (1, 2, 4, 8):
    print(m, model_errors(60, m))
```

Ignoring dependence drops the term $(m-1)(0.09)$. With eight clips per speaker the two standard errors are

$$
\sqrt{\frac{0.24}{480}}\approx0.02236,\qquad
\sqrt{\frac{0.24+7(0.09)}{480}}\approx0.04257 .
$$

The actual standard error is about 1.90 times the value calculated under independence. Each extra clip from one speaker tells us more about that speaker. The number of independent draws from the speaker population stays at 60.

<!-- page -->

### Step 5. Measure coverage in fresh evaluations

Keep the recognizer and speaker population fixed. Try $m=1,2,4,8$ clips per speaker. For each choice, recruit 60 fresh speakers in each of 2,000 simulated evaluations. Build both intervals from each dataset. A **hit** means that the lower endpoint is at most 0.40 and the upper endpoint is at least 0.40.

There are two levels of repetition. The outer loop generates fresh evaluations. Inside one evaluation each method draws $B=999$ resamples. This smaller $B$ makes the study quicker. It measures coverage for the procedure using 999 redraws, including variability from that finite number of draws.

```python
def coverage_run(m, repeats, B):
    rng = np.random.default_rng(1750 + m)
    hits = np.zeros((repeats, 2), dtype=bool)
    widths = np.zeros((repeats, 2))
    centers = np.zeros(repeats)
    for i in range(repeats):
        data = collect(rng, 60, m)
        centers[i] = data.mean() / m
        low, high = intervals(rng, data, m, B)
        hits[i] = (low <= 0.4) & (0.4 <= high)
        widths[i] = high - low
    return hits, widths, centers

repeats = 2_000
B = 999
study = {}
for m in (1, 2, 4, 8):
    study[m] = coverage_run(m, repeats, B)
```

The seed changes with $m$. Each row of `hits` stores two true or false values, one per method. The symbol `&` requires both endpoint conditions. Each row of `widths` records the two interval lengths. Both methods share the same observed rate, which we store in `centers`.

### Predict the result for eight clips per speaker

An interval using the independence formula has approximate half-width $1.96(0.02236)\approx0.04383$. In units of the true standard error, this is only $0.04383/0.04257\approx1.03$. If the sample rate is approximately normal and the half-width stays near that number, coverage should be roughly

$$
\Pr(-1.03\le Z\le 1.03)=2\Phi(1.03)-1\approx0.697,
$$

where $Z$ is standard normal and $\Phi$ is its cumulative distribution function. This is a rough prediction because interval endpoints change with the data and the counts are discrete.

<!-- page -->

### Step 6. Compare coverage, width and precision

In one column of `hits`, the average of the true or false values is the fraction of evaluations that covered 0.40. With $R$ independent evaluations and coverage estimate $\hat c$, the estimated standard error of that fraction is $\sqrt{\hat c(1-\hat c)/R}$. Calculate it separately for each column.

```python
for m, (hits, widths, centers) in study.items():
    coverage = hits.mean(axis=0)
    se = np.sqrt(coverage * (1 - coverage) / repeats)
    print(m, hits.sum(axis=0), coverage, se)
    print("Width and SD", widths.mean(axis=0),
          centers.std(ddof=1))
```

![The bars on the left extend two simulation standard errors on either side of each estimate. Points are offset slightly to show both methods. On the right, width is in percentage points. Each step doubles the clips per speaker.](figures/ch17-project.png)

With one clip each, resampling clips and resampling speakers define the same bootstrap distribution. Separate random draws give slightly different results. With eight clips each, the clip method's coverage drops to 69.95%, close to our prediction. The speaker method covers in 94.90% of evaluations. Its mean width of 16.57 percentage points reflects the variation lost by breaking up speakers.

<!-- page -->

### Step 7. Compare the methods on matched evaluations

For each $m$, check the sample standard deviation of the 2,000 observed rates against the true standard error derived in Step 4. The two columns of hit counts refer to the same evaluations.

| Clips per speaker | Clip hits | Speaker hits | SD of rates | True SE |
|---:|---:|---:|---:|---:|
| 1 | 1,922 | 1,918 | 0.06326 | 0.06325 |
| 2 | 1,837 | 1,923 | 0.05155 | 0.05244 |
| 4 | 1,699 | 1,922 | 0.04489 | 0.04610 |
| 8 | 1,399 | 1,898 | 0.04292 | 0.04257 |

At eight clips, the two estimated coverages have standard errors of about 1.03 and 0.49 percentage points. To measure uncertainty about the **difference** in coverage, keep the two outcomes from each evaluation paired.

Let $D_i$ be the speaker hit indicator minus the clip hit indicator in evaluation $i$. A value of $+1$ means only the speaker interval covered. A value of $-1$ means only the clip interval covered. If the methods agree, $D_i=0$.

```python
paired_hits = study[8][0].astype(int)
gain = paired_hits[:, 1] - paired_hits[:, 0]
print("Gain and SE", gain.mean(),
      gain.std(ddof=1) / np.sqrt(repeats))
print("Only speaker", (gain == 1).sum())
print("Only clip", (gain == -1).sum())
```

The conversion `astype(int)` turns each outcome into 1 or 0 before subtraction. There were 499 values of $+1$, none of $-1$ and $2{,}000-499=1{,}501$ ties. The estimated gain is $\bar D=499/2{,}000=0.2495$. Since $\sum_i D_i^2=499$, the estimated standard error of the gain is

$$
\sqrt{\frac{499-2{,}000(0.2495)^2}{1{,}999\cdot2{,}000}}
\approx0.00968.
$$

That is a difference of 24.95 percentage points with a simulation standard error of about 0.97 points. Increasing the number of redraws inside one study cannot restore the lost dependence. The choice of sampling unit changes which variation we measure.

<!-- page -->

### Step 8. Plan a new evaluation with a fixed clip budget

The team can now label 480 clips. Compare plans that split those clips evenly among different numbers of independently sampled speakers. Assume recruiting speakers is easy and the cost is entirely per clip. With $gm=480$, Step 4 gives

$$
\operatorname{SE}(\widehat P)
=\sqrt{\frac{0.24+(m-1)(0.09)}{480}} .
$$

```python
for m in (1, 2, 4, 8):
    g = 480 // m
    print(g, m, model_errors(g, m)[1])
```

The operator `//` gives the integer quotient. Each listed $m$ divides 480 exactly.

| Speakers | Clips per speaker | Total clips | True SE in percentage points |
|---:|---:|---:|---:|
| 480 | 1 | 480 | 2.24 |
| 240 | 2 | 480 | 2.62 |
| 120 | 4 | 480 | 3.26 |
| 60 | 8 | 480 | 4.26 |

The earlier comparison held the number of speakers fixed, so extra clips helped. This comparison holds the total number of clips fixed. For our target and cost model, the smallest standard error comes from recruiting the most speakers.

> **Example report.** We observed 166 errors on 480 commands from 60 independently recruited speakers. Our estimate was 34.6%, with a 95% percentile bootstrap interval of 26.5% to 42.9% based on 19,999 resamples of whole speakers. Each speaker contributed eight commands. This interval measures sampling uncertainty for a fixed recognizer in the population represented by these speakers.

Unequal numbers of clips require a decision about weighting. Averaging the speaker rates gives each person equal influence. Pooling all clips gives greater influence to people who contributed more. Also check that recruited speakers represent the intended audience. Resampling cannot supply missing groups.

### Your turn

Run `hits16, widths16, rates16 = coverage_run(16, repeats, B)`. Submit the two coverage estimates and mean widths, plus the observed standard deviation of `rates16`. Before running, compare $0.24/(60m)$ with the true variance, which simplifies to $0.09/60+0.15/(60m)$. What happens as $m$ grows while the number of speakers stays at 60?

> **Next chapter.** Would a revised recognizer reduce the error rate? Chapter 18 introduces hypothesis tests and randomized A/B comparisons.
