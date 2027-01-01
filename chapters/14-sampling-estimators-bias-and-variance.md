# Chapter 14 · Sampling, estimators, bias and variance

## 1. Why it matters in AI

Two reviewers check the same 60 predictions from a program that reads handwritten digits. They agree on every mistake. One reports an error rate of **21.7%**. The other reports **12.9%**. Which number should go on the dashboard for all 597 predictions?

Here is how the reviewers chose the images. They suspected the program often confused other digits with a nine. They picked 30 images that the program read as nine and 30 that it read as something else. The program's prediction was available before a person checked the correct answer.

| Program's prediction | In the full collection | Checked | Mistakes found |
|:---|---:|---:|---:|
| Nine | 75 | 30 | 10 |
| Any other digit | 522 | 30 | 3 |
| Total | 597 | 60 | 13 |

The first reviewer divided 13 by 60. The second gave each group's error rate a weight based on its share of the 597 images. Only about one eighth of all predictions were nines, yet half the checked images came from that group.

This is our first problem in **statistical inference**, the use of observed data to learn about a larger collection or the process that produced them. We will reproduce this particular audit, a systematic check of predictions, in the mini project. We will then ask how both calculations perform over many possible audits.

### A real example from AI evaluation

In [Gender Shades](https://proceedings.mlr.press/v81/buolamwini18a.html), Joy Buolamwini and Timnit Gebru studied commercial systems that classified faces by gender. They assembled a benchmark, a collection used to evaluate systems, with more balanced representation across skin types and gender categories. Reporting errors by group revealed disparities that a single overall score could hide.

Giving each group enough examples to assess its error rate is valuable. To summarize errors for a particular user population, we also need to know how often each group occurs there. The data needed to answer those two questions can differ.

> **Your goal.** State exactly what you want to learn, describe how records enter the sample and compare two rules for turning the sample into a number. Measure how far each rule is off on average and how much its answers vary.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 From one record to a sample

A **unit** is one thing we can select. It could be a message, a customer or an entire conversation. A **population** is the collection or distribution we want to describe. A **sample** consists of the units selected and the observations made on them. Let $N$ denote the size of a finite population and $n$ the number of observations in a sample.

Capital letters such as $X_i$ stand for random quantities before observation. A lowercase $x_i$ records the value we actually saw. The index $i$ is a position in the sample. A bar denotes an average.

$$
\bar X_n=\frac1n\sum_{i=1}^n X_i,\qquad
\bar x_n=\frac{x_1+\cdots+x_n}{n}.
$$

For example, take three measurements of how long a program takes to answer. The possible average $\bar X_3$ is random. For observed times 2, 5 and 2 seconds, the recorded average is $\bar x_3=(2+5+2)/3=3$ seconds.

### A rate is also an average

An **indicator** is 1 when a specified event occurs and 0 otherwise. Write $X_i=1$ for a mistake and $X_i=0$ for a correct prediction. If the probability of an error is $p$, this is a Bernoulli variable. Its expectation is $1p+0(1-p)=p$.

For the sample $(0,1,0,0,1)$, there are $K=2$ errors in $n=5$ positions. Its error rate is $\bar x_5=K/n=2/5=0.40$. The complementary accuracy is $1-0.40=0.60$.

If the sample instead had one mistake, the error rate would be $1/5=0.20$. The drop is 0.20, or **20 percentage points**. Relative to the old rate, the reduction is $0.20/0.40=0.50$, or 50%. We will usually measure errors in fractions and convert them to percentage points by multiplying by 100.

<!-- page -->

### 2.2 Average, spread and shared variation

The **expectation** $E[X]$ is the probability-weighted average of a random variable $X$. Write $\mu$ for its mean. The **variance** $\sigma^2$ averages the squared distance from $\mu$. Its nonnegative square root $\sigma$ is the **standard deviation** (SD).

$$
\mu=E[X],\qquad
\sigma^2=\operatorname{Var}(X)=E[(X-\mu)^2]=E[X^2]-\mu^2 .
$$

The last equality follows by expanding the square and using $E[X]=\mu$. A Bernoulli variable satisfies $X^2=X$. Consequently $E[X^2]=p$ and $\operatorname{Var}(X)=p-p^2=p(1-p)$.

The **covariance** of two variables $X,Y$ averages the product of their deviations. Expanding the product gives the second formula.

$$
\operatorname{Cov}(X,Y)=E[(X-E[X])(Y-E[Y])]
=E[XY]-E[X]E[Y].
$$

For fixed numbers $a,b$, Chapter 11 gave these rules when the second moments are finite.

$$
\begin{aligned}
E[aX+bY]&=aE[X]+bE[Y],\\
\operatorname{Var}(aX+bY)&=a^2\operatorname{Var}(X)+b^2\operatorname{Var}(Y)\\
&\quad+2ab\operatorname{Cov}(X,Y).
\end{aligned}
$$

Adding a fixed number shifts the mean without changing the variance. Independent variables have covariance zero. With dependent observations, check the covariance before dropping the last term.

### What Chapter 13 lets us use

An **iid sample** consists of independent observations with the same distribution. For a common mean $\mu$ and finite variance $\sigma^2$,

$$
E[\bar X_n]=\mu,\qquad
\operatorname{Var}(\bar X_n)=\frac{\sigma^2}{n},\qquad
\operatorname{SD}(\bar X_n)=\frac{\sigma}{\sqrt n}.
$$

The law of large numbers says that for any fixed tolerance $\varepsilon>0$, the probability of an average missing $\mu$ by at least $\varepsilon$ tends to zero as $n$ grows. We will see why the population supplying these observations must be named carefully.

<!-- page -->

### 2.3 Count the samples that could have happened

In **uniform sampling with replacement**, each draw picks one of $N$ units with probability $1/N$. We return it to the list and make the next draw independently. The same unit can appear again. The $N^n$ possible ordered lists of $n$ draws have equal probability $1/N^n$.

In **uniform sampling without replacement**, draw one unit uniformly, set it aside and repeat among those remaining. For $1\le n\le N$, an ordered list of distinct units has probability

$$
\frac1N\frac1{N-1}\cdots\frac1{N-n+1}
=\frac{(N-n)!}{N!}.
$$

A factorial $m!$ multiplies the integers from 1 to $m$, with $0!=1$. Each set of $n$ distinct units has $n!$ orders. The number of such sets is the combination count from Chapter 2,

$$
\binom Nn=\frac{N!}{n!(N-n)!}.
$$

Its reciprocal $1/\binom Nn$ is the probability of each set. We call this selection rule **simple random sampling without replacement**, abbreviated **SRS** in this chapter. Some books use SRS differently. Here the $n$ units are always distinct.

### What changes on the second draw?

A file has four records labeled A, B, C and D. Suppose the first draw gives A.

| Second draw | With replacement | Without replacement |
|:---|---:|---:|
| A | $1/4$ | 0 |
| B | $1/4$ | $1/3$ |
| C | $1/4$ | $1/3$ |
| D | $1/4$ | $1/3$ |

With replacement, there are $4^2=16$ equally likely ordered pairs. The unordered event “one A and one B” has probability $2/16$ because AB and BA both qualify. The pair AA has only one order and probability $1/16$.

Without replacement, there are $4(3)=12$ equally likely ordered pairs, so the set consisting of A and B has probability $2/12=1/6$. This agrees with $1/\binom42$. On the next page we can list every possible set.

<!-- page -->

## 3. Intuition in plain English

### 3.1 Six envelopes and one unknown average

Imagine four completed jobs on an AI server. Their processing times are A = 1, B = 3, C = 5 and D = 7 seconds. We can see the whole list while we learn. The person doing the measurement can open only one of six sealed envelopes. Each contains the times for a different pair of jobs.

Shuffle the envelopes well and draw one. Taking the average of the two times is a rule for guessing the mean of all four. The rule is an **estimator**. The number it returns for a particular envelope is an **estimate**.

![All six two-job samples have the same chance. Two different envelopes give the same estimate of four seconds.](figures/ch14-pairs.svg)

We know the target is $(1+3+5+7)/4=4$ seconds. If the chosen envelope contains A and B, the estimate is $(1+3)/2=2$. The rule missed by 2 seconds. Does that mean the rule usually reports times that are too short?

Open all six envelopes to find out. The estimates are 2, 3, 4, 4, 5 and 6. Their average is $(2+3+4+4+5+6)/6=4$ seconds. The low results balance the high ones exactly.

The **sampling distribution** gives the probabilities of the different estimates across all the samples this procedure can produce. Here the value 4 has probability $2/6$. Each of 2, 3, 5 and 6 has probability $1/6$.

<!-- page -->

### 3.2 A scale can be steady and still read low

Imagine weighing the same parcel many times. One scale gives a wide range of readings centered on the correct weight. A second scale always reads a little low but barely moves. To choose between them, we need to separate **bias**, the signed difference between the average reading and the target, from **variance**, the spread around the scale's own average measured by squared deviations.

Try three rules on the same six envelopes. Call the pair average $T$. For $U$ add one second to $T$. For $V$ average $T$ with a fixed reference value of 3 seconds. We chose that reference before opening an envelope.

![One dot per envelope for each rule. Adding one shifts every answer. Averaging with the reference compresses the distances between answers.](figures/ch14-estimates.svg)

The target is 4 seconds. Rule $T$ centers there. Rule $U=T+1$ centers at 5 seconds with exactly the same spread. Rule $V=(T+3)/2$ centers at $(4+3)/2=3.5$ seconds and cuts each distance from its own center in half.

Suppose the cost is proportional to **squared error**, the square of the difference between an estimate and its target. A two-second mistake then costs four times as much as a one-second mistake. Which rule would you choose now?

Rule $V$ sacrifices some accuracy in its center to avoid extreme answers. We will calculate whether that trade pays off here and show why the same choice can fail for a different population.

<!-- page -->

### 3.3 Two ways the sampling plan can change the answer

Write four job identifiers on cards and imagine two machines for choosing a pair. The first uses the six envelopes. The second flips a fair coin and gives you either AB or CD. Every job still has a one-half chance of being selected.

| Feature | Six envelopes | Coin chooses AB or CD |
|:---|:---|:---|
| Possible pairs | All six | Only two |
| Chance of selecting A | $3/6=1/2$ | $1/2$ |
| Chance of selecting A and B together | $1/6$ | $1/2$ |
| Possible pair means | 2, 3, 4, 5, 6 | 2, 6 |
| Average of estimates | 4 | $(2+6)/2=4$ |

Both methods center the sample mean on 4. Under the second, every estimate is two seconds away from 4. Equal chances for individuals can coexist with very different chances for pairs. This affects the precision of an estimate. **Precision** here means how tightly the estimates cluster across repeated samples.

### A job that cannot enter the sample

Now suppose the program records only jobs that finish in under 7 seconds. D disappears. A perfectly randomized selection of two jobs from the remaining records can produce AB, AC or BC. The pair means are

$$
\frac{1+3}{2}=2,\qquad
\frac{1+5}{2}=3,\qquad
\frac{3+5}{2}=4 .
$$

Their average is $(2+3+4)/3=3$ seconds. The estimate is centered one second below the target for all four jobs. Even if we read every recorded time, their average would still be 3.

> **Keep two questions separate.** Which units can enter the sample and how often? Once the sample is in hand, what rule turns its values into an estimate? Changing either choice can change the result.

<!-- page -->

## 4. Formal definitions and assumptions

### 4.1 Identify the target before doing arithmetic

A **parameter** is a fixed numerical feature of a population or probability model. The **estimand** is the particular quantity we intend to estimate. We use the Greek letter $\theta$ (theta) for this target. In this chapter the sample changes from one repetition to another while the target stays fixed.

**A finite collection.** Let $y_j$ be the value of unit $j$ in a population of $N$ units, numbered $j=1,\ldots,N$. For the moment imagine the values written on the back of cards. They exist even when we cannot see them. Define the population mean and variance by

$$
\mu_N=\frac1N\sum_{j=1}^N y_j,\qquad
\sigma_N^2=\frac1N\sum_{j=1}^N(y_j-\mu_N)^2.
$$

The divisor is $N$ because we are describing all $N$ values. A uniform draw from the list has exactly this mean and variance. A **census** observes every unit. We will usually see only the values on selected cards.

For the four jobs, the target $\theta=\mu_4$ is 4 seconds. The population variance is

$$
\sigma_4^2=\frac{(1-4)^2+(3-4)^2+(5-4)^2+(7-4)^2}{4}
=\frac{9+1+1+9}{4}=5\ \text{s}^2.
$$

**A process that generates new data.** If $X$ is the time for a future request under specified operating conditions, we might instead choose $\theta=\mu=E[X]$. Here a probability distribution defines the target. Measuring every request from yesterday reveals yesterday's mean exactly. Using that value to describe tomorrow needs assumptions connecting the two days.

### Specify the unit and its weight

“Average error” can refer to a uniformly chosen message or a uniformly chosen customer. Suppose one customer sends nine messages with zero errors. Another sends one message with one error. The message-weighted error rate is $1/10=0.10$. Giving each customer's rate equal weight gives $(0/9+1/1)/2=0.50$. We have changed the question, even with complete data.

<!-- page -->

### 4.2 Sampling frames and designs

The **sampling frame** is the list or mechanism from which units can actually be selected. The **sampling design** is the rule assigning probabilities to possible samples. A **probability sample** uses a specified random design with a known, positive chance of including each unit on the frame. A **convenience sample** takes units because they are easy to obtain. An online feedback form, for example, may attract customers with unusual experiences.

For a finite list let $\mathcal S$ be the random set of selected units and let

$$
I_j=\mathbf 1_{\{j\in\mathcal S\}},\qquad
\pi_j=P(j\in\mathcal S)=E[I_j].
$$

The symbol $\in$ means “belongs to.” The **inclusion probability** $\pi_j$ is the chance that unit $j$ is selected at least once. When sampling with replacement, this can differ from its chance on a single draw.

| Design | How to draw | What to watch |
|:---|:---|:---|
| Simple random sample | Choose $n$ distinct units so all size-$n$ sets are equally likely. | The draws are dependent. |
| Stratified sample | Split the list into groups and sample independently within each. | The groups can have different sampling fractions. |
| Cluster sample | Select groups at random and observe all or some members of the selected groups. | Members can share the same conditions. |
| Systematic sample | For integer step size $k$ with $N=nk$, draw a random start among the first $k$ units and take every $k$th unit. | Repeating patterns in list order can increase variability. |

A group sampled separately in a stratified design is a **stratum**. The plural is **strata**. For example, take a random sample of messages from every language. In a cluster design, we might instead choose ten conversations and read every message in them.

A **coverage error** arises when the frame fails to match the target population. **Nonresponse** occurs when a selected unit supplies no usable measurement. Random selection from a complete list can still produce a distorted set of observed answers if response depends on the answer itself.

<!-- page -->

### 4.3 From a statistic to a point estimate

A **statistic** is a quantity computed from the observed data and known information, without requiring unknown population values. For example, the sample maximum and the number of errors are statistics. The difference between a sample mean and an unknown population mean cannot be calculated from the sample alone.

A **point estimator** is a rule that uses the data to report a single number for a target. Let $g$ denote the rule. When only the observed values are needed, we write

$$
T=g(X_1,\ldots,X_n),\qquad
t=g(x_1,\ldots,x_n).
$$

Capital $T$ denotes the random estimator before observing the data. Lowercase $t$ denotes the realized estimate. Another common notation is $\hat\theta$, pronounced “theta hat.” Some rules also use sampled identifiers, group labels or known inclusion probabilities. Include those inputs when stating the rule.

### One observed sample, several estimators

Suppose we observe four response times $(2,3,4,11)$ seconds in that order and want to estimate a population mean.

| Rule | Estimator | Estimate in seconds |
|:---|:---|:---|
| Report the first time | $X_1$ | 2 |
| Report the average | $\bar X_4$ | $(2+3+4+11)/4=5$ |
| Report the middle of the sorted list | Sample median | $(3+4)/2=3.5$ |
| Average the sample mean with 3 seconds | $(\bar X_4+3)/2$ | $(5+3)/2=4$ |

Which of these is closest to the target? We cannot tell from these four values alone. In particular, the median summarizes the center of an ordered list. In a skewed distribution its population target may differ from the mean.

To assess a rule, we must say what stays fixed and what is repeated. In a finite audit, the file and prediction program stay fixed while the selected units vary. In an iid experiment we regenerate the observations from the same distribution. Both give a sampling distribution for $T$, but the two distributions need not be identical.

<!-- page -->

### 4.4 Bias, variance and standard error

Let $\theta$ be a fixed real target and let $T$ be a real-valued estimator with finite second moment. Every expectation below averages over the specified sampling process. Write $m_T=E[T]$ for the center of the sampling distribution.

The **estimation error** in a realized sample is $t-\theta$. Its sign records the direction of the miss. The **bias** of the rule is its expected signed error.

$$
\operatorname{Bias}(T)=E[T-\theta]=E[T]-\theta=m_T-\theta.
$$

A positive bias means that the rule tends to report high values on average. A negative bias means it tends to report low values. A rule is **unbiased** for a target over a class of populations if its expectation equals that target in every population in the class. A rule that happens to be centered correctly at one parameter value may fail elsewhere.

The **variance of an estimator** measures its spread around its own center. Its square root is the **standard error** (SE).

$$
\operatorname{Var}(T)=E[(T-m_T)^2],\qquad
\operatorname{SE}(T)=\sqrt{\operatorname{Var}(T)}.
$$

For a rule estimating seconds, bias and SE are measured in seconds. Variance is measured in seconds squared. We distinguish the theoretical SE from an **estimated SE**, a number calculated from available data to approximate the theoretical quantity.

### How to read the three numbers

Suppose $T$ reports 3 or 7 seconds, each with probability one half, and $\theta=4$ seconds. The observed error could be $3-4=-1$ or $7-4=3$. Across samples,

$$
\begin{aligned}
m_T&=(3+7)/2=5,\\
\operatorname{Bias}(T)&=5-4=1,\\
\operatorname{Var}(T)&=[(3-5)^2+(7-5)^2]/2=(4+4)/2=4,\\
\operatorname{SE}(T)&=\sqrt4=2 .
\end{aligned}
$$

The rule has positive bias even though half the estimates are too low. Bias describes repeated use of the rule. One observed error can have either sign.

<!-- page -->

### 4.5 Loss, mean squared error and consistency

A **loss** assigns a numerical cost to an estimate when the target is known. Smaller is better. Under **squared error loss** the cost is $(t-\theta)^2$. This penalizes large misses heavily. A different decision might call for absolute error $|t-\theta|$ or a higher cost for underestimation than for overestimation.

The **risk** of a rule is its expected loss. With squared error loss, risk is the **mean squared error** or **MSE**. The **root mean squared error** or **RMSE** converts the result back to the target's units.

$$
\operatorname{MSE}(T)=E[(T-\theta)^2],\qquad
\operatorname{RMSE}(T)=\sqrt{\operatorname{MSE}(T)}.
$$

For the 3-or-7 rule at $\theta=4$, the MSE is $[(-1)^2+3^2]/2=5$ seconds squared. Its RMSE is $\sqrt5\approx2.236$ seconds. The SE was 2 seconds. The difference comes from the bias, which we will isolate algebraically.

The risk can change when the true parameter changes. We will write $\operatorname{MSE}_p(T)$ when we want to emphasize that the true event probability is $p$.

### What happens as the sample grows?

Let $T_n$ denote a rule used with a sample of size $n$. We call the sequence **consistent** for $\theta$ if for every fixed tolerance $\varepsilon>0$,

$$
\lim_{n\to\infty}P(|T_n-\theta|\ge\varepsilon)=0 .
$$

This is convergence in probability from Chapter 13. The probability of missing by any fixed positive amount eventually becomes arbitrarily small. **Asymptotically unbiased** means only that $\operatorname{Bias}(T_n)\to0$. The second condition concerns the center alone.

For a fixed finite population sampled without replacement, $n$ can grow only up to $N$. We can discuss an exact census or study a sequence of larger populations with a specified design. Our $n\to\infty$ examples will use repeated draws from a fixed distribution.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Separate the two sources of squared error

The estimation error compares $T$ with the fixed target $\theta$. Variance compares $T$ with its own average $m_T=E[T]$. To connect them, add and subtract $m_T$.

$$
T-\theta=(T-m_T)+(m_T-\theta).
$$

The first part fluctuates with the sample. The second part is a constant, the bias. Square the sum, including the product term.

$$
(T-\theta)^2=(T-m_T)^2+2(T-m_T)(m_T-\theta)+(m_T-\theta)^2.
$$

Take expectations. The product term contains one random factor and one constant, so we can take the constant outside.

$$
\begin{aligned}
E[(T-\theta)^2]
&=E[(T-m_T)^2]+2(m_T-\theta)E[T-m_T]\\
&\quad +(m_T-\theta)^2,\\
E[T-m_T]&=E[T]-m_T=m_T-m_T=0.
\end{aligned}
$$

The middle term vanishes. Replace the first term by its name and the last by squared bias.

$$
\boxed{\operatorname{MSE}(T)=\operatorname{Var}(T)+\operatorname{Bias}(T)^2}
$$

This identity needs a finite second moment and a fixed target. It does not require normal data or independent observations.

### Two immediate checks

- For an unbiased estimator, MSE equals variance and RMSE equals SE.
- For a constant estimate $T=c$, the variance is zero. The MSE is $(c-\theta)^2$. A completely stable rule can give a terrible answer.

For the 3-or-7 rule, Section 4 found variance 4 and bias 1. This yields $4+1^2=5$, exactly the MSE we obtained by averaging the two squared errors.

> **Compare rules on equal terms.** Specify the target, the sampling design, the data budget and the loss. A smaller variance is useful, but if the bias also changes, calculate the whole MSE.

<!-- page -->

### 5.2 The sample mean and a competing unbiased rule

Suppose the $n$ observations are iid with mean $\mu$ and finite variance $\sigma^2$. Set $\theta=\mu$. Compare the first reading $T_1=X_1$ with the full average $T_2=\bar X_n$. Here the subscripts distinguish rules.

The first rule has $E[T_1]=\mu$ and $\operatorname{Var}(T_1)=\sigma^2$. For the second,

$$
\begin{aligned}
E[T_2]&=E\left[\frac1n\sum_{i=1}^n X_i\right]
=\frac1n\sum_{i=1}^n E[X_i]\\
&=\frac{n\mu}{n}=\mu.
\end{aligned}
$$

Both are unbiased. Independence removes the covariance terms from the variance of the sum, as shown in Chapter 13. Each weight $1/n$ is squared in the variance.

$$
\operatorname{Var}(T_2)
=\sum_{i=1}^n\left(\frac1n\right)^2\sigma^2
=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n}.
$$

With $n>1$ and $\sigma^2>0$, the second estimator has strictly smaller MSE. At $n=25$ its MSE is $1/25$ of the first rule's MSE, and its SE is $1/5$ as large.

### What about unequal fixed weights?

Consider $T=\sum_i a_i X_i$ for fixed real weights with $\sum_i a_i=1$. Then $E[T]=\mu\sum_i a_i=\mu$ and $\operatorname{Var}(T)=\sigma^2\sum_i a_i^2$. Compare those weights with $1/n$ by expanding a sum of squares.

$$
\begin{aligned}
0\le\sum_{i=1}^n(a_i-1/n)^2
&=\sum_i a_i^2-\frac2n\sum_i a_i+\frac{n}{n^2}\\
&=\sum_i a_i^2-\frac1n .
\end{aligned}
$$

So $\sum_i a_i^2\ge1/n$, with equality only when every $a_i=1/n$. The usual mean has minimum variance **among these fixed weighted averages of iid observations**. This argument does not compare every possible estimator, and it relies on equal variances and zero covariances.

<!-- page -->

### 5.3 Why the sample variance uses one fewer degree of freedom

Suppose now that $\theta=\sigma^2$. Retain the iid model. Let $n\ge2$ and write $Q=\sum_{i=1}^n (X_i-\bar X_n)^2$. In Chapter 1 we saw two rules,

$$
v_n=\frac Qn,\qquad s^2=\frac Q{n-1}.
$$

To evaluate them, first pretend that $\mu$ is known. Then $\sum_i(X_i-\mu)^2$ has expectation $n\sigma^2$. What changes when we use the sample's own mean?

Write $X_i-\mu=(X_i-\bar X_n)+(\bar X_n-\mu)$. The deviations from the sample mean sum to zero because $\sum_i X_i-n\bar X_n=0$. Square and sum.

$$
\begin{aligned}
\sum_i(X_i-\mu)^2
&=\sum_i(X_i-\bar X_n)^2
+2(\bar X_n-\mu)\sum_i(X_i-\bar X_n)\\
&\quad+\sum_i(\bar X_n-\mu)^2\\
&=Q+2(\bar X_n-\mu)(0)+n(\bar X_n-\mu)^2.
\end{aligned}
$$

Rearrange and take expectations. Since $E[\bar X_n]=\mu$, the expected squared difference of $\bar X_n$ from $\mu$ is its variance $\sigma^2/n$.

$$
\begin{aligned}
E[Q]&=n\sigma^2-nE[(\bar X_n-\mu)^2]\\
&=n\sigma^2-n(\sigma^2/n)=(n-1)\sigma^2,\\
E[v_n]&=\frac{n-1}{n}\sigma^2=\sigma^2-\frac{\sigma^2}n,\\
E[s^2]&=\frac{n-1}{n-1}\sigma^2=\sigma^2.
\end{aligned}
$$

The divisor-$n$ rule has bias $-\sigma^2/n$. Dividing by $n-1$ removes it. Here **degrees of freedom** counts how many deviations can be chosen freely. The last deviation is determined by the other $n-1$ because they must sum to zero. The algebra shows exactly how that constraint affects the expected sum of squares.

<!-- page -->

### 5.4 Estimating the standard error from observed data

The true variance of an iid sample mean is $\sigma^2/n$. Usually $\sigma^2$ is unknown. A **plug-in estimate** replaces an unknown quantity in a formula with an estimate. Substitute $s^2$ from Section 5.3.

$$
\widehat{\operatorname{Var}}(\bar X_n)=\frac{s^2}{n},\qquad
\widehat{\operatorname{SE}}(\bar X_n)=\sqrt{\frac{s^2}{n}}
=\frac{s}{\sqrt n},
$$

where $s=\sqrt{s^2}$. The variance estimate is unbiased since $E[s^2/n]=E[s^2]/n=\sigma^2/n$. The square root need not be unbiased.

**A two-draw check.** Suppose each independent observation is equally likely to be 0 or 2. Then $\mu=1$ and $\sigma^2=[(0-1)^2+(2-1)^2]/2=1$. There are four ordered samples of size two.

| Pair | Mean | $Q$ | $s^2=Q/(2-1)$ | Estimated SE $s/\sqrt2$ |
|:---|---:|---:|---:|---:|
| $(0,0)$ | 0 | 0 | 0 | 0 |
| $(0,2)$ | 1 | 2 | 2 | 1 |
| $(2,0)$ | 1 | 2 | 2 | 1 |
| $(2,2)$ | 2 | 0 | 0 | 0 |

The average of $s^2$ is $(0+2+2+0)/4=1$, as required. The average estimated SE is $(0+1+1+0)/4=0.5$. The true SE is $1/\sqrt2\approx0.7071$. A square root changes the comparison. A sample with two identical values can even give a zero estimated SE despite genuine uncertainty.

### A moment condition worth checking

We needed only $E[X^2]<\infty$ for the expectation of $s^2$. To study its MSE we square an expression already containing squares. A convenient sufficient assumption is a finite **fourth moment**, $E[X^4]<\infty$. Our numerical examples of variance estimation use bounded values, so all these moments exist.

<!-- page -->

### 5.5 Why a simple random sample estimates a finite mean

Turn now to a fixed list $y_1,\ldots,y_N$. The target is $\theta=\mu_N$. Choose a simple random sample of $n$ distinct units. Use $j$ for a population unit and $i$ for a draw position.

Every size-$n$ set has probability $1/\binom Nn$. To count sets containing a particular unit $j$, reserve one slot for it and choose the other $n-1$ units from $N-1$ possibilities. The chance of inclusion is

$$
\begin{aligned}
\pi_j
&=\frac{\binom{N-1}{n-1}}{\binom Nn}\\
&=\frac{(N-1)!}{(n-1)!(N-n)!}
  \frac{n!(N-n)!}{N!}\\
&=\frac{(N-1)!}{N!}\frac{n!}{(n-1)!}=\frac nN.
\end{aligned}
$$

Let $I_j$ be 1 if unit $j$ is included and 0 otherwise. Multiplying $y_j$ by $I_j$ keeps the value only for selected units. Because there are no repeats, the sum over selected units equals the sum of the draws.

$$
\bar X_n=\frac1n\sum_{j=1}^N I_j y_j.
$$

The $y_j$ are fixed numbers here. Take expectations over the sample design.

$$
\begin{aligned}
E[\bar X_n]
&=\frac1n\sum_{j=1}^N y_jE[I_j]\\
&=\frac1n\sum_{j=1}^N y_j\frac nN\\
&=\frac1N\sum_{j=1}^N y_j=\mu_N .
\end{aligned}
$$

We never used independence of the inclusion indicators. In fact, for any fixed-size design without repeats, equal inclusion probabilities $n/N$ are enough to prove this result. That explains the matching centers for the two machines in Section 3.3. Their different spreads require a closer look at how units enter together.

<!-- page -->

### 5.6 Why sampling without replacement changes variance

Assume $N>1$. Under SRS in random order, each position is equally likely to contain any unit. The full order can be made by shuffling the $N$ cards. Fixing a card at one position leaves $(N-1)!$ possible orders out of $N!$, giving probability $1/N$.

Let $d_j=y_j-\mu_N$ denote the population deviations. We have $\sum_j d_j=0$ and $\sum_j d_j^2=N\sigma_N^2$. A single draw $X_i$ therefore has mean $\mu_N$ and variance $\sigma_N^2$.

Take two different positions $i$ and $k$. Fixing two different units there leaves $(N-2)!$ possible orders. Thus each ordered pair of distinct units has probability $(N-2)!/N!=1/[N(N-1)]$. In the next sum the index $\ell$ runs over units other than $j$.

$$
\begin{aligned}
\operatorname{Cov}(X_i,X_k)
&=E[(X_i-\mu_N)(X_k-\mu_N)]\\
&=\frac1{N(N-1)}\sum_{j=1}^N
   \sum_{\ell\ne j} d_jd_\ell\\
&=\frac1{N(N-1)}\sum_{j=1}^N d_j
  \left(\sum_{\ell\ne j}d_\ell\right).
\end{aligned}
$$

The deviations of all other units sum to $0-d_j=-d_j$. Substitute and simplify.

$$
\begin{aligned}
\operatorname{Cov}(X_i,X_k)
&=-\frac{\sum_jd_j^2}{N(N-1)}
=-\frac{N\sigma_N^2}{N(N-1)}\\
&=-\frac{\sigma_N^2}{N-1}.
\end{aligned}
$$

**Check the direction.** If the first draw is $y_j$, the remaining mean is $(N\mu_N-y_j)/(N-1)=\mu_N-d_j/(N-1)$. Removing an above-average observation lowers what is left. With the four jobs, drawing the 7-second job leaves $(1+3+5)/3=3$ seconds. The second draw now has a lower expected value than the first had before sampling.

<!-- page -->

### 5.7 Derive the finite population correction

Use the general sum formula from Chapter 13. There are $n$ variance terms and $n(n-1)$ ordered covariance terms. For SRS, every variance is $\sigma_N^2$ and each covariance between distinct draws is $-\sigma_N^2/(N-1)$. Dividing the sum by $n$ divides its variance by $n^2$.

$$
\begin{aligned}
\operatorname{Var}(\bar X_n)
&=\frac1{n^2}\left[n\sigma_N^2+n(n-1)
\left(-\frac{\sigma_N^2}{N-1}\right)\right]\\
&=\frac{\sigma_N^2}{n}\left(1-\frac{n-1}{N-1}\right)\\
&=\frac{\sigma_N^2}{n}\frac{(N-1)-(n-1)}{N-1}\\
&=\frac{\sigma_N^2}{n}\frac{N-n}{N-1}.
\end{aligned}
$$

The final multiplier is a **finite population correction** for variance. It compares the variance of an SRS mean with that of an equally large uniform sample drawn with replacement. To correct the SE, take its square root.

$$
\operatorname{SE}(\bar X_n)=
\frac{\sigma_N}{\sqrt n}\sqrt{\frac{N-n}{N-1}} .
$$

### Check the extremes

| Sample size | Variance multiplier | Interpretation |
|:---|:---|:---|
| $n=1$ | $(N-1)/(N-1)=1$ | The first draw is the same either way. |
| $n=N$ | 0 | Every unit is observed. |
| $n=2,N=4$ | $(4-2)/(4-1)=2/3$ | Taking distinct jobs removes some uncertainty. |

For the four jobs the variance under draws with replacement is $5/2$. Without replacement the result is $(5/2)(2/3)=5/3$ seconds squared.

These equations assume $N>1$ and $1\le n\le N$. For a population containing just one unit, a census returns its value exactly. If a design selects whole clusters instead of a uniformly random set of distinct units, the covariance calculation can change. Do not apply the correction solely because the file has a known size.

<!-- page -->

### 5.8 Estimate the variance of an SRS mean

The formula in Section 5.7 uses $\sigma_N^2$, which usually requires the unavailable values of the entire population. Can we estimate the variance of our mean from the $n$ selected units? Assume SRS with $2\le n\le N$. Define $Q$ and $s^2=Q/(n-1)$ as in Section 5.3.

The same algebraic identity holds with $\mu_N$ in place of $\mu$.

$$
Q=\sum_i(X_i-\mu_N)^2-n(\bar X_n-\mu_N)^2.
$$

Each position has variance $\sigma_N^2$, and the sample mean is unbiased. Use its corrected variance in the second term.

$$
\begin{aligned}
E[Q]&=n\sigma_N^2-n\operatorname{Var}(\bar X_n)\\
&=\sigma_N^2\left(n-\frac{N-n}{N-1}\right)\\
&=\sigma_N^2\frac{nN-n-N+n}{N-1}
=(n-1)\frac{N}{N-1}\sigma_N^2 .
\end{aligned}
$$

Divide by $n-1$. We get $E[s^2]=N\sigma_N^2/(N-1)$. This is the population sum of squared deviations divided by $N-1$. To estimate our divisor-$N$ quantity $\sigma_N^2$ without bias, multiply $s^2$ by $(N-1)/N$.

Substituting that estimate into Section 5.7 gives

$$
\begin{aligned}
\widehat{\operatorname{Var}}(\bar X_n)
&=\frac{1}{n}\frac{N-1}{N}s^2\frac{N-n}{N-1}\\
&=\left(1-\frac nN\right)\frac{s^2}{n}.
\end{aligned}
$$

The estimated SE is the square root of this expression. The variance estimate is unbiased by construction.

**Why do two formulas appear in books?** The form $(N-n)/(N-1)$ goes with a population variance defined using $N$. The form $1-n/N$ goes with a population variance defined using $N-1$ or its unbiased estimate $s^2$. Pair the factor with the correct divisor. At a census either convention gives zero uncertainty in the mean.

<!-- page -->

### 5.9 Measure bias from unequal selection

Let $\mathcal S$ be a random set of exactly $n$ distinct units. The inclusion probabilities $\pi_j$ can now differ. We still have $\sum_j I_j=n$ on every draw, so taking expectations gives $\sum_j\pi_j=n$. For the ordinary sample mean, Section 5.5 gives

$$
E[\bar X_n]=\frac1n\sum_{j=1}^N\pi_jy_j .
$$

Subtract the population mean, which weights each unit by $1/N$.

$$
\begin{aligned}
\operatorname{Bias}(\bar X_n)
&=\frac1n\sum_j\pi_jy_j-\frac1N\sum_j y_j\\
&=\sum_j\left(\frac{\pi_j}n-\frac1N\right)y_j\\
&=\sum_j\left(\frac{\pi_j}n-\frac1N\right)(y_j-\mu_N).
\end{aligned}
$$

Why can we subtract $\mu_N$ in the last line? The coefficients sum to $(\sum_j\pi_j)/n-N/N=n/n-1=0$. We subtracted a constant times zero.

This equation describes one source of **selection bias**, a systematic difference caused by who gets observed. If large values tend to have larger inclusion chances, the ordinary mean can be too high. Unequal chances alone need not cause bias for every possible list. For example, if all values are equal, all the deviations vanish.

### The skipped job

When only A, B and C can enter a two-job sample, their inclusion probabilities are each $2/3$ and D's is zero. The expected weights in the mean are therefore $1/3,1/3,1/3,0$. Multiplying by the four times gives

$$
E[\bar X_2]=\tfrac13(1)+\tfrac13(3)+\tfrac13(5)+0(7)=3 .
$$

The bias is $3-4=-1$ second. With no observations from D, the same recorded data could also come from a population where D takes 70 seconds. No rule using only those observed times can be unbiased for both full-list means without additional information.

<!-- page -->

### 5.10 Correct known unequal probabilities

Suppose the list size $N$ is known, all inclusion probabilities are known and positive, and a selected unit always supplies its value. If unit $j$ enters only a fraction $\pi_j$ of samples, giving it weight $1/\pi_j$ when present compensates for its absence on other draws.

The **Horvitz–Thompson estimator** of a population mean is

$$
T_{\rm HT}=\frac1N\sum_{j\in\mathcal S}\frac{y_j}{\pi_j}
=\frac1N\sum_{j=1}^N\frac{I_j y_j}{\pi_j}.
$$

The first expression tells us how to calculate it from the observed data. The second makes the expectation easy. Since $E[I_j]=\pi_j$,

$$
\begin{aligned}
E[T_{\rm HT}]
&=\frac1N\sum_{j=1}^N\frac{y_j}{\pi_j}E[I_j]\\
&=\frac1N\sum_{j=1}^N\frac{y_j}{\pi_j}\pi_j
=\frac1N\sum_{j=1}^N y_j=\mu_N .
\end{aligned}
$$

This proof does not require the indicators to be independent. With SRS, each $\pi_j=n/N$, so $T_{\rm HT}=(1/N)(N/n)\sum_{j\in\mathcal S}y_j=\bar X_n$.

### Check a two-unit population

Two records have costs 2 and 6. Choose exactly one, with probabilities $3/4$ and $1/4$. The population mean is $(2+6)/2=4$. Reporting the selected value gives expectation $(3/4)2+(1/4)6=3$.

The weighted rule reports $2/[2(3/4)]=4/3$ for the first record and $6/[2(1/4)]=12$ for the second. Its expectation is $(3/4)(4/3)+(1/4)12=1+3=4$.

The upper answer, 12, is larger than either cost. Very small inclusion probabilities can create large estimates and high variance. Dividing by the sum of the observed weights instead of $N$ changes the rule. With just one draw those weights cancel, returning us to the biased unweighted answer.

<!-- page -->

### 5.11 Estimate an overall mean from separate groups

Partition the population into $H$ strata. Every unit belongs to exactly one group. Let $N_h$ be the number in group $h$, $W_h=N_h/N$ its known population share, and $\mu_h$ the mean in that group. The subscript $h$ runs from 1 through $H$. Since $\sum_h N_h=N$, the shares sum to one.

Each group contributes $N_h\mu_h$ to the population total, so

$$
\mu_N=\frac{\sum_h N_h\mu_h}{N}=\sum_h W_h\mu_h .
$$

Fix the group sample sizes before drawing any observations. Take an SRS of $n_h$ units independently within each group, with $1\le n_h\le N_h$. Let $\bar X_h$ be its sample mean. In Sections 5.11–5.14 the subscript $h$ labels a group. Section 5.5 gives $E[\bar X_h]=\mu_h$. Replace each group mean in the target with its sample mean.

$$
\begin{aligned}
T_{\rm st}&=\sum_h W_h\bar X_h,\\
E[T_{\rm st}]&=\sum_h W_h E[\bar X_h]
=\sum_h W_h\mu_h=\mu_N .
\end{aligned}
$$

The result is unbiased even if we deliberately sample a large fraction of a small group. This practice is called **oversampling** when the group's sample share is larger than its population share.

### A second derivation using inclusion probabilities

In group $h$ the inclusion probability is $n_h/N_h$. Its selected values sum to $n_h\bar X_h$. Substitute these into the rule from Section 5.10.

$$
\begin{aligned}
T_{\rm HT}
&=\frac1N\sum_h\frac{N_h}{n_h}(n_h\bar X_h)\\
&=\sum_h\frac{N_h}{N}\bar X_h=T_{\rm st}.
\end{aligned}
$$

Every sampled unit in group $h$ represents $N_h/n_h$ population units. In the opening audit, each sampled nine represents $75/30=2.5$ images. Each other sampled digit represents $522/30=17.4$ images. A unit's weight reflects the design that put it in the audit.

<!-- page -->

### 5.12 Calculate the price of pooling

Suppose we put all observed values into one list and take their average. This is the **pooled mean**. Let $n=\sum_h n_h$ and $q_h=n_h/n$, the share of the sample from group $h$. The pooled rule gives

$$
\begin{aligned}
T_{\rm pool}&=\frac{\sum_h n_h\bar X_h}{n}
=\sum_h q_h\bar X_h,\\
E[T_{\rm pool}]&=\sum_h q_h\mu_h,\\
\operatorname{Bias}(T_{\rm pool})
&=\sum_h(q_h-W_h)\mu_h .
\end{aligned}
$$

In a two-group design, write $q=q_1$ and $W=W_1$. Since the other shares are $1-q$ and $1-W$, the bias simplifies.

$$
\begin{aligned}
\operatorname{Bias}(T_{\rm pool})
&=(q-W)\mu_1+[(1-q)-(1-W)]\mu_2\\
&=(q-W)\mu_1+(W-q)\mu_2\\
&=(q-W)(\mu_1-\mu_2).
\end{aligned}
$$

The formula needs two differences to produce bias. The group shares must differ between sample and population, and the group means must differ from each other. Each difference contributes its sign.

### A shift in the source of requests

Suppose 90% of all requests are routine, with a 2% error rate. The other 10% are difficult, with a 20% error rate. Draw equal numbers within the two groups. Use the difficult group as group 1. Then $q=0.50$, $W=0.10$, $\mu_1=0.20$ and $\mu_2=0.02$.

$$
\begin{aligned}
\mu_N&=0.10(0.20)+0.90(0.02)=0.038,\\
E[T_{\rm pool}]&=0.50(0.20)+0.50(0.02)=0.110,\\
\operatorname{Bias}(T_{\rm pool})
&=(0.50-0.10)(0.20-0.02)=0.072 .
\end{aligned}
$$

That is an upward bias of 7.2 percentage points. Increasing the sample size while keeping the equal split leaves this bias unchanged for every feasible size. If the target were the equal-weight average of the two group rates, the same pooled rule would be unbiased for that different target.

<!-- page -->

### 5.13 Compare the precision of stratified designs

Let $a_h$ be fixed weights summing to one. They might be the population shares $W_h$ or the sample shares $q_h$. Let $V_h=\operatorname{Var}(\bar X_h)$. For $T=\sum_h a_h\bar X_h$, the variance of the sum includes a term for every pair of different groups.

$$
\begin{aligned}
\operatorname{Var}(T)
&=\sum_h a_h^2 V_h+
2\sum_{h<k}a_ha_k\operatorname{Cov}(\bar X_h,\bar X_k)\\
&=\sum_h a_h^2 V_h .
\end{aligned}
$$

The second line follows because the group samples are independently drawn. Within a group the draws can still be dependent. If group $h$ has population variance $\sigma_h^2$ with divisor $N_h$, its mean variance is

$$
V_h=
\begin{cases}
\sigma_h^2/n_h & \text{independent uniform draws with replacement},\\
\displaystyle\frac{\sigma_h^2}{n_h}\frac{N_h-n_h}{N_h-1}
 & \text{SRS with }N_h>1 .
\end{cases}
$$

If the only unit in a group is observed, its mean has variance zero. For a binary outcome with population fraction $p_h$, use $\sigma_h^2=p_h(1-p_h)$. This follows from averaging the zero and one values in that group.

### When only sampled labels are available

If $n_h\ge2$ for each sampled group, use the group sample variance $s_h^2$ with divisor $n_h-1$. For independent SRS draws across strata, Section 5.8 gives

$$
\widehat{\operatorname{Var}}(T_{\rm st})
=\sum_h W_h^2\left(1-\frac{n_h}{N_h}\right)\frac{s_h^2}{n_h}.
$$

Each term estimates the corresponding variance contribution without bias. A group observed in full contributes zero. An incompletely observed group with one sampled unit supplies no within-group variance estimate from this formula.

Changing $n_h$ changes the precision in group $h$ and its contribution to overall variance. For a fixed budget, giving one group more labels means giving another group fewer. In the project we will look at both consequences.

<!-- page -->

### 5.14 Allocate a fixed budget between two strata

Suppose we can check $n$ records, each at the same cost. Which split minimizes the variance of the population-weighted mean? Assume both stratum sizes exceed one, both variances are positive and we draw independently by SRS within groups.

First write the contribution from group $h$ as a constant times a difference.

$$
\begin{aligned}
W_h^2 V_h
&=W_h^2\sigma_h^2\frac{N_h-n_h}{n_h(N_h-1)}\\
&=W_h^2\sigma_h^2\frac{N_h}{N_h-1}
\left(\frac{1}{n_h}-\frac{1}{N_h}\right).
\end{aligned}
$$

Set $a=W_1\sigma_1\sqrt{N_1/(N_1-1)}$ and $b=W_2\sigma_2\sqrt{N_2/(N_2-1)}$. The variance is $a^2/n_1+b^2/n_2-a^2/N_1-b^2/N_2$. Only the first two terms change with the split.

Use $n=n_1+n_2$ with both counts positive. Compare those two terms with $(a+b)^2/n$ by putting them over a common denominator.

$$
\begin{aligned}
\frac{a^2}{n_1}+\frac{b^2}{n_2}-\frac{(a+b)^2}{n}
&=\frac{a^2n_2 n+b^2n_1 n-(a+b)^2n_1n_2}{n_1n_2 n}\\
&=\frac{a^2n_2^2-2abn_1n_2+b^2n_1^2}{n_1n_2 n}\\
&=\frac{(a n_2-b n_1)^2}{n_1n_2 n}\ge0 .
\end{aligned}
$$

Equality needs $a(n-n_1)=b n_1$, so $an=(a+b)n_1$ and $n_1=na/(a+b)$. This gives the best split if fractional counts are allowed and the group sizes permit it. Larger or more variable strata get more observations. This rule is called **Neyman allocation**.

Real counts must be integers from 1 through the group size. For a small budget, evaluate the variance for every feasible split. Group SDs are usually unknown in advance. Use prior measurements or a separate preliminary sample to plan, and check how the choice changes if those estimates are off.

<!-- page -->

### 5.15 Trade some bias for less variance

Return to an iid sample with target mean $\theta$ and variance $\sigma^2$. Suppose $c$ is a reference value chosen in advance. To reduce variation, move the sample mean partway toward $c$. This is called **shrinkage**. Choose a fixed weight $w$ between 0 and 1 and set

$$
T_w=(1-w)\bar X_n+wc .
$$

At $w=0$ we keep the mean. At $w=1$ we ignore the data and report $c$. Between these extremes, use linearity and the variance scaling rule.

$$
\begin{aligned}
E[T_w]&=(1-w)\theta+wc=\theta+w(c-\theta),\\
\operatorname{Bias}(T_w)&=w(c-\theta),\\
\operatorname{Var}(T_w)&=(1-w)^2\operatorname{Var}(\bar X_n)
=(1-w)^2\frac{\sigma^2}{n}.
\end{aligned}
$$

Write $v=\sigma^2/n$ for the variance of the original mean. Its MSE is $v$. For the new rule, add squared bias and compare.

$$
\begin{aligned}
\operatorname{MSE}(T_w)-v
&=(1-w)^2v+w^2(c-\theta)^2-v\\
&=(1-2w+w^2)v-v+w^2(c-\theta)^2\\
&=w^2[v+(c-\theta)^2]-2wv .
\end{aligned}
$$

For $w>0$, the difference is negative exactly when

$$
w[v+(c-\theta)^2]<2v
\quad\Longleftrightarrow\quad
(c-\theta)^2<\left(\frac2w-1\right)v .
$$

The benefit is largest when the reference is close to the true mean and the raw estimate is noisy. If the true mean is far from $c$, even a very stable estimate near $c$ can have high MSE.

The condition contains the unknown $\theta$. It tells us **where** a rule would help. It cannot be used to pick the winning rule after secretly looking up the answer. Compare plausible target values when deciding what to do with real data.

<!-- page -->

### 5.16 Estimate a probability from a small count

Suppose $K$ is the number of successes in $n$ independent Bernoulli trials of common success probability $p$. Then $E[K]=np$ and $\operatorname{Var}(K)=np(1-p)$. Compare these two rules for $\theta=p$.

$$
T=\frac K n,\qquad U=\frac{K+1}{n+2}.
$$

The second rule adds one success and one failure to the counts for calculation purposes. They are called **pseudocounts** because they were never observed. For $K=0$ out of eight, the two estimates are 0 and $1/10$.

We can express $U$ as a weighted average of $T$ and $1/2$.

$$
\frac n{n+2}\frac Kn+\frac2{n+2}\frac12
=\frac K{n+2}+\frac1{n+2}=U .
$$

Thus the reference is $c=1/2$ and the weight on it is $w=2/(n+2)$. The weight decreases as more trials arrive. Compute the moments directly.

$$
\begin{aligned}
E[T]&=np/n=p,\qquad
\operatorname{Var}(T)=\frac{np(1-p)}{n^2}=\frac{p(1-p)}n,\\
E[U]&=\frac{np+1}{n+2},\\
\operatorname{Bias}(U)
&=\frac{np+1-p(n+2)}{n+2}=\frac{1-2p}{n+2},\\
\operatorname{Var}(U)&=\frac{\operatorname{Var}(K)}{(n+2)^2}
=\frac{np(1-p)}{(n+2)^2}.
\end{aligned}
$$

The MSE formulas follow from Section 5.1.

$$
\operatorname{MSE}_p(T)=\frac{p(1-p)}{n},\qquad
\operatorname{MSE}_p(U)=\frac{np(1-p)+(1-2p)^2}{(n+2)^2}.
$$

At $p=1/2$ the second rule has zero bias and a smaller variance. At $p=0$ the data are always zero, so $T$ is exact while $U$ always reports $1/(n+2)$. A single comparison at one true probability cannot settle which rule is better everywhere.

<!-- page -->

### 5.17 Find the range where shrinkage wins

Set $n=8$. We want all $p$ for which $\operatorname{MSE}_p(U)<\operatorname{MSE}_p(T)$. Define $r=p(1-p)$. Expanding the squared bias numerator gives

$$
(1-2p)^2=1-4p+4p^2=1-4p(1-p)=1-4r.
$$

Thus the MSEs are $r/8$ and $[8r+(1-4r)]/100=(1+4r)/100$. Multiply the desired inequality by $800>0$.

$$
\begin{aligned}
\frac{1+4r}{100}&<\frac r8,\\
8+32r&<100r,\\
8&<68r,\\
r&>8/68=2/17 .
\end{aligned}
$$

To convert this back to $p$, complete the square. From $(p-1/2)^2=p^2-p+1/4$ we get $p(1-p)=1/4-(p-1/2)^2$. Substitute.

$$
\begin{aligned}
\frac14-(p-\tfrac12)^2&>\frac2{17},\\
(p-\tfrac12)^2&<\frac14-\frac2{17}=\frac9{68},\\
|p-\tfrac12|&<\frac3{\sqrt{68}}=\frac3{2\sqrt{17}} .
\end{aligned}
$$

A distance of less than $3/(2\sqrt{17})$ from $1/2$ gives the interval

$$
\frac12-\frac3{2\sqrt{17}}<p<\frac12+\frac3{2\sqrt{17}},
$$

or approximately $0.136197<p<0.863803$. At either endpoint $r=2/17$ and the MSEs agree at $(2/17)/8=1/68$. Strictly below the lower endpoint or above the upper one, the observed fraction $T$ has lower MSE.

The comparison concerns average squared error **when repeatedly drawing eight trials under the same $p$**. It never guarantees which answer is closer on the particular eight trials in front of us.

<!-- page -->

### 5.18 Read a risk curve

A **risk curve** shows expected loss as a function of the true parameter. Every horizontal position in this plot represents a different population of Bernoulli trials. Both estimators receive the same number of observations, $n=8$.

![The lower curve gives the smaller mean squared error. The observed fraction wins near the ends. The rule with two extra counts wins in the middle.](figures/ch14-risk.svg)

### Two ways of reading the plot

**At one specified probability.** Move vertically at $p=0.5$. The green curve gives $0.25/8=0.03125$. The orange curve gives $(1+4(0.25))/100=0.02000$. Both rules are centered correctly here. Shrinkage reduces the variance.

**Across all possible probabilities.** Suppose we care about the largest MSE a rule can incur. Since $r=1/4-(p-1/2)^2\le1/4$ and both curves increase with $r$, their highest points are at $p=1/2$. Among these two candidates, $U$ has the smaller worst-case MSE.

A team expecting very rare events might reasonably give more attention to $p$ near zero. For $p=0.01$, $r=0.0099$. The two MSEs are $0.0099/8=0.0012375$ and $(1+4(0.0099))/100=0.010396$. Here $T$ does much better.

The decision depends on the plausible populations and the cost of an error. An observed fraction of zero is one possible set of results. It does not establish that the true probability is zero.

<!-- page -->

### 5.19 Relate MSE to consistency

Suppose $T_n$ estimates a fixed parameter $\theta$. For a tolerance $\varepsilon>0$, the event $|T_n-\theta|\ge\varepsilon$ is the same as $(T_n-\theta)^2\ge\varepsilon^2$. Apply Markov's inequality from Chapter 13 to the nonnegative squared error.

$$
\begin{aligned}
0\le P(|T_n-\theta|\ge\varepsilon)
&\le\frac{E[(T_n-\theta)^2]}{\varepsilon^2}\\
&=\frac{\operatorname{Var}(T_n)+\operatorname{Bias}(T_n)^2}
{\varepsilon^2}.
\end{aligned}
$$

If the variance and bias both go to zero, this upper bound goes to zero for any fixed tolerance. Therefore $T_n$ is consistent. This is a sufficient condition. Exercise 10 shows why the reverse implication can fail.

### Three tests of the distinction

**Unbiased but inconsistent.** Let $X_1,X_2,\ldots$ be independent Bernoulli trials with $p=1/2$. Always reporting $T_n=X_1$ gives $E[T_n]=1/2$ for every $n$. Its distance from $1/2$ is always $1/2$, so $P(|T_n-1/2|\ge1/4)=1$. The rule never uses the accumulating information.

**Biased but consistent.** For $U_n=(K+1)/(n+2)$ with $K$ successes in $n$ trials at a fixed $p$, the bias has magnitude $|1-2p|/(n+2)\le1/(n+2)$. Also

$$
\operatorname{Var}(U_n)=\frac{np(1-p)}{(n+2)^2}
\le\frac{n/4}{n^2}=\frac1{4n}.
$$

Both bounds vanish, proving consistency even when the finite-sample bias is nonzero.

**Stable around the wrong target.** Keep a fixed shrinkage weight $w>0$ and $c\ne\theta$. The sample mean approaches $\theta$ in probability. The difference $T_w-[(1-w)\theta+wc]=(1-w)(\bar X_n-\theta)$ therefore approaches zero in probability. The new center differs from $\theta$ by the nonzero amount $w(c-\theta)$. The estimates settle at that shifted value.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Which scale should we trust?

Use the four jobs from Section 3 and a uniformly chosen pair. Our target is the full mean, $\theta=4$ seconds. Compare $T$, the pair average, with $U=T+1$ and $V=(T+3)/2$. The cost is squared error.

**Step 1. Enumerate the possible answers.** Each column has probability $1/6$.

| Rule | AB | AC | AD | BC | BD | CD |
|:---|---:|---:|---:|---:|---:|---:|
| $T$ | 2 | 3 | 4 | 4 | 5 | 6 |
| $U$ | 3 | 4 | 5 | 5 | 6 | 7 |
| $V$ | 2.5 | 3 | 3.5 | 3.5 | 4 | 4.5 |

**Step 2. Find the centers and biases.** We have $E[T]=24/6=4$. Thus $E[U]=4+1=5$ and $E[V]=(4+3)/2=3.5$. Subtracting the target 4 gives the biases $0,1,-0.5$, respectively.

**Step 3. Calculate spread and risk.** The variance of $T$ is

$$
\operatorname{Var}(T)=\frac{(-2)^2+(-1)^2+0^2+0^2+1^2+2^2}{6}
=\frac{10}{6}=\frac53 .
$$

Adding one leaves this unchanged. Multiplication by $1/2$ multiplies variance by $1/4$, so $\operatorname{Var}(V)=(1/4)(5/3)=5/12$.

| Rule | Variance | Squared bias | MSE in seconds squared |
|:---|---:|---:|---:|
| $T$ | $5/3$ | 0 | $5/3$ |
| $U$ | $5/3$ | 1 | $8/3$ |
| $V$ | $5/12$ | $1/4$ | $5/12+3/12=2/3$ |

**Decision.** Choose $V$ for this population and loss. Check the answer directly. Its six signed errors are $-1.5,-1,-0.5,-0.5,0,0.5$. The average of their squares is $(2.25+1+0.25+0.25+0+0.25)/6=4/6=2/3$. The rule wins on average even though the two envelopes AD and BC let $T$ hit the target exactly while $V$ misses.

<!-- page -->

### Example 2 · Easy · Report an error rate and its estimated SE

An audit selects 20 distinct records by SRS from a list of 100. Four sampled records contain a mistake. Estimate the population error rate and the standard error of the estimate.

**Step 1. Identify the variable.** Write $X_i=1$ if the $i$th checked record contains a mistake and 0 otherwise. The observed fraction is

$$
\hat p=\bar x_{20}=4/20=0.20 .
$$

By Section 5.5 this sample fraction is an unbiased estimator of the finite population error rate.

**Step 2. Calculate the sample variance.** Four observations have deviation $1-0.2=0.8$. The other 16 have deviation $0-0.2=-0.2$. Thus

$$
\begin{aligned}
Q&=4(0.8)^2+16(-0.2)^2\\
&=4(0.64)+16(0.04)=2.56+0.64=3.20,\\
s^2&=\frac{3.20}{20-1}=\frac{3.20}{19}\approx0.168421 .
\end{aligned}
$$

**Step 3. Allow for sampling without replacement.** Apply the estimated variance formula in Section 5.8.

$$
\begin{aligned}
\widehat{\operatorname{Var}}(\hat p)
&=\left(1-\frac{20}{100}\right)\frac{3.20}{19(20)}\\
&=0.8\frac{0.16}{19}\approx0.00673684,\\
\widehat{\operatorname{SE}}(\hat p)
&\approx\sqrt{0.00673684}=0.08208\ \text{(rounded)}.
\end{aligned}
$$

Report an estimated error rate of 20% with estimated SE about 8.21 percentage points. With the independent-draw formula we would have obtained $\sqrt{0.16/19}\approx0.09177$, ignoring the fact that one fifth of the list was checked.

**What is still unknown?** The remaining 80 records could contain very few or very many mistakes. The estimated SE uses variation in the 20 observed indicators to describe repeated sampling. It does not give the realized distance from 20% to the unknown full-list error rate.

<!-- page -->

### Example 3 · Medium · Should we always divide by $n-1$?

Take three independent fair Bernoulli draws. We know $p=1/2$ for this comparison, so the true variance is $\theta=p(1-p)=1/4$. Compare $v_3=Q/3$ and $s^2=Q/2$ as estimators of that variance.

**Step 1. Find the possible squared deviations.** The eight ordered samples are equally likely. Two are constant, 000 and 111. They have $Q=0$. Three have one success, giving mean $1/3$ and

$$
Q=(1-1/3)^2+2(0-1/3)^2=4/9+2/9=2/3 .
$$

The three remaining samples have two successes. Their mean is $2/3$ and $Q=2(1/3)^2+(-2/3)^2=2/3$ again.

| Case | Probability | $v_3$ | $s^2$ |
|:---|---:|---:|---:|
| All equal | $2/8=1/4$ | 0 | 0 |
| Mixed | $6/8=3/4$ | $2/9$ | $1/3$ |

**Step 2. Check bias.** The expectations are $(3/4)(2/9)=1/6$ and $(3/4)(1/3)=1/4$. Thus $v_3$ has bias $1/6-1/4=-1/12$, while $s^2$ is unbiased.

**Step 3. Average squared errors.** On mixed samples, $2/9-1/4=-1/36$ and $1/3-1/4=1/12$. Use both rows of the table.

$$
\begin{aligned}
\operatorname{MSE}(v_3)
&=\frac14\left(\frac14\right)^2+\frac34\left(\frac1{36}\right)^2\\
&=\frac1{64}+\frac1{1728}=\frac{28}{1728}=\frac7{432},\\
\operatorname{MSE}(s^2)
&=\frac14\left(\frac14\right)^2+\frac34\left(\frac1{12}\right)^2\\
&=\frac1{64}+\frac1{192}=\frac4{192}=\frac1{48}.
\end{aligned}
$$

Here $7/432<1/48=9/432$. The divisor-$n$ rule wins on MSE in this particular experiment. The divisor-$(n-1)$ rule wins on unbiasedness. The choice depends on the stated objective.

<!-- page -->

### Example 4 · Medium · Two populations reverse the ranking

A model produces a particular warning twice in eight independent trials. Estimate its warning probability. Then compare the two rules under two possible true probabilities.

**Step 1. Calculate the estimates.** With $K=2$ and $n=8$, the raw and smoothed fractions are

$$
t=2/8=0.25,\qquad u=(2+1)/(8+2)=0.30 .
$$

These two numbers would be available to the analyst. To study repeated performance, we will now supply hypothetical values of $p$.

**Step 2. Suppose $p=0.25$.** The raw estimator is unbiased. For $U$ we use the bias and variance from Section 5.16.

$$
\begin{aligned}
\operatorname{MSE}_p(T)&=0.25(0.75)/8=0.0234375,\\
\operatorname{Bias}(U)&=[1-2(0.25)]/10=0.05,\\
\operatorname{Var}(U)&=8(0.25)(0.75)/100=0.015,\\
\operatorname{MSE}_p(U)&=0.015+0.05^2=0.0175 .
\end{aligned}
$$

Here $U$ has lower expected squared error even though $T$ hit the target exactly in our particular sample.

**Step 3. Suppose $p=0.05$.** The same data could occur in this population too. The new calculations are

$$
\begin{aligned}
\operatorname{MSE}_p(T)&=0.05(0.95)/8=0.0059375,\\
\operatorname{Bias}(U)&=[1-2(0.05)]/10=0.09,\\
\operatorname{Var}(U)&=8(0.05)(0.95)/100=0.0038,\\
\operatorname{MSE}_p(U)&=0.0038+0.09^2=0.0119 .
\end{aligned}
$$

Now $T$ wins. Pulling toward 0.5 shifts $U$ too far upward. The variance of $U$ is smaller in both populations, yet its MSE is larger in the second.

**Explain the distinction.** The pair of estimates $(0.25,0.30)$ came from one observed count. Each MSE used the probabilities of *all* counts from zero through eight at a chosen $p$. A risk curve varies $p$ while keeping the rule fixed.

<!-- page -->

### Example 5 · Hard · Spend 40 reviews where they help

Take the groups in Section 5.12. A file contains 100 difficult requests with 20 mistakes and 900 routine requests with 18 mistakes. Imagine that the rates are known from a complete review so we can compare designs. We want to estimate the overall fraction $38/1000=0.038$ using just 40 checks.

**Step 1. Identify the weights.** Let $m$ be the number of difficult requests sampled, leaving $40-m$ routine ones. Use SRS within each stratum independently. Multiply the two sampled rates by $0.1$ and $0.9$. The weighted estimator is unbiased for every allowed split.

**Step 2. Calculate its variance.** The within-group population variances are $0.20(0.80)=0.16$ and $0.02(0.98)=0.0196$. From Section 5.13,

$$
V(m)=0.1^2\frac{0.16}{m}\frac{100-m}{99}
+0.9^2\frac{0.0196}{40-m}\frac{900-(40-m)}{899}.
$$

For a 10/30 split this gives

$$
\begin{aligned}
V(10)&=0.01\frac{0.16}{10}\frac{90}{99}
+0.81\frac{0.0196}{30}\frac{870}{899}\\
&\approx0.00014545+0.00051213=0.00065758 .
\end{aligned}
$$

**Step 3. Locate promising splits.** Section 5.14 gives $a=0.1\sqrt{0.16(100/99)}\approx0.04020$ and $b=0.9\sqrt{0.0196(900/899)}\approx0.12607$. The fractional choice is $40a/(a+b)\approx9.67$. Compare the two adjacent choices with proportional and equal allocation.

| Difficult / routine | Variance of weighted estimate | SE in percentage points |
|:---|---:|---:|
| 4 / 36 | 0.00081171 | 2.849 |
| 9 / 31 | 0.00065845 | 2.566 |
| 10 / 30 | 0.00065758 | 2.564 |
| 20 / 20 | 0.00084167 | 2.901 |

The 10/30 split has the smallest variance shown. Section 7 checks all 39 feasible choices. The difference from 9/31 is very small. If the true rates were uncertain, a small change in the planning assumptions could change which split we preferred.

<!-- page -->

### Example 6 · Hard · Choosing the better-looking model

Two fixed classifiers each have accuracy $1/2$ on future questions. For a small experiment give each classifier its own two fresh questions. Assume all four correctness indicators are independent Bernoulli draws with probability $1/2$. Choose the classifier with the higher observed score and report that score. Break a tie by choosing the first classifier.

Does this report estimate the future accuracy of the selected classifier without bias?

**Step 1. Work out one score.** Each model has four equally likely correctness patterns, 00, 01, 10 and 11. Its score is 0, $1/2$ or 1 with probabilities $1/4,1/2,1/4$. The expected score is $0+(1/2)(1/2)+1/4=1/2$.

**Step 2. Find the distribution of the reported score.** Call the two scores $A,B$ and their maximum $M$. For any cutoff $t$, $M\le t$ requires both $A\le t$ and $B\le t$. By independence,

$$
P(M\le t)=P(A\le t)P(B\le t).
$$

Both scores must be zero for $M=0$. Each score is at most $1/2$ with probability $1/4+1/2=3/4$. Therefore

$$
\begin{aligned}
P(M=0)&=(1/4)^2=1/16,\\
P(M=1/2)&=(3/4)^2-1/16=8/16,\\
P(M=1)&=1-(3/4)^2=7/16 .
\end{aligned}
$$

**Step 3. Compare with the target.** Either choice has future accuracy $1/2$. The expected reported score and its bias are

$$
\begin{aligned}
E[M]&=0(1/16)+(1/2)(8/16)+1(7/16)=11/16,\\
\operatorname{Bias}(M)&=11/16-1/2=3/16=0.1875 .
\end{aligned}
$$

**Decision.** Use the first data to choose a model. Then evaluate the chosen model on fresh independent questions. Whichever model was selected, the new score has conditional expectation $1/2$. Averaging over the choice still gives $1/2$. If the original classifiers answered the same questions, their scores might be dependent and the numerical product in Step 2 would need to change.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Start with a sampling distribution we can list

Run these blocks in order or run the companion Python file, which also contains the project. The terminal command `python -m pip install numpy scipy scikit-learn` installs the packages. The reported run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

We will write our own assessment function, sample distinct units using random integers and build Bernoulli draws from uniform numbers. Then we will compare with library functions.

```python
import numpy as np

def assess(values, target):
    t = np.asarray(values, dtype=float)
    m = t.sum() / t.size
    bias = m - target
    var = ((t - m)**2).sum() / t.size
    mse = ((t - target)**2).sum() / t.size
    assert np.isclose(mse, var + bias**2)
    return np.array([m, bias, var, mse])

jobs = np.array([1., 3., 5., 7.])
pairs = []
for i in range(4):
    for j in range(i + 1, 4):
        pairs.append((jobs[i] + jobs[j]) / 2)

T = np.array(pairs)
U = T + 1
V = (T + 3) / 2
for rule in [T, U, V]:
    print(rule, assess(rule, 4))
```

The function `assess` takes an array of equally weighted estimates and a known target. The return order is mean, bias, variance and MSE. The assertion checks the identity in Section 5.1, allowing small differences from computer rounding.

The loop generates each pair once. The second index starts at `i + 1`, so a job cannot be paired with itself or paired a second time in reverse order.

| Rule | Mean | Bias | Variance | MSE |
|:---|---:|---:|---:|---:|
| $T$ | 4.0 | 0 | 1.66667 | 1.66667 |
| $U$ | 5.0 | 1 | 1.66667 | 2.66667 |
| $V$ | 3.5 | $-0.5$ | 0.41667 | 0.66667 |

These are exact sampling results up to rounding. Every equally likely possibility is present. When we supply random repetitions instead, the same function will give simulation estimates of these quantities.

<!-- page -->

### 7.2 Build a sampler without replacement

To sample $n$ distinct jobs, give each trial its own row of identifiers. At position `i` choose a random position from `i` onward. Exchange the two elements. The chosen identifier is now fixed. The next step can touch only the remaining positions. This is the first part of the **Fisher–Yates shuffle**, a method for randomly permuting a list.

```python
rng = np.random.default_rng(1402)
trials = 100_000

def srs_indices(N, n, rows):
    if not 1 <= n <= N:
        raise ValueError("Require 1 <= n <= N")
    deck = np.tile(np.arange(N), (rows, 1))
    r = np.arange(rows)
    for i in range(n):
        j = rng.integers(i, N, size=rows)
        old = deck[:, i].copy()
        deck[:, i] = deck[r, j]
        deck[r, j] = old
    return deck[:, :n]

idx = srs_indices(4, 2, trials)
assert np.all(idx[:, 0] != idx[:, 1])
srs_times = jobs[idx].sum(axis=1) / 2
wr_idx = rng.integers(0, 4, size=(trials, 2))
wr_times = jobs[wr_idx].sum(axis=1) / 2
print("Distinct", assess(srs_times, 4))
print("Replacement", assess(wr_times, 4))
```

A **seed** fixes the starting state of a random generator. Here `tile` copies the list from 0 to $N-1$ into `rows` rows. At each step `j` holds one column index for each row. The expression `deck[r, j]` takes the entry at the paired row and column in each trial. We copy the old column before overwriting it so we can finish the swap.

**Why is it uniform?** Every remaining identifier is equally likely to be chosen at the next step. A particular ordered sample has probability $(1/N)[1/(N-1)]\cdots[1/(N-n+1)]$. Section 2.3 showed that dropping the order gives an SRS.

| Draw rule | Simulated mean | Simulated variance | Exact variance |
|:---|---:|---:|---:|
| Without replacement | 4.00857 | 1.66970 | $5/3$ |
| With replacement | 3.99700 | 2.50077 | $5/2$ |

The two simulated biases are 0.00857 and $-0.00300$ seconds. Both true biases are zero. A finite simulation has sampling variation of its own.

<!-- page -->

### 7.3 Can the sample estimate its own uncertainty?

For Example 2 we saw four errors in an SRS of 20. To test the estimator we need a full population. For this simulation, suppose the hidden file has 15 mistakes in 100 records. This is a teaching assumption. It was impossible to determine that total from the four observed errors alone.

```python
file_errors = np.zeros(100, dtype=int)
file_errors[:15] = 1
rates20 = np.empty(trials)
for start in range(0, trials, 1000):
    stop = min(start + 1000, trials)
    ids = srs_indices(100, 20, stop - start)
    rates20[start:stop] = file_errors[ids].sum(axis=1) / 20

def variance_of_rate(rate, N, n):
    return (1 - n / N) * rate * (1 - rate) / (n - 1)

estimated_var = variance_of_rate(rates20, 100, 20)
actual_var = 0.15 * 0.85 / 20 * (100 - 20) / 99
print("Rate", assess(rates20, 0.15))
print("Variances", estimated_var.mean(), actual_var)
print("SEs", np.sqrt(estimated_var).mean(),
      np.sqrt(actual_var))
print("One audit", np.sqrt(variance_of_rate(4/20, 100, 20)))
print("Zero SE", (estimated_var == 0).mean())
```

The function processes 1,000 audits at a time to avoid storing a huge table of decks. Each row index selects one record in the file. Setting the first 15 values to one is enough because all sets of 20 records have the same selection probability.

**Derive the formula used by `variance_of_rate`.** In a binary sample of size $n$, write $r$ for the observed fraction of ones. There are $nr$ ones and $n(1-r)$ zeros. The sum of squared deviations is

$$
\begin{aligned}
Q&=nr(1-r)^2+n(1-r)r^2\\
&=nr(1-r)[(1-r)+r]=nr(1-r).
\end{aligned}
$$

Insert $s^2=Q/(n-1)$ into $(1-n/N)s^2/n$ to get $(1-n/N)r(1-r)/(n-1)$. Use $2\le n\le N$.

The average estimated variance was 0.005145, close to the true 0.005152. The average estimated SE was 0.06949 and the true SE was 0.07177. The specific audit with four errors gave an estimated SE of 0.08208. About 2.59% of simulated audits even returned a zero estimated SE. Section 7.8 will explain that last result.

<!-- page -->

### 7.4 Compare estimators using exactly the same observations

Generate a zero or one by comparing a uniform draw $U$ on $[0,1)$ with a probability $p$. Since $P(U<p)=p$, this comparison implements a Bernoulli draw. Each row of `coin` contains three such observations at $p=1/2$.

```python
coin = (rng.random((trials, 3)) < 0.5).astype(float)
means3 = coin.sum(axis=1) / 3
residuals = coin - means3[:, None]
Q = (residuals**2).sum(axis=1)
print("Divide by 3", assess(Q / 3, 0.25))
print("Divide by 2", assess(Q / 2, 0.25))

def eight_risks(p):
    r = p * (1 - p)
    return np.array([r / 8, (1 + 4 * r) / 100])

for prob in [0.05, 0.25, 0.5, 0.95]:
    k = (rng.random((trials, 8)) < prob).sum(axis=1)
    raw = assess(k / 8, prob)
    smooth = assess((k + 1) / 10, prob)
    print("Risk", prob, raw[-1], smooth[-1])
    print("Theory", eight_risks(prob))
```

The expression `means3[:, None]` gives the row means a second dimension of length one. NumPy then subtracts the correct mean from every entry in its row. The two variance rules use the same $Q$ in every trial.

| Variance estimator | Simulated bias | Simulated MSE | Exact MSE |
|:---|---:|---:|---:|
| $Q/3$ | $-0.08290$ | 0.01608 | $7/432\approx0.01620$ |
| $Q/2$ | 0.00064 | 0.02073 | $1/48\approx0.02083$ |

The second experiment gives each probability estimator the same count `k`. Index `-1` selects the MSE from the last position of the output of `assess`.

| True $p$ | Raw MSE, simulated | Smoothed MSE, simulated | Exact raw | Exact smoothed |
|---:|---:|---:|---:|---:|
| 0.05 | 0.00597 | 0.01193 | 0.00594 | 0.01190 |
| 0.25 | 0.02321 | 0.01736 | 0.02344 | 0.01750 |
| 0.50 | 0.03133 | 0.02005 | 0.03125 | 0.02000 |
| 0.95 | 0.00591 | 0.01188 | 0.00594 | 0.01190 |

Compare the first and last rows. Their theoretical risks are identical because $p(1-p)$ is unchanged by exchanging $p$ and $1-p$. The simulated numbers vary slightly because the two rows used different random draws.

<!-- page -->

### 7.5 Repeat the model selection experiment

Example 6 used two classifiers with the same true accuracy. We will simulate the score each classifier gets on two questions, record the winner and then give that same winner a new test. Generate both potential new scores independently of the choice. Use only the one for the model selected in the first round.

```python
def scores():
    return (rng.random((trials, 2)) < 0.5).sum(axis=1) / 2

first = scores()
second = scores()
choose_first = first >= second
reported = np.where(choose_first, first, second)
new_first = scores()
new_second = scores()
fresh = np.where(choose_first, new_first, new_second)
print("First", assess(first, 0.5))
print("Selected", assess(reported, 0.5))
print("Fresh", assess(fresh, 0.5))
```

The array `choose_first` contains a true value where the first score wins or ties. The function `np.where` picks from its second argument in those rows and its third argument elsewhere. The same choice is used twice. Deciding again using the new scores would repeat the original problem.

| Report | Simulated mean | Bias | Variance | MSE |
|:---|---:|---:|---:|---:|
| First classifier alone | 0.500560 | 0.000560 | 0.125065 | 0.125065 |
| Highest initial score | 0.687435 | 0.187435 | 0.089746 | 0.124878 |
| Chosen classifier on fresh data | 0.499500 | $-0.000500$ | 0.124860 | 0.124860 |

The selected score has an average close to the predicted $11/16=0.6875$. Testing on fresh data brings the average back near $1/2$.

### Why are the three MSEs so close?

Both a single model's score and the selected score are exactly $1/2$ with probability $1/2$. In the remaining cases each score is either 0 or 1, a distance of $1/2$ from the target. Therefore each has MSE

$$
P(\text{score}\ne1/2)(1/2)^2=(1/2)(1/4)=1/8 .
$$

The selected score puts much more of its error on the high side. Its smaller variance cancels its extra squared bias in this example. If the business concern is overstating performance, MSE alone hides important information. Always examine the direction of the errors.

<!-- page -->

### 7.6 Find the best split of the review budget

For Example 5 the file contains 100 difficult requests and 900 routine requests. We assume the difficult and routine groups have error rates of 0.20 and 0.02. A review costs the same in either group.

We can check all feasible allocations directly. To estimate the two means separately we must take at least one observation in each group. Each group is large enough to supply as many as 39 records. Thus the possible numbers of difficult requests are 1 through 39.

```python
def split_variance(m):
    left = 0.16 / m * (100 - m) / 99
    right = 0.0196 / (40 - m) * (900 - (40 - m)) / 899
    return 0.1**2 * left + 0.9**2 * right

splits = np.arange(1, 40)
variances = split_variance(splits)
best = splits[variances.argmin()]
print("Best", best, 40 - best, split_variance(best))
for m in [4, 9, 10, 20]:
    print("Split", m, 40 - m, np.sqrt(split_variance(m)))
```

The array of counts runs from 1 through 39. NumPy computes the variance for every count in the array. The method `argmin` returns the **index** of the first minimum. Looking up that position in `splits` gives the number of difficult requests. The first index is zero even though the first feasible count is one.

The minimum is attained at 10 difficult and 30 routine requests. The predicted variance is about $0.000657584$, giving an SE of $\sqrt{0.000657584}\approx0.02564$ or 2.564 percentage points.

### What if we had only group sizes?

If we had no error histories or preliminary sample, we could allocate in proportion to population shares. The difficult group would receive $40(100/1000)=4$ labels. Its population-weighted overall SE is about 2.849 percentage points under the assumed rates. The difference from the minimum here is $2.849-2.564=0.285$ percentage points.

This comparison used the known rates of a teaching population. In an actual audit, those rates are precisely what we hope to learn. Record the evidence used to choose a split before collecting the labels that will be used for the final estimate.

<!-- page -->

### 7.7 Verify the risk curves with SciPy

A simulation estimates a risk using repeated random samples. For the eight-trial problem we can also calculate it by summing nine terms. Recall from Chapter 8 that $K$, the count of successes, has binomial probability mass function

$$
P(K=k)=\binom8k p^k(1-p)^{8-k},\qquad k=0,\ldots,8.
$$

For an estimator $g(K)$, each count contributes its probability times the squared error of the rule at that count. Add all contributions to obtain

$$
\operatorname{MSE}_p(g(K))
=\sum_{k=0}^8 P(K=k)[g(k)-p]^2 .
$$

```python
from scipy.stats import binom, hypergeom

outcomes = np.arange(9)
grid = np.linspace(0., 1., 401)
max_gap = 0.
for prob in grid:
    masses = binom.pmf(outcomes, 8, prob)
    t = outcomes / 8
    u = (outcomes + 1) / 10
    exact = np.array([
        (masses * (t - prob)**2).sum(),
        (masses * (u - prob)**2).sum()
    ])
    gap = np.max(np.abs(exact - eight_risks(prob)))
    max_gap = max(max_gap, gap)
print("Largest gap", max_gap)
assert max_gap < 1e-12
```

The function `linspace` gives 401 evenly spaced probabilities including 0 and 1. For each, `binom.pmf` returns the nine masses in order. The two arrays `t` and `u` give the estimates corresponding to counts 0 through 8. Each row of the calculation multiplies the probability and squared error for the same count.

The largest absolute gap between this calculation and the two formulas in `eight_risks` was about $3.47\times10^{-17}$. The check compares two paths to the answer. The derivation used only the count's mean and variance, while this calculation used its entire distribution.

A grid of 401 values gives a strong software check. The inequality in Section 5.17 gives the comparison for **every** real $p$ between zero and one, including probabilities between the grid points.

<!-- page -->

### 7.8 Use the library for finite sampling

For the simulated file of 100 records with 15 errors, ask how many of those errors appear in an SRS of 20. The count has a **hypergeometric distribution** from Chapter 8. Among all $\binom{100}{20}$ possible samples, the number with exactly $k$ errors is $\binom{15}k\binom{85}{20-k}$. Choose the incorrect records and the correct records separately. Divide by the number of possible samples.

$$
P(K=k)=\frac{\binom{15}k\binom{85}{20-k}}{\binom{100}{20}}.
$$

```python
library = np.random.default_rng(1403)
law = hypergeom(M=100, n=15, N=20)
counts = law.rvs(size=trials, random_state=library)
print("Count mean and variance", law.mean(), law.var())
print("Zero errors", law.pmf(0))
print("Exactly four", law.pmf(4), (counts == 4).mean())
print("SD of rate", law.std() / 20, (counts / 20).std())

assert np.isclose(law.var() / 20**2, actual_var)
assert np.allclose(Q / 3, coin.var(axis=1, ddof=0))
assert np.allclose(Q / 2, coin.var(axis=1, ddof=1))
assert np.isclose(T.var(), 5 / 3)
```

SciPy's argument names differ from our mathematical notation. In `hypergeom`, `M` is the population size, `n` is the number marked in the population and `N` is the number drawn. We mark an error. The method `rvs` draws random counts. The method `pmf` gives the exact model probability of a particular count, evaluated numerically.

**Why did some audits have zero estimated SE?** Here an audit cannot contain 20 errors because the entire population has only 15. It can contain zero. That probability is

$$
P(K=0)=\frac{\binom{15}0\binom{85}{20}}{\binom{100}{20}}
\approx0.02619 .
$$

This agrees with the 0.02587 fraction from our sampler. The probability of four errors was about 0.20038. The library simulation gave 0.19885.

Finally, `ddof` specifies how much to subtract from the number of entries in the variance divisor. The assertions compare NumPy's two divisor options with the hand calculations using the same coin draws. The default divisor also recovers the variance $5/3$ across all six equally likely job pairs.

<!-- page -->

### 7.9 Simulate the four allocations

One hypergeometric draw per stratum lets us sample error counts without building a separate deck for every trial. In NumPy's `hypergeometric` call, the first argument counts marked records, the second counts unmarked records and the third gives the number selected. The fourth gives the number of repetitions.

The difficult group has 20 errors and 80 correct predictions. The routine group has 18 errors and $900-18=882$ correct predictions. The two samples use independent draws. The pooled and weighted rules use the same two counts within a trial.

```python
for m in [4, 9, 10, 20]:
    difficult = library.hypergeometric(20, 80, m, trials)
    routine = library.hypergeometric(18, 882, 40-m, trials)
    pooled40 = (difficult + routine) / 40
    weighted40 = (0.1 * difficult / m
                  + 0.9 * routine / (40 - m))
    results = assess(weighted40, 0.038)
    expected = split_variance(m)
    print(m, "Pooled", assess(pooled40, 0.038))
    print(m, "Weighted", results)
    assert abs(results[1]) < 6 * np.sqrt(expected / trials)
    assert abs(results[2] / expected - 1) < 0.03
```

| Difficult / routine | Pooled bias | Weighted bias | Weighted MSE | Predicted MSE |
|:---|---:|---:|---:|---:|
| 4 / 36 | 0.000037 | 0.000037 | 0.000809 | 0.000812 |
| 9 / 31 | 0.022701 | 0.000100 | 0.000658 | 0.000658 |
| 10 / 30 | 0.026871 | $-0.000106$ | 0.000653 | 0.000658 |
| 20 / 20 | 0.072005 | $-0.000086$ | 0.000839 | 0.000842 |

At 4/36 the two rules give the same answer in every trial because the sample shares match the population shares. With the equal split the simulated pooled bias is about 0.072, as predicted in Section 5.12.

The first check allows six standard errors for the **simulated bias**. We are averaging `trials` independent estimates, each with variance `expected`, so the SE of their average is `sqrt(expected / trials)`. The second check flags a relative variance discrepancy over 3%. These are practical software checks. They are too coarse to rank the very similar 9/31 and 10/30 designs reliably. Use the exact variance comparison for that distinction.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Mistakes about sampling

**“The computer drew at random, so we have the right sample.”** Random selection only operates on the available frame. Suppose we want the proportion of failed uploads but the system creates a log entry only after an upload finishes successfully. Every random sample of that log shows zero failures. To measure the failure rate, record attempted uploads before their outcomes are known.

**“Each customer was equally likely to appear, so this was an SRS.”** In Section 3.3 each job appeared with probability $1/2$ under two different designs. The design that chose AB or CD assigned zero probability to four of the six possible pairs. Check the probabilities of complete samples before using the SRS variance formula.

**“An unanswered survey is evidence of satisfaction.”** Suppose 100 users are invited to rate an answer, 60 reply and 48 of those replies are favorable. The favorable fraction among respondents is $48/60=0.80$. If the missing 40 all disapproved, the favorable fraction among those invited would be $48/100=0.48$. If all approved it would be $(48+40)/100=0.88$. Without extra assumptions the data leave that whole range open.

**“Oversampling always spoils a result.”** A separate sample from a rare group can improve our estimate of that group's performance. For the overall rate, combine group estimates using the intended population shares. This requires usable measurements within each group. Weighting cannot recover the missing opinions in the survey example just by knowing how many people did not reply.

### What to record in an audit log

| Question | Example entry |
|:---|:---|
| What is one unit? | One attempted upload, including retries. |
| Which units belong to the target? | All attempts during a specified week. |
| What list was used? | The records created at the start of each attempt. |
| How were units selected? | Separate random samples by device type, with counts fixed in advance. |
| How are missing outcomes handled? | Record them separately and check the possible range of the failure rate. |
| How are groups combined? | Weight by each device type's share of attempts that week. |

If we instead want the fraction of users who experience at least one failure, the unit and calculation must change. A single user may make several attempts.

<!-- page -->

### 8.2 Mistakes about estimators

**“My estimate was too low, so the estimator is biased.”** A realized error concerns one sample. Bias averages over the sampling distribution. In Example 1 the pair AB gave 2 seconds for a 4-second target, yet the pair mean was unbiased. A simulation can estimate bias when we supply a known target and a specific sampling mechanism.

**“I should use $n-1$ everywhere.”** For an iid sample, $Q/(n-1)$ estimates the population variance without bias. To describe all observations in a file, divide the squared deviations by the file size. For the MSE of an equally weighted list of $R$ possible estimates, average their squared errors using $R$. Always identify the quantity before choosing the divisor.

**“Standard error measures how far I am from the truth.”** SE measures spread around $E[T]$. If a rule always reports 0.9 when the target is 0.7, its SE is zero. Its bias is $0.9-0.7=0.2$, and its RMSE is $\sqrt{0+0.2^2}=0.2$. A small SE can accompany a large systematic error.

**“The estimator with the least bias wins.”** A rule can reduce expected squared loss by accepting some bias in exchange for a large reduction in variance. The reference value and plausible range of the target matter. Section 5.18 gave two populations for which the same pair of estimators reversed their ranking.

**“The best score in my search is a fair evaluation.”** Trying several model versions and reporting only the best result favors positive errors. Treat selection as part of the procedure whose behavior needs checking. Keep independent data for a final assessment. Repeatedly using that final assessment to change the model makes it part of the search too.

**“Simulation proves that my assumptions fit reality.”** Drawing new samples from a fixed file can test formulas and reveal the consequences of a design. It cannot show that the file covers the intended users. Check how the file was collected, which records were lost and whether its mix matches the intended application.

> **Three numbers to label carefully.** An observed estimate is calculated from the sample in hand. A theoretical SE describes variation over repeated samples. The error of a simulation comes from using a finite number of repetitions to study the procedure. More repetitions reduce that last source of uncertainty without adding any new labeled records.

<!-- page -->

## 9. Exercises and full solutions

### Easy

**1. Check the list.** An archive estimates the fraction of 400 pages with transcription errors using a sample proportion. Only its 300 typed pages appear on the list. Two of 20 sampled uniformly without replacement have errors. Identify population, frame, parameter, estimator and estimate.

**2. Quantify the bias.** In Exercise 1, suppose 8% of typed pages and 28% of the other pages contain errors. Find the bias. Would reviewing every listed page remove it?

**3. Distinguish error measures.** An estimator $T$ reports 38 or 42 with probabilities $1/4$ and $3/4$. When $\theta=42$, find its bias, SE and MSE.

### Medium

**4. Estimate spread.** Four iid proofreading times in minutes are $2,4,4,6$. Calculate both variance estimates using divisors $n$ and $n-1$. Which rule is unbiased for the population variance?

**5. Sample a shelf.** Four boxes contain $0,2,4,10$ spare parts. Choose two by simple random sampling without replacement. Find the variance of the sample mean by listing pairs and using the finite population formula.

**6. Weight the groups.** Local and distant deliveries account for 75% and 25% of orders. Their mean costs are 10 and 14 dollars and their SDs are 2 and 6 dollars, respectively. Independently sample 12 iid costs per group. Compare the bias and MSE of the ordinary and share-weighted means.

**7. Reallocate the sample.** In Exercise 6, would 18 local and six distant orders lower the variance of the share-weighted estimate?

### Hard

**8. Shrink a score.** For iid scores with mean $\theta$ and SD 12, when does $T=0.6\bar X_{16}+0.4(50)$ have lower MSE than $\bar X_{16}$?

**9. Change the weight.** In Exercise 8, compare consistency for weights $w=0.4$ and $w=1/\sqrt n$ in $T_n=(1-w)\bar X_n+50w$.

**10. Model a glitch.** For Exercise 8’s scores, an independent glitch adds $n$ to $\bar X_n$ with probability $1/n^2$. Find the MSE and decide whether the reported mean is consistent.

<!-- page -->

### Solutions 1–2

**1. Check the list.** The target population consists of all 400 scanned pages. The sampling frame is the list of 300 typed pages. The sample consists of the 20 pages drawn from that list. Each of the $400-300=100$ pages outside the list has zero chance of selection.

The parameter $\theta$ is the fraction of all 400 pages containing at least one transcription error. Let $K$ be the number of pages with an error in a random sample of 20. The estimator is the rule $T=K/20$. The observed value $K=2$ gives the estimate

$$
t=\frac2{20}=0.10.
$$

This 10% describes the sample. The draw directly represents the typed pages. Using its error rate for the entire archive requires information about the missing pages or an assumption about their error rate.

**2. Quantify the bias.** Compute the actual number of pages with errors in each group.

$$
\begin{aligned}
\text{Typed pages with errors}&=300(0.08)=24,\\
\text{Other pages with errors}&=100(0.28)=28,\\
\theta&=\frac{24+28}{400}=\frac{52}{400}=0.13.
\end{aligned}
$$

Each draw position has probability $24/300=0.08$ of containing an error. Adding the 20 indicator expectations gives $E[K]=20(0.08)=1.6$. This addition works even though the draws are dependent.

$$
\begin{aligned}
E[T]&=E[K]/20=1.6/20=0.08,\\
\operatorname{Bias}(T)&=E[T]-\theta=0.08-0.13=-0.05.
\end{aligned}
$$

The observed error of the estimate in Exercise 1 is $0.10-0.13=-0.03$, or three percentage points low. The bias over repeated samples is five percentage points low.

Reviewing all 300 listed pages would always give $24/300=0.08$. That procedure has zero sampling variance and keeps the same bias. The other 100 pages would still be missing.

<!-- page -->

### Solutions 3–4

**3. Distinguish error measures.** The estimator's mean is $E[T]=(1/4)(38)+(3/4)(42)=9.5+31.5=41$. Its bias is $41-42=-1$. Compute the variance around 41, the center of the estimator's distribution.

$$
\begin{aligned}
\operatorname{Var}(T)
&=\tfrac14(38-41)^2+\tfrac34(42-41)^2\\
&=\tfrac14(9)+\tfrac34(1)=3,\\
\operatorname{SE}(T)&=\sqrt{3}\approx1.732.
\end{aligned}
$$

The MSE uses the target 42 as its center. With probability $1/4$ the estimator misses by four units, and otherwise it hits the target exactly.

$$
\operatorname{MSE}(T)=\tfrac14(38-42)^2+\tfrac34(42-42)^2
=\tfrac14(16)+0=4.
$$

Adding the variance and squared bias gives the same answer, $3+(-1)^2=4$.

**4. Estimate spread.** The sample mean is $(2+4+4+6)/4=16/4=4$ minutes. Subtract 4 from each time, square and sum.

$$
\sum_{i=1}^4(x_i-\bar x)^2=(-2)^2+0^2+0^2+2^2=8.
$$

The two estimates in minutes squared are $8/4=2$ and $8/(4-1)=8/3\approx2.667$. To check bias, imagine repeating the four draws from the same distribution with finite variance $\sigma^2$.

The expected sum of squared deviations about the sample mean is $(n-1)\sigma^2$. One way to recover this result is to begin with squared deviations about the true mean $\mu$ and subtract the effect of centering at $\bar X_4$.

$$
\begin{aligned}
E\left[\sum_{i=1}^4(X_i-\bar X_4)^2\right]
&=\sum_{i=1}^4 E[(X_i-\mu)^2]-4E[(\bar X_4-\mu)^2]\\
&=4\sigma^2-4(\sigma^2/4)=3\sigma^2.
\end{aligned}
$$

Dividing by three gives expectation $\sigma^2$, so the divisor $n-1$ is unbiased. Dividing by four gives expectation $3\sigma^2/4$. These calculations compare the rules across samples. They cannot tell which number is closer in this particular batch.

<!-- page -->

### Solution 5 · Two ways to measure the spread of pair averages

**5. Sample a shelf.** The sample size is $n=2$ and the number of boxes is $N=4$. Simple random sampling without replacement gives each unordered pair the same probability. There are $4(3)/2=6$ pairs because each of the four first choices has three possible partners and reversing the order leaves the pair unchanged.

**Step 1. List the sampling distribution.** Average the counts in each pair. The mean over all six possible sample means is $(1+2+5+3+6+7)/6=24/6=4$.

| Contents of the two boxes | Sample mean | Squared deviation from 4 |
|:--|--:|--:|
| 0 and 2 | 1 | 9 |
| 0 and 4 | 2 | 4 |
| 0 and 10 | 5 | 1 |
| 2 and 4 | 3 | 1 |
| 2 and 10 | 6 | 4 |
| 4 and 10 | 7 | 9 |

Each row has probability $1/6$, so the variance is

$$
\operatorname{Var}(\bar X_2)=\frac{9+4+1+1+4+9}{6}
=\frac{28}6=\frac{14}3.
$$

**Step 2. Start from the whole shelf.** The population mean is $(0+2+4+10)/4=4$. Use divisor $N$ for the population variance in the formula below.

$$
\sigma_N^2=\frac{(0-4)^2+(2-4)^2+(4-4)^2+(10-4)^2}{4}
=\frac{16+4+0+36}{4}=14.
$$

Apply the finite population correction.

$$
\begin{aligned}
\operatorname{Var}(\bar X_2)
&=\frac{\sigma_N^2}{n}\frac{N-n}{N-1}\\
&=\frac{14}{2}\frac{4-2}{4-1}
=7\left(\frac23\right)=\frac{14}3.
\end{aligned}
$$

Independent draws with replacement would give variance $14/2=7$. Without replacement, drawing the box of ten first rules it out on the next draw. The same restriction applies to the empty box. This reduces the variation of the pair averages.

<!-- page -->

### Solution 6 · Which mix of orders does the mean describe?

**6. Weight the groups.** Let $L$ and $D$ be the sample means of local and distant costs. The target $\theta$ is the population mean cost per order. Use the share of all orders from each group.

$$
\theta=\tfrac34(10)+\tfrac14(14)=7.5+3.5=11.
$$

**Step 1. Summarize each sample mean.** The local mean has expectation 10 dollars, the distant mean 14 dollars. For each group, divide the individual variance by the number sampled.

$$
\operatorname{Var}(L)=\frac{2^2}{12}=\frac13,\qquad
\operatorname{Var}(D)=\frac{6^2}{12}=3.
$$

The samples are independent, so a weighted sum of the two means has no covariance contribution to its variance.

**Step 2. Give every sampled order the same weight.** Each group supplies 12 of the 24 observations. The ordinary mean is $T=(12L+12D)/24=(L+D)/2$.

$$
\begin{aligned}
E[T]&=(10+14)/2=12,\\
\operatorname{Bias}(T)&=12-11=1,\\
\operatorname{Var}(T)&=\left(\tfrac12\right)^2\left(\tfrac13+3\right)
=\tfrac14\cdot\tfrac{10}3=\tfrac56,\\
\operatorname{MSE}(T)&=\tfrac56+1^2=\tfrac{11}6\approx1.833.
\end{aligned}
$$

**Step 3. Restore the population weights.** Define $H=3L/4+D/4$. Its expected value is $(3/4)(10)+(1/4)(14)=11$, giving bias zero.

$$
\begin{aligned}
\operatorname{MSE}(H)&=\operatorname{Var}(H)+0^2\\
&=\left(\tfrac34\right)^2\tfrac13+\left(\tfrac14\right)^2(3)\\
&=\tfrac3{16}+\tfrac3{16}=\tfrac38=0.375.
\end{aligned}
$$

Both MSEs are in dollars squared. The ordinary mean gives the more expensive, more variable distant group half the weight. Restoring its quarter share removes the one-dollar bias and reduces the variance too.

<!-- page -->

### Solution 7 · How should the 24 orders be split?

**7. Reallocate the sample.** Keep the assumptions and target of Exercise 6. The population weights $3/4$ and $1/4$ stay fixed when we change the number sampled from each group. Let $m$ be the local sample size. The distant sample size is $24-m$, where $1\le m\le23$ so that both group means can be computed.

**Step 1. Write the variance for any allocation.** Denote the share-weighted estimator for this allocation by $H_m$. In the local term the factor $(3/4)^2$ multiplies the individual variance $2^2$. In the distant term $(1/4)^2$ multiplies $6^2$. Both products equal $36/16=9/4$.

$$
\begin{aligned}
\operatorname{Var}(H_m)
&=\left(\frac34\right)^2\frac{2^2}{m}
 +\left(\frac14\right)^2\frac{6^2}{24-m}\\
&=\frac94\left(\frac1m+\frac1{24-m}\right)\\
&=\frac94\frac{24-m+m}{m(24-m)}
=\frac{54}{m(24-m)}.
\end{aligned}
$$

**Step 2. Compare the two proposals.** The variances in dollars squared are

$$
\operatorname{Var}(H_{18})=\frac{54}{18(6)}=\frac12,\qquad
\operatorname{Var}(H_{12})=\frac{54}{12(12)}=\frac38.
$$

Sampling 18 local orders increases variance by $1/2-3/8=1/8$. Although distant orders are less frequent, their costs have three times the standard deviation.

**Step 3. Check whether any split does better.** The variance is smallest when its positive denominator is largest. Complete the square in the denominator.

$$
m(24-m)=24m-m^2=144-(m-12)^2\le144.
$$

The square is zero only when $m=12$. Thus the original equal split has the smallest variance among these allocations of 24 independent observations. The conclusion depends on the two groups' shares and standard deviations, and it assumes the budget limits the total number of observations.

<!-- page -->

### Solution 8 · How far can the target be from 50?

**8. Shrink a score.** The target is the unknown mean $\theta$. The ordinary sample mean $\bar X_{16}$ has expectation $\theta$, so its bias is zero. Its variance and MSE are both $12^2/16=144/16=9$ in squared score units.

**Step 1. Find the bias of the new rule.** The estimator $T$ places weight 0.6 on the sample and 0.4 on the fixed reference score 50. Take the expectation and subtract $\theta$.

$$
\begin{aligned}
E[T]&=0.6E[\bar X_{16}]+0.4(50)=0.6\theta+20,\\
\operatorname{Bias}(T)&=0.6\theta+20-\theta\\
&=20-0.4\theta=0.4(50-\theta).
\end{aligned}
$$

**Step 2. Measure the variance reduction.** The fixed score contributes zero variance. Multiplying the random part by 0.6 multiplies its variance by $0.6^2$.

$$
\begin{aligned}
\operatorname{Var}(T)&=0.6^2(9)=0.36(9)=3.24,\\
\operatorname{MSE}(T)&=3.24+0.16(50-\theta)^2.
\end{aligned}
$$

**Step 3. Compare the MSEs.** The new rule can afford a squared bias smaller than the variance it saves.

$$
\begin{aligned}
3.24+0.16(50-\theta)^2&<9,\\
0.16(50-\theta)^2&<5.76,\\
(50-\theta)^2&<5.76/0.16=36,\\
|50-\theta|&<6.
\end{aligned}
$$

This means the true mean lies strictly within six points of 50. The new estimator has lower MSE when **$44<\theta<56$**. At 44 or 56 the rules tie. Beyond that range the bias costs more than the reduction in variance saves.

The condition involves the population mean. Seeing a sample mean close to 50 does not establish that the true mean lies in this interval.

<!-- page -->

### Solution 9 · Fixed and shrinking weights

**9. Change the weight.** Now let the number of scores $n$ grow. For a weight $w$ fixed before seeing the scores, the calculation from Exercise 8 gives

$$
\begin{aligned}
E[T_n]-\theta&=(1-w)\theta+50w-\theta=w(50-\theta),\\
\operatorname{Var}(T_n)&=(1-w)^2\frac{144}{n},\\
\operatorname{MSE}(T_n)&=(1-w)^2\frac{144}{n}+w^2(50-\theta)^2.
\end{aligned}
$$

**Step 1. Keep $w=0.4$.** The weak law gives $\bar X_n\to\theta$ in probability. Subtract the proposed limit of $T_n$ to check it directly.

$$
T_n-(0.6\theta+20)=0.6(\bar X_n-\theta).
$$

The right side tends to zero in probability because a miss of size $\varepsilon>0$ requires a sample mean miss of at least $\varepsilon/0.6$. Thus $T_n$ approaches $0.6\theta+20$. This equals $\theta$ only at $\theta=50$.

If $\theta\ne50$, let $d=|0.6\theta+20-\theta|>0$. Whenever $T_n$ lies within $d/2$ of its limit, it is farther than $d/2$ from $\theta$. This happens with probability tending to one. The fixed-weight rule therefore fails the consistency requirement for those means.

**Step 2. Set $w=1/\sqrt n$.** Here $0\le1-w\le1$ and $w^2=1/n$. Insert these into the MSE formula.

$$
0\le\operatorname{MSE}(T_n)
\le\frac{144}{n}+\frac{(50-\theta)^2}{n}
=\frac{144+(50-\theta)^2}{n}.
$$

For each fixed $\theta$ the upper bound tends to zero. Applying Markov's inequality to the squared error gives

$$
P(|T_n-\theta|\ge\varepsilon)
\le\frac{\operatorname{MSE}(T_n)}{\varepsilon^2}\longrightarrow0.
$$

The shrinking-weight rule is consistent for every fixed mean. Its reference score gradually loses influence as more scores arrive.

<!-- page -->

### Solution 10 · A rare error can dominate the MSE

**10. Model a glitch.** Let $I_n$ be one when the glitch occurs and zero otherwise. Its probability of one is $1/n^2$. The reported mean is $T_n=\bar X_n+nI_n$. The glitch is independent of the scores.

**Step 1. Compute the bias.** The sample mean has expectation $\theta$. The mean amount added by the glitch is $n(1/n^2)=1/n$, so the bias is $1/n$.

**Step 2. Square the total error.** Write $A_n=\bar X_n-\theta$. Then $E[A_n]=0$ and $E[A_n^2]=144/n$. Independence gives $E[A_nI_n]=E[A_n]E[I_n]=0$. Also $I_n^2=I_n$, because the indicator is zero or one.

$$
\begin{aligned}
\operatorname{MSE}(T_n)
&=E[(A_n+nI_n)^2]\\
&=E[A_n^2]+2nE[A_nI_n]+n^2E[I_n^2]\\
&=\frac{144}{n}+2n(0)+n^2\frac1{n^2}\\
&=\frac{144}{n}+1\longrightarrow1.
\end{aligned}
$$

**Step 3. Check consistency directly.** Fix any tolerance $\varepsilon>0$. If there is no glitch and the sample mean is within the tolerance, the reported value is also within it. Therefore a miss requires either a glitch or a sample mean miss, possibly both. Use the union bound and Chebyshev's inequality.

$$
\begin{aligned}
P(|T_n-\theta|\ge\varepsilon)
&\le P(I_n=1)+P(|\bar X_n-\theta|\ge\varepsilon)\\
&\le\frac1{n^2}+\frac{144}{n\varepsilon^2}\longrightarrow0.
\end{aligned}
$$

The reported mean is **consistent**. The glitch probability goes to zero, yet the squared size of the glitch grows as $n^2$. Their product stays at one. This is why a vanishing MSE suffices to prove consistency while consistency alone need not force the MSE to vanish.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · How good is an estimate?

**State the target.** Name the population, the unit and the quantity $\theta$. Check the frame from which the sample is drawn. A sampling design specifies which samples can occur and with what probabilities. An estimator $T$ is a rule. Its observed value $t$ is the estimate.

**Compare repeated performance.** Expectations are over repeated samples with the target fixed. For finite second moments,

$$
\begin{aligned}
\operatorname{Bias}(T)&=E[T]-\theta,\\
\operatorname{Var}(T)&=E[(T-E[T])^2],\qquad
\operatorname{SE}(T)=\sqrt{\operatorname{Var}(T)},\\
\operatorname{MSE}(T)&=E[(T-\theta)^2]
=\operatorname{Var}(T)+\operatorname{Bias}(T)^2 .
\end{aligned}
$$

Unbiasedness concerns the center. Precision concerns spread. Consistency means $P(|T_n-\theta|\ge\varepsilon)\to0$ for every fixed $\varepsilon>0$. Vanishing MSE is sufficient for consistency. RMSE is the square root of MSE, in the original units.

**Choose the variance formula for a sample mean.** Let $n$ be the number observed and $s^2=\sum_i(X_i-\bar X_n)^2/(n-1)$ for $n\ge2$. For a finite list of $N>1$ units, $\sigma_N^2$ uses divisor $N$. In both rows the mean is unbiased for the mean of the population sampled.

| Design | True variance of the mean | Estimated variance |
|:---|:---|:---|
| iid observations | $\sigma^2/n$ | $s^2/n$ |
| SRS without replacement | $\dfrac{\sigma_N^2}{n}\dfrac{N-n}{N-1}$ | $\left(1-\dfrac nN\right)\dfrac{s^2}{n}$ |

**Combine independently sampled strata.** For known population shares $W_h$ and unbiased group means $\bar X_h$, use the population shares even when sample shares differ.

$$
T=\sum_h W_h\bar X_h,\qquad
\operatorname{Var}(T)=\sum_h W_h^2\operatorname{Var}(\bar X_h).
$$

**Check the tradeoff.** Moving an unbiased mean toward a fixed reference $c$ by a fixed fraction $w$ gives bias $w(c-\theta)$ and multiplies variance by $(1-w)^2$. Compare MSEs at plausible targets. Check the actual decision cost, the available labels and which units could have been missed.

<!-- page -->

### Mini project · Audit 597 predictions with 60 labels

An **audit** compares a system’s decisions with independently checked answers. A team can check 60 of a reader’s 597 predictions. It wants to inspect 30 images the reader called nine and 30 it gave other labels. Can those 60 checks tell us the fraction of **all 597** predictions that are wrong?

### Step 1. Identify the two groups before seeing any test labels

Use [scikit-learn’s handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) in their original order. As in Chapter 13, train on the first 1,200 images. Each image has 64 pixel values. Divide them by 16 to scale brightness from zero to one. Average the training images of each digit to make ten templates.

```python
import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

distances = np.column_stack([
    ((test - t)**2).sum(axis=1) for t in templates
])
pred = distances.argmin(axis=1)
nine = np.flatnonzero(pred == 9)
other = np.flatnonzero(pred != 9)
assert (len(nine), len(other)) == (75, 522)
```

The reader sums the squared pixel differences from each template and predicts the digit with the smallest sum. Keep these predictions fixed. The function `flatnonzero` lists positions where a condition is true. There are 75 predicted nines and 522 other predictions.

Each group is a **stratum**. Because we grouped by the reader’s output, we already know the stratum sizes. We still need human labels to learn which predictions were wrong.

<!-- page -->

### Step 2. Draw one audit and calculate two answers

Within each stratum choose 30 distinct positions uniformly, **without replacement**. Select the two samples independently. Only after selection do we look up the 60 labels. We treat the dataset labels as correct.

```python
N = len(test)
w = len(nine) / N
rng = np.random.default_rng(1400)
i = rng.choice(nine, 30, replace=False)
j = rng.choice(other, 30, replace=False)
assert len(np.unique(np.concatenate([i, j]))) == 60

miss9 = (pred[i] != labels[1200 + i]).sum()
miss_rest = (pred[j] != labels[1200 + j]).sum()
pooled = (miss9 + miss_rest) / 60
weighted = w * miss9 / 30 + (1 - w) * miss_rest / 30
print(miss9, miss_rest, pooled, weighted)
```

The functions `concatenate` and `unique` join the index lists and keep distinct entries. The assertion checks that we chose 60 different images. Add 1,200 to each test position because `labels` also contains the training labels.

| Stratum | Available | Inspected | Wrong | Observed error rate |
|:--|--:|--:|--:|--:|
| Predicted nine | 75 | 30 | 10 | $10/30=1/3$ |
| Other predictions | 522 | 30 | 3 | $3/30=1/10$ |

**Pooled estimate.** Count all the errors and divide by the number checked.

$$
\frac{10+3}{60}=\frac{13}{60}\approx0.21667.
$$

**Population-weighted estimate.** Let $w=75/597$ be the share of predicted nines in the collection. The remaining share is $1-w=522/597$. Weight each observed rate by the share it represents.

$$
\frac{75}{597}\frac{10}{30}+\frac{522}{597}\frac{3}{30}
=\frac{25+52.2}{597}\approx0.12931.
$$

Both estimates use exactly the same 60 labels. Pooling gives predicted nines half the weight even though they account for only about 12.56% of the collection.

<!-- page -->

### Step 3. Report uncertainty with only the 60 labels

Before revealing any other labels, estimate the standard error of the population-weighted answer. For a stratum of size $M$ with $n$ checked records and observed error fraction $r$, Section 7.3 gave the variance estimate $(1-n/M)r(1-r)/(n-1)$. Apply it to each sample of 30.

$$
\begin{aligned}
\hat v_9
&=\left(1-\frac{30}{75}\right)
\frac{(1/3)(2/3)}{29}\approx0.00459770,\\
\hat v_r
&=\left(1-\frac{30}{522}\right)
\frac{(1/10)(9/10)}{29}\approx0.00292509.
\end{aligned}
$$

The subscripts 9 and $r$ denote predicted nines and the remaining predictions. We drew the two samples independently. For the weighted estimate $T_w$, multiply the two variance estimates by the squares of the weights and add them.

$$
\begin{aligned}
\widehat{\operatorname{Var}}(T_w)
&=\left(\frac{75}{597}\right)^2\hat v_9
 +\left(\frac{522}{597}\right)^2\hat v_r\\
&\approx0.00007256+0.00223631=0.00230887,\\
\widehat{\operatorname{SE}}(T_w)
&\approx\sqrt{0.00230887}\approx0.04805.
\end{aligned}
$$

```python
v9_hat = variance_of_rate(miss9 / 30, len(nine), 30)
vr_hat = variance_of_rate(miss_rest / 30, len(other), 30)
audit_var = w**2 * v9_hat + (1 - w)**2 * vr_hat
print("Estimated SE", np.sqrt(audit_var))
```

The code reuses `variance_of_rate` from Section 7.3. Notice how the larger group contributes most of the uncertainty in the overall rate. Each of its 30 audited records represents many more predictions.

> **What the reviewers can report now.** We estimate that 12.93% of the 597 predictions are wrong, with an estimated standard error of 4.81 percentage points. We checked 30 predicted nines and 30 other predictions at random without replacement within each group, then weighted the rates by their group sizes.

This answers the dashboard question. The 21.67% figure describes the inspected records. The true error rate for the whole file is still unknown to the reviewers.

<!-- page -->

### Step 4. Reveal the remaining labels to study bias

We now use all labels to evaluate the audit procedure in a teaching experiment. A live team with exactly 60 labels would stop before this step. The extra labels let us calculate the target and assess what would happen across repeated audits.

Let $p_9$ be the true error fraction among predicted nines and $p_r$ the corresponding fraction among the remaining predictions. Let $\theta$ be the overall error fraction. An error indicator equals one for a wrong prediction and zero otherwise.

```python
errors = (pred != labels[1200:]).astype(int)
err9 = errors[nine]
rest = errors[other]
assert (err9.sum(), rest.sum()) == (24, 47)
p9, pr = err9.mean(), rest.mean()
theta = errors.mean()
np.testing.assert_allclose(theta, w * p9 + (1 - w) * pr)
print(p9, pr, theta)
print((p9 + pr) / 2 - theta)
```

There are 24 errors among the predicted nines and 47 in the other group.

$$
\begin{aligned}
p_9&=24/75=0.32,\qquad p_r=47/522\approx0.090038,\\
\theta&=w p_9+(1-w)p_r\\
&=\frac{75}{597}\frac{24}{75}+\frac{522}{597}\frac{47}{522}
=\frac{71}{597}\approx0.118928.
\end{aligned}
$$

Write $\hat p_9$ and $\hat p_r$ for the two sample rates. Each is unbiased for its own stratum because every member of that group has the same chance of selection. For a fixed weight $u$ between zero and one, define $T_u=u\hat p_9+(1-u)\hat p_r$. Then

$$
\begin{aligned}
E[T_u]&=u p_9+(1-u)p_r,\\
\operatorname{Bias}(T_u)
&=u p_9+(1-u)p_r-w p_9-(1-w)p_r\\
&=(u-w)p_9+(w-u)p_r=(u-w)(p_9-p_r).
\end{aligned}
$$

For the equal audit sizes, pooling means $u=1/2$. Its bias is about $(0.5-0.125628)(0.32-0.090038)=0.08609$, an overstatement of 8.61 percentage points on average. Using $u=w$ makes the bias zero.

<!-- page -->

### Step 5. Calculate the cost of unequal sampling

For a stratum of $M$ images with error fraction $p$, the population variance of the error indicator, using divisor $M$, is $p(1-p)$. Let $V(p,M,n)$ denote the variance of its sample rate from $n$ uniform draws without replacement. The finite population formula gives

$$
V(p,M,n)=\frac{p(1-p)}{n}\frac{M-n}{M-1}.
$$

For the 30/30 audit, write $v_9$ and $v_r$ for the two sample-rate variances.

$$
\begin{aligned}
v_9&=\frac{0.32(0.68)}{30}\frac{75-30}{75-1}
\approx0.00441081,\\
v_r&=\frac{(47/522)(475/522)}{30}\frac{522-30}{522-1}
\approx0.00257903.
\end{aligned}
$$

The two samples are independent, so the covariance of their rates is zero. Squaring the weights gives

$$
\operatorname{Var}(T_u)=u^2v_9+(1-u)^2v_r.
$$

**Pooling.** With $u=1/2$, both squared weights are $1/4$. Add the variances and divide by four.

$$
\begin{aligned}
\operatorname{Var}(T_{1/2})&\approx(0.00441081+0.00257903)/4
\approx0.00174746,\\
\operatorname{SE}(T_{1/2})&\approx\sqrt{0.00174746}\approx0.04180,\\
\operatorname{MSE}(T_{1/2})&\approx0.00174746+(0.08609118)^2
\approx0.00915915.
\end{aligned}
$$

**Using population weights.** The bias vanishes. The mean squared error (MSE) equals the variance.

$$
\begin{aligned}
\operatorname{MSE}(T_w)&=\left(\frac{75}{597}\right)^2v_9+
\left(\frac{522}{597}\right)^2v_r\approx0.00204135,\\
\operatorname{SE}(T_w)&\approx\sqrt{0.00204135}\approx0.04518.
\end{aligned}
$$

Pooling gives a slightly smaller standard error, yet its bias makes its MSE more than four times as large. Precision around the wrong center can be costly.

<!-- page -->

### Step 6. Compare other uses of the same 60 labels

A **simple random sample** (SRS) gives every possible set of 60 different images the same chance. Its ordinary error fraction is unbiased for $\theta$. Its variance is $V(\theta,597,60)$, using the formula from Step 5.

A second option sets the sample counts close to the population proportions. We expect $60(75/597)\approx7.54$ predicted nines in an SRS. Round this to eight and assign the remaining $60-8=52$ places to the other group. Continue using $w=75/597$ for the overall estimate, since $8/60$ differs slightly from $75/597$.

```python
def rate_var(p, size, draws):
    return p * (1 - p) / draws * (size - draws) / (size - 1)

def plan(m, weight):
    v9 = rate_var(p9, len(nine), m)
    vr = rate_var(pr, len(other), 60 - m)
    bias = (weight - w) * (p9 - pr)
    var = weight**2 * v9 + (1 - weight)**2 * vr
    return bias, var

theory = {
    "Pooled 30/30": plan(30, 0.5),
    "Weighted 30/30": plan(30, w),
    "SRS 60": (0.0, rate_var(theta, N, 60)),
    "Weighted 8/52": plan(8, w),
}
for name, (bias, var) in theory.items():
    print(name, bias, np.sqrt(var), var + bias**2)
```

In `plan`, the argument `m` counts the predicted nines selected, while `weight` sets their contribution to the estimate. The dictionary `theory` keeps each rule’s bias and variance. We use unrounded inputs throughout.

| Rule | Bias | SE | MSE |
|:--|--:|--:|--:|
| Pooled 30/30 | 0.086091 | 0.041803 | 0.009159 |
| Weighted 30/30 | 0 | 0.045181 | 0.002041 |
| SRS of 60 | 0 | 0.039668 | 0.001574 |
| Weighted 8/52 | 0 | 0.038410 | 0.001475 |

For this fixed collection, the weighted 8/52 plan gives the smallest overall MSE among these four options. We still need to check the separate question about predicted nines.

<!-- page -->

### Step 7. Simulate 100,000 independent audits per plan

We could repeat the index selection from Step 2. A faster simulation keeps just the number of mistakes in each sample. Imagine drawing $n$ tickets without replacement from a box of $M$ tickets, of which $K$ are marked. Here a mark represents an incorrect prediction.

The number of marked tickets drawn follows a **hypergeometric distribution**. To see why, let $J$ be that count. For any possible $j$, choose $j$ marked tickets and $n-j$ unmarked ones. Divide by the total number of size-$n$ samples.

$$
P(J=j)=\frac{\binom Kj\binom{M-K}{n-j}}{\binom Mn}.
$$

For predicted nines in the 30/30 plan, use $M=75$, $K=24$ and $n=30$. Seeing exactly 10 mistakes has probability $\binom{24}{10}\binom{51}{20}/\binom{75}{30}$.

```python
sim = np.random.default_rng(1401)
R = 100_000

def rates(pop, n):
    bad = int(pop.sum())
    good = len(pop) - bad
    counts = sim.hypergeometric(bad, good, n, size=R)
    return counts / n

r9, rr = rates(err9, 30), rates(rest, 30)
samples = {
    "Pooled 30/30": (r9 + rr) / 2,
    "Weighted 30/30": w * r9 + (1 - w) * rr,
    "SRS 60": rates(errors, 60),
    "Weighted 8/52": w * rates(err9, 8)
                     + (1 - w) * rates(rest, 52),
}
```

The first three arguments of `hypergeometric` give the number marked, the number unmarked and the sample size. The option `size=R` repeats the experiment $R$ times. The full list is available again at the start of each audit. Within an audit, no position is drawn twice.

Both 30/30 estimates use the same two arrays of rates so that each comparison uses the same labels. The SRS draws from the entire list in one step. The 8/52 plan again samples the groups separately.

<!-- page -->

### Step 8. Check the analytical results

For each rule, subtract the target from every simulated estimate. Averaging the signed differences estimates bias. Averaging the squared differences estimates MSE. The standard deviation of the estimates measures the spread across audits.

```python
for name, estimates in samples.items():
    differences = estimates - theta
    simulated_bias = differences.mean()
    simulated_mse = (differences**2).mean()
    print(name, simulated_bias, estimates.std(),
          simulated_mse)
    bias, var = theory[name]
    assert abs(simulated_bias - bias) < 6 * np.sqrt(var / R)
    np.testing.assert_allclose(
        simulated_mse, var + bias**2, rtol=0.02, atol=0
    )
```

Compare these simulation results with the formulas in Step 6.

| Rule | Simulated bias | Simulated SD | Simulated MSE |
|:--|--:|--:|--:|
| Pooled 30/30 | 0.086231 | 0.041663 | 0.009172 |
| Weighted 30/30 | $-0.000105$ | 0.045088 | 0.002033 |
| SRS of 60 | $-0.000112$ | 0.039706 | 0.001577 |
| Weighted 8/52 | 0.000076 | 0.038503 | 0.001483 |

**How close should a simulation come?** Each estimate has variance `var`. Subtracting a fixed target leaves that variance unchanged. Averaging $R$ independent differences divides their variance by $R$. Thus the simulated bias has standard error $\sqrt{\operatorname{Var}(T)/R}$ for an estimator $T$.

For weighted 30/30, this is approximately $\sqrt{0.00204135/100{,}000}=0.000143$. A simulated bias of $-0.000105$ is less than one simulation standard error from zero.

The first check allows a gap of six simulation standard errors. The second permits 2% relative error in the MSE calculation. Both are practical checks for this run. The exact bias, variance and MSE follow from the sampling plan and the known teaching population.

<!-- page -->

### Step 9. Find the best split with the full file visible

We can now answer a planning question using the known teaching population. If the only objective is to minimize the MSE of the weighted overall error rate, how many of the 60 checks should go to predicted nines?

For $m$ predicted nines and $60-m$ other predictions, the variance from Section 5.13 is

$$
w^2 V(p_9,75,m)+(1-w)^2V(p_r,522,60-m).
$$

The weighted estimator is unbiased for every allowed split, so its variance is its MSE. We need at least one draw from each group to estimate both rates. Here each group is large enough to supply 59 records. Test every integer from 1 to 59 using the function `plan` from Step 6.

```python
options = np.arange(1, 60)
costs = np.array([plan(m, w)[1] for m in options])
winner = options[costs.argmin()]
print("Best split", winner, 60 - winner)
for m in (8, 11, 12, 30):
    print(m, 60 - m, 100 * np.sqrt(plan(m, w)[1]))
```

The function `plan` returns bias first and variance second. Index `1` picks the variance. We take the square root only after finding the smallest value. Here are four of the results, in percentage points.

| Predicted nines | Other predictions | SE of overall rate |
|---:|---:|---:|
| 8 | 52 | 3.8410 |
| 11 | 49 | 3.7823 |
| 12 | 48 | 3.7827 |
| 30 | 30 | 4.5181 |

**Check against the algebra.** Using $w=75/597$ and the two true error fractions in Section 5.14's formula gives

$$
\begin{aligned}
a&=w\sqrt{p_9(1-p_9)(75/74)}\approx0.058997,\\
b&=(1-w)\sqrt{p_r(1-p_r)(522/521)}\approx0.250517,\\
60a/(a+b)&\approx60(0.058997)/(0.058997+0.250517)\approx11.44.
\end{aligned}
$$

The integer search favors 11. The gain over the 8/52 plan is only $3.8410-3.7823=0.0587$ percentage points of SE. Finding it required the true stratum error rates. A team limited to 60 labels can plan the near-proportional split using only the group sizes.

<!-- page -->

### Step 10. Choose a plan for the decision

What happens if the team also needs a precise estimate **among predicted nines**? Use $\hat p_9$ alone for that target. With $m$ labels in the nine group, its standard error is $\sqrt{V(p_9,75,m)}$. Compare this with the SE of the weighted estimate for all predictions.

```python
for m in (8, 30):
    _, overall_var = plan(m, w)
    nine_var = rate_var(p9, len(nine), m)
    print(m, np.sqrt(overall_var), np.sqrt(nine_var))
```

![Exact standard errors for this collection as the number of predicted nines in a 60-image audit changes. Orange dots mark the two allocations we compared. The panels have different vertical scales.](figures/ch14-project.png)

**For the overall error rate**, the weighted 8/52 plan has an SE of 3.84 percentage points. An SRS of 60 is nearly as precise at 3.97 points and needs no advance grouping.

**For predicted nines**, increasing their allocation from 8 to 30 cuts their SE from 15.69 to 6.64 points. The price is a rise in the weighted overall SE to 4.52 points. If the 30/30 split is required, use population weights for the overall rate.

Choose the target and sampling rule before seeing audit labels. The chart uses all known errors here for comparison. A live audit could use the predicted group sizes to plan an 8/52 split, but it would need earlier data or a separate pilot study to anticipate the group error rates.

> **Next chapter.** Chapter 15 introduces maximum likelihood estimation, a way to choose model parameters by asking which values make the observed data most likely.
