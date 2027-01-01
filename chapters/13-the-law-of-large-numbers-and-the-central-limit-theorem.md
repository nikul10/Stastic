# Chapter 13 · The law of large numbers and the central limit theorem

## 1. Why it matters in AI

A handwriting reader gets 18 of 20 images right. Its **accuracy**, the fraction of correct answers, is $18/20=0.90$. A team has set a target of 90%. One engineer wants to celebrate. Another wants to repeat the test with 400 images.

Suppose the reader stays exactly the same. Could it become **less** likely to pass the target when the test gets bigger?

Yes. In the mini project we will see this happen with the digit reader from Chapter 10. It got 526 of 597 images right before human review. We will draw new batches from those records, put each image back after drawing it and keep the reader fixed. That rule lets us calculate the chance of a passing score and compare it with thousands of simulated tests.

### A real example from image recognition

An image **classifier** is a program that assigns an image to a category. Some classifiers rank the categories by how well each matches the image. A **top-five error** occurs when the correct category is absent from the first five choices.

In [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), He, Zhang, Ren and Sun reported a 3.57% top-five error rate on the ImageNet test set for a group of models used together. Behind that percentage is an average. Give each image a 1 for an error and a 0 otherwise. Add those numbers and divide by the number of images.

For a fixed list and a fixed prediction rule, the score is a fact about that list. To ask how much scores might vary on another list, we need to specify how the images would be drawn. Repeated pictures of one object and independent pictures from many sources can give very different answers.

### Two questions behind every average

1. **Stability.** As we add observations, how likely is the average to be far from the value we want?
2. **Shape.** If we repeat the entire experiment many times, what does the distribution of the different averages look like?

> **Your goal.** Explain why an average settles down, calculate the size of its remaining fluctuations and decide when a bell curve gives a useful probability. You will also learn how to spot a convincing average of the wrong thing.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 One draw, one batch and many batches

A **random variable** is a numerical result of a random experiment. A **distribution** describes the probabilities of its possible values. A **population** here is the set of possible observations together with the rule giving their probabilities. It can be a finite list or a model for a stream of future measurements.

A **sample** is a collection of observations drawn according to a rule. We will also call one such collection a **batch**. Write $n$ for the sample size, a positive integer. The variable $X_i$ is the observation in position $i$, where $i$ runs from 1 to $n$. Its recorded value is $x_i$.

The **sum** and **sample mean** are

$$
S_n=\sum_{i=1}^n X_i=X_1+\cdots+X_n,\qquad
\bar X_n=\frac{S_n}{n}.
$$

The bar means “average.” Before drawing, $\bar X_n$ is random. After drawing, the observed mean $\bar x_n$ is one number.

### A small experiment with exact answers

A machine takes either 1 or 3 seconds per request, each with probability $1/2$. Draw two times independently, meaning that learning one gives no information about the other. Each ordered pair has probability $(1/2)(1/2)=1/4$.

| First time | Second time | Sum | Mean |
|---:|---:|---:|---:|
| 1 | 1 | 2 | 1 |
| 1 | 3 | 4 | 2 |
| 3 | 1 | 4 | 2 |
| 3 | 3 | 6 | 3 |

The mean takes the value 2 with probability $2/4=1/2$. An individual time can never be 2. The distribution of the average can already look different from the distribution of a single observation.

We could run this two-request experiment 10,000 times. The sample size in each batch would still be $n=2$. We use $R$ for the number of repetitions, here $R=10{,}000$. Increasing $R$ lets us see the two-request experiment more clearly. Changing $n$ changes the experiment itself.

<!-- page -->

### 2.2 Mean, variance and shared variation

For one observation $X$, the **expectation** $E[X]$ is its probability-weighted average. Call this population mean $\mu$. The **variance** $\sigma^2$ averages the squared distance from $\mu$. Its nonnegative square root $\sigma$ is the **standard deviation** (SD).

$$
\mu=E[X],\qquad
\sigma^2=\operatorname{Var}(X)=E[(X-\mu)^2]=E[X^2]-\mu^2.
$$

For the 1-or-3-second machine, $\mu=(1+3)/2=2$ seconds and $\sigma^2=[(1-2)^2+(3-2)^2]/2=1$ second squared. The table on the previous page gives

$$
\begin{aligned}
E[\bar X_2]&=\tfrac14(1)+\tfrac12(2)+\tfrac14(3)=2,\\
\operatorname{Var}(\bar X_2)
&=\tfrac14(1-2)^2+\tfrac12(2-2)^2+\tfrac14(3-2)^2\\
&=\tfrac14+0+\tfrac14=\tfrac12.
\end{aligned}
$$

Here averaging two requests cuts the variance in half. The SD falls from $1$ to $\sqrt{1/2}\approx0.707$ seconds.

### Rules from Chapters 7 and 11

For variables $X,Y$ with finite second moments and fixed numbers $a,b$, expectation distributes over sums. Scaling a deviation by $a$ scales its square by $a^2$.

$$
E[aX+bY]=aE[X]+bE[Y],\qquad
\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X).
$$

The **covariance** $\operatorname{Cov}(X,Y)=E[(X-E[X])(Y-E[Y])]$ measures shared variation. Expanding the square of a sum gives

$$
\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)
+2\operatorname{Cov}(X,Y).
$$

Independent variables have covariance zero. In the little experiment, if the second time simply copied the first, the mean would equal the first time and its variance would remain 1. The rule for drawing a sample matters as much as its size.

<!-- page -->

### 2.3 Counts, waiting times and the bell curve

An **indicator** $\mathbf 1_A$ equals 1 when event $A$ occurs and 0 otherwise. If $P(A)=p$, this is a Bernoulli variable of parameter $p$. Its mean is $1p+0(1-p)=p$. Since squaring either 0 or 1 leaves it unchanged, its variance is $p-p^2=p(1-p)$.

For $n$ independent trials with this same probability, the count $K$ of successes has the binomial distribution $\operatorname{Bin}(n,p)$ from Chapter 8. For an integer $k$ from 0 through $n$,

$$
P(K=k)=\binom nk p^k(1-p)^{n-k},
\qquad \binom nk=\frac{n!}{k!(n-k)!}.
$$

The factorial $n!$ multiplies the integers from 1 through $n$, with $0!=1$. The coefficient counts placements of the $k$ successes. A sample accuracy is $K/n$ when success means a correct answer.

**Waiting times.** In Chapter 9 the exponential model with rate $\lambda>0$ gave $P(X>x)=e^{-\lambda x}$ for $x\ge0$, with $\mu=\sigma=1/\lambda$. Here $e\approx2.71828$ is the base of natural logarithms. We will use a rate of $1/2$ per second, giving a mean and SD of 2 seconds and a long tail of unusually large values.

**Normal probabilities.** A normal or Gaussian variable with mean $m$ and variance $s^2>0$ has distribution $N(m,s^2)$. A standard normal $G\sim N(0,1)$ has density $\phi$ and cumulative distribution function (CDF) $\Phi$.

$$
\phi(t)=\frac{e^{-t^2/2}}{\sqrt{2\pi}},\qquad
\Phi(t)=P(G\le t)=\int_{-\infty}^t\phi(u)\,du.
$$

A density gives probability per unit length. The integral adds the area to the left of $t$, with $u$ the position along that axis and $\pi$ the circle constant. For $Y\sim N(m,s^2)$, subtracting $m$ and dividing by $s$ gives a standard normal. Thus $P(Y\le y)=\Phi((y-m)/s)$.

<!-- page -->

### 2.4 What does “approaches” mean?

A **sequence** is a list indexed by the positive integers. The sequence $a_n=1/\sqrt n$ has values $1,1/2,1/3,1/4$ at $n=1,4,9,16$. Its values approach zero. We write $a_n\to0$ as $n\to\infty$. The arrow means that any fixed positive tolerance can eventually be met and kept.

More precisely, $a_n\to a$ means that for every number $\varepsilon>0$ there is a whole number $N$ such that $|a_n-a|<\varepsilon$ for **all** $n\ge N$. Here $|\cdot|$ means absolute value, so the condition measures distance without regard to sign.

**Find an actual cutoff.** To get $1/\sqrt n$ strictly below 0.05, multiply by the positive $\sqrt n$, divide by 0.05 and square.

$$
\frac1{\sqrt n}<0.05
\quad\Longleftrightarrow\quad
1<0.05\sqrt n
\quad\Longleftrightarrow\quad
20<\sqrt n
\quad\Longleftrightarrow\quad
400<n .
$$

Thus $N=401$ works. In general take any integer $N>1/\varepsilon^2$. A sequence can approach zero without ever equaling zero.

### Trapping a number between two bounds

If $0\le b_n\le c_n$ and $c_n\to0$, then $b_n\to0$. Indeed, once $c_n<\varepsilon$, the smaller $b_n$ must be below $\varepsilon$ too. This is a useful form of the **squeeze principle**.

For example, if the probability of a bad result is at most $5/n$, then it is below 0.01 whenever $n>500$. We never needed an exact formula for that probability.

### A quick check on a limit of products

We will use the fact that if $a_n\to a$ and $b_n\to b$, then $a_nb_n\to ab$. Add and subtract $a_n b$ and take absolute values.

$$
|a_nb_n-ab|
=|a_n(b_n-b)+b(a_n-a)|
\le |a_n|\,|b_n-b|+|b|\,|a_n-a|.
$$

The inequality says the magnitude of a sum cannot exceed the sum of the magnitudes. Eventually $|a_n-a|<1$, so $|a_n|\le |a|+1$. Each term on the right is bounded by a fixed number times a distance tending to zero. Their sum therefore tends to zero. The same reasoning shows that adding or subtracting two convergent sequences adds or subtracts their limits.

For random averages the word “approaches” needs extra care. We can follow a sequence of recorded values, track the probability of a large error, or track the fraction of a distribution below a cutoff. The next pictures separate these ideas.

<!-- page -->

## 3. Intuition in plain English

### 3.1 One running average looks like a long trip

Imagine keeping a travel diary. If the first traffic light makes you wait a full minute, the average wait on your trip is one minute. After a hundred lights, one more long wait changes your average much less. It can still pull the average away from the usual value.

Replace traffic lights with requests to an AI service. Record each wait and update the **running mean**, the average of all waits so far. Suppose independent waits have the exponential model from Section 2.3. The long-run target is 2 seconds. Each colored line below is one simulated diary.

![Three running means over 2,000 requests. On the logarithmic horizontal axis, moving from 10 to 20 takes the same space as moving from 100 to 200 because each step doubles the count.](figures/ch13-paths.svg)

Follow the purple line. At 1,000 requests its mean was about 2.039 seconds. After 2,000 it was 2.072 seconds. The error grew from about 0.039 to 0.072 seconds, even though the number of observations doubled.

The broad pattern is easier to see across all three lines. Early averages wander widely. Later averages are concentrated near the target. This is the intuition behind the **law of large numbers** (LLN). It allows setbacks along the way.

**Pause and predict.** If 100 teams each start a fresh diary and stop after exactly 64 requests, would you expect all 100 averages to equal 2 seconds? What might their differences look like?

<!-- page -->

### 3.2 Many diaries give a distribution

Now collect one final average from each team and erase everything else in its diary. Sort those averages into narrow intervals called **bins**. A **histogram** draws a bar over each bin. We use a density scale, so bar area equals the fraction of averages in that bin.

Here each panel represents 100,000 fresh batches. Only the number of waits per batch changes. Each individual wait still has mean 2 seconds and SD 2 seconds.

![Distributions of average waits on identical axes. The SD above each panel describes the batch average. The vertical line marks two seconds.](figures/ch13-means.svg)

The first panel uses one wait per batch. Its peak is near zero, and a few large values drag its mean to the right. This pattern is called **right skew**. Four waits per batch give a rounder peak. At 64, the averages form a narrow mound around 2 seconds.

In the last panel a bar is higher than 1. That is fine. The bar has width 0.1 second, so a height of 1.5 per second represents a fraction of $1.5(0.1)=0.15$. The figure ends at 8 seconds. The omitted counts are 1,822, 14 and 0 from left to right. They still count in the denominators.

### Two changes are happening together

The distribution gets narrower, and its shape becomes more symmetric. To study the shape alone, we need a ruler that changes with the width of each distribution. The next figure uses that ruler on the very same batches.

<!-- page -->

### 3.3 Magnify the differences that remain

Center each batch average at the population mean. Then divide by the SD of the batch average. This operation is called **standardizing**. An average exactly one of its own SDs above the target gets a score of $+1$, whatever its original units.

For the 64-request batches the SD of the average is $2/\sqrt{64}=0.25$ seconds. Section 5 will derive this rule. An observed average of 2.5 seconds therefore has standardized score

$$
z=\frac{2.5-2}{0.25}=\frac{0.5}{0.25}=2.
$$

![The same batches measured in standard deviations of their averages. The orange line is the standard normal density in every panel.](figures/ch13-standardized.svg)

At $n=1$, no standardized wait can fall below $-1$ because a wait cannot be negative. At $n=4$ the lower limit is $-2$. At $n=64$ it is $-8$. In the visible range the final histogram follows the orange curve closely. Outside the displayed range there were 674, 218 and 23 observations, respectively, all on the right.

This picture illustrates the **central limit theorem** (CLT). Under conditions we will specify, the distribution of the standardized average approaches a standard normal distribution. The underlying waits remain exponential throughout.

> **Keep both views.** The LLN concerns errors measured against a fixed tolerance, such as half a second. The CLT describes how the remaining errors are distributed when measured in units that shrink with the sample size.

<!-- page -->

## 4. Formal definitions and assumptions

### 4.1 Specify how observations arrive

Let $X_1,X_2,\ldots$ be real-valued random variables. In the main results of this chapter they are **independent and identically distributed**, abbreviated **iid**.

- **Identically distributed** means all have the same probability law. If $F$ is their common CDF, then $P(X_i\le x)=F(x)$ for every position $i$ and every real $x$. It does not require identical recorded values.
- **Independent** here means joint independence. For any finite selection of distinct positions $i_1,\ldots,i_m$ and sets of possible outcomes $A_1,\ldots,A_m$ for which probabilities are defined,

$$
P(X_{i_1}\in A_1,\ldots,X_{i_m}\in A_m)
=\prod_{j=1}^m P(X_{i_j}\in A_j).
$$

Here $\in$ means “belongs to,” the comma means all conditions hold together and $\prod$ means multiply the factors. Independence in pairs alone need not guarantee this full product rule.

We assume $E[X_i^2]<\infty$, a **finite second moment**. This also gives a finite first absolute moment because $|x|\le 1+x^2$ for all real $x$. For $|x|\le1$ use the 1 on the right. For $|x|>1$ use $x^2\ge |x|$. Thus the common mean $\mu$ exists, and the variance $\sigma^2=E[(X_i-\mu)^2]$ is finite. For the CLT we also require $\sigma^2>0$.

### Which data collection plans fit?

| Plan | Assessment |
|:---|:---|
| Randomly select an image from a fixed list, return it and repeat with fresh independent choices. | The scores of a fixed classifier are iid under this rule. |
| Select images from that list without returning them. | Earlier choices change what remains. |
| Time requests before and after a software update. | The distribution may change partway through. |
| Record each answer twice. | The copies are dependent even if every entry has the same distribution. |

These are sufficient conditions for the versions we prove. Other versions can allow different sampling plans.

<!-- page -->

### 4.2 Sampling distributions and standard error

The **sampling distribution** of a quantity calculated from data is its probability law when we repeat the entire sampling procedure with the same $n$. In the two-request table it gave probabilities $1/4,1/2,1/4$ for the possible means $1,2,3$. We could calculate that law without running any experiments.

The **standard error** (SE) of a sample mean is the standard deviation of its sampling distribution. It measures how much sample means vary around their own expectation. In the iid setting of Section 4.1, the exact identities are

$$
\begin{aligned}
E[S_n]&=n\mu, &\operatorname{Var}(S_n)&=n\sigma^2,\\
E[\bar X_n]&=\mu, &\operatorname{Var}(\bar X_n)&=\frac{\sigma^2}{n},\\
\operatorname{SE}(\bar X_n)&=\frac{\sigma}{\sqrt n}.
\end{aligned}
$$

We will derive these identities before using them for predictions. None requires an individual observation to be Gaussian.

### Three different distances

| Quantity | What it measures | Example with waits |
|:---|:---|:---|
| $\sigma$ | SD of one draw | 2 seconds |
| $\sigma/\sqrt n$ | SD of the average of $n$ draws | 0.25 seconds at $n=64$ |
| $\lvert\bar x_n-\mu\rvert$ | Absolute error of this particular average | 0.5 seconds if $\bar x_{64}=2.5$ |

A standard error is a scale. It places no hard maximum on a particular error. If the true $\sigma$ is unknown, so is the exact SE in this formula. In Stage 3 we will study how to estimate it from data.

A simulation may have its own standard error. For example, each simulated batch either passes a target or fails. A fraction calculated from $R$ independently simulated batches is an average of $R$ indicators. The uncertainty in that fraction depends on $R$, while the chance that one batch passes depends on $n$.

<!-- page -->

### 4.3 Two forms of the law of large numbers

Keep the iid and finite second moment assumptions. Fix a tolerance $\varepsilon>0$ in the units of one observation. An average misses that tolerance when $|\bar X_n-\mu|\ge\varepsilon$.

**Weak law of large numbers.** For every fixed $\varepsilon>0$,

$$
\lim_{n\to\infty}P(|\bar X_n-\mu|\ge\varepsilon)=0 .
$$

The notation $\lim$ asks for the value approached as the index grows. This conclusion is called **convergence in probability** to $\mu$, written $\bar X_n\xrightarrow{P}\mu$. It asks about the chance of a miss at one chosen sample size.

For example, if $\mu=2$ seconds and $\varepsilon=0.1$ second, the probability that the mean at size $n$ lies at or below 1.9 or at or above 2.1 tends to zero.

**Strong law of large numbers.** Consider an indefinitely long sequence of observations in their original order. Compute all its running averages. Then

$$
P\!\left(\lim_{n\to\infty}\bar X_n=\mu\right)=1 .
$$

This conclusion is called **almost sure convergence**. On a set of runs with probability one, every positive tolerance has some point after which the running average stays within it. The point can depend on the run and on the tolerance. Probability one allows exceptions whose combined probability is zero.

### What changes between the statements?

For the weak law, first pick one large $n$ and inspect the chance of a miss there. For the strong law, look along a single random sequence and ask whether the misses of a fixed tolerance eventually stop altogether.

Neither statement gives a date at which a particular running average is guaranteed to stay close. Neither requires the errors to shrink at every step. Section 5 proves both results under our stated assumptions. The classical iid laws also hold with a finite first absolute moment alone. The finite-variance proofs here give us an especially useful numerical error bound.

<!-- page -->

### 4.4 The central limit theorem

Assume again that $X_1,X_2,\ldots$ are iid with common mean $\mu$ and $0<\sigma^2<\infty$. The **standardized sample mean** is

$$
Z_n=\frac{\bar X_n-\mu}{\sigma/\sqrt n}
=\frac{\sqrt n(\bar X_n-\mu)}{\sigma}
=\frac{S_n-n\mu}{\sigma\sqrt n}.
$$

The last step uses $\bar X_n=S_n/n$ and $\sqrt n/n=1/\sqrt n$. The iid central limit theorem states that for every fixed real cutoff $t$,

$$
\lim_{n\to\infty}P(Z_n\le t)=\Phi(t).
$$

This is **convergence in distribution** to a standard normal, written $Z_n\xrightarrow{d}N(0,1)$. In general this means the CDFs approach the limiting CDF at all its continuous points. Here $\Phi$ is continuous everywhere. It has no jumps.

### A moving target in the original units

Because $\sigma/\sqrt n>0$, we can multiply the inequality by that number and add $\mu$ without reversing its direction.

$$
P(Z_n\le t)
=P\!\left(\bar X_n\le\mu+t\frac{\sigma}{\sqrt n}\right).
$$

The standardized cutoff $t$ stays fixed while the cutoff on the original scale moves toward $\mu$. For $t=1$, the probability on the right approaches $\Phi(1)\approx0.84134$. At the same time, the LLN says a fixed band of any positive width around $\mu$ eventually contains nearly all the probability. The band and the moving cutoff answer different questions.

For practical calculations we often use the approximations

$$
\bar X_n\ \text{approximately}\ N\!\left(\mu,\frac{\sigma^2}{n}\right),
\qquad
S_n\ \text{approximately}\ N(n\mu,n\sigma^2).
$$

These are statements about probability calculations for finite $n$. The theorem gives no universal sample size at which a chosen approximation becomes accurate. We will compare it with exact answers where possible.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 How much can one new observation change the mean?

Return to one running diary. Suppose you have the mean $\bar x_n$ of the first $n$ observations. Multiplying it by $n$ recovers their sum. Add the next observation $x_{n+1}$ and divide by the new count.

$$
\begin{aligned}
\bar x_{n+1}
&=\frac{n\bar x_n+x_{n+1}}{n+1}\\
&=\frac{(n+1)\bar x_n-\bar x_n+x_{n+1}}{n+1}\\
&=\frac{(n+1)\bar x_n}{n+1}
  +\frac{x_{n+1}-\bar x_n}{n+1}\\
&=\bar x_n+\frac{x_{n+1}-\bar x_n}{n+1}.
\end{aligned}
$$

The change is the gap between the new value and the old average divided by the new count. Its sign depends on the gap. Its magnitude depends on both the gap and the count.

### Same new wait, three different histories

Suppose the current mean is 2 seconds and the next wait is 12 seconds.

| Old count $n$ | Gap | Change | New mean |
|---:|---:|---:|---:|
| 4 | $12-2=10$ | $10/5=2$ | 4 seconds |
| 99 | $12-2=10$ | $10/100=0.1$ | 2.1 seconds |
| 999 | $12-2=10$ | $10/1000=0.01$ | 2.01 seconds |

This identity lets a monitoring program update an average using just a count, a mean and the next value. It works for any sequence of finite numbers. No probability assumption entered the algebra.

A shrinking weight on the newest observation alone cannot prove the LLN. If $x_i=i$ for every $i$, the first $n$ observations sum to $n(n+1)/2$ because the forward and backward lists add to $n$ copies of $n+1$. The average is $(n+1)/2$. It grows without bound even though the new weight is always $1/(n+1)$.

<!-- page -->

### 5.2 The expectation and variance of a batch

Assume each observation has mean $\mu$ and variance $\sigma^2$. By linearity, even if the observations are dependent,

$$
\begin{aligned}
E[S_n]&=\sum_{i=1}^n E[X_i]=\sum_{i=1}^n\mu=n\mu,\\
E[\bar X_n]&=E[S_n/n]=E[S_n]/n=n\mu/n=\mu .
\end{aligned}
$$

To compute variance, center each observation by writing $D_i=X_i-\mu$. Then $E[D_i]=0$ and $E[D_i^2]=\sigma^2$. Subtracting the expected sum leaves $S_n-n\mu=\sum_i D_i$. Multiply two copies of this sum.

$$
\begin{aligned}
\operatorname{Var}(S_n)
&=E\!\left[\left(\sum_{i=1}^n D_i\right)
           \left(\sum_{j=1}^n D_j\right)\right]\\
&=\sum_{i=1}^n\sum_{j=1}^n E[D_iD_j]\\
&=\sum_{i=1}^n E[D_i^2]+2\sum_{i<j} E[D_iD_j]\\
&=n\sigma^2+2\sum_{i<j}\operatorname{Cov}(X_i,X_j).
\end{aligned}
$$

The double sum contains $n$ diagonal terms with $i=j$. Each pair with $1\le i<j\le n$ also appears in the opposite order, which gives the factor 2.

**Now use independence.** For $i\ne j$ we get $E[D_iD_j]=E[D_i]E[D_j]=0$. Only the diagonal remains. Dividing the sum by $n$ divides its variance by $n^2$.

$$
\begin{aligned}
\operatorname{Var}(S_n)&=n\sigma^2,\\
\operatorname{Var}(\bar X_n)&=\left(\frac1n\right)^2 n\sigma^2
=\frac{\sigma^2}{n},\\
\operatorname{SE}(\bar X_n)&=\sqrt{\frac{\sigma^2}{n}}
=\frac{\sigma}{\sqrt n}.
\end{aligned}
$$

This part of the argument needs only zero covariance between distinct observations. Full independence will matter when we prove the normal limit.

<!-- page -->

### 5.3 Why doubling precision costs four times as much

Suppose the population SD is $\sigma>0$ and we want a standard error at most $h>0$. Starting with the exact formula, multiply by the positive $\sqrt n$, divide by $h$ and square.

$$
\begin{aligned}
\frac{\sigma}{\sqrt n}\le h
&\quad\Longleftrightarrow\quad \sigma\le h\sqrt n\\
&\quad\Longleftrightarrow\quad \sigma/h\le\sqrt n\\
&\quad\Longleftrightarrow\quad n\ge \sigma^2/h^2.
\end{aligned}
$$

The smallest acceptable integer is $\lceil\sigma^2/h^2\rceil$. The **ceiling** $\lceil x\rceil$ is the smallest integer at least $x$. For example, $\lceil12.01\rceil=13$ and $\lceil12\rceil=12$.

If we change the target from $h$ to $h/2$, the unrounded requirement becomes $\sigma^2/(h/2)^2=4\sigma^2/h^2$. Equivalently, quadrupling an existing sample size halves the standard error exactly.

### A proportion is a special case

Let $X_i$ indicate a correct prediction on trial $i$. For independent trials with common success probability $p$, the number correct is $K=S_n$, and the observed fraction correct is $\hat p=K/n$. The hat indicates that this random fraction is being used to estimate $p$. From Section 2.3, $\mu=p$ and $\sigma^2=p(1-p)$. Substitute into Section 5.2.

$$
E[\hat p]=p,\qquad
\operatorname{Var}(\hat p)=\frac{p(1-p)}{n},\qquad
\operatorname{SE}(\hat p)=\sqrt{\frac{p(1-p)}n}.
$$

Even without knowing $p$, we can bound the variance of one trial. Expand a square to get $(p-1/2)^2=p^2-p+1/4$. Rearranging gives

$$
p(1-p)=\tfrac14-(p-\tfrac12)^2\le\tfrac14 .
$$

Consequently $\operatorname{SE}(\hat p)\le1/(2\sqrt n)$. At $n=400$ that is at most $1/40=0.025$, or 2.5 percentage points. A particular test can still miss the target by more than this.

<!-- page -->

### 5.4 From a mean to a bound on a probability

To prove that large errors become unlikely, we need a link between an expectation and the probability of crossing a threshold. Start with a nonnegative random variable $W$ of finite mean and a number $a>0$.

Imagine paying $a$ coins each time $W$ reaches at least $a$, and paying zero otherwise. Your payment is $a\mathbf 1_{\{W\ge a\}}$. Compare it with $W$ on each outcome.

| Outcome | Payment | Comparison |
|:---|---:|:---|
| $0\le W<a$ | 0 | $0\le W$ |
| $W\ge a$ | $a$ | $a\le W$ |

In both cases $a\mathbf 1_{\{W\ge a\}}\le W$. Taking expectations preserves the order because the weights in a probability average are nonnegative. The expectation of an indicator equals the probability of its event.

$$
\begin{aligned}
E[a\mathbf 1_{\{W\ge a\}}]&\le E[W],\\
aP(W\ge a)&\le E[W],\\
P(W\ge a)&\le \frac{E[W]}a .
\end{aligned}
$$

This is **Markov's inequality**. A very large value consumes a lot of the available average. Such values cannot be too common if the average is small.

### Apply it to squared errors

For any $Y$ of finite variance with mean $m$, set $W=(Y-m)^2$ and $a=\varepsilon^2$ for $\varepsilon>0$. The events $|Y-m|\ge\varepsilon$ and $(Y-m)^2\ge\varepsilon^2$ coincide. Hence

$$
\begin{aligned}
P(|Y-m|\ge\varepsilon)
&=P((Y-m)^2\ge\varepsilon^2)\\
&\le\frac{E[(Y-m)^2]}{\varepsilon^2}
=\frac{\operatorname{Var}(Y)}{\varepsilon^2}.
\end{aligned}
$$

This is **Chebyshev's inequality**. Squaring makes errors on either side count. It also prevents negative and positive errors from canceling. If the bound exceeds 1, replace it with the certain upper bound 1.

<!-- page -->

### 5.5 Prove the weak law and get a numerical guarantee

For an iid sample with finite variance, choose $Y=\bar X_n$ in Chebyshev's inequality. By Section 5.2 its mean is $\mu$ and its variance is $\sigma^2/n$. Consequently, for every fixed $\varepsilon>0$,

$$
\begin{aligned}
0\le P(|\bar X_n-\mu|\ge\varepsilon)
&\le\frac{\operatorname{Var}(\bar X_n)}{\varepsilon^2}\\
&=\frac{\sigma^2/n}{\varepsilon^2}
=\frac{\sigma^2}{n\varepsilon^2}.
\end{aligned}
$$

The numerator is fixed. The denominator grows without bound. The upper bound tends to zero, so the squeeze principle proves

$$
P(|\bar X_n-\mu|\ge\varepsilon)\longrightarrow0.
$$

This is the weak law. If $\sigma=0$, every draw equals its mean with probability one and the miss probability is already zero for every $n$.

### A finite sample calculation

Let $0<\delta<1$ be the largest acceptable probability of a miss. We can require the **bound** to be at most $\delta$. Every factor in the denominator is positive.

$$
\begin{aligned}
\frac{\sigma^2}{n\varepsilon^2}\le\delta
&\quad\Longleftrightarrow\quad \sigma^2\le n\delta\varepsilon^2\\
&\quad\Longleftrightarrow\quad n\ge\frac{\sigma^2}{\delta\varepsilon^2}.
\end{aligned}
$$

For the waits with $\sigma=2$ seconds, take a tolerance of half a second and an allowed miss probability of 0.05.

$$
n\ge \frac{2^2}{0.05(0.5)^2}
=\frac4{0.05(0.25)}=\frac4{0.0125}=320 .
$$

So 320 independent waits with these moments suffice for a miss probability of at most 5%. Smaller samples might meet the same goal. This calculation did not use the shape of the waiting-time distribution. We paid for that flexibility with a potentially loose bound.

<!-- page -->

### 5.6 From one large sample size to a whole run

The strong law asks for eventual agreement along a run. We will first check sample sizes $1,4,9,16,\ldots$, the perfect squares, then fill the gaps. This choice makes it possible to bound the chance of **any** late miss.

Write $A_k$ for the event $|\bar X_{k^2}-\mu|\ge\varepsilon$, with $k$ a positive integer and $\varepsilon>0$ fixed. Section 5.5 gives $P(A_k)\le\sigma^2/(k^2\varepsilon^2)$.

The **union bound** says that the probability of at least one event is no larger than the sum of the probabilities. Adding counts overlapping outcomes more than once. For an infinite list, split it into disjoint events according to the first event that occurs. The probability of each such piece is at most that of the corresponding original event. Adding the pieces gives the same bound.

Starting at an integer $m\ge2$, we get

$$
P(\text{some }A_k\text{ occurs for } k\ge m)
\le\sum_{k=m}^\infty P(A_k)
\le\frac{\sigma^2}{\varepsilon^2}\sum_{k=m}^\infty\frac1{k^2}.
$$

An infinite sum here means the limit of its finite sums. For $k\ge2$,

$$
\frac1{k^2}\le\frac1{k(k-1)}=\frac1{k-1}-\frac1k .
$$

The difference on the right has numerator $k-(k-1)=1$. Sum through an integer $M\ge m$. All interior terms cancel.

$$
\begin{aligned}
\sum_{k=m}^M\frac1{k^2}
&\le\left(\frac1{m-1}-\frac1m\right)
+\cdots+\left(\frac1{M-1}-\frac1M\right)\\
&=\frac1{m-1}-\frac1M .
\end{aligned}
$$

Let $M$ grow. Since $1/M\to0$, the probability of any miss at these square checkpoints from $m$ onward is at most $\sigma^2/[\varepsilon^2(m-1)]$. That bound tends to zero as $m$ grows. We never assumed the overlapping running averages were independent.

<!-- page -->

### 5.7 Prove the strong law between checkpoints

If misses at square checkpoints occurred infinitely often, there would be a miss after every starting index $m$. The probability of infinitely many misses is therefore at most $\sigma^2/[\varepsilon^2(m-1)]$ for **every** $m\ge2$. It must be zero.

Do this for tolerances $1,1/2,1/3,\ldots$ in the chosen units. The probability that any of these infinitely many conclusions fails is at most a sum of zeros by the union bound. Each positive tolerance exceeds some $1/j$. Thus with probability one, $\bar X_{k^2}\to\mu$.

**First take nonnegative observations.** Choose $k$ so that $k^2\le n<(k+1)^2$. Nonnegative terms make the sums increase or stay fixed. Hence $S_{k^2}\le S_n\le S_{(k+1)^2}$. Using the largest denominator on the left and the smallest on the right gives

$$
\frac{S_{k^2}}{(k+1)^2}\le\frac{S_n}n
\le\frac{S_{(k+1)^2}}{k^2}.
$$

Insert each endpoint's own average by multiplying and dividing by its count.

$$
\frac{k^2}{(k+1)^2}\bar X_{k^2}
\le \bar X_n\le
\frac{(k+1)^2}{k^2}\bar X_{(k+1)^2}.
$$

The right multiplier is $(1+1/k)^2\to1$ and the left is its reciprocal. Both outside expressions approach $\mu$ on every run where the square averages converge. They trap the full sequence at the same limit.

**Now allow negative readings.** Split $X_i$ into $U_i=\max(X_i,0)$ and $V_i=\max(-X_i,0)$. Then $X_i=U_i-V_i$. Each sequence separately is iid, nonnegative and has finite second moment since $U_i^2,V_i^2\le X_i^2$.

With probability one both averages converge, since either failure has probability zero. Subtract their limits.

$$
\bar X_n=\bar U_n-\bar V_n\longrightarrow
E[U_1]-E[V_1]=E[U_1-V_1]=\mu .
$$

This proves the strong law in our setting. Dependence between $U_i$ and $V_i$ for the same reading presents no problem.

<!-- page -->

### 5.8 Find the right scale for a limit

The LLN tells us that an unscaled average concentrates at one point. How much should we magnify its deviations to keep a visible distribution? Suppose we multiply $\bar X_n-\mu$ by a positive number $c_n$ and ask for variance one. For $\sigma>0$,

$$
\begin{aligned}
\operatorname{Var}(c_n(\bar X_n-\mu))&=c_n^2\frac{\sigma^2}n,\\
c_n^2\sigma^2/n=1
&\quad\Longrightarrow\quad c_n^2=n/\sigma^2
\quad\Longrightarrow\quad c_n=\sqrt n/\sigma .
\end{aligned}
$$

This explains the square root in the CLT. Define the centered and scaled inputs $Y_i=(X_i-\mu)/\sigma$. Subtracting $\mu$ gives zero mean, and dividing by $\sigma$ divides the variance by $\sigma^2$. Each $Y_i$ has mean 0 and variance 1. They are still iid. Write

$$
\begin{aligned}
Z_n&=\frac{\sqrt n}{\sigma}\left(\frac1n\sum_{i=1}^n X_i-\mu\right)\\
&=\frac{1}{\sqrt n}\sum_{i=1}^n\frac{X_i-\mu}{\sigma}
=\frac{Y_1+\cdots+Y_n}{\sqrt n}.
\end{aligned}
$$

**Start with a case we know.** Let $G_1,\ldots,G_n$ be independent standard normals, independent of all the $Y_i$. Chapter 12 proved that any weighted sum of independent standard normals is Gaussian. The sum $T_n=(G_1+\cdots+G_n)/\sqrt n$ has mean zero and variance $\sum_i(1/\sqrt n)^2=n/n=1$. Therefore $T_n$ is **exactly** standard normal, for every $n$.

**Why mean and variance alone are insufficient.** A variable taking $-1$ and $1$ with equal probability also has mean 0 and variance 1. It puts no probability between $-0.5$ and $0.5$, while a standard normal puts positive probability there. We still need an argument about shape.

**Proof plan.** Replace the $Y_i$ in $Z_n$ with the $G_i$ one at a time. We will show that, for a carefully chosen way of measuring the distribution, the total change tends to zero. Then we will turn this into a statement about probabilities. The reason this works is that the old and new inputs agree in their first two moments.

<!-- page -->

### 5.9 How to compare two distributions by replacing inputs

For a random variable $W$, the CDF at $t$ equals the expectation of a step function. Define $I_t(x)=1$ when $x\le t$ and $0$ otherwise. Then

$$
E[I_t(W)]=1P(W\le t)+0P(W>t)=P(W\le t).
$$

One tiny change across the step can change this function by a whole unit. We will first compare expectations of functions $f$ that move smoothly from 1 to 0 over a short interval. Such a function gives fractional credit near the cutoff. In Section 5.15 we will pin down the exact step between two of these functions.

### A three-input rehearsal

Start with $n=3$. The table lists the sums **before** dividing by $\sqrt3$. At each step, only one position changes.

| Number replaced | First | Second | Third |
|---:|:---:|:---:|:---:|
| 0 | $Y_1$ | $Y_2$ | $Y_3$ |
| 1 | $G_1$ | $Y_2$ | $Y_3$ |
| 2 | $G_1$ | $G_2$ | $Y_3$ |
| 3 | $G_1$ | $G_2$ | $G_3$ |

In the second replacement, the unchanged part is $W=(G_1+Y_3)/\sqrt3$. If we fix its value at $w$, the old argument of $f$ is $w+Y_2/\sqrt3$ and the new one is $w+G_2/\sqrt3$. Neither input depends on $W$.

Suppose for a moment that $f(w+h)$ were exactly $a+bh+ch^2$, with $a,b,c$ determined by $w$. For $U=Y_2$ or $U=G_2$,

$$
E[a+bU/\sqrt3+cU^2/3]
=a+b(0)/\sqrt3+c(1)/3=a+c/3.
$$

The two expectations agree. A smooth function is close to a quadratic over short distances. We need a bound on the part left over, since there will be $n$ replacements. The next two pages build that bound using calculus from Chapter 9.

<!-- page -->

### 5.10 A calculus tool for one small change

A **derivative** $f'(x)$ is the limit of the slope $[f(x+h)-f(x)]/h$ as the nonzero step $h$ approaches zero. The **second derivative** $f''$ is the derivative of $f'$ and describes how the slope changes. We will use functions with continuous first and second derivatives.

Recall three rules from Chapter 9. A derivative of a product $uv$ is $u'v+uv'$. The chain rule says that a derivative of $f(g(s))$ is $f'(g(s))g'(s)$. Integrating a continuous derivative over an interval gives the change in the original function between the endpoints.

Fix numbers $w,h$. Let $g(s)=f(w+sh)$ for $0\le s\le1$. The argument moves from $w$ to $w+h$ as $s$ runs from 0 to 1. Even a negative $h$ works. The chain rule gives

$$
g'(s)=h f'(w+sh),\qquad
g''(s)=h^2 f''(w+sh).
$$

We need an integral that measures change beyond the starting slope. Apply the product rule to $(1-s)g'(s)$.

$$
\begin{aligned}
\frac{d}{ds}[(1-s)g'(s)]&=-g'(s)+(1-s)g''(s),\\
(1-s)g''(s)&=\frac{d}{ds}[(1-s)g'(s)]+g'(s).
\end{aligned}
$$

Integrate from 0 to 1. The notation $[H(s)]_0^1$ means $H(1)-H(0)$.

$$
\begin{aligned}
\int_0^1(1-s)g''(s)\,ds
&=[(1-s)g'(s)]_0^1+[g(s)]_0^1\\
&=0-g'(0)+g(1)-g(0).
\end{aligned}
$$

Isolate $g(1)$ and substitute the expressions in terms of $f$.

$$
f(w+h)=f(w)+h f'(w)+h^2\int_0^1(1-s)f''(w+sh)\,ds .
$$

We have an exact equality. The integral records how the slope changes over the whole step.

<!-- page -->

### 5.11 Separate the part that cancels

In the integral from Section 5.10, add and subtract $f''(w)$. The constant part contributes $f''(w)\int_0^1(1-s)\,ds=f''(w)[s-s^2/2]_0^1=f''(w)/2$. Hence

$$
f(w+h)=f(w)+h f'(w)+\frac{h^2}{2}f''(w)+r(w,h),
$$

where the **remainder**, the exact difference from the quadratic part, is

$$
r(w,h)=h^2\int_0^1(1-s)[f''(w+sh)-f''(w)]\,ds.
$$

This is the second-order Taylor formula with a remainder. We have just derived it. We will use bounded functions $f$ with bounded first derivative, and two finite positive constants $B,L$ such that for all real $u,v$,

$$
|f''(u)|\le B,\qquad |f''(u)-f''(v)|\le L|u-v|.
$$

The second condition says that the change in the second derivative is at most a constant times the distance moved. Section 5.14 will construct exactly such functions.

**Two bounds.** The absolute value of a sum is at most the sum of the absolute values. This rule also holds for integrals by taking limits of sums. The difference inside the integral has magnitude at most $B+B=2B$. It is also at most $Ls|h|$. Use each bound separately.

$$
\begin{aligned}
|r(w,h)|&\le h^2(2B)\int_0^1(1-s)\,ds=Bh^2,\\
|r(w,h)|&\le h^2 L|h|\int_0^1(s-s^2)\,ds\\
&=L|h|^3[s^2/2-s^3/3]_0^1=L|h|^3/6 .
\end{aligned}
$$

So $|r(w,h)|\le h^2\min(B,L|h|/6)$, where $\min$ chooses the smaller number. This bound works uniformly over the starting point $w$. The cubic bound is especially useful for short steps. The quadratic bound lets us handle occasional large observations without needing a finite third moment.

<!-- page -->

### 5.12 Bound the cost of one replacement

Choose an input $U$ with mean 0 and variance 1, independent of the other terms in the sum. Keep its distribution fixed as $n$ varies. Let $w$ be the sum of those other terms divided by $\sqrt n$. Keep $w$ fixed for now. Put $h=U/\sqrt n$ in the Taylor formula and average over $U$.

$$
\begin{aligned}
E[f(w+U/\sqrt n)]
&=f(w)+\frac{E[U]}{\sqrt n} f'(w)
   +\frac{E[U^2]}{2n} f''(w)+E[r(w,U/\sqrt n)]\\
&=f(w)+\frac{f''(w)}{2n}+E[r(w,U/\sqrt n)] .
\end{aligned}
$$

The first two surviving terms are identical for the original and the Gaussian inputs. To track the last one, define

$$
b_n(U)=E\!\left[U^2\min\!\left(B,\frac{L|U|}{6\sqrt n}\right)\right].
$$

From the previous page and $|E[V]|\le E[|V|]$ for an integrable random variable $V$, we have $|E[r(w,U/\sqrt n)]|\le b_n(U)/n$.

**Why does $b_n(U)$ tend to zero?** Choose a cutoff $M>0$. On $|U|\le M$ use the bound $LM/(6\sqrt n)$ inside the minimum. On $|U|>M$ use $B$. Add the contributions.

$$
\begin{aligned}
0\le b_n(U)
&\le\frac{LM}{6\sqrt n}E[U^2\mathbf 1_{\{|U|\le M\}}]
+B E[U^2\mathbf 1_{\{|U|>M\}}]\\
&\le\frac{LM}{6\sqrt n}+B E[U^2\mathbf 1_{\{|U|>M\}}].
\end{aligned}
$$

The last step uses $E[U^2]=1$. To see why the tail vanishes, group the contributions to $E[U^2]$ by the disjoint bands $j\le |U|<j+1$ for $j=0,1,2,\ldots$. Their nonnegative contributions sum to 1. The part left over after the first $M$ bands therefore tends to zero for increasing integer $M$. The contribution from $|U|>M$ is no larger than this leftover part. For any desired error, first choose $M$ large enough to make the second term below half the error. Hold $M$ fixed and then choose $n$ large enough for the first term to be below the other half. This proves $b_n(U)\to0$.

<!-- page -->

### 5.13 Add up all the replacements

For $k=0,\ldots,n$, define the partly replaced sum

$$
V_k=\frac{G_1+\cdots+G_k+Y_{k+1}+\cdots+Y_n}{\sqrt n}.
$$

Use zero for an empty sum. Thus $V_0=Z_n$ and $V_n=T_n$. At step $k$ remove the changing term and call the rest $W_k$. In symbols,

$$
W_k=\frac{G_1+\cdots+G_{k-1}+Y_{k+1}+\cdots+Y_n}{\sqrt n}.
$$

We have $V_{k-1}=W_k+Y_k/\sqrt n$ and $V_k=W_k+G_k/\sqrt n$. The old and new inputs are both independent of $W_k$. For a fixed value $w$ of $W_k$, Section 5.12 shows that the difference in the two expectations has magnitude at most

$$
\frac{b_n(Y_k)}n+\frac{b_n(G_k)}n
=\frac{b_n(Y_1)+b_n(G_1)}n .
$$

The equality uses identical distributions within each family. This bound is independent of $w$, so averaging over $W_k$ keeps the same bound. We are using the law of total expectation from Chapter 10. Divide outcomes into groups by the other inputs, average within groups and then weight each answer by its group probability. For continuous inputs the weighted sum becomes an integral. Since every conditional difference lies between the same two bounds, so does its average.

Now insert all intermediate expectations. The terms cancel in pairs. Taking absolute values can only increase the bound when we add the magnitudes separately.

$$
\begin{aligned}
|E[f(Z_n)]-E[f(T_n)]|
&=\left|\sum_{k=1}^n\{E[f(V_{k-1})]-E[f(V_k)]\}\right|\\
&\le\sum_{k=1}^n\left|E[f(V_{k-1})]-E[f(V_k)]\right|\\
&\le n\,\frac{b_n(Y_1)+b_n(G_1)}n\\
&=b_n(Y_1)+b_n(G_1)\longrightarrow0 .
\end{aligned}
$$

Each $T_n$ has the same distribution as a standard normal $G$. Therefore $E[f(Z_n)]\to E[f(G)]$ for every fixed function satisfying our smoothness and boundedness conditions. The CDF uses a step with a jump. We still need to cover that case.

<!-- page -->

### 5.14 Build a smooth version of a step

We need a function $H$ that equals 1 to the left of 0 and 0 to the right of 1. Between 0 and 1 it should decrease smoothly, with its first two derivatives joining the constant pieces at zero slope and zero second derivative.

Choose $H'(v)=-C v^2(1-v)^2$ inside the interval. Each endpoint has a squared factor so both the slope and its derivative will vanish there. We choose $C$ so the total drop is one. Use the power rule $\int_0^v u^j\,du=v^{j+1}/(j+1)$ for the nonnegative integers $j$ below. It follows by differentiating the right side.

$$
\begin{aligned}
\int_0^v u^2(1-u)^2\,du
&=\int_0^v(u^2-2u^3+u^4)\,du\\
&=\frac{v^3}{3}-\frac{v^4}{2}+\frac{v^5}{5}.
\end{aligned}
$$

At $v=1$ the value is $(10-15+6)/30=1/30$. Hence $C=30$. Starting from 1 and subtracting the accumulated drop gives

$$
H(v)=
\begin{cases}
1 & v\le0,\\
1-10v^3+15v^4-6v^5 & 0<v<1,\\
0 & v\ge1 .
\end{cases}
$$

**Check the bounds.** On the middle interval, differentiating $H'$ gives

$$
\begin{aligned}
H''(v)&=-60v(1-v)^2+60v^2(1-v)\\
&=-60v(1-v)(1-2v),\\
H'''(v)&=-60(1-6v+6v^2).
\end{aligned}
$$

Here $H'''$ is the derivative of $H''$ inside the interval. Since $0\le v(1-v)\le1/4$ and $|1-2v|\le1$, we have $|H'|\le30/16$, $|H''|\le15$ and $|H'''|\le60$ because $1-6v(1-v)$ lies between $-1/2$ and 1.

Both $H'$ and $H''$ meet their zero values at the endpoints. Within the interval, integrating the bound on $H'''$ shows the change in $H''$ is at most 60 times the distance traveled. Outside, $H''$ is constant. Split any trip at 0 and 1 and add the changes. The same bound holds across the whole line.

<!-- page -->

### 5.15 Put the sharp cutoff between two smooth ones

Choose a cutoff $t$ and a small width $d>0$. Slide the function from the previous page so it drops just before $t$ or just after $t$. Define

$$
f_-(x)=H\!\left(\frac{x-t+d}{d}\right),\qquad
f_+(x)=H\!\left(\frac{x-t}{d}\right).
$$

The first drops from 1 to 0 between $t-d$ and $t$. The second drops from 1 to 0 between $t$ and $t+d$. Our target is $I_t(x)=\mathbf 1_{\{x\le t\}}$.

![The smooth lower and upper curves enclose the sharp step. At the cutoff itself, the filled point gives the step value 1.](figures/ch13-squeeze.svg)

Read the inequalities from left to right. For $x\le t-d$ the lower curve is one. It can fall early but never exceeds the step. The upper curve remains one through $t$ and is zero by $t+d$. Thus

$$
I_{t-d}(x)\le f_-(x)\le I_t(x)\le f_+(x)\le I_{t+d}(x).
$$

Both curves qualify for Section 5.13. For either shift, write $f(x)=H((x-a)/d)$ where $a$ is the start of the drop. The chain rule gives $f'(x)=H'((x-a)/d)/d$ and $f''(x)=H''((x-a)/d)/d^2$. Thus $|f''|\le15/d^2$. A move of length $|x-y|$ changes the argument of $H''$ by $|x-y|/d$. The change in $f''$ is at most $60|x-y|/d^3$. Both bounds are finite for fixed $d$.

<!-- page -->

### 5.16 Complete the central limit proof

Apply the middle inequalities from Section 5.15 to $Z_n$. Taking expectations gives

$$
E[f_-(Z_n)]\le P(Z_n\le t)\le E[f_+(Z_n)].
$$

For each fixed $d$, Section 5.13 says the two ends approach $E[f_-(G)]$ and $E[f_+(G)]$ with $G$ standard normal. The outside inequalities in Section 5.15, now applied to $G$, give

$$
\Phi(t-d)\le E[f_-(G)]\le E[f_+(G)]\le\Phi(t+d).
$$

To bound the gap from $\Phi(t)$, observe that the standard normal density is everywhere at most $1/\sqrt{2\pi}$, because $e^{-u^2/2}\le1$. Over an interval of width $d$ the area is at most $d/\sqrt{2\pi}$. Hence

$$
\Phi(t-d)\ge\Phi(t)-\frac{d}{\sqrt{2\pi}},\qquad
\Phi(t+d)\le\Phi(t)+\frac{d}{\sqrt{2\pi}}.
$$

**Choose the two errors in order.** Let $\eta>0$ be any desired probability accuracy.

1. Pick $d$ small enough that $d/\sqrt{2\pi}<\eta/2$. This fixes both smooth functions.
2. Choose $n$ large enough that both expectations for $Z_n$ differ from their Gaussian counterparts by less than $\eta/2$ for this and all larger sample sizes.
3. Combine the lower bounds, then the upper bounds.

$$
\begin{aligned}
P(Z_n\le t)&>E[f_-(G)]-\eta/2\\
&\ge\Phi(t)-d/\sqrt{2\pi}-\eta/2>\Phi(t)-\eta,\\
P(Z_n\le t)&<E[f_+(G)]+\eta/2\\
&\le\Phi(t)+d/\sqrt{2\pi}+\eta/2<\Phi(t)+\eta .
\end{aligned}
$$

This proves $P(Z_n\le t)\to\Phi(t)$ for every fixed real $t$. The proof used iid observations with finite, positive variance. It allowed observations with no density and required no finite third moment. In particular, it applies to zeros and ones whenever $0<p<1$.

<!-- page -->

### 5.17 Turn the theorem into an interval calculation

Suppose we need $P(l<\bar X_n\le u)$ for two cutoffs $l<u$. Subtract $\mu$ and divide through by the positive standard error $s_n=\sigma/\sqrt n$. Define $z_l=(l-\mu)/s_n$ and $z_u=(u-\mu)/s_n$.

$$
\begin{aligned}
P(l<\bar X_n\le u)
&=P(z_l<Z_n\le z_u)\\
&=P(Z_n\le z_u)-P(Z_n\le z_l)\\
&\approx\Phi(z_u)-\Phi(z_l).
\end{aligned}
$$

The first two steps are exact. The last is a finite-sample approximation. For fixed **standardized** endpoints the CLT proves convergence of both CDF terms. For a specific batch size, especially far into a tail, the difference between an actual probability and the approximation deserves a check.

### What fraction lies within a few standard errors?

Choose $l=\mu-cs_n$ and $u=\mu+cs_n$ for a fixed $c>0$. Their standardized cutoffs are $-c$ and $c$. Symmetry gives $\Phi(-c)=1-\Phi(c)$. Therefore

$$
\begin{aligned}
P(-c<Z_n\le c)&\longrightarrow\Phi(c)-\Phi(-c)\\
&=\Phi(c)-[1-\Phi(c)]=2\Phi(c)-1 .
\end{aligned}
$$

| $c$ | $\Phi(c)$ | Limiting fraction inside |
|---:|---:|---:|
| 1 | 0.841345 | 0.68269 |
| 1.96 | 0.975002 | 0.95000 |
| 2 | 0.977250 | 0.95450 |
| 3 | 0.998650 | 0.99730 |

For discrete averages, including an endpoint can change a finite-sample answer. Its effect at a fixed standardized cutoff $t$ vanishes in the limit. For any $d>0$, $P(Z_n=t)$ is at most $P(t-d<Z_n\le t)$. That upper bound tends to $\Phi(t)-\Phi(t-d)\le d/\sqrt{2\pi}$. We can choose $d$ as small as we like. This also justifies using either strict or inclusive endpoints for these limits.

<!-- page -->

### 5.18 A continuity correction for whole counts

A binomial count $K$ lands on integers. A normal distribution spreads its probability continuously. To compare them, imagine drawing a bar of width one centered at each integer $k$. Its edges are $k-0.5$ and $k+0.5$. Give the bar height $P(K=k)$, so its area is exactly the probability mass.

The **continuity correction** uses the outside edges of all the included bars when approximating their total area by a normal curve. For $K\sim\operatorname{Bin}(n,p)$ with $0<p<1$, take $Y\sim N(np,np(1-p))$. For integer cutoffs $a,b$ within the possible count range, $a\le b$, the translations are

| Count event | Last or first included count | Normal approximation |
|:---|:---|:---|
| $K\le b$ | Ends at $b$ | $P(Y\le b+0.5)$ |
| $K<b$ | Ends at $b-1$ | $P(Y\le b-0.5)$ |
| $K\ge a$ | Starts at $a$ | $P(Y\ge a-0.5)$ |
| $K>a$ | Starts at $a+1$ | $P(Y\ge a+0.5)$ |
| $a\le K\le b$ | Includes both ends | $P(a-0.5\le Y\le b+0.5)$ |

For an impossible or certain event, use the exact answer 0 or 1. For other one-sided events we extend the open end of the normal approximation to infinity. This can assign probability beyond the possible count range. Check the exact binomial answer when an endpoint is close to 0 or $n$.

### From a percentage to a count

For a required fraction $r$ with $0\le r\le1$,

$$
K/n\ge r\quad\Longleftrightarrow\quad K\ge nr
\quad\Longleftrightarrow\quad K\ge\lceil nr\rceil .
$$

For $n=21$ and $r=0.90$, the threshold is $\lceil18.9\rceil=19$ correct. The normal approximation starts at $18.5$. Applying the correction directly to 18.9 would give 18.4, a different boundary. First identify the included integers.

The half-step is a useful geometric approximation. The CLT itself supplies no guarantee that it will improve every finite probability. A strongly skewed or very sparse count can still be poorly described by a normal curve.

<!-- page -->

### 5.19 What happens when observations are related?

Return to the general variance calculation of Section 5.2. Suppose all observations have variance $\sigma^2>0$ and every distinct pair has the same correlation $\rho$. This is a specific dependence model. It makes each pair's covariance $\rho\sigma^2$.

There are $n$ choices for the first position and $n-1$ choices for a different second position. Each unordered pair appears twice, so there are $n(n-1)/2$ distinct pairs. Substitute into the formula for the variance of the sum, then divide by $n^2$.

$$
\begin{aligned}
\operatorname{Var}(\bar X_n)
&=\frac{n\sigma^2+2[n(n-1)/2]\rho\sigma^2}{n^2}\\
&=\frac{\sigma^2}{n}[1+(n-1)\rho]\\
&=\sigma^2\left[\frac1n+\rho-\frac{\rho}{n}\right]\\
&=\sigma^2\left[\rho+\frac{1-\rho}{n}\right].
\end{aligned}
$$

At $\rho=0$ we recover $\sigma^2/n$. At $\rho=1$ the variance stays at $\sigma^2$. With a fixed positive $\rho$ the variance approaches $\rho\sigma^2$. The shared part survives averaging. A fixed negative $\rho$ cannot work for arbitrarily large $n$ since $1+(n-1)\rho$ would eventually be negative.

### A numerical warning

If a batch of 100 measurements has common pairwise correlation 0.10 and each measurement has SD 2, the independent formula gives an SE of $2/\sqrt{100}=0.2$. The dependence model gives

$$
\sqrt{4[0.10+0.90/100]}=\sqrt{0.436}\approx0.6603 .
$$

The second SE is over three times larger. In practice some measurements share a customer, device or source document and others do not. In that case the correlations can vary by pair. Return to the full covariance sum and identify what was drawn independently before choosing a formula.

> **Carry forward.** Independence makes the variance calculation simple. The LLN explains the concentration of an average. The CLT describes the shape after we magnify its fluctuations. A question about data collection comes before all three calculations.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · List all possible batch averages

Return to the machine whose independent request times are 1 or 3 seconds with equal probabilities. For four requests, find the sampling distribution of the average. What is the probability that it differs from 2 seconds by at least 1 second?

**Step 1. Count long requests.** Let $K$ be the number taking 3 seconds. Each of the four requests has two possible outcomes, so there are $2^4=16$ equally likely ordered lists. A list with $k$ long requests contains $4-k$ short ones.

$$
S_4=3K+1(4-K)=4+2K,\qquad
\bar X_4=(4+2K)/4=1+K/2.
$$

**Step 2. Group the lists.** There are $\binom4k$ ways to choose the long positions. For example, at $k=2$ the count is $4!/(2!2!)=24/(2\cdot2)=6$.

| $k$ | 0 | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|---:|
| Number of lists | 1 | 4 | 6 | 4 | 1 |
| $\bar x_4$ in seconds | 1 | 1.5 | 2 | 2.5 | 3 |
| Probability | $1/16$ | $4/16$ | $6/16$ | $4/16$ | $1/16$ |

Only the two extreme columns are at least one second from 2. Therefore $P(|\bar X_4-2|\ge1)=2/16=0.125$. For two observations the corresponding probability was $2/4=0.5$.

**Step 3. Check the spread independently.** The mean is 2 by symmetry. Use the squared deviations and all five weights.

$$
\begin{aligned}
\operatorname{Var}(\bar X_4)
&=\frac{1(1)^2+4(0.5)^2+6(0)^2+4(0.5)^2+1(1)^2}{16}\\
&=\frac{1+1+0+1+1}{16}=\frac14.
\end{aligned}
$$

Thus the SE is $\sqrt{1/4}=0.5$ seconds, matching $\sigma/\sqrt4=1/2$. The distribution still has just five possible values. The standard error formula is already exact.

<!-- page -->

### Example 2 · Easy · When the bell curve is exact

A camera estimates the position of a stationary target. Assume each horizontal error, measured in millimeters, is independently distributed as $N(0,9)$. Average nine positions. What is the probability that the average error is within 2 mm of zero?

**Step 1. Identify the scale.** Each error $X_i$ has SD $\sqrt9=3$ mm. Let $G_i$ be independent standard normals. We can write $X_i=3G_i$. Then

$$
\bar X_9=\frac19\sum_{i=1}^9 3G_i
=\frac13\sum_{i=1}^9 G_i .
$$

**Step 2. Use the Gaussian sum rule.** A weighted sum of independent Gaussians is Gaussian. Its mean is $9(1/3)(0)=0$, and the variance is the sum of the squared weights because each $G_i$ has variance one.

$$
\operatorname{Var}(\bar X_9)
=\sum_{i=1}^9(1/3)^2=9(1/9)=1 .
$$

Thus the nine-position average is exactly $N(0,1)$ in the chosen units.

**Step 3. Calculate the probability.** The endpoints have zero probability because the distribution is continuous.

$$
\begin{aligned}
P(|\bar X_9|\le2)
&=P(-2\le\bar X_9\le2)\\
&=\Phi(2)-\Phi(-2)\\
&=\Phi(2)-[1-\Phi(2)]\\
&=2\Phi(2)-1\approx2(0.97725)-1=0.95450.
\end{aligned}
$$

A single reading would give $P(|X_1|\le2)=2\Phi(2/3)-1\approx2(0.74750746)-1\approx0.49501$. Nine independent readings improve the chance of meeting the tolerance from about 49.5% to 95.45% under this model.

**Check the total.** The sum $S_9$ has SD $\sqrt9(3)=9$ mm. The event $|\bar X_9|\le2$ is $|S_9|\le18$. Standardizing gives $18/9=2$, exactly the same cutoff. A sum needs a different scale from an average.

<!-- page -->

### Example 3 · Medium · Compare a bound with a prediction

Take $n=64$ independent exponential waits of mean 2 seconds. Find the probability that the sample mean is between 1.5 and 2.5 seconds. Compare three answers.

**Step 1. A bound.** The standard error is $2/\sqrt{64}=0.25$. Chebyshev bounds the probability of missing the target by at least half a second.

$$
P(|\bar X_{64}-2|\ge0.5)
\le\frac{(0.25)^2}{(0.5)^2}=\frac{0.0625}{0.25}=0.25 .
$$

The probability inside is at least $1-0.25=0.75$.

**Step 2. A CLT approximation.** The two standardized cutoffs are $(1.5-2)/0.25=-2$ and $(2.5-2)/0.25=2$. Thus we estimate the inside probability by $\Phi(2)-\Phi(-2)\approx0.95450$. We used the same numbers as Example 2. This time the underlying waits are skewed, so we must check the approximation.

**Step 3. An exact model calculation.** Chapter 9 showed that if independent exponential gaps have rate $\lambda$, the arrival count $N(t)$ by time $t$ is Poisson with mean $\lambda t$. Interpret our waits as gaps between arrivals. The time of arrival 64 is their sum $S_{64}$. The event $S_{64}>t$ means at most 63 arrivals by $t$.

$$
\begin{aligned}
P(1.5<\bar X_{64}\le2.5)
&=P(96<S_{64}\le160)\\
&=P(S_{64}>96)-P(S_{64}>160)\\
&=P(N(96)\le63)-P(N(160)\le63).
\end{aligned}
$$

The two Poisson means are $96/2=48$ and $160/2=80$. For mean $m$ write $F_m(k)=e^{-m}\sum_{j=0}^k m^j/j!$ for the Poisson CDF. Using this finite sum, evaluated in Section 7,

$$
F_{48}(63)-F_{80}(63)
\approx0.984363349-0.029048875\approx0.95531447 .
$$

The approximation was close to the exact value. The lower bound was correct and left more room for uncertainty. The next example shows why checking the two tails separately can be informative.

<!-- page -->

### Example 4 · Medium · A good total can hide two errors

A team cares particularly about **slow** batches. For the same 64 waits, compare the chance of exceeding 2.5 seconds on average with the chance of falling below 1.5 seconds. Does the symmetric approximation describe each tail equally well?

**Step 1. Recover both exact tails.** Use the arrival-count identity from Example 3. A continuous wait has no point mass at either cutoff.

$$
\begin{aligned}
P(\bar X_{64}\le1.5)
&=1-P(S_{64}>96)\\
&=1-F_{48}(63)\approx1-0.98436335=0.01563665,\\
P(\bar X_{64}>2.5)
&=P(S_{64}>160)=F_{80}(63)\approx0.02904887 .
\end{aligned}
$$

**Step 2. Compare with the normal curve.** Symmetry gives the same approximation for each tail, $\Phi(-2)=1-\Phi(2)\approx0.02275013$.

| Event | Exact model, rounded | Normal | Normal minus exact |
|:---|---:|---:|---:|
| Fast tail | 0.01563665 | 0.02275013 | $+0.00711348$ |
| Slow tail | 0.02904887 | 0.02275013 | $-0.00629874$ |
| Either tail | 0.04468553 | 0.04550026 | $+0.00081474$ |

**Step 3. Translate the error into a decision.** Suppose a service can tolerate slow batches at most 2.5% of the time. The approximation gives 2.275%, below the limit. The exact model gives about 2.905%, above the limit. Under the stated model, this design misses the requirement.

To measure how much the normal calculation understates the slow tail relative to its true size, divide the shortfall by the exact probability.

$$
\frac{0.02904887-0.02275013}{0.02904887}
=\frac{0.00629874}{0.02904887}\approx0.2168 .
$$

That is roughly a 22% relative shortfall. The overestimate on the fast side nearly cancels the underestimate on the slow side in the combined probability. Check the exact event that drives the decision.

<!-- page -->

### Example 5 · Hard · Passing a count threshold

A model answers each of 25 independent questions correctly with probability $p=0.8$. It passes if it gets at least 22 right. Compare the exact probability with two normal calculations.

**Step 1. Sum the included masses.** The number correct is $K\sim\operatorname{Bin}(25,0.8)$. Write $p_k=P(K=k)$. Start at $p_{25}=0.8^{25}$. To move down one count, divide adjacent binomial masses. Using the factorial formula for the coefficients gives

$$
\frac{\binom{25}{k-1}}{\binom{25}k}
=\frac{25!}{(k-1)!(26-k)!}\frac{k!(25-k)!}{25!}
=\frac{k}{26-k}.
$$

One fewer success removes one factor of 0.8 and adds one factor of 0.2. Hence

$$
\frac{p_{k-1}}{p_k}=\frac{k}{26-k}\frac{0.2}{0.8}
=\frac{k}{4(26-k)} .
$$

| Correct | Calculation | Probability |
|---:|:---|---:|
| 25 | $0.8^{25}$ | 0.00377789 |
| 24 | $p_{25}(25/4)$ | 0.02361183 |
| 23 | $p_{24}(24/8)$ | 0.07083550 |
| 22 | $p_{23}(23/12)$ | 0.13576804 |

Adding the four entries gives $P(K\ge22)\approx0.23399326$.

**Step 2. Use the count itself as the cutoff.** The mean count is $25(0.8)=20$. The variance is $25(0.8)(0.2)=4$, giving SD 2. Using 22 as the threshold for a continuous curve gives

$$
1-\Phi((22-20)/2)=1-\Phi(1)\approx0.15866 .
$$

**Step 3. Include the whole bar for 22.** Its left edge is 21.5. The corrected standardized cutoff is $(21.5-20)/2=0.75$.

$$
1-\Phi(0.75)\approx1-0.77337=0.22663 .
$$

The absolute probability error decreases from about $0.23399-0.15866=0.07533$ to $0.23399-0.22663=0.00736$. The correction helps here. For an actual test with known $n$ and $p$, the exact binomial calculation is straightforward and avoids the approximation.

<!-- page -->

### Example 6 · Hard · How many independent images?

A team tests a fixed classifier on 100 independent images. For each image it stores the same decision four times, giving 400 rows. Assume the chance of a correct decision is 0.8 for each independent image. An analyst reports an SE of 2 percentage points. Check the calculation.

**Step 1. Write the actual average.** Let $X_i$ be 1 if image $i$ is classified correctly and 0 otherwise. Each of its four rows carries the same $X_i$. The reported accuracy $A$ is

$$
A=\frac1{400}\sum_{i=1}^{100}(X_i+X_i+X_i+X_i)
=\frac4{400}\sum_{i=1}^{100}X_i=\bar X_{100}.
$$

The duplicates leave the score unchanged. Each $X_i$ has variance $0.8(0.2)=0.16$. The actual SE is

$$
\sqrt{\frac{0.16}{100}}=\sqrt{0.0016}=0.04 .
$$

The analyst used $\sqrt{0.16/400}=0.02$, half the correct value.

**Step 2. Recover the missing uncertainty another way.** The 400 diagonal variance terms sum to $400(0.16)=64$. Within each image's four rows there are $\binom42=4(3)/2=6$ unordered pairs of copies. Their covariance equals $\operatorname{Cov}(X_i,X_i)=0.16$. Across images the covariance is zero. The full variance formula gives

$$
\begin{aligned}
\operatorname{Var}(A)
&=\frac{64+2(100)(6)(0.16)}{400^2}\\
&=\frac{64+192}{160{,}000}=\frac{256}{160{,}000}=0.0016 .
\end{aligned}
$$

Taking its square root again gives 0.04.

**Step 3. Design a real improvement.** Let $m$ be the number of independent images needed for SE at most 0.02. Solve $\sqrt{0.16/m}\le0.02$, giving $m\ge0.16/0.02^2=400$. We need 300 more independent images under the same sampling plan. Adding more copies of every existing row would leave the accuracy and its standard error unchanged.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 From uniform draws to a running mean

Run the following blocks in order, then run the project blocks in Section 10. The companion Python file contains them all. Install the packages with `python -m pip install numpy scipy scikit-learn`. The reported run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

A **seed** fixes the starting state of a random number generator for reproducibility. We will start with uniform draws and write the transformations ourselves. Later we will generate another set of samples with library methods.

```python
import numpy as np

rng = np.random.default_rng(1300)

def waits(shape):
    u = rng.random(shape)
    return -2 * np.log1p(-u)

def running_means(values):
    result = np.empty(len(values))
    avg = 0.0
    for count, x in enumerate(values, start=1):
        avg += (x - avg) / count
        result[count - 1] = avg
    return result

path = waits(2_000)
running = running_means(path)
for n in [1, 4, 16, 64, 256, 1_000, 2_000]:
    print("Running", n, running[n - 1])
assert np.isclose(running[-1], path.mean())
```

Why use `-2 * np.log1p(-u)`? It computes $-2\ln(1-u)$, where $\ln$ is the natural logarithm. For $U$ uniform on $[0,1)$ and $x\ge0$,

$$
\begin{aligned}
P(-2\ln(1-U)>x)
&=P(\ln(1-U)<-x/2)\\
&=P(1-U<e^{-x/2})\\
&=P(U>1-e^{-x/2})=e^{-x/2}.
\end{aligned}
$$

This is the desired exponential tail. Dividing by $-2$ reverses the first inequality. The last line uses the length of the upper interval for a uniform draw.

The loop implements Section 5.1. The call `enumerate` counts from 1 while the result array starts at index 0. The first wait was 5.01320 seconds. The averages after 16, 64 and 2,000 waits were 1.99362, 1.92574 and 1.97449 seconds. The final check compared the update rule with averaging the entire array.

<!-- page -->

### 7.2 Repeat the whole experiment

Now start fresh for every batch. Store one mean per batch. Processing 1,000 rows at a time keeps the largest temporary table manageable. In each row the $n$ columns are independent observations. In the final array the $R$ entries are independent batch means.

```python
R = 100_000

def batch_means(n, repeats):
    means = np.empty(repeats)
    for start in range(0, repeats, 1000):
        stop = min(start + 1000, repeats)
        block = waits((stop - start, n))
        means[start:stop] = block.sum(axis=1) / n
    return means

averages = {}
for n in [1, 4, 16, 64, 320]:
    means = batch_means(n, R)
    averages[n] = means
    center = means.sum() / R
    sd = np.sqrt(((means - center)**2).sum() / R)
    miss = (np.abs(means - 2) >= 0.5).mean()
    bound = min(1., 4 / (n * 0.5**2))
    print("Batch", n, center, sd, 2 / np.sqrt(n))
    print("Miss", miss, bound)
```

The slice `start:stop` excludes `stop`. The option `axis=1` adds across columns within each row. We divide by $n$ to get the row means. Then we use all $R$ means to describe the simulated sampling distribution. The variable `miss` counts the fraction outside a fixed open band of half-width 0.5 second.

| $n$ | Mean of means | Observed SD | Exact SE | Miss fraction | Chebyshev bound |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.00852 | 2.00052 | 2.00000 | 0.81402 | 1.00 |
| 4 | 1.99922 | 0.99952 | 1.00000 | 0.61968 | 1.00 |
| 16 | 1.99615 | 0.49916 | 0.50000 | 0.31428 | 1.00 |
| 64 | 1.99840 | 0.25016 | 0.25000 | 0.04468 | 0.25 |
| 320 | 2.00069 | 0.11184 | 0.11180 | 0.00005 | 0.05 |

The SD column closely follows $2/\sqrt n$. The miss probability falls sharply. At $n=320$ there were only five misses, so the last fraction provides a rough indication of a very small probability. We will check it exactly in Section 7.7.

<!-- page -->

### 7.3 Look for the bell curve in the right place

A narrow histogram alone does not show whether its shape is normal. For each sample size, subtract the known mean 2 and divide by the theoretical standard error. Compare the resulting CDF at three fixed points with $\Phi$. This checks the quantity that appears in the CLT.

```python
for n, means in averages.items():
    z = (means - 2) / (2 / np.sqrt(n))
    cdf = [(z <= t).mean().item() for t in [-1, 0, 1]]
    print("Standardized", n, z.mean(), z.std(), cdf)
    print("Within two", (np.abs(z) <= 2).mean())

slow = (averages[64] > 2.5).mean()
fast = (averages[64] <= 1.5).mean()
inside = 1 - slow - fast
print("Tails", fast, slow, inside)
```

The dictionary `averages` maps each batch size to its simulated means. Its method `items()` returns the size and array together. The comparison `z <= t` gives one true or false value per batch. Their mean is the fraction at or below $t$. The call `item()` converts a NumPy number to an ordinary Python number for display.

| $n$ | At $-1$ | At $0$ | At $1$ | Within two SEs |
|---:|---:|---:|---:|---:|
| 1 | 0.00000 | 0.63053 | 0.86291 | 0.94990 |
| 4 | 0.14281 | 0.56492 | 0.85079 | 0.95808 |
| 16 | 0.15863 | 0.53512 | 0.84435 | 0.95847 |
| 64 | 0.15999 | 0.51982 | 0.84268 | 0.95532 |
| 320 | 0.15711 | 0.50364 | 0.83974 | 0.95425 |
| Standard normal | 0.15866 | 0.50000 | 0.84134 | 0.95450 |

**What would a single check miss?** Even at $n=1$ the final column looks close to the normal value. Yet the first CDF entry is zero. For one wait, $Z_1=(X_1-2)/2$ cannot be below $-1$, and hitting $-1$ exactly has probability zero. The standard normal puts almost 16% of its area there.

The CDF at zero also has a direct interpretation. It counts batches at or below the true mean. A single exponential wait is below its mean with probability $1-e^{-1}\approx0.63212$. Our simulated 0.63053 is close. As the sample size increases, that fraction approaches one half.

At $n=64$ the observed fast, slow and middle fractions were $0.01588$, $0.02880$ and $0.95532$. These will be our three targets for comparison.

<!-- page -->

### 7.4 Compute two reference probabilities from scratch

For a Poisson count of mean $m$, let $p_j=e^{-m}m^j/j!$. Start with $p_0=e^{-m}$. Since $j!=j(j-1)!$, multiplying $p_{j-1}$ by $m/j$ gives $p_j$. This avoids forming large factorials. For the normal CDF, reuse the midpoint integration method from Chapter 9.

```python
def poisson_cdf(k, mean):
    term = np.exp(-mean)
    total = term
    for j in range(1, k + 1):
        term *= mean / j
        total += term
    return total

def Phi(t, pieces=20_000):
    width = abs(t) / pieces
    x = (np.arange(pieces) + 0.5) * width
    y = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    return 0.5 + np.sign(t) * width * y.sum()

fast_exact = 1 - poisson_cdf(63, 48)
slow_exact = poisson_cdf(63, 80)
middle_exact = 1 - fast_exact - slow_exact
print("Exact", fast_exact, slow_exact, middle_exact)
print("Normal", Phi(-2), 1 - Phi(2), Phi(2) - Phi(-2))
```

For a nonnegative integer `k` the loop adds masses 0 through `k` inclusive. This calculation works well for the moderate means in Example 3. At a very large mean the first mass can round to zero, and multiplication cannot recover later masses. A tested library is safer in that setting.

In `Phi` we divide the interval from 0 to $|t|$ into equal strips. The points $(j+0.5)$ times the strip width are their centers. Multiply the sum of density heights by the width to estimate the area. Symmetry gives half the area below zero. The function `sign` adds the strip area for positive $t$, subtracts it for negative $t$ and contributes zero at $t=0$.

| Region for $n=64$ | Simulation | Exact model, rounded | Normal |
|:---|---:|---:|---:|
| At or below 1.5 s | 0.01588 | 0.015637 | 0.022750 |
| Above 2.5 s | 0.02880 | 0.029049 | 0.022750 |
| Between the two cutoffs | 0.95532 | 0.955314 | 0.954500 |

The finite Poisson sum gives the model probability up to computer rounding. The midpoint integral evaluates an approximation based on a different distribution. Improving the integration grid cannot remove the discrepancy between those distributions.

<!-- page -->

### 7.5 Simulate the test and try a rare event

For a uniform draw $U$, the event $U<p$ has probability $p$ for $0\le p\le1$. The function below treats each true comparison as a success and counts the successes in every row. We will also compute the four exact masses from Example 5 by stepping downward from 25.

```python
def success_counts(n, prob, repeats):
    out = np.empty(repeats, dtype=int)
    for start in range(0, repeats, 1000):
        stop = min(start + 1000, repeats)
        u = rng.random((stop - start, n))
        out[start:stop] = (u < prob).sum(axis=1)
    return out

correct = success_counts(25, 0.8, R)
print("At least 22", (correct >= 22).mean())
mass = 0.8**25
pass_exact = mass
for k in (25, 24, 23):
    mass *= k / (4 * (26 - k))
    pass_exact += mass
print(pass_exact, 1 - Phi(0.75), 1 - Phi(1))

rare = success_counts(100, 0.01, R)
print("Zero rare events", (rare == 0).mean(), 0.99**100)
print("Normal", Phi((0.5 - 1) / np.sqrt(0.99)))
```

In Example 5, 23,422 of 100,000 tests passed. Compare the probability estimates.

| Method | Chance of at least 22 correct |
|:---|---:|
| Simulated fraction | 0.23422 |
| Exact binomial | 0.23399 |
| Normal with the 21.5 cutoff | 0.22663 |
| Normal with the 22 cutoff | 0.15866 |

**A larger sample with a bigger approximation error.** For 100 independent trials with event probability 0.01, the chance of seeing none is $0.99^{100}\approx0.36603$. The observed fraction was 0.36499. The count has mean $100(0.01)=1$ and variance $100(0.01)(0.99)=0.99$. The corrected normal probability of at most zero is

$$
\Phi\!\left(\frac{0.5-1}{\sqrt{0.99}}\right)\approx0.30765 .
$$

The gap is about 0.05838. A sample size of 100 still leaves only one expected event. The count is concentrated near a hard lower boundary. Check the expected counts of successes and failures and the particular tail you need before trusting a normal approximation.

<!-- page -->

### 7.6 Separate extra rows from extra information

Example 1 needs a count $K$ of long requests among four. Its mean time is $1+K/2$. Example 6 needs two different ways to build 400 rows. First take 100 decisions and copy each four times. Then draw 400 independent decisions instead. Repeat each experiment 100,000 times.

```python
two_times = 1 + success_counts(4, 0.5, R) / 2
print("Four waits", (np.abs(two_times - 2) >= 1).mean())
print("SD", two_times.std())

original = success_counts(100, 0.8, R)
copied_score = (4 * original) / 400
fresh_score = success_counts(400, 0.8, R) / 400
assert np.array_equal(copied_score, original / 100)
print("Copies", copied_score.mean(), copied_score.std())
print("Fresh", fresh_score.mean(), fresh_score.std())
```

The first two outputs gave an extreme-mean frequency of 0.12677 and a standard deviation of 0.50072 seconds. Exact enumeration gave 0.125 and 0.5 seconds.

For the copied data, the numerator is four times the original success count and the denominator is four times the original number of images. We can compute every score without storing the extra rows. The function `array_equal` verifies that the two formulas give exactly the same number in every batch.

| Source of 400 rows | Mean accuracy | SD across batches | Theoretical SE |
|:---|---:|---:|---:|
| 100 images copied four times | 0.79994 | 0.04002 | 0.04000 |
| 400 fresh images | 0.80008 | 0.01997 | 0.02000 |

The two mean scores are nearly identical. Looking only at those means would hide the extra variability in the copied case. The batch-to-batch SD reveals it.

### A connection to model training

Suppose the training program creates four versions of each of 100 pictures by changing brightness or cropping. This process is called **data augmentation**. The versions are no longer identical, so the calculation for four exact copies need not apply. They still share an original image, and their errors may be related.

If we want to measure performance on newly photographed objects, retain the original identifiers. Keep versions of the same object together when separating training examples from test examples. Then decide whether different objects, people or recording sessions are the independent units for the question at hand.

<!-- page -->

### 7.7 Check the probability calculations with SciPy

We now use library methods for the same questions. A **probability mass function** (`pmf`) gives a discrete probability at one value. The method `cdf` gives the probability at or below a cutoff. The **survival function** (`sf`) gives the probability strictly above it. In a small upper tail, evaluating `sf` directly can avoid losing precision when subtracting a CDF close to one from one.

```python
from scipy.stats import binom, norm, poisson

for t in [-2., -1., 0., 0.75, 1., 2.]:
    print("CDF", t, Phi(t), norm.cdf(t))
    assert abs(Phi(t) - norm.cdf(t)) < 1e-9

assert np.isclose(fast_exact, poisson.sf(63, 48))
assert np.isclose(slow_exact, poisson.cdf(63, 80))
assert np.isclose(pass_exact, binom.sf(21, 25, 0.8))
print("Rare", binom.pmf(0, 100, 0.01))

for n in averages:
    lower = poisson.sf(n - 1, 0.75 * n)
    upper = poisson.cdf(n - 1, 1.25 * n)
    exact_miss = lower + upper
    approx_miss = 2 * norm.sf(0.25 * np.sqrt(n))
    print("Exact vs normal", n, exact_miss, approx_miss)
```

The midpoint calculations agreed with SciPy to within $10^{-9}$ at all six checked values. For 22 or more successes, `binom.sf(21, 25, 0.8)` includes 22. Starting at 22 inside `sf` would accidentally exclude it.

For general $n$, an average at or below 1.5 seconds means at least $n$ arrivals by time $1.5n$. The Poisson mean is $1.5n/2=0.75n$. An average above 2.5 means at most $n-1$ arrivals by time $2.5n$, with Poisson mean $1.25n$. The normal calculation adds two equal tails at $0.5/(2/\sqrt n)=0.25\sqrt n$.

| $n$ | Exact miss probability | Normal estimate |
|---:|---:|---:|
| 1 | 0.814138 | 0.802587 |
| 4 | 0.617794 | 0.617075 |
| 16 | 0.312097 | 0.317311 |
| 64 | 0.044686 | 0.045500 |
| 320 | 0.00001613 | 0.00000774 |

At $n=320$ the absolute gap is tiny, yet the normal probability is less than half the exact one. The standardized threshold has moved out to $0.25\sqrt{320}\approx4.47$. The fixed-cutoff CLT gives no promise about relative accuracy in such a shrinking tail.

<!-- page -->

### 7.8 Reproduce the figures with NumPy's samplers

The library's exponential sampler takes the **mean wait**, called `scale`, as its first argument. A rate of $1/2$ per second gives a scale of 2 seconds. The next two seeds reproduce the inputs to the three pictures in Section 3.

```python
paths_rng = np.random.default_rng(1301)
series = paths_rng.exponential(2, size=(3, 2_000))
lengths = np.arange(1, 2_001)
traces = series.cumsum(axis=1) / lengths
print("At 1000 and 2000", traces[:, [999, 1999]])
assert np.allclose(traces[0], running_means(series[0]))

draw = np.random.default_rng(1302)
for n in [1, 4, 64]:
    means = draw.exponential(2, size=(R, n)).mean(axis=1)
    z = (means - 2) / (2 / np.sqrt(n))
    print("Figures", n, means.mean(), means.std())
    print("Outside", (means > 8).sum(),
          (np.abs(z) > 4).sum())
    assert abs(means.mean() - 2) < 0.03
    assert abs(z.std() - 1) < 0.02
```

The method `cumsum(axis=1)` accumulates along each row from left to right. The array `lengths` is the list $1,2,\ldots,2000$. NumPy divides every row by that same list. Column indices 999 and 1999 refer to the 1,000th and 2,000th observations.

| Running mean in seconds | 1,000 observations | 2,000 observations |
|:---|---:|---:|
| Run 1 | 1.95478 | 1.95457 |
| Run 2 | 1.94505 | 1.97616 |
| Run 3 | 2.03902 | 2.07184 |

The method `allclose` checks agreement with the update rule, allowing for minor rounding differences. In the second experiment the SDs of the raw means were 1.99446, 1.00076 and 0.25017 seconds. The standardized SDs were 0.99723, 1.00076 and 1.00068. The two final checks flag large discrepancies for these particular simulation sizes.

**Rebuild a bar.** For the raw means, count values in each interval of width 0.1 second and divide by $R(0.1)$. For standardized values use bins of width 0.2 and divide by $R(0.2)$. The area of each bar then equals its count divided by $R$. Keep the full $R$ even when the drawing omits a tail, so the part still visible retains its correct area.

<!-- page -->

### 7.9 Check whether a simulation discrepancy is surprising

Draw a fresh set of nine camera errors per batch with NumPy's normal sampler. Its first arguments are mean and SD. Use the binomial sampler for the test with 25 questions. It produces one success count per batch.

```python
verify = np.random.default_rng(1303)
camera = verify.normal(0, 3, size=(R, 9)).mean(axis=1)
print("Camera", (np.abs(camera) <= 2).mean())
lib_counts = verify.binomial(25, 0.8, size=R)
print("Library pass", (lib_counts >= 22).mean())

def check_fraction(observed, target, repeats):
    se = np.sqrt(target * (1 - target) / repeats)
    print("Gap and SE", observed - target, se)
    assert abs(observed - target) < 6 * se

check_fraction(slow, slow_exact, R)
check_fraction(fast, fast_exact, R)
check_fraction((correct >= 22).mean(), pass_exact, R)
check_fraction((lib_counts >= 22).mean(), pass_exact, R)
check_fraction((np.abs(camera) <= 2).mean(),
               norm.cdf(2) - norm.cdf(-2), R)
```

Suppose the exact probability of a batch event is $\theta$. In $R$ independent repetitions, its simulated fraction has SE $\sqrt{\theta(1-\theta)/R}$ by Section 5.3. This is the scale against which to compare a simulation gap.

| Event | Simulation | Exact, rounded | Simulation SE |
|:---|---:|---:|---:|
| Slow mean, 64 waits | 0.02880 | 0.029049 | 0.000531 |
| Fast mean, 64 waits | 0.01588 | 0.015637 | 0.000392 |
| Pass, from scratch | 0.23422 | 0.233993 | 0.001339 |
| Pass, library sampler | 0.23328 | 0.233993 | 0.001339 |
| Nine-position camera tolerance | 0.95450 | 0.954500 | 0.000659 |

Every check passed. The factor six in the code is a loose programming check for gross mistakes. It is possible for correct code to fail a random check or for incorrect code to pass one.

At $n=320$ the exact miss probability was about 0.00001613. Even $R=100{,}000$ batches give an expected count of only $100{,}000(0.00001613)\approx1.61$ misses. The observed count of five is a reminder that an impressive number of repetitions can still give very few observations of a rare event.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 What the two theorems actually describe

**“The next draw should correct the last few.”** If a fair coin gives five heads, independence still gives probability $1/2$ of heads on the next toss. The first five outcomes make up a fraction $5/n$ of a record of $n$ tosses. Their weight shrinks without any force steering the next toss toward tails.

**“After enough examples, the observations turn normal.”** In Section 3 every observation was an exponential wait at every sample size. A single draw still had a long right tail. The CLT concerned the distribution of a centered and scaled **average** over repeated batches.

**“The LLN and CLT predict different limits.”** Their rulers differ. For mean-2 waits the fixed band $[1.5,2.5]$ eventually holds nearly all averages. A band of one SE on either side has endpoints $2\pm2/\sqrt n$ and keeps narrowing. Its limiting probability is about 68.27%. At $n=16$ the two bands happen to coincide. By $n=64$ the fixed band stretches two SEs each way.

**“Thirty observations are enough.”** There is no general cutoff. An average of independent normal errors is exactly normal even at $n=2$. For 100 independent events of probability 0.01, the count has mean one, and the chance of no events is far from its normal approximation. Shape, sample size and the event being estimated all matter.

**“A standard error of 0.02 means my estimate is accurate to 0.02.”** An SE is an SD across repeated samples. Observed errors can be larger. If the normal approximation is good and the expectation equals the target, roughly $1-0.6827=0.3173$ of averages will miss by more than one SE.

**“The mean is stable, so I know the rare-event probability.”** A simulation of 100,000 batches at $n=320$ in Section 7 missed a half-second tolerance just five times. Even when a typical batch is easy to model, a rare outcome can have substantial uncertainty relative to its own probability. Check how many actual events support the estimate.

> **Before using a bell curve**, state the random quantity, its unit, its center, its spread and the event of interest. For a count, write the first and last included integers before applying a correction.

<!-- page -->

### 8.2 When the assumptions deserve more attention

**A precise score can describe the wrong population.** Suppose a reader is 98% accurate on printed digits and 70% accurate on handwritten digits. Assume these conditional accuracies hold in both the test and the intended use. If a test draws 90% printed and 10% handwritten examples, its expected accuracy is

$$
0.90(0.98)+0.10(0.70)=0.882+0.070=0.952 .
$$

In actual use the mix might be 30% printed and 70% handwritten. Then the expected accuracy is

$$
0.30(0.98)+0.70(0.70)=0.294+0.490=0.784 .
$$

More independent tests drawn from the first mixture concentrate the score near 95.2%, leaving a gap of $95.2-78.4=16.8$ percentage points from the intended target. Document where the observations came from.

**Independence cannot be read from the row count.** Repeated images, frames from one clip and several questions about one document can have related errors. Time-ordered requests can share a temporary slowdown. Check what was independently selected, and whether the system changed between observations. The appropriate unit might be a user, clip or session.

### A finite mean with no finite variance

A distribution with unusually large values can defeat the usual standard error. Let $X$ equal $2^k$ with probability $3/4^k$ for each integer $k\ge1$. These probabilities sum to one. To check this, write $A_m=r+r^2+\cdots+r^m$ for $0<r<1$. Subtracting $rA_m$ cancels the middle terms, so $(1-r)A_m=r-r^{m+1}$. Letting $m$ grow gives $\sum_{k=1}^\infty r^k=r/(1-r)$. Now

$$
\begin{aligned}
\sum_{k=1}^\infty 3/4^k&=3(1/4)/(1-1/4)=1,\\
E[X]&=3\sum_{k=1}^\infty(1/2)^k=3(1/2)/(1-1/2)=3,\\
E[X^2]&=\sum_{k=1}^\infty (2^k)^2(3/4^k)
=\sum_{k=1}^\infty3=\infty .
\end{aligned}
$$

The broader iid LLN still applies because $E[|X|]=3$. Our finite-variance bound and the CLT with scale $\sigma/\sqrt n$ cannot be used here. Seeing a finite SD in every finite dataset does not establish a finite population variance.

<!-- page -->

## 9. Exercises and full solutions

For Exercises 1–5, 7 and 10, a robot cuts fabric. Assume the absolute length errors $X_i$ are independent and uniform on $[0,12]$ millimeters. Let $\bar X_n$ be their mean. Use the standard normal CDF values $\Phi(1.1)\approx0.864334$ and $\Phi(2)\approx0.97725$.

### Easy

**1. Describe one cut.** Find the mean $\mu$, variance $\sigma^2$ and standard deviation $\sigma$ of $X_i$.

**2. Combine 300 cuts.** Find the mean and standard deviation of both the sum $S_{300}$ and the average $\bar X_{300}$.

**3. Meet a precision target.** Find the smallest $n$ giving a standard error of at most 0.11 mm.

### Medium

**4. Bound the risk.** Use Chebyshev's inequality to bound $P(|\bar X_{300}-\mu|\ge0.4)$. What minimum sample size makes this bound at most 5%?

**5. Compare the approximation.** Use the central limit theorem to approximate the probability in Exercise 4 at $n=300$. Explain the difference.

**6. Count votes.** Each of 100 independent reviewers votes yes with probability $1/2$. Approximate the probability of 45 through 55 yes votes inclusive using a continuity correction.

**7. Critique a guarantee.** A colleague says the strong law makes the average move closer to $\mu$ with every cut and makes individual errors approach $\mu$. Assess both claims and distinguish the two laws of large numbers.

### Hard

**8. Inspect rare defects.** Each of 2,500 independent chips has defect probability 0.0004. Compare the exact probability of zero defects with a continuity-corrected normal estimate of at most zero defects. Use $\Phi(-0.5001)\approx0.30850$.

**9. Share an offset.** A scale reads $Y_i=100+B+E_i$ grams. A single offset $B$ is equally likely to be $-1$ or $1$. The $E_i$ are independent of one another and $B$, each equally likely to be $-2$ or $2$. Find the variance and long-run limit of the average reading.

**10. Shrink the tolerance.** For the fabric robot, find the limiting probability that $|\bar X_n-\mu|$ is less than $2\sigma/\sqrt n$. Repeat for $\sigma/n^{1/4}$. Why do the answers differ?

<!-- page -->

### Solutions 1–2

**1. Describe one cut.** Every interval of the same width inside $[0,12]$ carries the same probability. Its constant density must integrate to one, so the density is $1/(12-0)=1/12$ per millimeter. Multiply the possible error by this density and integrate to find its mean.

$$
\mu=\int_0^{12}x\frac1{12}\,dx
=\frac1{12}\left[\frac{x^2}{2}\right]_0^{12}
=\frac{144}{24}=6.
$$

For the second moment, use the square of the error. Subtract the square of the mean to obtain the variance.

$$
\begin{aligned}
E[X_i^2]&=\frac1{12}\int_0^{12}x^2\,dx
=\frac1{12}\left[\frac{x^3}{3}\right]_0^{12}
=\frac{1728}{36}=48,\\
\sigma^2&=E[X_i^2]-\mu^2=48-6^2=48-36=12.
\end{aligned}
$$

The mean is 6 mm and the variance is 12 square millimeters. The standard deviation is $\sigma=\sqrt{12}=2\sqrt3\approx3.464$ mm.

**2. Combine 300 cuts.** The sum $S_{300}=X_1+\cdots+X_{300}$ adds the absolute errors. Each cut contributes 6 to the expected sum. Independence makes all covariances between distinct cuts zero, so the variances also add.

$$
\begin{aligned}
E[S_{300}]&=300(6)=1{,}800,\\
\operatorname{Var}(S_{300})&=300(12)=3{,}600,\\
\operatorname{SD}(S_{300})&=\sqrt{3{,}600}=60.
\end{aligned}
$$

Divide the sum by 300 to form the average. Dividing a random variable by a positive constant divides both its mean and its standard deviation by that constant.

$$
E[\bar X_{300}]=\frac{1{,}800}{300}=6,\qquad
\operatorname{SD}(\bar X_{300})=\frac{60}{300}=0.2.
$$

The total absolute error averages 1,800 mm with standard deviation 60 mm. Across repeated batches of 300 cuts, the batch average has mean 6 mm and standard error 0.2 mm.

<!-- page -->

### Solutions 3–4

**3. Meet a precision target.** The standard error of the mean of $n$ independent cuts is $\sigma/\sqrt n$. Both sides of the desired inequality are positive. Squaring therefore preserves their order.

$$
\begin{aligned}
\frac{\sqrt{12}}{\sqrt n}&\le0.11,\\
\frac{12}{n}&\le0.11^2=0.0121,\\
12&\le0.0121n,\\
n&\ge\frac{12}{0.0121}\approx991.7355.
\end{aligned}
$$

We must round up to a whole number of cuts. Check both neighboring integers with enough decimal places to see the difference.

$$
\sqrt{\frac{12}{991}}\approx0.110041,\qquad
\sqrt{\frac{12}{992}}\approx0.109985.
$$

The smallest qualifying sample size is **992**. This target concerns the spread of averages over repeated batches. An individual batch average may still miss 6 mm by more than 0.11 mm.

**4. Bound the risk.** Chebyshev's inequality uses the variance of the quantity whose error we wish to bound. For the sample mean this variance is $12/n$. Put $\varepsilon=0.4$ mm.

$$
\begin{aligned}
P(|\bar X_n-\mu|\ge0.4)
&\le\frac{\operatorname{Var}(\bar X_n)}{0.4^2}
=\frac{12}{0.16n}=\frac{75}{n}.
\end{aligned}
$$

At $n=300$, the bound is $75/300=0.25$. Thus the probability of missing the target by at least 0.4 mm is at most 25%.

For a bound of at most 5%, use $0.05$ on the right. Multiply by the positive sample size and divide by $0.05$.

$$
\frac{75}{n}\le0.05
\quad\Longrightarrow\quad75\le0.05n
\quad\Longrightarrow\quad n\ge\frac{75}{0.05}=1{,}500.
$$

This is the smallest size certified by this particular bound. The actual probability may already be below 5% at smaller sample sizes.

<!-- page -->

### Solutions 5–6

**5. Compare the approximation.** The cut errors are independent draws from the same distribution with finite positive variance. The central limit theorem suggests approximating the standardized mean by a standard normal. Using the standard error from Exercise 2, set $Z_{300}=(\bar X_{300}-6)/0.2$.

$$
\begin{aligned}
P(|\bar X_{300}-6|\ge0.4)
&=P(|Z_{300}|\ge0.4/0.2)\\
&=P(|Z_{300}|\ge2)\\
&\approx2[1-\Phi(2)]\\
&\approx2(1-0.97725)=0.04550.
\end{aligned}
$$

The factor two includes both tails of the symmetric normal curve. The estimate of about 4.55% is consistent with the upper bound of 25%. Chebyshev's inequality gives a guarantee from the variance alone. The normal approximation uses the shape expected for a large sample mean and has some approximation error at finite $n$.

**6. Count votes.** Let $K$ count yes votes. Each reviewer contributes a one for yes or zero for no, so $K$ has a binomial distribution. Its mean is $100(1/2)=50$ and its variance is $100(1/2)(1-1/2)=25$. Use a normal variable $G\sim N(50,25)$ with standard deviation $\sqrt{25}=5$.

The integer 45 occupies the interval from 44.5 to 45.5 under the continuity correction. The interval for 55 ends at 55.5. Including all the counts in between gives

$$
\begin{aligned}
P(45\le K\le55)
&\approx P(44.5<G<55.5)\\
&=\Phi\left(\frac{55.5-50}{5}\right)
-\Phi\left(\frac{44.5-50}{5}\right)\\
&=\Phi(1.1)-\Phi(-1.1)\\
&=2\Phi(1.1)-1\approx2(0.864334)-1=0.728668\approx0.72867.
\end{aligned}
$$

A numerical check using the exact binomial masses gives

$$
\sum_{k=45}^{55}\binom{100}{k}\left(\frac12\right)^{100}
\approx0.72875.
$$

Each term counts the ways to choose $k$ yes voters and multiplies by the probability of one particular voting pattern. The two answers agree to three decimal places.

<!-- page -->

### Solution 7 · What the two laws promise

**7. Critique a guarantee.** The cut errors are independent and identically distributed with finite mean 6 mm.

**Step 1. Distinguish the statements.** For any fixed tolerance $\varepsilon>0$, the weak law gives

$$
P(|\bar X_n-6|\ge\varepsilon)\longrightarrow0
\quad\text{as }n\to\infty.
$$

Imagine starting many fresh batches and keeping their averages after $n$ cuts. The chance that one such average misses the chosen tolerance tends to zero.

The strong law concerns a single continuing sequence of cuts. It says

$$
P\left(\lim_{n\to\infty}\bar X_n=6\right)=1.
$$

With probability one, for each fixed positive tolerance the sequence eventually stays within that tolerance. The cut at which it starts staying inside can vary across sequences.

**Step 2. Check the direction of the next move.** Suppose the first error lies strictly between 5.9 and 6.1 mm and the second strictly between 9 and 10 mm. Both intervals have positive width. Independence gives this event probability

$$
\frac{6.1-5.9}{12}\cdot\frac{10-9}{12}
=\frac{0.2}{144}=\frac1{720}.
$$

The first average is within 0.1 mm of 6. The second average exceeds $(5.9+9)/2=7.45$ mm. Its distance from 6 exceeds 1.45 mm. The average can move farther away on the next cut.

**Step 3. Check individual readings.** For every index $i$, the same uniform distribution gives

$$
P(|X_i-6|\ge1)=P(X_i\le5)+P(X_i\ge7)
=\frac5{12}+\frac5{12}=\frac56.
$$

The probability of a miss by an individual reading stays at $5/6$ however late we look. In fact, the chance that the next $m$ readings all stay within 1 mm of 6 is $(1/6)^m$, which tends to zero. For each starting index, staying inside forever therefore has probability zero. Adding these zero probabilities over all possible starting indices still gives zero.

<!-- page -->

### Solution 8 · A large batch with few defects

**8. Inspect rare defects.** Let $K$ count defective chips. Under the stated assumptions, $K$ is binomial with $n=2{,}500$ and $p=0.0004$.

**Step 1. Compute the exact probability.** Each chip passes with probability $1-0.0004=0.9996$. Zero defects requires all chips to pass. By independence,

$$
P(K=0)=(1-p)^n=(0.9996)^{2500}\approx0.36781.
$$

**Step 2. Compute the normal approximation.** Match the mean and variance of the count.

$$
\begin{aligned}
E[K]&=np=2{,}500(0.0004)=1,\\
\operatorname{Var}(K)&=np(1-p)=1(0.9996)=0.9996,\\
\operatorname{SD}(K)&=\sqrt{0.9996}\approx0.99980.
\end{aligned}
$$

Since counts cannot be negative, $P(K=0)=P(K\le0)$. Correct the upper boundary to 0.5 and use $G\sim N(1,0.9996)$.

$$
\begin{aligned}
P(K\le0)&\approx P(G\le0.5)
=\Phi\left(\frac{0.5-1}{\sqrt{0.9996}}\right)\\
&\approx\Phi(-0.5001)\approx0.30850.
\end{aligned}
$$

This estimate falls short by about $0.36781-0.30850=0.05931$, or 5.93 percentage points.

**Step 3. Diagnose the mismatch.** The expected number of defects is just one. The lower limit of zero lies about one standard deviation below the mean. The normal curve spreads mass far into negative values, and the true count has a long right tail. A large number of trials alone does little to remove that asymmetry when successes are so rare.

As a check, Chapter 9's Poisson approximation with expected count one gives

$$
P(K=0)\approx e^{-1}\frac{1^0}{0!}=e^{-1}\approx0.36788.
$$

The approximation error here is about $0.00007$. With an exact binomial calculation this simple, we can also use the exact answer directly.

<!-- page -->

### Solution 9 · A common error survives averaging

**9. Share an offset.** The scale receives one offset $B$ for the entire sequence. Only the $E_i$ terms are drawn afresh at each reading. Write $\bar Y_n$ for the mean reading and $\bar E_n$ for the average of the fresh errors.

**Step 1. Average the readings.** There are $n$ copies each of 100 and $B$ in the sum.

$$
\bar Y_n=\frac{100n+nB+\sum_{i=1}^n E_i}{n}
=100+B+\bar E_n.
$$

The opposite values in each error distribution have equal probability, so $E[B]=(-1+1)/2=0$ and $E[E_i]=(-2+2)/2=0$. Hence $E[\bar Y_n]=100$.

**Step 2. Track the two sources of variance.** With zero means, the variances equal the second moments.

$$
\begin{aligned}
\operatorname{Var}(B)&=\frac{(-1)^2+1^2}{2}=1,\\
\operatorname{Var}(E_i)&=\frac{(-2)^2+2^2}{2}=4.
\end{aligned}
$$

The fresh errors are independent, so the variance of their sum is $4n$. Dividing by $n$ to get the average divides its variance by $n^2$. Since $B$ is independent of these errors,

$$
\operatorname{Var}(\bar Y_n)
=0+\operatorname{Var}(B)+\operatorname{Var}(\bar E_n)
=1+\frac{4n}{n^2}=1+\frac4n.
$$

The variance approaches one gram squared. Treating the readings as independent would incorrectly shrink the shared contribution too.

**Step 3. Find the long-run limit.** The strong law applies to the independent, identically distributed $E_i$, giving $\bar E_n\to0$ with probability one. Therefore

$$
\bar Y_n\longrightarrow100+B
\quad\text{with probability one}.
$$

Half of the sequences approach 99 grams and half approach 101 grams. Averaging reduces the fresh noise. Correcting the offset requires other information, such as a measurement of a known reference mass.

<!-- page -->

### Solution 10 · Two shrinking tolerances

**10. Shrink the tolerance.** Both target widths tend to zero. The weak law directly controls the probability of a miss for a *fixed* width. To study changing widths, compare them with the standard error $\sigma/\sqrt n$.

**Step 1. Use the central limit theorem for the first width.** The error distribution has finite, positive variance and the cuts are independent and identically distributed. Set $Z_n=(\bar X_n-\mu)/(\sigma/\sqrt n)$. Divide both sides of the inequality by the positive standard error.

$$
P\left(|\bar X_n-\mu|<\frac{2\sigma}{\sqrt n}\right)
=P(|Z_n|<2).
$$

The two standardized endpoints are fixed at $-2$ and $2$. The central limit theorem gives the limiting probability

$$
\begin{aligned}
\lim_{n\to\infty}P(-2<Z_n<2)
&=\Phi(2)-\Phi(-2)\\
&=2\Phi(2)-1\approx0.95450.
\end{aligned}
$$

**Step 2. Compare the second width with the standard error.** Their ratio is

$$
\frac{\sigma/n^{1/4}}{\sigma/\sqrt n}
=\frac{n^{1/2}}{n^{1/4}}=n^{1/4}.
$$

This grows without bound. To handle the moving cutoffs directly, apply Chebyshev's inequality at each $n$. Squaring the tolerance gives $\sigma^2/n^{1/2}$.

$$
\begin{aligned}
0\le P\left(|\bar X_n-\mu|\ge\frac{\sigma}{n^{1/4}}\right)
&\le\frac{\sigma^2/n}{\sigma^2/n^{1/2}}\\
&=\frac{n^{1/2}}{n}=\frac1{\sqrt n}.
\end{aligned}
$$

The upper bound tends to zero, so the miss probability tends to zero. Taking the complement gives a limiting probability of **one** inside the second tolerance.

The first tolerance always extends two standard errors on either side of the mean. The second extends more and more standard errors on either side even as its physical width in millimeters shrinks.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Two questions about one average

Assume $X_1,\ldots,X_n$ are independent draws from the same distribution with mean $\mu$ and finite variance $\sigma^2$. A sample of size $n$ gives one sum $S_n=\sum_i X_i$ and one average $\bar X_n=S_n/n$. Repeating that experiment $R$ times gives $R$ averages from the sampling distribution.

| Quantity | Mean | Variance | Standard deviation |
|:---|---:|---:|---:|
| One observation $X_i$ | $\mu$ | $\sigma^2$ | $\sigma$ |
| Sum $S_n$ | $n\mu$ | $n\sigma^2$ | $\sqrt n\,\sigma$ |
| Mean $\bar X_n$ | $\mu$ | $\sigma^2/n$ | $\sigma/\sqrt n$ |
| Fraction correct at success probability $p$ | $p$ | $p(1-p)/n$ | $\sqrt{p(1-p)/n}$ |

**How stable is the average?** The weak law gives convergence in probability for every fixed $\varepsilon>0$. Chebyshev supplies an explicit bound.

$$
P(|\bar X_n-\mu|\ge\varepsilon)\le
\frac{\sigma^2}{n\varepsilon^2}\longrightarrow0.
$$

For a miss probability at most $\delta$ with $0<\delta<1$, it suffices to take $n\ge\sigma^2/(\delta\varepsilon^2)$. The strong law says $P(\lim_{n\to\infty}\bar X_n=\mu)=1$. A running average can temporarily move away from its target.

**What shape do the fluctuations have?** For $\sigma>0$, the central limit theorem gives, for each fixed real $t$,

$$
Z_n=\frac{\bar X_n-\mu}{\sigma/\sqrt n}
=\frac{S_n-n\mu}{\sigma\sqrt n},\qquad
P(Z_n\le t)\longrightarrow\Phi(t).
$$

For a normal approximation, standardize both cutoffs and subtract CDF values. For an inclusive count range $a$ through $b$, try the corrected boundaries $a-0.5$ and $b+0.5$. Check the actual tail of interest.

**Before reporting a score**

- Name the population and the independently drawn unit. Duplicated rows do not supply independent evidence.
- Quadrupling $n$ halves the SE. Increasing $R$ makes a simulation more precise at the same $n$.
- Keep a guarantee, an approximation and an observed fraction distinct. Use an exact model calculation when it is available.

<!-- page -->

### Mini project · Can a digit reader pass by chance?

A digit reader passes a check if it gets **at least 90%** of a batch right. A **batch** is a group of images scored together. We will draw images from one fixed collection, allowing repeats. How often will the same reader pass on 20, 100 or 400 draws?

### Step 1. Freeze the reader

Rebuild Chapter 10’s digit reader with [scikit-learn’s handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Keep the original order. Use only the first 1,200 images for training. Each image has 64 pixel values. Divide by 16 to put them on a scale from zero to one. The **label** is the correct digit.

```python
import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
truth = labels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

distances = np.column_stack([
    ((test - t)**2).sum(axis=1) for t in templates
])
predicted = distances.argmin(axis=1)
errors = (predicted != truth).astype(int)
print(len(errors), errors.sum())
assert len(errors) == 597 and errors.sum() == 71
```

A **template** is the average training image for one label. For each test image, subtract a template pixel by pixel, square each difference and add the 64 squares. The ten columns of `distances` hold these sums in digit order. The method `argmin` picks the column with the smallest sum in each row.

The reader makes 71 errors on the 597 images held aside. We **freeze** the reader by keeping its templates unchanged. The array `errors` records one for each mistake and zero for each correct prediction.

<!-- page -->

### Step 2. Predict how much the score will move

Treat the 597 stored results as the entire population for this experiment. Draw an entry uniformly **with replacement**. Every entry remains available on the next draw. Choose independently each time. The same image can appear twice, with the same prediction both times.

Let $X_i$ be the error indicator on draw $i$. Its probability of being one is $p=71/597\approx0.118928$. Its probability of being zero is $q=1-p=526/597\approx0.881072$. Since $X_i^2=X_i$, its variance is $p-p^2=pq$.

For a batch of size $n$, the error count is $S_n=\sum_{i=1}^n X_i$. The **accuracy** $A_n$ is the fraction of correct predictions. Subtract the error fraction from one.

$$
\begin{aligned}
A_n&=\frac{n-S_n}{n}=1-\bar X_n,\\
E[A_n]&=1-E[\bar X_n]=1-p=q,\\
\operatorname{Var}(A_n)&=(-1)^2\operatorname{Var}(\bar X_n)
=\frac{pq}{n},\\
\operatorname{SE}(A_n)&=\sqrt{\frac{pq}{n}}.
\end{aligned}
$$

Thus the mean score stays fixed while the standard error, the standard deviation across fresh batches, shrinks. With 20 draws it is about $\sqrt{0.104784/20}=0.07238$, or 7.24 percentage points.

```python
p = errors.mean()
q = 1 - p
sizes = [20, 100, 400]
print(p, q, p * q)
np.testing.assert_allclose(errors.var(), p * q)
for size in sizes:
    se = np.sqrt(p * q / size)
    print(size, size // 10, se)
```

The variance check uses all 597 entries with equal weight. The expression `size // 10` gives the largest allowed error count. To see why, solve the passing rule.

$$
1-S_n/n\ge0.90
\quad\Longleftrightarrow\quad S_n/n\le0.10
\quad\Longleftrightarrow\quad S_n\le n/10.
$$

Our three limits are 2, 10 and 40 errors. A batch exactly on the limit passes.

<!-- page -->

### Step 3. Simulate 50,000 batches per size

Use the same 597 results throughout. Each call to `choice` draws entries from this list. Each row of `block` represents one batch. Adding along `axis=1` counts mistakes in that batch. We process up to 500 batches at a time to keep the memory requirement small.

```python
rng = np.random.default_rng(1313)
repeats = 50_000

def draw_counts(size):
    counts = np.empty(repeats, dtype=int)
    for start in range(0, repeats, 500):
        count = min(500, repeats - start)
        shape = (count, size)
        block = rng.choice(errors, shape, replace=True)
        counts[start:start + count] = block.sum(axis=1)
    return counts

batch_results = {}
for size in sizes:
    counts = draw_counts(size)
    scores = 1 - counts / size
    passed = counts <= size // 10
    batch_results[size] = passed.mean()
    print(size, scores.mean(), scores.std(), passed.sum())
    print("Pass fraction", passed.mean())
```

The seed 1313 makes the experiment repeatable. The array `passed` records true when the count is within the limit. Its sum counts passes, and its mean estimates the pass probability. The method `scores.std()` measures the spread of the simulated accuracies.

| Draws per batch | Mean score | Theoretical SE | Simulated SD |
|--:|--:|--:|--:|
| 20 | 0.88094 | 0.07238 | 0.07251 |
| 100 | 0.88097 | 0.03237 | 0.03237 |
| 400 | 0.88107 | 0.01619 | 0.01618 |

The means stay close to $q$. Increasing the batch size from 100 to 400 divides the theoretical standard error by $\sqrt{400/100}=2$. The measured spread follows this prediction.

**Before calculating the exact probabilities**, decide which size you expect to pass most often. The threshold 0.90 lies above the mean 0.88107. How will a narrower spread affect the chance of reaching it?

<!-- page -->

### Step 4. Calculate the exact chance for 20 draws

The error indicators are independent with the same probability $p$ of a mistake. Their sum follows the binomial distribution. To pass a 20-image check the reader can make zero, one or two errors.

For exactly $j$ errors, choose their $j$ positions in $\binom{20}{j}$ ways. Each placement requires $j$ errors and $20-j$ correct results. By independence it has probability $p^j q^{20-j}$.

$$
\begin{aligned}
P(S_{20}=0)&=q^{20}\approx0.079475,\\
P(S_{20}=1)&=20p q^{19}\approx0.214551,\\
P(S_{20}=2)&=\frac{20(19)}{2}p^2q^{18}\approx0.275123.
\end{aligned}
$$

The three cases are disjoint. Add their probabilities.

$$
\begin{aligned}
P(A_{20}\ge0.90)&=P(S_{20}\le2)\\
&\approx0.079475+0.214551+0.275123\\
&=0.569149.
\end{aligned}
$$

More than half of these small batches pass even though the reader’s accuracy across the source collection is below 90%. Exactly two errors account for about 27.51% of all batches. Changing the rule to **strictly above** 90% would exclude that entire case.

```python
from math import comb
from scipy.stats import binom

by_hand = 0.0
for j in range(3):
    mass = comb(20, j) * p**j * q**(20 - j)
    by_hand += mass
    print(j, mass)

np.testing.assert_allclose(by_hand, binom.cdf(2, 20, p))
```

Python’s `comb` counts the choices of positions. The loop covers $j=0,1,2$. SciPy’s `binom.cdf(k, n, p)` gives the probability of at most $k$ errors in $n$ draws. The assertion checks that the library and our three-term calculation agree within numerical tolerance.

<!-- page -->

### Step 5. Compare the central limit approximation

Let $k$ be the largest error count that passes. The mean count is $np$ and its standard deviation is $\sqrt{npq}$. The continuity correction places the cutoff halfway between the last accepted count $k$ and the first rejected count $k+1$. Using the standard normal cumulative probability $\Phi$ gives

$$
P(S_n\le k)\approx
\Phi\!\left(\frac{k+0.5-np}{\sqrt{npq}}\right).
$$

For 100 draws the cutoff is $10.5$. We have $100p\approx11.89280$ and $\sqrt{100pq}\approx3.23704$. The standardized cutoff is $(10.5-11.89280)/3.23704\approx-0.43027$. Thus the approximation is $\Phi(-0.43027)\approx0.33350$.

```python
from scipy.stats import norm

for size in sizes:
    k = size // 10
    mean_count = size * p
    sd_count = np.sqrt(size * p * q)
    z = (k + 0.5 - mean_count) / sd_count
    approx = norm.cdf(z)
    exact = binom.cdf(k, size, p)
    print(size, z, exact, approx)
    print("Simulation gap", batch_results[size] - exact)
```

The function `norm.cdf` evaluates $\Phi$. Compare the results with the exact binomial probabilities and the fractions from Step 3.

| Batch size | Passes out of 50,000 | Simulation | Exact | Corrected normal |
|--:|--:|--:|--:|--:|
| 20 | 28,459 | 0.56918 | 0.56915 | 0.53343 |
| 100 | 17,250 | 0.34500 | 0.34564 | 0.33350 |
| 400 | 6,767 | 0.13534 | 0.13634 | 0.13737 |

For 20 draws the expected number of errors is only $20p\approx2.38$. The count has little room to vary below its mean and a long tail above it. Even with the correction, a symmetric bell misses the exact pass probability by about $0.56915-0.53343=0.03572$, or 3.57 percentage points. For 400 draws the gap is about 0.10 percentage points.

<!-- page -->

### Step 6. Explain the change in pass rates

The bars show exact probabilities for ranges of accuracy. Read down one column to see where batches of that size land. The final two shaded rows include all passing scores. For instance, the bottom range includes a perfect score of 100%.

![Exact score probabilities under independent draws from the 597 stored results. Bar lengths share one scale. Pass chances use unrounded probabilities, so the displayed parts can differ slightly from their sum.](figures/ch13-project.png)

**Where did the probability go?** With 20 draws, about 22.3% of batches score at least 85% but below 90%. With 400 draws that share grows to 83.8%. This range contains the mean score of about 88.11%.

The law of large numbers explains why this matters. Write $\delta=0.90-q\approx0.01893$, a positive distance from the mean to the target. Every passing batch differs from $q$ by at least $\delta$. Thus

$$
P(A_n\ge0.90)\le P(|A_n-q|\ge\delta)\longrightarrow0.
$$

A sufficiently large batch is unlikely to pass under this model. The result describes a limit. Integer error cutoffs can make the pass probability jump upward at some individual batch sizes.

<!-- page -->

### Step 7. Check the simulation and make a recommendation

There are two sources of variation to keep separate. The batch size $n$ controls the spread of **one score**. The number of repetitions controls how precisely our simulation estimates **the chance of passing**.

For a fixed size let $\theta=P(A_n\ge0.90)$ and let $R=50{,}000$ count the simulated batches. Each pass indicator is one with probability $\theta$. Its variance is $\theta(1-\theta)$. The simulated pass fraction averages $R$ independent indicators, so its standard error is $\sqrt{\theta(1-\theta)/R}$.

```python
for size in sizes:
    prob = binom.cdf(size // 10, size, p)
    pass_se = np.sqrt(prob * (1 - prob) / repeats)
    gap = abs(batch_results[size] - prob)
    print(size, pass_se, gap)
    assert gap < 6 * pass_se
```

The final line is a rough software check. It flags a simulated result more than six simulation standard errors from its exact target. For 400 draws the simulation standard error is about 0.00153. The observed difference is about $|0.13534-0.13634|=0.00100$. All three checks pass.

### Reference decision

**Report the full collection score and the batch size alongside any pass result.** A 20-image pass is common under this resampling scheme even for a reader scoring $526/597\approx88.11\%$ on the source collection. For the specified experiment, the exact binomial calculation gives the pass chance directly.

The reader’s templates and its prediction for each image stayed fixed. Only the selected images changed. Retraining on different images would introduce another source of variation. Drawing without replacement would change the dependence between draws.

A sample from this list cannot show how well the reader handles new writers. To investigate that question, collect independent examples from the intended users and decide the evaluation rule before inspecting their scores.

> **Next stage.** Chapter 14 begins statistical inference. We will ask how a sample is selected, which population quantity it helps estimate and how much an estimate varies across samples.
