# Chapter 18 · Hypothesis testing and A/B tests

## 1. Why it matters in AI

You run a voice assistant. Yesterday your team replaced the part that turns sound into words. Today more commands work. Did the new recognizer help, or did people just ask easier questions today?

An **A/B test** runs two versions side by side. Here a lottery assigns each new user to the current version A or the candidate B. Score one first command per user. A success means the assistant takes the correct action within five seconds. An independent check uses the same rule for both versions. Timeouts count as failures.

Imagine this result from a preplanned experiment with invented data.

| Version | Users | Successes | Failures | Success rate |
|:---|---:|---:|---:|---:|
| A | 1,000 | 600 | 400 | 60% |
| B | 1,000 | 660 | 340 | 66% |

Subtract the percentages. B leads by **six percentage points**. Relative to A, the gain is $6/60=0.10$, or **10%**. The engineering team needs at least three percentage points to cover the extra computing cost.

A **hypothesis test** is a rule for deciding when data count as evidence against a specified claim. We will ask how often a gap this large in either direction would arise if the two versions had equal success probabilities. We will also ask how precisely the experiment measures the gain. These questions can lead to different decisions.

### A real example from recommendations

A **recommender system** selects and orders items for a person. In [*The Netflix Recommender System*](https://doi.org/10.1145/2843948) (2015), Carlos A. Gomez-Uribe and Neil Hunt describe how Netflix combines evaluation on stored data with A/B tests involving members. A ranking can look good on past viewing records. Showing that ranking can change what members watch next. An experiment lets us study that response.

> **Your goal.** Run a randomized comparison, calculate how surprising the result would be under no effect and write a decision that reflects both uncertainty and cost.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Count the outcomes a lottery can produce

A **random assignment** uses a known chance mechanism to choose which version each unit receives. A **unit** is an entity we assign, here a person. An **arm** is a group assigned to one version. Call A the control, our point of comparison, and B the treatment, the change we want to study.

For eight people, put their eight distinct names in a bag. Mix well, draw four different names for B without returning them and give A to the rest. Every set of four has the same chance. This is **complete randomization** with fixed group sizes.

How many possible sets are there? A list in draw order has eight choices for the first name, seven for the next, then six and five. Each set appears in $4\cdot3\cdot2\cdot1=24$ orders. Divide to remove those repeats.

$$
\frac{8\cdot7\cdot6\cdot5}{4\cdot3\cdot2\cdot1}
=\frac{1680}{24}=70.
$$

In general, write $N$ for the total number of distinct units and $m$ for the number chosen, with $0\le m\le N$. The number of unordered choices is

$$
\binom Nm=\frac{N!}{m!(N-m)!}.
$$

Here $N!$ means the product of integers from 1 to $N$, with $0!=1$. The notation on the left reads “$N$ choose $m$.” Each possible set in our lottery has probability $1/70$.

### Two different lotteries

**Random sampling** chooses the people who enter the study. **Random assignment** decides which version the enrolled people receive. The first helps us generalize to a population. The second helps us compare versions fairly within the study.

An experiment restricted to quiet rooms can randomize perfectly. That alone tells us little about how the recognizer will perform in a crowded station.

<!-- page -->

### 2.2 From one binary outcome to a count

A **binary outcome** has two possible values. Let $X_i$ be 1 for success and 0 for failure on trial $i$. Write $\Pr$ for probability. A **Bernoulli** model gives $\Pr(X_i=1)=p$ and $\Pr(X_i=0)=1-p$, where $p$ is a fixed success probability.

The **expectation** $E[X_i]$ is the probability-weighted average. The **variance** $\operatorname{Var}(X_i)$ is the expected squared distance from that average. Since $0^2=0$ and $1^2=1$, we have $X_i^2=X_i$.

$$
\begin{aligned}
E[X_i]&=0(1-p)+1p=p,\\
\operatorname{Var}(X_i)
&=E[X_i^2]-(E[X_i])^2\\
&=p-p^2=p(1-p).
\end{aligned}
$$

Suppose $n$ trials are **independent and identically distributed** (iid). The trials follow the same probability law and learning outcomes of some trials gives no information about the others at fixed $p$. The count $K=X_1+\cdots+X_n$ has a **binomial distribution**, written $K\sim\operatorname{Bin}(n,p)$.

For a count $k$ between 0 and $n$, each specific sequence with $k$ successes has probability $p^k(1-p)^{n-k}$. There are $\binom nk$ ways to choose the positions for the successes, so

$$
\Pr_p(K=k)=\binom nk p^k(1-p)^{n-k}.
$$

The subscript on $\Pr_p$ specifies the rate used for the calculation. Uppercase $K$ is random before we collect data. Lowercase $k$ is a value it can take.

### When the binomial model fits

Ten different people independently choose between two answers. If each chooses B with probability $1/2$, the number choosing B is binomial. In the eight-person lottery the number assigned B is always four. Drawing one name for B leaves one fewer place for the remaining people. Different questions call for different counting rules.

<!-- page -->

### 2.3 Measure the spread of an estimate

A **statistic** is a number computed from data. A statistic used to estimate a population quantity is an **estimator**. Its **standard error** (SE) is the standard deviation of its values across repetitions of the experiment. A standard deviation is the positive square root of a variance, or zero if there is no variation.

For $n$ iid Bernoulli trials write $\widehat P=K/n$ for the sample fraction. Expectations add, variances of independent variables add, and multiplying by $1/n$ multiplies the variance by $1/n^2$. Thus

$$
\begin{aligned}
E[\widehat P]&=\frac{np}{n}=p,\\
\operatorname{Var}(\widehat P)&=\frac{np(1-p)}{n^2}
=\frac{p(1-p)}{n},\\
\operatorname{SE}(\widehat P)&=\sqrt{\frac{p(1-p)}{n}}.
\end{aligned}
$$

For $p=0.60$ and $n=1000$ this is $\sqrt{0.24/1000}\approx0.01549$, or about 1.55 percentage points. Two independent estimates can both move, so we will need to account for variation in both arms.

### The same idea for measured times

For observations $x_1,\ldots,x_n$, write $\bar x$ for their average and $s$ for their sample standard deviation, with $n\ge2$.

$$
\bar x=\frac{1}{n}\sum_{i=1}^n x_i,\qquad
s=\sqrt{\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)^2}.
$$

The sum sign means add the indicated expression once per index $i$. For iid observations with finite variance, $s/\sqrt n$ estimates the SE of the average. The divisor $n-1$ in $s^2$ accounts for estimating the mean from the same data. Chapter 14 showed why it gives the correct average variance estimate.

<!-- page -->

### 2.4 Read a curve as a probability statement

A **reference distribution** describes how a statistic would vary under specified assumptions. One important reference is the standard normal, the bell-shaped distribution with mean 0 and variance 1. Write $Z\sim\mathcal N(0,1)$. Its **cumulative distribution function** (CDF) is $\Phi(x)=\Pr(Z\le x)$.

A **tail** is the region beyond a chosen value. Because the normal has no mass at a single point and is symmetric,

$$
\Pr(Z\ge x)=1-\Phi(x)=\Phi(-x).
$$

A **quantile** $z_q$ is the cutoff with $\Phi(z_q)=q$ for $0<q<1$. Here are reference values for the hand calculations. Displayed values are rounded.

| Cutoff $x$ | Area to left $\Phi(x)$ | Area to right $1-\Phi(x)$ |
|---:|---:|---:|
| 0 | 0.5000 | 0.5000 |
| 0.8416 | 0.8000 | 0.2000 |
| 1.6449 | 0.9500 | 0.0500 |
| 1.9600 | 0.9750 | 0.0250 |
| 2.7789 | 0.99727 | 0.00273 |

The **central limit theorem** from Chapter 13 explains why a large iid average, centered at its mean and divided by its SE, is approximately standard normal under finite, positive variance. For binary outcomes we need enough expected successes **and** failures. A large number of users can still leave very few errors.

### Where intervals enter

A **95% confidence interval** comes from a procedure designed to cover a fixed parameter in 95% of repeated experiments. Chapter 17 also gave an exact reference for a mean of iid normal measurements with unknown spread. For observations of mean $\mu$ and positive spread, the standardized mean $(\bar X-\mu)/(S/\sqrt n)$ using the random sample standard deviation $S$ follows **Student's $t$ distribution** with $n-1$ degrees of freedom, the number of independent pieces of information left for estimating spread. We will use its wider tails for a small sample of timing differences.

<!-- page -->

## 3. Intuition in plain English

### 3.1 Shuffle the names and keep the scores

Imagine a card game. Each person has a card with a result on the back. You deal four people to B and four to A, then turn over the cards. All four successes went to B. Was it a lucky deal?

For a moment assume **switching versions would change nobody's outcome**. Each result is then printed permanently on its card. We can replay the lottery many ways and see how often it produces a gap as large as the one we saw.

![The top deal gives B all four successes. The lower deal puts two successes in each arm. Each numbered person keeps the same outcome in both deals.](figures/ch18-shuffle.svg)

Count the deals. Out of 70 possible sets for B, just one gives B all four successes. One other deal gives A all four. If we agreed to flag a gap in either direction, the chance of such a complete split is $2/70\approx2.86\%$.

**What the game assumes.** We see each person under only one version. If the version changes someone's result, the back of that card could read differently in a new deal. Freezing the scores is a way to examine a specific claim about the world.

<!-- page -->

### 3.2 Decide what “as surprising” means

Ten independent judges each see two answers in random order. Each judge must choose one. Eight prefer B. Under the claim that each judge is equally likely to pick either answer, how often would a study favor B **at least this strongly**?

Write $K$ for the number choosing B. Eight qualifies. So do nine and ten. If we had instead promised to flag strong preferences in either direction, then zero, one and two would also qualify. Those counts are just as far from the center at five.

![For ten fair choices, the height of each bar is the probability of that count. The upper tail includes 8, 9 and 10. A two-sided distance rule adds 0, 1 and 2.](figures/ch18-tails.svg)

The **p-value** measures the probability of a result at least as extreme as ours under the claim being tested, with “extreme” defined by the question we chose. The upper tail has probability $56/1024\approx0.0547$. Including both tails gives $112/1024\approx0.1094$.

A team that always backs whichever answer won and then quotes just the winning tail has given itself two ways to win. The quoted number accounts for only one of them.

<!-- page -->

### 3.3 Set a smoke alarm before you need it

A smoke alarm compares a reading to a cutoff. Cooking can trigger it without a fire. A small fire can produce too little smoke to set it off. Raising the cutoff reduces false alarms and makes small fires easier to miss.

For an experiment, the **null hypothesis** is the claim we use to calibrate the alarm. The **alternative** describes the change we want to detect. Imagine a reading $Z$ with standard deviation 1. Under the null it follows a normal curve centered at 0. Under one specific alternative the center moves to 3. Ring the alarm for readings at or above 1.645.

![The shaded area above the cutoff under the null is the false alarm probability. The shaded area below it under the alternative is the probability of missing that change.](figures/ch18-errors.svg)

The Greek letter $\alpha$ (alpha) labels our planned false alarm limit. Here the false alarm probability is about 5%. The letter $\beta$ (beta) labels the miss probability at the chosen alternative, about 8.77%. The chance of detecting that change is called **power**, about 91.23%.

The picture shows two possible worlds for the same experiment. To read an area, first pick the curve. The area gives a chance of a particular alarm behavior assuming that curve. It cannot tell us which curve generated today's reading.

<!-- page -->

## 4. Formal definitions

### 4.1 Specify the comparison before seeing outcomes

A **potential outcome** is the result a unit would have under a particular assignment. For user $i$, let $Y_i(A)$ and $Y_i(B)$ be the two possible binary scores. Write $W_i=1$ if the lottery assigns B and $W_i=0$ if it assigns A. The observed score is

$$
Y_i=(1-W_i)Y_i(A)+W_iY_i(B).
$$

Put $W_i=0$ into the formula and the second term disappears. Put $W_i=1$ into it and the first disappears. We never need to observe both to estimate an average effect.

For a randomly drawn eligible user define the population rates $p_A=E[Y_i(A)]$ and $p_B=E[Y_i(B)]$. Our **estimand**, the quantity we want to learn, is

$$
\Delta=E[Y_i(B)-Y_i(A)]=p_B-p_A.
$$

The Greek capital delta denotes a difference. Positive $\Delta$ means B helps on average. For the particular $N$ people enrolled, the corresponding target is $\Delta_N=\sum_{i=1}^N[Y_i(B)-Y_i(A)]/N$. Random sampling connects the two targets.

### Assumptions for a causal interpretation

- **Randomization.** The lottery is independent of both potential outcomes. Each user has a positive chance of either assignment.
- **Consistency.** Each version and scoring rule is well defined. A user assigned a version receives the intervention as defined. We study assignment, so an unsuccessful attempt stays in the assigned arm.
- **No interference.** One person's result is unaffected by other users' assignments. A shared overloaded server can break this.
- **Observation.** Every assigned user has a consistently measured outcome. A lost log leaves an unknown result, unlike a recorded timeout.

Recruit users when their first eligible command arrives, before either version can affect who enters the denominator.

<!-- page -->

### 4.2 Choose the claim and its challenger

A **hypothesis** is a statement about the process generating the data. Write $H_0$ for the null and $H_1$ for the alternative. Let $\delta_0$ be a reference difference chosen in advance. The direction of the alternative determines the tail we use.

| Scientific question | $H_0$ | $H_1$ |
|:---|:---|:---|
| Any difference? | $\Delta=0$ | $\Delta\ne0$ |
| Gain above a threshold? | $\Delta\le\delta_0$ | $\Delta>\delta_0$ |
| Error reduction, using error as the outcome? | $\Delta\ge0$ | $\Delta<0$ |

A **two-sided** test seeks change in either direction. A **one-sided** test specifies a direction. A **simple null** specifies one distribution for the data. A **composite null** allows several. Equal binary rates leave the common rate unknown, so the first row is composite in our A/B model.

### Two meanings of no effect

The **sharp null** says $Y_i(B)=Y_i(A)$ for every enrolled person. It lets us fill in every unseen result for the card game. The **null of zero average effect** for those people says only $\Delta_N=0$.

| User | If A | If B | Change |
|:---|---:|---:|---:|
| 1 | 0 | 1 | $+1$ |
| 2 | 1 | 0 | $-1$ |

The average change is $(1-1)/2=0$. Both cards would change if turned over under the other version. So an average of zero allows the sharp null to be false.

We will use a randomization argument for the sharp null with a fixed set of users. Separately, we will use a model for independent users drawn from a population to test $p_A=p_B$. The same table of counts may appear in both arguments. The source of randomness matters.

<!-- page -->

### 4.3 Turn the comparison into a test

Let $D$ denote all random data collected according to the study plan, and $d$ the observed data. A **test statistic** $T(D)$ measures departure from the null. Write $t_{\rm obs}=T(d)$ for the observed value. First define $T$ so larger values are stronger evidence against $H_0$.

For a fully specified null let $D'$ be a fresh repetition under that null, following the same assignment, measurement and stopping rules. Define the **upper-tail p-value**

$$
p_{\rm test}(d)=\Pr_{H_0}\!\left(T(D')\ge t_{\rm obs}\right).
$$

The symbol $p_{\rm test}$ is different from a success probability such as $p_A$. Including ties matters for counts. For a lower-tail question use $-T$ in place of $T$. For a two-sided distance from a specified center $c_0$, use $|T-c_0|$. Other two-sided orderings are possible. State the one you use.

### From a number to a rule

Choose a **significance level** $0<\alpha<1$ before looking. We **reject** $H_0$ if $p_{\rm test}\le\alpha$ and **fail to reject** otherwise. The **rejection region** is the set of data sets that lead to rejection. A **critical value** is a cutoff on the test statistic marking that region.

A p-value is **valid** if, for every distribution allowed by $H_0$ and any threshold $0\le u\le1$,

$$
\Pr_{H_0}\big(p_{\rm test}(D)\le u\big)\le u.
$$

For a composite null, one valid construction takes the largest tail probability allowed by the null, or its least upper bound if no largest value is attained. Section 5 shows when a boundary gives that value. A large-sample approximation can miss this guarantee at finite sample sizes.

<!-- page -->

### 4.4 Account for both kinds of error

The decision is random before data arrive. Each row of this table assumes a particular data-generating process. Its two probabilities add to one.

| Truth | Reject $H_0$ | Fail to reject $H_0$ |
|:---|:---|:---|
| A null case | Type I error | Correct restraint |
| An alternative case | Detection | Type II error |

A **Type I error** rejects a true null. A **level-$\alpha$ test** has probability at most $\alpha$ of doing this for every null case. The largest such probability, or least upper bound, is the **size** of the test. A test with size below the nominal level is **conservative** at that level.

A **Type II error** misses a particular alternative. Write $\theta$ for a full specification of the process, such as $(p_A,p_B)=(0.60,0.65)$. At that alternative,

$$
\begin{aligned}
\beta(\theta)&=\Pr_\theta(\text{fail to reject }H_0),\\
\operatorname{power}(\theta)&=\Pr_\theta(\text{reject }H_0)=1-\beta(\theta).
\end{aligned}
$$

Power depends on the true effect, the spread, the sample sizes and the test. Asking for “80% power” requires saying **for what change**. For a given design, baseline and direction, the **minimum detectable effect** is the smallest change for which power reaches the chosen target. Smaller changes can still happen to be detected.

### Three different numbers

An **effect estimate** says how much the outcome changed in the sample. A **p-value** summarizes incompatibility with the specified null under the assumptions. A **practical threshold** is the change worth acting on, based on costs and benefits. We call a result **statistically significant** at the chosen level when the test rejects. That label gives no minimum useful gain.

<!-- page -->

### 4.5 Write the experiment plan

A **metric** is a numerical summary used to judge performance. The **primary metric** drives the main test. A **guardrail** tracks possible damage, such as slow responses or increased cost. A **fixed horizon** specifies in advance when the decision will be made.

Here is the plan for our opening data. Writing and saving a plan before seeing results is called **preregistration** when it is recorded in a way that makes later changes traceable.

| Item | Plan |
|:--------|:-------------------------|
| Eligibility | New user reaches the service with a first eligible command. |
| Assignment | Randomly choose 1,000 of 2,000 users for B. Give A to the remaining 1,000. |
| Primary metric | Fraction with a correct action within five seconds. Include timeouts as failures. |
| Target | Difference in population rates, B minus A, among eligible users. |
| Main test | Equal rates versus either direction, $\alpha=0.05$, using the large-sample rule derived below. |
| Timing | One analysis after every score is resolved. No early win declarations. |
| Decision | Require the lower end of a two-sided 95% interval to exceed 0.03 before switching on economic grounds. |
| Safety | Monitor harmful actions. Stop for safety if needed. Do not claim a planned efficacy result after an unplanned stop. |

The number 1,000 per arm is an illustrative budget. We will calculate the power it buys and plan a larger study for a specific change. The condition on the interval is a separate business rule. Detecting a difference from zero is easier than establishing a gain above three points.

### Protect the comparison

Keep a record of assignment, exposure, outcome and missing data for each randomized unit. An **intention-to-treat analysis** compares people as assigned, even if a fallback handled a command. Dropping fallbacks after assignment could remove the hardest cases from only one arm.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Why the difference in arm means measures a causal effect

Hold the $N$ people and both lists of potential outcomes fixed. Let $n_B$ be the number chosen for B and $n_A=N-n_B$ the number for A. Both are positive. Our estimator is the B mean minus the A mean,

$$
\widehat\Delta
=\frac{1}{n_B}\sum_{i=1}^N W_iY_i(B)
-\frac{1}{n_A}\sum_{i=1}^N(1-W_i)Y_i(A).
$$

The assignment indicators select which terms count. To give user $i$ a place in B, reserve that place and choose the other $n_B-1$ people from $N-1$.

$$
\begin{aligned}
E[W_i]&=\Pr(W_i=1)
=\frac{\binom{N-1}{n_B-1}}{\binom N{n_B}}\\
&=\frac{(N-1)!}{(n_B-1)!\,n_A!}
  \frac{n_B!\,n_A!}{N!}=\frac{n_B}{N}.
\end{aligned}
$$

It follows that $E[1-W_i]=1-n_B/N=n_A/N$. Take the expectation over the lottery. Fixed outcomes can be pulled outside the expectation.

$$
\begin{aligned}
E[\widehat\Delta]
&=\frac{1}{n_B}\sum_i\frac{n_B}{N}Y_i(B)
-\frac{1}{n_A}\sum_i\frac{n_A}{N}Y_i(A)\\
&=\frac1N\sum_i\big[Y_i(B)-Y_i(A)\big]=\Delta_N.
\end{aligned}
$$

The estimator is **unbiased** for the enrolled people's average effect. We used only linearity of expectation. In fact, the indicators depend on one another because every B place taken leaves fewer places for others.

If enrolled users are iid draws from our target population, averaging their $\Delta_N$ over possible samples gives $(1/N)\sum_i\Delta=\Delta$. Both the lottery and the recruitment process now enter the conclusion.

<!-- page -->

### 5.2 Recover a null distribution from the lottery

Under the sharp null, every user has a fixed outcome. Call the total number of successes $S$. Let $J$ count successes that land in B. The **randomization distribution** lists the probabilities of the statistics we get by repeating the assignment with the outcomes held fixed.

To obtain $J=j$ we must choose $j$ of the $S$ successful people and $n_B-j$ of the $N-S$ others. Each choice in the first group can go with each choice in the second. Multiply the counts, then divide by all possible B sets.

$$
\Pr_0(J=j)=
\frac{\binom Sj\binom{N-S}{n_B-j}}{\binom N{n_B}}.
$$

Here $\Pr_0$ means probability under the stated null. The count must satisfy $0\le j\le S$ and $0\le n_B-j\le N-S$. Solving both gives

$$
\max(0,n_B-(N-S))\le j\le\min(S,n_B).
$$

This distribution for sampling without replacement is called the **hypergeometric distribution**. Every assignment with $j$ successes in B leaves $S-j$ in A, so the difference is

$$
\begin{aligned}
d(j)&=\frac{j}{n_B}-\frac{S-j}{n_A}\\
&=j\left(\frac1{n_B}+\frac1{n_A}\right)-\frac S{n_A}.
\end{aligned}
$$

Each extra success in B increases the difference by the positive quantity in parentheses. Thus for an upper test with observed count $j_{\rm obs}$, add probabilities for $j\ge j_{\rm obs}$. For an absolute-gap test, add them for $|d(j)|\ge|d(j_{\rm obs})|$.

A **permutation test** rearranges labels to build a reference distribution. In our experiment it replays the actual randomization. If the lottery assigned separately within cities, we would have to rearrange labels within each city.

<!-- page -->

### 5.3 Why the same count appears in Fisher's exact test

Try a second experiment. Sample independent users from a population. Given the assignment, suppose the scores in both arms are independent Bernoulli trials with a common rate $0<p<1$ under $H_0$. The total $S$ is now random. We can condition on the observed total $S=s$ to remove the unknown rate.

For $J=j$ in B and $s-j$ successes in A, multiply the two binomial probabilities.

$$
\begin{aligned}
&\Pr_p(J=j,S=s)\\
&=\binom{n_B}{j}p^j(1-p)^{n_B-j}
 \binom{n_A}{s-j}p^{s-j}(1-p)^{n_A-s+j}\\
&=\binom{n_B}{j}\binom{n_A}{s-j}p^s(1-p)^{N-s}.
\end{aligned}
$$

All $N$ trials have the same success probability. Thus $\Pr_p(S=s)=\binom Ns p^s(1-p)^{N-s}$. Divide the joint probability by this total probability and cancel.

$$
\begin{aligned}
\Pr_p(J=j\mid S=s)
&=\frac{\binom{n_B}{j}\binom{n_A}{s-j}}{\binom Ns}\\
&=\frac{n_B!n_A!s!(N-s)!}
{j!(n_B-j)!(s-j)!(n_A-s+j)!N!}\\
&=\frac{\binom sj\binom{N-s}{n_B-j}}{\binom N{n_B}}.
\end{aligned}
$$

The last line follows by grouping $s!$ with $j!(s-j)!$ and $(N-s)!$ with the two remaining cell factorials. This is Section 5.2's distribution. At $p=0$ or $p=1$, every score is identical and there is only one possible table.

**Fisher's exact test** for a two-by-two table uses this conditional law. A common two-sided implementation adds probabilities of tables whose probability is at most that of the observed table. Here the **margins** are the row and column totals. With unequal margins this ordering can differ from absolute distance. The two agree in the symmetric card example.

<!-- page -->

### 5.4 Why including the observed outcome controls false alarms

Suppose a null statistic has $m$ possible values ordered from most to least extreme, $t_1>t_2>\cdots>t_m$. Combine all ties at the same value. Write $q_j=\Pr_0(T=t_j)$ and let $r_j$ be the p-value if we observe $t_j$. Then

$$
r_1=q_1,\qquad r_2=q_1+q_2,\qquad
r_j=\sum_{h=1}^j q_h.
$$

At a cutoff $u$, take the largest index $k$ with $r_k\le u$. If none exists, the rejection probability is zero. Otherwise the only values that reject are $t_1,\ldots,t_k$. Add their probabilities.

$$
\Pr_0(p_{\rm test}\le u)
=\sum_{j=1}^k q_j=r_k\le u.
$$

This proves validity for an exact finite reference distribution. If we omitted ties, the most extreme attainable result would get a p-value of zero even when it had a substantial chance. For example, a single fair coin toss would give a strictly-more-heads probability of zero whenever we observed heads.

### Conditioning and unknown parameters

Section 5.3 gives a valid conditional p-value at every possible total $s$. The law of total probability now gives the same bound for the overall experiment.

$$
\begin{aligned}
\Pr_p(p_{\rm test}\le u)
&=\sum_s \Pr_p(p_{\rm test}\le u\mid S=s)\Pr_p(S=s)\\
&\le \sum_s u\Pr_p(S=s)=u.
\end{aligned}
$$

There is another route when a parameter is unknown. If the reported tail is at least as large as the tail computed at every allowed parameter, then a reported value at most $u$ implies the true null tail is at most $u$. The rejection event can only get smaller. This explains the largest-tail construction in Section 4.3.

<!-- page -->

### 5.5 Derive an exact test for a preference rate

Let $\pi$ be the probability an independent judge chooses B. Assume no ties and $n$ iid judgments. We test $H_0:\pi\le\pi_0$ against $H_1:\pi>\pi_0$ using the count $K$ choosing B. Here $\pi_0$ is a fixed baseline such as $1/2$.

Why use the boundary $\pi_0$? Imagine one independent random number $U_i$ per judge, uniform between 0 and 1. Give B a vote when $U_i\le\pi$. That happens with probability $\pi$. Increasing $\pi$ with these same numbers can only add votes. It follows that the probability of $K\ge k$ can only increase with $\pi$.

Thus the largest allowed upper tail occurs at $\pi_0$. For observed $k$,

$$
p_{\rm test}=\Pr_{\pi_0}(K\ge k)
=\sum_{j=k}^n\binom nj\pi_0^j(1-\pi_0)^{n-j}.
$$

Choose the smallest integer cutoff $c$ for which this sum starting at $c$ is at most $\alpha$. If necessary set $c=n+1$ and never reject. The test rejects exactly when $K\ge c$.

### Compute power with the same rule

Keep $c$ fixed and change the generating probability to a particular $\pi_1>\pi_0$. Now

$$
\begin{aligned}
\beta(\pi_1)&=\sum_{j=0}^{c-1}\binom nj\pi_1^j(1-\pi_1)^{n-j},\\
1-\beta(\pi_1)&=\sum_{j=c}^{n}\binom nj\pi_1^j(1-\pi_1)^{n-j}.
\end{aligned}
$$

These are two parts of the same probability distribution. An **exact test** computes probabilities from the specified distribution without a large-sample approximation. Counts come in whole numbers, so an exact rule can have size well below 5% at a nominal 5% level.

<!-- page -->

### 5.6 Measure the false alarm and miss areas

Let $Z$ be a continuous statistic that follows $\mathcal N(0,1)$ under a simple null. Under a chosen alternative let $Z\sim\mathcal N(\lambda,1)$ with $\lambda>0$, a shift measured in standard deviations. Consider the rule “reject when $Z\ge c$.”

To spend exactly $\alpha$ on the upper tail, solve

$$
\begin{aligned}
\Pr_0(Z\ge c)&=\alpha,\\
1-\Phi(c)&=\alpha,\\
\Phi(c)&=1-\alpha,\\
c&=z_{1-\alpha}.
\end{aligned}
$$

Under the alternative $Z-\lambda$ is standard normal. A miss occurs to the left of the same cutoff.

$$
\begin{aligned}
\beta(\lambda)&=\Pr_\lambda(Z<c)\\
&=\Pr_\lambda(Z-\lambda<c-\lambda)=\Phi(c-\lambda),\\
1-\beta(\lambda)&=1-\Phi(c-\lambda)=\Phi(\lambda-c).
\end{aligned}
$$

For the smoke alarm, $\alpha=0.05$, $c=1.64485$ and $\lambda=3$. Subtract to get $c-\lambda=-1.35515$. A normal table gives $\beta\approx0.08769$ and power $1-0.08769=0.91231$.

### What a continuous null p-value looks like

Here $p_{\rm test}=1-\Phi(Z)$. For any $0<u<1$, the CDF increases strictly, so

$$
\begin{aligned}
\Pr_0(1-\Phi(Z)\le u)
&=\Pr_0(\Phi(Z)\ge1-u)\\
&=\Pr_0(Z\ge z_{1-u})=1-(1-u)=u.
\end{aligned}
$$

The p-value is uniform between 0 and 1 in this model. Section 5.4 explains why exact p-values based on a small number of counts can look very different.

<!-- page -->

### 5.7 Give both tails a chance

For a standard normal reference use the absolute value as the measure of extremeness. If the observed score is $z$ and $a=|z|$, the extreme outcomes are $Z\le-a$ and $Z\ge a$. These tails do not overlap except possibly at zero, a point of probability zero.

$$
\begin{aligned}
p_{\rm test}
&=\Pr_0(|Z|\ge a)\\
&=\Phi(-a)+1-\Phi(a)\\
&=2[1-\Phi(a)]=2\Phi(-a).
\end{aligned}
$$

To find the rejection rule, solve $2[1-\Phi(a)]\le\alpha$. Dividing by two gives $1-\Phi(a)\le\alpha/2$. Subtract 1 and multiply by $-1$, reversing the inequality. Then $\Phi(a)\ge1-\alpha/2$, so $a\ge z_{1-\alpha/2}$.

For $\alpha=0.05$ each tail receives 0.025. At $z=1.8$, the upper probability is about 0.03593. The two-sided result is $2(0.03593)=0.07186$. Which result answers our question depends on the plan.

### The price of choosing a side after seeing the answer

Suppose we inspect the sign and always take the smaller one-sided p-value. A nominal 5% test would now reject at $Z\ge z_{0.95}$ **or** $Z\le-z_{0.95}$. Under a standard normal null these events are disjoint.

$$
\Pr_0(\text{reject})=0.05+0.05=0.10.
$$

Doubling the observed upper tail for a positive score works here because the reference is symmetric and continuous. For a skewed count distribution write down the set of outcomes as extreme as the observed one and add their probabilities directly. In a discrete distribution even the center can have positive mass, so count it at most once.

<!-- page -->

### 5.8 Invert a test to recover an interval

Suppose $X_1,\ldots,X_n$ are iid normal measurements with unknown mean $\mu$ and known standard deviation $\sigma>0$. Under $H_0:\mu=\mu_0$ the sample mean $\bar X$ has mean $\mu_0$ and standard deviation $e=\sigma/\sqrt n$. Averages of independent normals are normal. Therefore $Z=(\bar X-\mu_0)/e$ is standard normal.

Let $c=z_{1-\alpha/2}$. For observed mean $\bar x$, the two-sided test fails to reject when

$$
\begin{aligned}
\left|\frac{\bar x-\mu_0}{e}\right|&<c,\\
-c&<(\bar x-\mu_0)/e<c,\\
-ce&<\bar x-\mu_0<ce,\\
-ce-\bar x&<-\mu_0<ce-\bar x,\\
\bar x-ce&<\mu_0<\bar x+ce.
\end{aligned}
$$

We used $e>0$ and reversed the order on multiplying by $-1$. The last line lists the candidate means retained by the tests. This is the confidence interval construction from Chapter 17. With the rule $p_{\rm test}\le\alpha$ we exclude exact endpoints. Closing them leaves coverage unchanged in this continuous model.

### Why the coverage follows

Let $C(D)$ be the set of candidate values whose tests fail to reject. The true value $\mu$ is absent exactly when its test rejects. Thus

$$
\Pr_\mu(\mu\in C(D))
=1-\Pr_\mu(\text{reject the true }\mu)\ge 1-\alpha
$$

for valid tests. This is called **test inversion**. The correspondence requires the same statistic, tail convention and error model on both sides. The common large-sample A/B test and interval below use different estimates of spread. Their decisions can disagree near a cutoff.

<!-- page -->

### 5.9 Find the spread of a difference in success rates

Return to the population model. Assume users are iid draws, the lottery gives fixed positive arm sizes, outcomes are observed for everyone and there is no interference. Conditional on the assignment, A and B contain different independent people. Within an arm $g$ (either A or B), each outcome has success probability $p_g$.

Let $K_g$ be the number of successes among the $n_g$ users in arm $g$, so $K_g\sim\operatorname{Bin}(n_g,p_g)$. Write $\widehat P_g=K_g/n_g$ and $\widehat\Delta=\widehat P_B-\widehat P_A$. Section 2.3 gives

$$
E[\widehat\Delta]=p_B-p_A=\Delta,\qquad
\operatorname{Var}(\widehat P_g)=\frac{p_g(1-p_g)}{n_g}.
$$

Why do variances add when we subtract? Put $U=\widehat P_B-p_B$ and $V=\widehat P_A-p_A$. Both have expectation zero. Independence gives $E[UV]=E[U]E[V]=0$.

$$
\begin{aligned}
\operatorname{Var}(\widehat\Delta)
&=E[(\widehat\Delta-\Delta)^2]\\
&=E[(U-V)^2]\\
&=E[U^2]-2E[UV]+E[V^2]\\
&=\frac{p_B(1-p_B)}{n_B}+\frac{p_A(1-p_A)}{n_A}.
\end{aligned}
$$

Taking the square root gives the SE of the estimated difference. The formula is unchanged across assignments with the same arm sizes under this sampling model.

### Where independence came from

The two potential outcomes **of one person** may be related. The two observed arms use **different people**. Scoring both versions on each of the same recordings changes the calculation. So does conditioning on all potential outcomes of a fixed set of enrolled users. The exact lottery argument in Section 5.2 needs neither independent assignment indicators nor a population model.

<!-- page -->

### 5.10 Estimate the spread under equal rates

Under $H_0:p_A=p_B=p$, insert the same probability into both terms.

$$
\begin{aligned}
\operatorname{Var}_0(\widehat\Delta)
&=\frac{p(1-p)}{n_B}+\frac{p(1-p)}{n_A}\\
&=p(1-p)\left(\frac1{n_B}+\frac1{n_A}\right).
\end{aligned}
$$

We do not know $p$. Pooling means combining the successes and observations from both arms. With observed counts $k_A,k_B$, we have $k=k_A+k_B$ successes and $N-k$ failures, where $N=n_A+n_B$.

Chapter 15 called the probability of the observed data, viewed as a function of $p$, the **likelihood**. Here every specific list of outcomes has likelihood

$$
p^{k_A}(1-p)^{n_A-k_A}p^{k_B}(1-p)^{n_B-k_B}
=p^k(1-p)^{N-k}.
$$

This is exactly the single-rate problem solved there. Its maximizing value is the combined success fraction, including the endpoints when all outcomes agree. In terms of the observed arm fractions $\hat p_g=k_g/n_g$,

$$
\hat p_{\rm pool}
=\frac{k_A+k_B}{n_A+n_B}
=\frac{n_A\hat p_A+n_B\hat p_B}{n_A+n_B}.
$$

This weighted average gives each user one vote. A plain average of the two rates gives the same answer for equal sizes, but can mislead when sizes differ. For example, 1 of 2 and 72 of 90 give a pooled $73/92\approx0.7935$ and an unweighted $(0.5+0.8)/2=0.65$.

Substitute the pooled fraction to estimate the null SE.

$$
\hat e_0=\sqrt{\hat p_{\rm pool}(1-\hat p_{\rm pool})
\left(\frac1{n_A}+\frac1{n_B}\right)}.
$$

<!-- page -->

### 5.11 Put the A/B gap on a standard scale

Set $\hat\Delta=\hat p_B-\hat p_A$. Under equal rates the expected gap is zero. Subtract that value and divide by the estimated null SE.

$$
z_{\rm obs}=\frac{\hat\Delta-0}{\hat e_0}
=\frac{\hat p_B-\hat p_A}
{\sqrt{\hat p_{\rm pool}(1-\hat p_{\rm pool})
(1/n_A+1/n_B)}}.
$$

This is the **pooled two-proportion $z$ test**. A score of 2 says the gap is two estimated null standard errors above zero. A negative score favors A for our success metric.

### Why a normal reference is reasonable

1. For a fixed $0<p<1$ and large arms, the central limit theorem makes each sample rate approximately normal. Assume both arms grow and neither arm shrinks to a vanishing fraction of the sample.
2. The rates are independent under our model. Their difference is approximately normal with mean zero under $H_0$ and variance from Section 5.10. With the true SE, standardizing therefore gives an approximately standard normal variable.
3. By the law of large numbers, the pooled fraction approaches $p$. The ratio of estimated to true SE is $\sqrt{\hat p_{\rm pool}(1-\hat p_{\rm pool})/[p(1-p)]}$, which approaches 1. Dividing the standardized score by a factor approaching 1 preserves the limiting reference distribution.

Use $2\Phi(-|z_{\rm obs}|)$ for a two-sided p-value. For an upper alternative $p_B>p_A$, the equal-rate reference gives the upper tail $1-\Phi(z_{\rm obs})$. The test is approximate.

**A check before calculating.** Examine $n_g\hat p_{\rm pool}$ and $n_g(1-\hat p_{\rm pool})$ in each arm. Ten or more in each cell is a common rough screen, with no guarantee. For very sparse counts, use the exact conditional law when appropriate. If every outcome agrees then $\hat e_0=0$ and the ratio is undefined. The conditional test has p-value 1.

<!-- page -->

### 5.12 Estimate the effect without assuming equality

To describe the range of plausible gains, allow different rates. Replace the two probabilities in Section 5.9 by their own estimates. This gives the **unpooled standard error**

$$
\hat e_1=\sqrt{\frac{\hat p_A(1-\hat p_A)}{n_A}
+\frac{\hat p_B(1-\hat p_B)}{n_B}}.
$$

With large independent arms and rates away from 0 and 1, the centered estimate divided by this SE is approximately standard normal. Put $c=z_{1-\alpha/2}$. Start with the central probability statement

$$
\Pr\!\left(-c\le\frac{\widehat\Delta-\Delta}{\widehat e_1}\le c\right)
\approx1-\alpha.
$$

Here $\widehat e_1$ denotes the random SE estimate before observation. At positive observed $\hat e_1$, the corresponding inequalities give

$$
\begin{aligned}
-c\hat e_1&\le\hat\Delta-\Delta\le c\hat e_1,\\
-c\hat e_1-\hat\Delta&\le-\Delta\le c\hat e_1-\hat\Delta,\\
\hat\Delta-c\hat e_1&\le\Delta\le\hat\Delta+c\hat e_1.
\end{aligned}
$$

This large-sample construction is a **Wald interval**. It can have poor coverage with small samples or rare events. A useful warning sign is an endpoint outside the possible difference range $[-1,1]$. Trimming endpoints cannot repair a poor approximation.

### A decision about cost

A lower endpoint above zero supports an improvement by this interval rule. A lower endpoint above 0.03 supports the stronger business requirement in Section 4.5. For a formal test of $\Delta=0.03$, simple pooling assumes the wrong difference. A large-sample Wald comparison would standardize $\hat\Delta-0.03$ by $\hat e_1$, with a tail chosen in advance.

<!-- page -->

### 5.13 Predict power before collecting data

Plan equal sizes $n_A=n_B=n$ and a two-sided level $\alpha$. Choose planning values $0<p_A<p_B<1$ with enough expected successes and failures for a normal approximation. Write $d=p_B-p_A$. Let $\bar p=(p_A+p_B)/2$ be the anticipated pooled rate. Define two constants

$$
s_0=\sqrt{2\bar p(1-\bar p)},\qquad
s_1=\sqrt{p_A(1-p_A)+p_B(1-p_B)}.
$$

The estimated pooled rate varies from study to study. For planning we approximate it by $\bar p$. Then the test uses a threshold $c\,s_0/\sqrt n$ on the absolute gap, with $c=z_{1-\alpha/2}$. Under the planned alternative, the gap has mean $d$ and SE $s_1/\sqrt n$ by Section 5.9.

To compute rejection to the right, subtract the true alternative mean $d$ and divide by the positive alternative SE.

$$
\begin{aligned}
\Pr_d\!\left(\widehat\Delta\ge\frac{cs_0}{\sqrt n}\right)
&=\Pr_d\!\left(
\frac{\widehat\Delta-d}{s_1/\sqrt n}
\ge\frac{cs_0/\sqrt n-d}{s_1/\sqrt n}\right)\\
&\approx 1-\Phi\!\left(\frac{cs_0-d\sqrt n}{s_1}\right).
\end{aligned}
$$

For rejection to the left, the boundary changes sign and we use the lower tail.

$$
\begin{aligned}
\Pr_d\!\left(\widehat\Delta\le-\frac{cs_0}{\sqrt n}\right)
&\approx\Phi\!\left(\frac{-cs_0/\sqrt n-d}{s_1/\sqrt n}\right)\\
&=\Phi\!\left(\frac{-cs_0-d\sqrt n}{s_1}\right).
\end{aligned}
$$

Here $\Pr_d$ uses the whole planned pair of rates. Add the two disjoint probabilities for **two-sided power**. The second term counts significant results in the wrong direction. If the purpose is a successful launch of B, report the first term separately and include any extra decision criteria.

<!-- page -->

### 5.14 Solve for the number of users per arm

Let $1-\beta_*$ be the desired power, such as 0.80. For planning a positive gain, require this much probability in the **right** rejection region alone. We still use the two-sided cutoff $c$. Ignoring the small left-tail contribution gives a slightly larger requirement within the planning approximation.

$$
\begin{aligned}
1-\Phi\!\left(\frac{cs_0-d\sqrt n}{s_1}\right)&\ge1-\beta_*,\\
\Phi\!\left(\frac{cs_0-d\sqrt n}{s_1}\right)&\le\beta_*,\\
\frac{cs_0-d\sqrt n}{s_1}&\le z_{\beta_*}=-z_{1-\beta_*},\\
cs_0-d\sqrt n&\le -z_{1-\beta_*}s_1,\\
d\sqrt n&\ge cs_0+z_{1-\beta_*}s_1,\\
\sqrt n&\ge\frac{cs_0+z_{1-\beta_*}s_1}{d}.
\end{aligned}
$$

We used the increasing normal CDF, its symmetry and positive $s_1,d$. For target power above one half, both sides are positive. Squaring and rounding up gives

$$
n=\left\lceil\left(\frac{cs_0+z_{1-\beta_*}s_1}{d}\right)^2\right\rceil
\quad\text{per arm}.
$$

The ceiling brackets mean the smallest whole number at least as large as the expression. The total for two arms is $2n$.

### Why small effects cost so much

If $s_0$ and $s_1$ stay nearly constant, halving $d$ doubles the required $\sqrt n$. Squaring gives about four times as many people. Unknown baselines, variable traffic, clustering and additional tests can all change the design. Check the planned analysis by simulation before relying on the formula.

<!-- page -->

### 5.15 Read a power curve

A **power curve** plots the probability of rejection as one design choice or population feature changes. Here the horizontal axis varies the number of users **in each arm**. Keep the A rate at 0.60 and the two-sided level at 0.05.

![Each curve adds both rejection tails from Section 5.13. The markers show sample sizes from Section 5.14 for 80% target power. Both assume one final analysis.](figures/ch18-power.svg)

For a five-point gain at 1,000 users per arm, power is about 0.637. Under that alternative the test would miss about $1-0.637=0.363$ of such changes. For a three-point gain the power falls to about 0.281 at the same budget.

Read horizontally from 80% to a curve and then down to see the sample size needed. The five-point curve crosses near 1,471 per arm. The three-point curve needs about 4,129 per arm. Section 6 works through the arithmetic.

**Power for which claim?** The three-point curve asks whether we can detect a change from zero when the true gain is three points. Establishing a gain **above** three points is a different goal. When the true gain is 0.03, the null $\Delta\le0.03$ holds. A valid level-$\alpha$ test rejects that null with probability at most $\alpha$.

<!-- page -->

### 5.16 Test two models on the same binary cases

Suppose two models classify the same independent images. Each image gives a **pair** of scores. Write 1 for correct and 0 for wrong. Let $q_{ab}$ be the population probability that A scores $a$ and B scores $b$, for $a,b$ equal to 0 or 1.

| Result | B wrong | B correct |
|:---|:---|:---|
| A wrong | $q_{00}$ | $q_{01}$ |
| A correct | $q_{10}$ | $q_{11}$ |

A pair is **discordant** if the scores differ. The probability of discordance is $q_{01}+q_{10}$. The difference in population accuracies is

$$
p_B-p_A=(q_{01}+q_{11})-(q_{10}+q_{11})=q_{01}-q_{10}.
$$

Thus equal accuracies mean $q_{01}=q_{10}$. Given a discordance, the probability B alone is correct becomes

$$
\frac{\Pr(\text{B alone correct})}{\Pr(\text{discordant})}
=\frac{q_{01}}{q_{01}+q_{10}}=\frac12
$$

when the denominator is positive. Assume pairs are iid. Conditional on which cases are discordant, their directions are independent fair choices under the null. Every set of $m$ discordances gives that same law. Therefore, given only their count $m$, the number $J$ won by B is $\operatorname{Bin}(m,1/2)$.

This is the **exact McNemar test**. For observed $j$ use the two-sided distance $|j-m/2|$ and include ties. If $m=0$ the only possible count is zero and the conditional p-value is 1.

**Which denominator?** If there are $n$ images, the estimated accuracy gain is $[j-(m-j)]/n=(2j-m)/n$. The $n-m$ agreements contribute zero to the numerator, yet they are still images on which the model will be used.

<!-- page -->

### 5.17 Test a mean saving with paired observations

Suppose the same job runs on both systems. Let $A_i,B_i$ be its two durations. Use $D_i=A_i-B_i$, so a positive difference means time saved by B. Each job yields one difference. Assume the $n\ge2$ differences are iid normal with mean $\mu_D$ and unknown standard deviation $\sigma_D>0$. Randomize run order and reset caches to avoid giving the second run a systematic advantage.

Let $\bar D$ be the sample mean and $S_D$ the sample standard deviation of the differences. To test $H_0:\mu_D=\mu_0$, first consider the statistic that would use known spread.

$$
Z=\frac{\bar D-\mu_0}{\sigma_D/\sqrt n}\sim\mathcal N(0,1).
$$

Chapter 17 derived two facts for this normal sample. The quantity $Q=(n-1)S_D^2/\sigma_D^2$ is the sum of squares of $n-1$ independent standard normals, and $Q$ is independent of $Z$. Dividing $Z$ by the square root of $Q/(n-1)$ defines a Student variable with $n-1$ degrees of freedom.

$$
\begin{aligned}
T&=\frac{Z}{\sqrt{Q/(n-1)}}\\
&=\frac{(\bar D-\mu_0)/(\sigma_D/\sqrt n)}
{\sqrt{S_D^2/\sigma_D^2}}\\
&=\frac{\bar D-\mu_0}{\sigma_D/\sqrt n}\frac{\sigma_D}{S_D}
=\frac{\bar D-\mu_0}{S_D/\sqrt n}.
\end{aligned}
$$

For an observed score $t$, the two-sided **paired $t$ test** gives $2[1-F_{n-1}(|t|)]$, where $F_\nu$ is the Student CDF with $\nu$ degrees of freedom. Inverting it as in Section 5.8 gives the paired interval $\bar d\pm t_{n-1,1-\alpha/2}\,s_D/\sqrt n$, using the corresponding Student quantile.

Pairing subtracts each job's shared difficulty. Inspect the **differences** for unusual values. With very few jobs a single stalled run can dominate both the mean and the estimated SE.

<!-- page -->

### 5.18 Account for multiple opportunities to reject

A **family** is a set of planned claims for which we want to limit the chance of any false rejection. That chance is the **family-wise error rate**. Imagine $m$ tests, with every null true. If the decisions are independent and each test has false alarm probability $\alpha$, multiply the probabilities of no alarm.

$$
\begin{aligned}
\Pr(\text{no alarms})&=(1-\alpha)^m,\\
\Pr(\text{at least one alarm})&=1-(1-\alpha)^m.
\end{aligned}
$$

For ten independent tests at 5%, this gives $1-0.95^{10}\approx0.4013$. Metrics on the same users usually depend on each other. We need a result that allows dependence.

### Divide a family error budget

Let $I$ be the set of indices of true nulls and $E_j$ the event of rejecting test $j$. The probability of a union is at most the sum of the probabilities because the sum counts overlaps more than once. This is the **union bound**. Give each of $m$ valid tests a cutoff $\alpha/m$.

$$
\begin{aligned}
\Pr(\text{any false rejection})
&=\Pr\!\left(\bigcup_{j\in I} E_j\right)\\
&\le\sum_{j\in I}\Pr(E_j)
\le\sum_{j\in I}\frac{\alpha}{m}
=|I|\frac{\alpha}{m}\le\alpha .
\end{aligned}
$$

The notation $|I|$ counts the true nulls. The **Bonferroni correction** uses this argument. Equivalently compare each adjusted p-value $\min(1,m p_{\rm test})$ to $\alpha$. The cap keeps the adjusted result at most one.

For ten planned metrics use $0.05/10=0.005$ per metric. The guarantee requires valid individual tests. With approximate normal p-values it too is approximate. Smaller cutoffs also make real effects harder to detect.

<!-- page -->

### 5.19 Treat the stopping rule as part of the experiment

A **look** is an opportunity to use the data so far to make a decision. Imagine looking at the same metric after each batch and stopping whenever the ordinary p-value is small enough. This is a form of **optional stopping**.

Consider two planned batch sizes. Imagine generating all data even if we would have stopped earlier. Let $E_1$ mean the first look crosses its threshold and $E_2$ mean the final look crosses its threshold. We reject early or we reach the end and reject there. These paths are disjoint.

$$
\begin{aligned}
\Pr(\text{reject})
&=\Pr(E_1)+\Pr(E_1^c\cap E_2)\\
&=\Pr(E_1)+\Pr(E_2)-\Pr(E_1\cap E_2)\\
&=\Pr(E_2)+\Pr(E_1\cap E_2^c).
\end{aligned}
$$

The superscript $c$ means the event does not occur. The last term is the probability of an early alarm that would have disappeared by the end. If the final look already spends the whole 5% and that term is positive, the procedure exceeds 5%.

### Why repeated looks are related

Let $X_1,X_2$ be independent counts in two fresh batches. The first cumulative count is $X_1$ and the second is $X_1+X_2$. Their covariance, the average product of centered values, is

$$
\begin{aligned}
\operatorname{Cov}(X_1,X_1+X_2)
&=\operatorname{Var}(X_1)+\operatorname{Cov}(X_1,X_2)\\
&=\operatorname{Var}(X_1)+0.
\end{aligned}
$$

When the first count varies, the cumulative counts are dependent. Multiplying independent no-alarm probabilities is unjustified. One simple plan is to allocate 0.01 to the early look and 0.04 to the final look. Their sum is 0.05, so the union bound applies with valid fixed-look tests. The mini project measures how much power different schedules buy.

<!-- page -->

### 5.20 Compute a p-value by random reassignment

Enumerating all sets of 1,000 out of 2,000 users would be impractical. Under the sharp null, generate $B$ fresh independent assignments from the original lottery. In this subsection $B$ in math denotes a **number of draws**. Each draw preserves the planned arm sizes.

Let $T_0$ be the observed absolute gap and $T_b$ the absolute gap at redraw $b$. Let $C$ count the redraws with $T_b\ge T_0$. Conditional on the scores and original assignment, the chance of a hit in one fresh draw is the exact randomization tail $p_*$. Thus $C\sim\operatorname{Bin}(B,p_*)$ and

$$
E[C/B]=p_*,\qquad
\operatorname{SE}(C/B)=\sqrt{p_*(1-p_*)/B}.
$$

This describes numerical precision. For a **Monte Carlo test**, a test based on random simulation, treat the original draw as one of the possible assignments and use

$$
p_{\rm MC}=\frac{1+C}{B+1}.
$$

### Where the extra one comes from

Under the sharp null the original assignment and the $B$ new ones all come from the same lottery. Their labels can be swapped without changing the joint distribution. This property is called **exchangeability**. Rank the $B+1$ statistics from largest to smallest, breaking any ties by a fair lottery for a moment.

The original has equal chance of each rank. For cutoff $u$ there are $\lfloor u(B+1)\rfloor$ ranks at most $u(B+1)$, where the floor rounds down. The rejection probability is therefore at most $u(B+1)/(B+1)=u$. Counting every tie as at least as extreme gives the original the last rank in its tied group. This can only decrease the rejection probability.

That last rank is exactly $1+C$. Even zero hits among 999 fresh assignments gives $1/1000$, a useful reminder of limited resolution. Choose the number of draws before looking. Enumerating the complete set once already includes the observed assignment and needs no extra one.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Did eight judges settle the question?

Use the ten independent forced choices from Section 3.2. Before collecting votes we chose $H_0:\pi\le1/2$ versus $H_1:\pi>1/2$ at $\alpha=0.05$. Here $\pi$ is the chance of a B vote. At the boundary all $2^{10}=1024$ ordered vote sequences are equally probable.

**Step 1. Count the upper tail.** Eight B votes leave two A votes. Choose those two positions. Nine B votes leave one A position. Ten leave none.

$$
\begin{aligned}
\binom{10}{8}&=\frac{10\cdot9}{2\cdot1}=45,\\
\binom{10}{9}&=10,\qquad \binom{10}{10}=1,\\
\Pr_{1/2}(K\ge8)&=\frac{45+10+1}{1024}=0.0546875.
\end{aligned}
$$

This exceeds 0.05. We fail to reject. A two-sided test based on distance from five would give $2(56)/1024=0.109375$ by symmetry.

**Step 2. Find the actual rule.** Nine votes would give $(10+1)/1024=0.0107422$. Since eight do not suffice, the smallest rejecting count is nine. The test has size about 1.07%. There is no integer cutoff between eight and nine.

**Step 3. Test the rule in a world where B is popular.** Suppose $\pi=0.80$. Keep the nine-vote cutoff.

$$
\begin{aligned}
\Pr_{0.8}(K\ge9)
&=10(0.8)^9(0.2)+(0.8)^{10}\\
&=0.268435456+0.1073741824\\
&=0.3758096384.
\end{aligned}
$$

Even here the chance of missing the change is $1-0.37581\approx0.62419$. The failure to reject after eight votes gives little reason to declare a tie.

<!-- page -->

### Example 2 · Easy · Audit a suspicious split

An assignment service is supposed to flip an independent fair coin for every new user. Before examining outcomes, you check the first 16 complete assignment records. Fourteen say B and two say A. You planned to flag an imbalance in **either** direction at level 0.01.

A discrepancy between the planned and observed proportions of assigned users is called a **sample ratio mismatch** when it is too large to explain comfortably by the intended lottery. It can signal a recording or assignment problem.

**Step 1. Choose the reference.** Under the intended coin rule, the B count $K$ follows $\operatorname{Bin}(16,1/2)$. The expected count is $16/2=8$. The observed distance is $|14-8|=6$.

**Step 2. Identify all qualifying counts.** Solve $|K-8|\ge6$. Either $K-8\le-6$, which gives $K\le2$, or $K-8\ge6$, which gives $K\ge14$. The fair model makes the two tails equal.

**Step 3. Count the smaller numbers.** There is one way to get zero B labels, 16 ways to get one and $16\cdot15/2=120$ ways to get two. Each full label sequence has probability $1/2^{16}$.

$$
\begin{aligned}
p_{\rm test}
&=2\frac{\binom{16}{0}+\binom{16}{1}+\binom{16}{2}}{2^{16}}\\
&=2\frac{1+16+120}{65{,}536}
=\frac{274}{65{,}536}\approx0.00418.
\end{aligned}
$$

**Step 4. Act on the right problem.** Flag the split for investigation. Check the original assignment records against the analysis table for duplicate IDs, lost records and filters applied only to one arm. This test tells us nothing about which version performs better.

Had the service promised **exactly** eight per arm in these 16 people, a 14-to-2 split would have probability zero under that plan. Always check which lottery ran.

<!-- page -->

### Example 3 · Medium · Count every randomized deal

Return to the eight people from Figure 1. Four succeeded and four failed. Four were assigned B, with all four successes in B. Test the sharp null of no change for anyone. Use the absolute gap in success rates and $\alpha=0.05$.

**Step 1. Write the difference as a function of one count.** If B receives $j$ successful people, A gets $4-j$. Both denominators are four.

$$
d(j)=\frac j4-\frac{4-j}4=\frac{2j-4}4=\frac j2-1.
$$

**Step 2. Count assignments.** From the four successes choose $j$, then choose $4-j$ of the four failures. Multiply. Each of the 70 sets has probability $1/70$.

| $j$ | Successful choices | Failure choices | Sets | $d(j)$ |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | $-1$ |
| 1 | 4 | 4 | 16 | $-0.5$ |
| 2 | 6 | 6 | 36 | 0 |
| 3 | 4 | 4 | 16 | $0.5$ |
| 4 | 1 | 1 | 1 | 1 |

Check the total $1+16+36+16+1=70$. Every allocation is accounted for.

**Step 3. Select the tail.** We observed $j=4$, so $|d(4)|=1$. Only the first and last rows meet $|d(j)|\ge1$.

$$
p_{\rm test}=\frac{1+1}{70}=\frac1{35}\approx0.02857.
$$

We reject the sharp null. The data give evidence against frozen outcomes under this assignment plan.

**Step 4. Change one detail.** If B had received three successes and A one, the observed gap would be $0.5$. Four rows qualify. We get $(1+16+16+1)/70=34/70\approx0.486$. With very small groups, a single swap of a success and a failure can change the evidence dramatically.

<!-- page -->

### Example 4 · Medium · Score two classifiers on the same images

Two fixed models label the same 100 independently sampled images. Human reviewers establish the correct label without seeing either prediction. A correct label scores 1. Use a two-sided 5% test of equal population accuracies.

| Image outcome | B wrong | B correct | Total |
|:---|---:|---:|---:|
| A wrong | 8 | 10 | 18 |
| A correct | 2 | 80 | 82 |
| Total | 10 | 90 | 100 |

**Step 1. Estimate the gain.** A is correct on $2+80=82$ images and B on $10+80=90$. The difference is

$$
\frac{90-82}{100}=\frac{10-2}{100}=0.08.
$$

B leads by eight percentage points. Both models succeeded on 80 of the same cases. That information would disappear from two separate lists of totals.

**Step 2. Isolate the direction of disagreement.** On $10+2=12$ images exactly one system is correct. Under equality, B's wins among those disagreements have the distribution $\operatorname{Bin}(12,1/2)$. B won ten. The distance from six is four, so the two-sided tail includes counts at least ten or at most two.

**Step 3. Compute the exact probability.**

$$
\begin{aligned}
p_{\rm test}
&=2\frac{\binom{12}{0}+\binom{12}{1}+\binom{12}{2}}{2^{12}}\\
&=2\frac{1+12+12\cdot11/2}{4096}\\
&=\frac{158}{4096}\approx0.03857.
\end{aligned}
$$

Reject equal accuracies at 5%. The measured gain is eight points on all images. The fraction $10/12$ answers a narrower question about the cases where the systems differ.

**Check the unit.** If the 100 images were consecutive frames from one video, the assumption of independent images would be doubtful. More separate videos would help us learn how the comparison travels to new footage.

<!-- page -->

### Example 5 · Medium · Measure a time saving

Five independent jobs run on two inference engines, programs that execute a trained model. Randomize order within job. Assume iid Gaussian savings with unknown spread. Test a zero mean saving against either direction at 5%.

| Milliseconds | Job 1 | Job 2 | Job 3 | Job 4 | Job 5 |
|:---|---:|---:|---:|---:|---:|
| A | 21 | 53 | 13 | 32 | 46 |
| B | 17 | 52 | 10 | 27 | 44 |
| $D=A-B$ | 4 | 1 | 3 | 5 | 2 |

**Step 1. Center the differences.** Their average is $(4+1+3+5+2)/5=15/5=3$. Subtracting three gives $1,-2,0,2,-1$.

**Step 2. Estimate the spread.** Square and add, then divide by four degrees of freedom.

$$
s_D^2=\frac{1+4+0+4+1}{5-1}=\frac{10}{4}=2.5,\qquad
\hat e=\sqrt{2.5/5}=\sqrt{0.5}\approx0.7071.
$$

**Step 3. Compare to the reference.** The observed statistic is

$$
t=\frac{3-0}{\sqrt{0.5}}\approx4.2426.
$$

From a Student table, $t_{4,0.975}\approx2.7764$. The absolute statistic is larger, so we reject. A finer table or the library in Section 7 gives $2[1-F_4(4.2426)]\approx0.01324$.

**Step 4. Put milliseconds back.** The 95% margin is $2.7764\sqrt{0.5}\approx1.9632$. The interval is

$$
[3-1.9632,\ 3+1.9632]=[1.0368,\ 4.9632]\text{ ms}.
$$

All five measured jobs ran faster on B. The inference concerns a **mean** saving in the specified job population. It does not promise that every future job will run faster. The Gaussian assumption matters with only five differences.

<!-- page -->

### Example 6 · Hard · Decide whether to switch recognizers

Use the planned two-sided test and cost rule from Section 4.5. A achieved 600 successes out of 1,000 and B achieved 660 out of 1,000.

**Step 1. Estimate the effect.** We get $\hat p_A=0.60$, $\hat p_B=0.66$ and $\hat\Delta=0.66-0.60=0.06$. Under equality the estimated common rate is $(600+660)/(1000+1000)=1260/2000=0.63$. Each arm has expected counts of 630 successes and 370 failures under this fitted null.

**Step 2. Standardize under equality.**

$$
\begin{aligned}
\hat e_0&=\sqrt{0.63(0.37)(1/1000+1/1000)}\\
&=\sqrt{0.2331(0.002)}=\sqrt{0.0004662}\approx0.021592,\\
z_{\rm obs}&=0.06/0.021592\approx2.779.
\end{aligned}
$$

The upper area from the normal table is about 0.00273. Doubling it gives a two-sided p-value of roughly 0.00546. Reject equality at 5%.

**Step 3. Estimate uncertainty about the gain.** Now let each rate contribute its own variance.

$$
\begin{aligned}
\hat e_1&=\sqrt{\frac{0.60(0.40)+0.66(0.34)}{1000}}\\
&=\sqrt{(0.24+0.2244)/1000}\approx0.021550,\\
1.96\hat e_1&\approx0.04224,\\
0.06\pm0.04224&\quad\Longrightarrow\quad [0.01776,\ 0.10224].
\end{aligned}
$$

**Step 4. Make the promised decision.** The lower bound is about 1.78 points, below the three-point cost threshold.

> **To the product team.** B completed six more commands per hundred users in the trial. The approximate 95% interval runs from a 1.78-point gain to a 10.22-point gain. We have evidence of improvement, but the gain could be too small to cover the cost. Keep A under the agreed rule.

<!-- page -->

### Example 7 · Hard · Plan a fresh experiment

Plan a new two-sided test of equal rates at 5%. Ask for 80% power at $p_A=0.60$, $p_B=0.65$. A five-point gain is the change we wish to **detect against zero**. Use $c=1.959964$ and $z_{0.80}=0.841621$.

**Step 1. Calculate the two scales.** The planned difference is $d=0.65-0.60=0.05$. The average rate is $(0.60+0.65)/2=0.625$.

$$
\begin{aligned}
s_0&=\sqrt{2(0.625)(0.375)}=\sqrt{0.46875}\approx0.684653,\\
s_1&=\sqrt{0.60(0.40)+0.65(0.35)}\\
&=\sqrt{0.24+0.2275}=\sqrt{0.4675}\approx0.683740.
\end{aligned}
$$

**Step 2. Put the cutoff below the alternative's 20th percentile.** Apply Section 5.14.

$$
\begin{aligned}
\sqrt n&\ge\frac{1.959964(0.684653)+0.841621(0.683740)}{0.05}\\
&\approx\frac{1.341896+0.575450}{0.05}=38.34692.
\end{aligned}
$$

Squaring gives about $1470.49$. Round up to **1,471 users per arm**, or 2,942 in total.

**Step 3. Check the power.** With $\sqrt{1471}\approx38.3536$, the upper boundary on the alternative's standard scale is

$$
\frac{1.341896-0.05(38.3536)}{0.683740}\approx-0.8421.
$$

The upper probability is $\Phi(0.8421)\approx0.80014$. The other tail adds less than 0.000001. This checks the planning approximation.

**Step 4. Price a smaller gain.** For B at 0.63, $\bar p=0.615$, $s_0=\sqrt{0.47355}$ and $s_1=\sqrt{0.4731}$. Substituting gives $[(1.348749+0.578886)/0.03]^2\approx4128.64$. Allow **4,129 per arm**, or 8,258 in total.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Build the vote distribution one judge at a time

Run the blocks in order or use the companion Python file. Install the libraries with `python -m pip install numpy scipy`. These results use Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. We start with NumPy and Python's standard library. SciPy checks begin in Section 7.10.

Before anyone votes, the probability of zero B votes is 1. Suppose `mass[j]` is the probability of $j$ B votes so far. The next judge gives a vote to A with probability $1-p$, keeping $j$ unchanged, or to B with probability $p$, increasing $j$ by one. Split each old probability between these two destinations and add the contributions.

```python
import numpy as np

def binom_probs(n, p):
    mass = np.array([1.0])
    for _ in range(n):
        nxt = np.zeros(len(mass) + 1)
        nxt[:-1] += (1-p) * mass
        nxt[1:] += p * mass
        mass = nxt
    return mass

fair = binom_probs(10, 0.5)
print("Sequence counts", fair * 1024)
print("Upper, two tails", fair[8:].sum(), 2*fair[:3].sum())
print("Assignment audit", 2*binom_probs(16, 0.5)[:3].sum())
print("Paired images", 2*binom_probs(12, 0.5)[:3].sum())
assert np.isclose(fair.sum(), 1)
```

The slice `[:-1]` selects all positions except the last. The slice `[1:]` selects all except the first. For a fair vote the first update makes $[0.5,0.5]$. The next combines $[0.25,0.25,0]$ and $[0,0.25,0.25]$ into $[0.25,0.5,0.25]$. The central count can happen in two orders.

At ten votes the numbers of sequences are $1,10,45,120,210,252,210,120,45,10,1$. We get **0.0546875** and **0.109375** for the two questions in Example 1. The assignment audit gives 0.004181 and the paired images give 0.038574. The symmetric small tails here are disjoint, so it is safe to double one of them.

<!-- page -->

### 7.2 Run the decision rule in two populations

We need the probability of at least $k$ votes for every $k$. Reverse the array, compute running sums, then reverse the sums back. Now entry $k$ contains the mass from $k$ through ten. Look for the first index with mass at most 0.05. We know one exists here from Example 1.

```python
def estimate(flags):
    fraction = np.mean(flags)
    se = np.sqrt(fraction * (1-fraction) / len(flags))
    return fraction, se

tails = np.cumsum(fair[::-1])[::-1]
cutoff = np.flatnonzero(tails <= 0.05)[0]
print("Cutoff", cutoff)
R = 200_000
votes_rng = np.random.default_rng(1801)
for prob in [0.5, 0.8]:
    votes = votes_rng.random((R, 10)) < prob
    votes_for_b = votes.sum(axis=1)
    truth = binom_probs(10, prob)[cutoff:].sum()
    print("Preference", prob, truth,
          estimate(votes_for_b >= cutoff))
```

A **seed** is a starting value for a reproducible sequence of simulated draws. The generator makes a rectangular array with `R` rows and ten columns. Each number is uniform between 0 and 1. Comparing to `prob` gives a B vote with that probability. Summing across columns with `axis=1` counts B votes for each study.

The cutoff is nine. Each study now gives a binary rejection indicator. Its average estimates the rejection rate $r$. Using Section 2.3 with $R$ independent studies, its estimated **simulation SE** is $\sqrt{\hat r(1-\hat r)/R}$. This describes numerical variation across simulation runs.

| True B preference | Exact rejection rate | Simulated | Simulation SE |
|---:|---:|---:|---:|
| 0.50 | 0.010742 | 0.011100 | 0.000234 |
| 0.80 | 0.375810 | 0.375710 | 0.001083 |

The first row checks the false alarm probability. The second checks power. Both simulated fractions are within two simulation SEs of their targets. Sampling can occasionally produce a larger discrepancy even with a correct program.

<!-- page -->

### 7.3 Enumerate the assignments in the card game

Represent the eight people by positions 0 through 7. The first four succeeded. Each possible set of four indices for B identifies one complete assignment. Python's `combinations` visits each set once, which saves us from listing the $4!$ orders of the same four people.

```python
from itertools import combinations

cards = np.array([1, 1, 1, 1, 0, 0, 0, 0])

def count_deals(scores):
    counts = []
    for ids in combinations(range(len(scores)), 4):
        counts.append(scores[list(ids)].sum())
    return np.array(counts)

in_b = count_deals(cards)
gaps = in_b/4 - (cards.sum() - in_b)/4
deal_p = np.mean(np.abs(gaps) >= 1)
print("Assignments", len(gaps), np.bincount(in_b))
print("Absolute tail", deal_p)
print("Half gap", np.mean(np.abs(gaps) >= 0.5))
```

The expression `scores[list(ids)]` retrieves the outcomes at the selected positions. Even if all four numbers are identical, their positions still belong to different people. Selecting positions correctly weights the 70 possible assignments.

The total number of successes is always four. Subtracting `in_b` from that total gives the number in A for each of the 70 trials. The command `np.bincount` counts how often each nonnegative integer occurs.

| B successes | 0 | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|---:|
| Number of deals | 1 | 16 | 36 | 16 | 1 |

The comparison `np.abs(gaps) >= 1` creates 70 true or false entries. A mean treats true as one and false as zero, giving $2/70=0.0285714$. At a half-point gap on the zero-to-one scale the tail is $34/70=0.4857143$.

**Try a tempting mistake.** If you assigned equal weight to the five columns, you would obtain $2/5=0.4$ for the first question. That would make the single extreme deal as likely as the 36 balanced deals.

<!-- page -->

### 7.4 Approximate the same tail by simulation

Use the exact answer to audit a random shuffle. Each redraw permutes the eight positions, assigns the first four to B and the rest to A. Every four-person set for B occurs in $4!4!$ of the $8!$ complete orders, so the induced assignment is uniform.

```python
shuffle_rng = np.random.default_rng(1802)
draws = 99_999
hits = 0
for _ in range(draws):
    shuffled = shuffle_rng.permutation(cards)
    gap = shuffled[:4].mean() - shuffled[4:].mean()
    hits += int(abs(gap) >= 1)
mc_p = (hits + 1) / (draws + 1)
mc_se = np.sqrt(deal_p * (1-deal_p) / draws)
print("Shuffles", hits, hits/draws, mc_p, mc_se)
```

One permutation has no repeated person. Separate permutations are independent draws, so two different trials can draw the same allocation. This distinction explains why the binomial calculation in Section 5.20 applies to the hit count.

We got **2,892 hits**. The estimated tail is $2892/99999\approx0.0289203$. The Monte Carlo test includes the original assignment and gives

$$
\frac{2892+1}{99999+1}=\frac{2893}{100000}=0.02893.
$$

The known exact probability is $1/35$. The simulation SE for the raw hit fraction is

$$
\sqrt{\frac{(1/35)(34/35)}{99999}}\approx0.000527.
$$

The raw discrepancy of about $0.000349$ is less than one SE. Enumerating 70 assignments is cheaper in this case. We practiced the randomized computation here because we can tell whether it works.

### What gets shuffled?

A bootstrap from Chapter 17 might sample the same user twice and omit another. In this sharp-null experiment, **all eight users stay**. Only the arm labels change, according to the original assignment plan. Resampling separately within the two observed arms would keep their large observed difference at the center of the resamples.

<!-- page -->

### 7.5 Simulate the paired time test from standard normals

Our observed statistic divides a mean difference by its estimated SE. Under a zero mean and positive Gaussian spread, each difference is a standard normal times the same positive constant. Multiplying all entries by that constant scales both mean and SE equally. The scale cancels in their ratio, so we can simulate standard normals directly.

```python
a_time = np.array([21, 53, 13, 32, 46])
b_time = np.array([17, 52, 10, 27, 44])

def mean_score(x):
    means = x.mean(axis=-1)
    residuals = x - np.expand_dims(means, -1)
    n = x.shape[-1]
    spread2 = (residuals**2).sum(axis=-1) / (n-1)
    return means / np.sqrt(spread2/n)

observed_t = mean_score(a_time - b_time)
time_rng = np.random.default_rng(1803)
null_times = time_rng.standard_normal((R, 5))
null_t = mean_score(null_times)
print("Time", observed_t,
      estimate(np.abs(null_t) >= abs(observed_t)))
```

The last axis, `axis=-1`, contains the five jobs. For a matrix with 200,000 rows the means have shape `(200000,)`. The command `expand_dims` adds a length-one dimension so each mean is subtracted from all five entries of its own row. For one list of five entries, the same code subtracts a single common mean. We assume nonzero sample spread.

The observed statistic is $4.24264$. We generated 200,000 null studies and counted the fraction with equally large or larger absolute scores. The result was **0.01301**, with simulation SE about **0.000253**. Section 7.10 will compute the same reference tail directly from the Student distribution.

### A useful diagnostic

The numerator of the simulated score is close to zero on average. In a few samples the five values also happen to lie close to each other, producing a very small denominator. Those rows explain why judging a small-sample score against a standard normal curve can make a result look too surprising.

<!-- page -->

### 7.6 Program the two-arm calculation

Use counts `ka` and `kb` from 0 to their respective positive arm sizes `na` and `nb`. The function works with one experiment or equal-length arrays of experiments. It returns the gap, its SE under equal rates, its SE allowing different rates and the signed test statistic. We take the 97.5th percentile from the standard normal table with extra digits.

```python
def ab_score(ka, na, kb, nb):
    pa, pb = ka/na, kb/nb
    gap = pb - pa
    pool = (ka + kb) / (na + nb)
    null_se = np.sqrt(pool*(1-pool)*(1/na + 1/nb))
    se = np.sqrt(pa*(1-pa)/na + pb*(1-pb)/nb)
    z = np.divide(gap, null_se, out=np.zeros_like(null_se),
                  where=null_se > 0)
    return gap, null_se, se, z

zcrit = 1.959963984540054
diff, e0, e1, score = ab_score(600, 1000, 660, 1000)
interval = diff + np.array([-1, 1]) * zcrit * e1
print("Assistant", diff, e0, e1, score, interval)
print("Test and cost rule", abs(score) >= zcrit,
      interval[0] > 0.03)
```

The `out` argument initializes the output to zeros. The `where` argument performs division only where the denominator is positive. When every score agrees, we store zero as a convention for no evidence of a difference. A zero-width Wald interval in such a case is unreliable. Switch to an appropriate sparse-data method.

The opening data give

| Output | Result |
|:---|---:|
| Observed gain | 0.060000 |
| Estimated SE under equality | 0.021592 |
| Estimated SE allowing different rates | 0.021550 |
| Standardized score | 2.778850 |
| Approximate 95% interval | $[0.017763,0.102237]$ |

The last line of code prints `True False`. The first flag asks whether the score reaches the two-sided cutoff. The second asks whether the interval clears our practical threshold. The two answers reproduce the decision in Example 6.

<!-- page -->

### 7.7 Run a randomized experiment from user records

So far we have analyzed the opening table. Now create **new** synthetic data where we know the true rates. Generate a random arrangement of 2,000 distinct integers, one for each incoming user. Assign B to the positions holding an integer below 1,000. Exactly half the positions qualify, each possible half equally likely.

```python
trial_rng = np.random.default_rng(1804)
n = 1000
random_order = trial_rng.permutation(2*n)
group_b = random_order < n
chance = np.where(group_b, 0.65, 0.60)
outcome = trial_rng.random(2*n) < chance
success_a = outcome[~group_b].sum()
success_b = outcome[group_b].sum()
assert group_b.sum() == n
print("One trial", success_a, success_b)
print(ab_score(success_a, n, success_b, n))
```

The array `group_b` is a **Boolean mask**, a list of true or false entries selecting users. Its complement `~group_b` selects A. The command `np.where` chooses a probability for each position. A second collection of independent random draws determines whether each assigned command succeeds.

| Quantity | A | B |
|:---|---:|---:|
| Population success probability | 0.600 | 0.650 |
| Users assigned | 1,000 | 1,000 |
| Observed successes | 587 | 626 |
| Observed success rate | 0.587 | 0.626 |

The observed gain is $0.626-0.587=0.039$. Dividing by the estimated null SE of $0.02185$ gives $z\approx1.7851$. Its magnitude is below 1.96, so this experiment fails to reject equality at the two-sided 5% level.

**What did the simulation reveal?** Here we can see a Type II error because we supplied different success probabilities to the generator. In an actual trial we would only see the assignments and scores. We would need an interval and a discussion of power before interpreting a failure to reject.

<!-- page -->

### 7.8 Check the normal approximation against a binary null

One way to audit the original opening test is to generate an equal-rate population. Use the fitted 0.63 in each arm and simulate 200,000 experiments. Compare them to 200,000 draws directly from the normal reference.

Each arm's count has a binomial law under the model. We can draw counts directly because the test uses only the two counts and the two fixed denominators. This saves the memory needed for hundreds of millions of individual user records.

```python
null_rng = np.random.default_rng(1805)
null_a = null_rng.binomial(1000, 0.63, size=R)
null_b = null_rng.binomial(1000, 0.63, size=R)
null_z = ab_score(null_a, 1000, null_b, 1000)[3]
normal_z = null_rng.standard_normal(R)
for sample in [null_z, normal_z]:
    print("At observed", estimate(np.abs(sample) >= abs(score)))
    print("At cutoff", estimate(np.abs(sample) >= zcrit))
```

The index `[3]` selects the fourth value returned by `ab_score`. Each experiment recomputes its own pooled rate and denominator. The two comparisons use different cutoffs, the observed score from Example 6 and the planned 5% critical value.

| Reference | Tail at $2.77885$ | SE | Tail at $1.95996$ | SE |
|:---|---:|---:|---:|---:|
| Binary model | 0.005300 | 0.000162 | 0.049340 | 0.000484 |
| Standard normal | 0.005620 | 0.000167 | 0.050515 | 0.000490 |

The first column of probabilities estimates how often a result would look at least as extreme as the opening data. The second checks how often our planned rule would reject. The small discrepancies reflect simulation noise and, for the binary model, the discrete counts and estimated denominator.

**Scope of this check.** The equal-rate null permits every common probability. We tried just one. At a rate of $0.999$ and $n=1000$, the expected failures per arm would be only one. A satisfactory simulation at 0.63 would tell us very little about that case.

<!-- page -->

### 7.9 Check the sample size calculation

The following function assumes $0<p_A<p_B<1$, a two-sided 5% test, 80% target power and balanced arms. It implements the planning approximation from Section 5.14. Simulate the actual test at each proposed size with the estimated denominator.

```python
def required_n(pa, pb):
    avg = (pa + pb) / 2
    s0 = np.sqrt(2*avg*(1-avg))
    s1 = np.sqrt(pa*(1-pa) + pb*(1-pb))
    z80 = 0.8416212335729143
    root = (zcrit*s0 + z80*s1) / (pb-pa)
    return int(np.ceil(root**2))

plan_rng = np.random.default_rng(1806)
plans = [(0.60, 1471), (0.65, 1000), (0.63, 1000)]
for pb in [0.65, 0.63]:
    plans.append((pb, required_n(0.60, pb)))

for pb, n in plans:
    a = plan_rng.binomial(n, 0.60, size=R)
    b = plan_rng.binomial(n, pb, size=R)
    z = ab_score(a, n, b, n)[3]
    print("Plan", pb, n, estimate(np.abs(z) >= zcrit))
```

The function `np.ceil` rounds up. The first pair in `plans` has equal rates, giving us a check on false alarms. The next two use the original budget. The loop adds the planned sizes.

| $p_A$ | $p_B$ | Per arm | Simulated rejection fraction | Simulation SE |
|---:|---:|---:|---:|---:|
| 0.60 | 0.60 | 1,471 | 0.050265 | 0.000489 |
| 0.60 | 0.65 | 1,000 | 0.637435 | 0.001075 |
| 0.60 | 0.63 | 1,000 | 0.281420 | 0.001006 |
| 0.60 | 0.65 | 1,471 | 0.800725 | 0.000893 |
| 0.60 | 0.63 | 4,129 | 0.800055 | 0.000894 |

Both new sizes give about 80% power in this design. The first estimate slightly exceeds 0.05 by less than one simulation SE. A single observed excess of that size cannot distinguish a small calibration error from ordinary simulation noise.

<!-- page -->

### 7.10 Check votes and paired tests with SciPy

A **survival function**, abbreviated `sf`, returns the probability of exceeding its argument. For a count, $\Pr(K\ge9)=\Pr(K>8)$, so supply 8. The distinction matters whenever a single count has positive probability.

```python
from scipy import stats

def test_votes(k, n, side="two-sided"):
    return stats.binomtest(k, n, p=0.5,
                           alternative=side).pvalue

print("Library votes", test_votes(8, 10, "greater"),
      test_votes(8, 10))
print("Library split", test_votes(14, 16))
print("Library pairs", test_votes(10, 12))
print("Exact power", stats.binom.sf(8, 10, 0.8))
time_fit = stats.ttest_rel(a_time, b_time)
print("Paired times", time_fit.statistic, time_fit.pvalue,
      time_fit.confidence_interval())
assert np.isclose(observed_t, time_fit.statistic)
```

The function `binomtest` returns an object containing the p-value at `.pvalue`. The argument `greater` includes the observed count and larger ones. The two-sided version sums outcomes whose probability under the null is no greater than that of the observed count. For a fair coin this agrees with distance from the center.

| Check | Library result |
|:---|---:|
| Eight B votes out of ten, upper | 0.0546875 |
| Eight B votes out of ten, two-sided | 0.109375 |
| Fourteen B assignments out of sixteen | 0.00418091 |
| Ten wins on twelve disagreements | 0.03857422 |
| Power with true preference 0.8 | 0.37580964 |

The paired time test `ttest_rel` subtracts the second array from the first, preserving the job pairs. We get $t=4.24264$, a two-sided p-value of **0.013236** and a 95% interval of **1.03676 to 4.96324 ms**. The simulation in Section 7.5 gave 0.01301, within one simulation SE of the library result.

<!-- page -->

### 7.11 Compare two exact library calculations

The eight-card comparison has only 70 distinct assignments. Request full enumeration in SciPy by passing `np.inf`, the symbol for positive infinity, as the number of resamples. This setting is only practical for small problems.

```python
def b_minus_a(b, a):
    return b.mean() - a.mean()

exact = stats.permutation_test(
    (cards[:4], cards[4:]), b_minus_a,
    permutation_type="independent", vectorized=False,
    n_resamples=np.inf, alternative="two-sided"
)
table = [[4, 0], [0, 4]]
fisher = stats.fisher_exact(table, alternative="two-sided")
print("Exact tests", exact.statistic,
      len(exact.null_distribution),
      exact.pvalue, fisher.pvalue)
assert np.isclose(exact.pvalue, deal_p)
assert np.isclose(fisher.pvalue, deal_p)
```

The first input array gives B's outcomes, the second gives A's. The label `independent` requests reallocation between groups of fixed sizes. It describes the two-sample design. The statistic is evaluated on one allocation at a time because we set `vectorized=False`. We get an observed difference of 1 and a reference array with 70 entries.

For Fisher's test we pass a table of counts. Each row is an arm. Each column is a success or failure count.

| Arm | Success | Failure |
|:---|---:|---:|
| B | 4 | 0 |
| A | 0 | 4 |

Both functions return **0.0285714**. Our `assert` statements use `np.isclose` to allow tiny numerical rounding differences.

### Check the two-sided convention

The permutation routine doubles the smaller inclusive one-sided tail, capped at one. The Fisher routine orders tables by their probability under the conditional null. Our own code orders by absolute distance. Here symmetry and the shape of the five probabilities make all three agree. For an asymmetric table, read a routine's definition before trying to reproduce its answer by hand.

<!-- page -->

### 7.12 Derive the same test from a table of counts

A **contingency table** lists counts by two categories, here arm and outcome. Under equal rates the expected success count in arm $g$ is $n_g\hat p_{\rm pool}$. Its expected failure count is $n_g(1-\hat p_{\rm pool})$.

For each cell write $O$ for observed count and $E$ for expected count. **Pearson's chi-square statistic** sums $(O-E)^2/E$ over cells with positive expected counts. We will show why it equals our squared score for a two-by-two table with positive row and column totals.

Let $p=\hat p_{\rm pool}$, $q=1-p$ and $N=n_A+n_B$. First write the departure of B's success count from its expected value.

$$
\begin{aligned}
r&=k_B-n_Bp\\
&=n_B\hat p_B-n_B\frac{n_A\hat p_A+n_B\hat p_B}{N}\\
&=\frac{n_B}{N}\big[(n_A+n_B)\hat p_B-n_A\hat p_A-n_B\hat p_B\big]\\
&=\frac{n_An_B}{N}(\hat p_B-\hat p_A).
\end{aligned}
$$

The departures in each row and column sum to zero. So the other three are $-r,-r,r$. All four squares are $r^2$. Call the sum $X^2$.

$$
\begin{aligned}
X^2&=r^2\left(\frac1{n_Ap}+\frac1{n_Aq}+
                       \frac1{n_Bp}+\frac1{n_Bq}\right)\\
&=r^2\left(\frac1{n_A}+\frac1{n_B}\right)
         \left(\frac1p+\frac1q\right)\\
&=\left(\frac{n_An_B}{N}\right)^2\hat\Delta^2
\frac{N}{n_An_B}\frac{1}{pq}\\
&=\frac{\hat\Delta^2}{pq(1/n_A+1/n_B)}=z_{\rm obs}^2.
\end{aligned}
$$

The third line used $p+q=1$. The square of one standard normal has a **chi-square distribution with one degree of freedom**. Thus $\Pr(Z^2\ge z^2)=\Pr(|Z|\ge|z|)$ for the same normal reference. Squaring loses the sign, so keep the signed effect alongside the test.

<!-- page -->

### 7.13 Compare the large-sample and conditional answers

In the opening data the two row sizes are 1,000 each. The fitted common success rate is 0.63, giving the same expected row $[630,370]$ twice. All four observed counts differ from expectation by 30 in magnitude. Pearson's statistic is therefore

$$
2\left(\frac{30^2}{630}+\frac{30^2}{370}\right)
=2(1.428571+2.432432)\approx7.72201.
$$

SciPy offers a **continuity correction** for this table, a small adjustment of each observed count toward its expected value when approximating discrete counts by a continuous curve. Turn it off here so the calculation matches the formula we just derived.

```python
counts = np.array([[600, 400], [660, 340]])
check = stats.chi2_contingency(counts, correction=False)
z_p = 2 * stats.norm.sf(abs(score))
print("Normal", z_p)
print("Table", check.statistic, check.pvalue)
print("Expected", check.expected_freq)
print("Conditional", stats.fisher_exact(counts).pvalue)
assert np.isclose(check.statistic, score**2)
assert np.isclose(check.pvalue, z_p)
```

Both the normal survival function and the table test return **0.00545517**. The square of $2.778850$ is about 7.72201. Using `sf` evaluates the small tail directly, avoiding numerical loss when a CDF is very close to one.

### Why does Fisher's test return 0.00626676?

The conditional test fixes the total successes at 1,260. Equal arm sizes make 660 successes in B as likely as 600. To see why the probabilities decrease above 630, let $h(j)$ be the probability of $j$ successes in B from Section 5.2. Cancel consecutive factorials to get
$$
\frac{h(j+1)}{h(j)}=
\frac{1260-j}{j+1}\frac{1000-j}{j-259}.
$$

For $630\le j<1000$ each numerator is smaller than its denominator. Thus the two-sided tail is

$$
2\sum_{j=660}^{1000}
\frac{\binom{1260}{j}\binom{740}{1000-j}}{\binom{2000}{1000}}.
$$

This sums discrete probabilities for a fixed total. The pooled test uses a smooth approximation and allows the total to vary in its sampling model. Both answers reject at 0.05. A threshold between the two answers would give different decisions. Pick the method before looking at the two results.

<!-- page -->

### 7.14 Calculate the two tails of the power curve

Use the library normal CDF to compute the formula in Section 5.13. The command `ppf` is the inverse CDF. For example, `ppf(0.975)` finds the value with 97.5% of the area to its left.

```python
def approx_power(n, pa, pb):
    avg = (pa + pb) / 2
    s0 = np.sqrt(2*avg*(1-avg))
    s1 = np.sqrt(pa*(1-pa) + pb*(1-pb))
    c = stats.norm.ppf(0.975)
    shift = (pb-pa) * np.sqrt(n)
    right = stats.norm.sf((c*s0 - shift)/s1)
    left = stats.norm.cdf((-c*s0 - shift)/s1)
    return right, left, right + left

for pb, n in plans:
    print("Approx", pb, n, approx_power(n, 0.60, pb))

alarm_cut = stats.norm.ppf(0.95)
print("Alarm", alarm_cut, stats.norm.cdf(alarm_cut - 3))
```

Read each triple as the probabilities of rejection to the right, rejection to the left and rejection in either direction. Compare the last number with Section 7.9.

| True B rate | Users per arm | Right | Left | Total |
|---:|---:|---:|---:|---:|
| 0.60 | 1,471 | 0.025000 | 0.025000 | 0.050000 |
| 0.65 | 1,000 | 0.636795 | 0.000010 | 0.636804 |
| 0.63 | 1,000 | 0.280405 | 0.000419 | 0.280823 |
| 0.65 | 1,471 | 0.800137 | 0.000001 | 0.800138 |
| 0.63 | 4,129 | 0.800034 | 0.000001 | 0.800035 |

Totals use unrounded probabilities. Under equality each tail receives half the 5% budget. With a positive effect, the chance of crossing on the wrong side becomes very small at the planned sizes. The final line also reproduces the alarm cutoff 1.64485 and miss probability 0.08769 from Section 5.6.

**What the simulation checked.** The formula treats the pooled denominator as fixed at a planned value. The simulation estimates it anew in each trial. Their close agreement here supports using the approximation for these rates and arm sizes.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Reading too much into one number

**“Our p-value is 0.00546, so the probability of equal rates is 0.546%.”** The calculation assumes equality and asks about extreme data. A probability of equality given data would need a model that assigns probability to equality before the data and describes alternatives. Exercise 10 shows how much the mix of proposals matters even when the error rates of the test are known.

**“The probability of our exact result is tiny. We must have a discovery.”** A particular ordered list of ten fair choices has probability $1/1024$. Every other list is equally rare. We learn about a preference by grouping outcomes according to a planned statistic, such as the number of votes for B.

**“We have a 95% chance of getting the same decision again.”** Replication means running a fresh study. At a true five-point gain, 1,000 users per arm and a 60% baseline, our estimated chance of a rejection in a fresh study is about 64%. Even when the effect is real, two experiments can disagree.

**“Failure to reject proves the systems are interchangeable.”** In Section 7.7 the systems differed by five points and the test missed the difference. If we care whether the versions are close enough, specify the largest acceptable difference in each direction in advance and look for a sufficiently narrow interval.

### A report that a reader can audit

| Incomplete report | What to include |
|:---|:---|
| “B won.” | Metric, unit, assignment, arm sizes and raw counts |
| “The uplift was 10%.” | Baseline, absolute difference and relative change |
| “It was significant.” | Hypotheses, direction, test, p-value and level |
| “No important harm.” | Outcome checked, tolerable harm and interval |
| “We tested it.” | Stopping rule, missing data and other tests tried |

When a decision is expensive, give the reader enough information to recover the arithmetic and question the assumptions.

<!-- page -->

### 8.2 Losing the experiment while preparing the data

**“Every request is another independent user.”** A frequent user may issue hundreds of similar commands. Treating those rows as independent gives that person extra weight and can shrink the SE. Choose a target such as success on the first eligible command, or keep entire users together in the analysis. Chapter 17 showed how to resample whole groups.

**“Only users who clicked need to be included.”** Version B can change who clicks. Restricting the analysis to clickers compares groups selected after treatment. Report the outcome per assigned user when that is the planned target. Exercise 3 shows how conditioning on opening a suggestion can reverse the apparent result.

**“Missing outcomes are all failures.”** A recorded timeout can have a known score of zero. A missing log may hide either outcome. Imagine 60 known successes, 30 known failures and ten unknown results among 100 users. The success rate could be as low as $60/100=0.60$ or as high as $(60+10)/100=0.70$. Report the range, examine why the logs are missing and repeat this reasoning for both arms.

**“User assignment guarantees the arms cannot affect each other.”** A slower B could occupy a shared queue and delay requests in A. Randomization at the user level no longer isolates the outcomes we assumed. Consider isolated queues or randomize whole independent groups and analyze them as groups.

### Check the pipeline before trusting a small tail

An **A/A test** sends both arms to the same version while keeping the lottery and logging paths intact. It can reveal duplicate assignments, unequal exposure or an outcome recorded differently across arms. Check user counts and event definitions directly. A single large p-value cannot certify the pipeline. Even a sound 5% procedure will occasionally reject when the versions are identical.

A model chosen by trying many versions on the same evaluation set needs fresh evidence. Keep a record of every comparison. Use a planned correction for simultaneous claims or confirm the selected version with new independent data.

<!-- page -->

### 8.3 Confusing absence of evidence with evidence of closeness

Suppose a cheaper recognizer is worthwhile only if its success rate stays within one percentage point of the current version. Define a **tolerance** $\varepsilon=0.01$, the largest change in either direction we will treat as negligible. The claim of **equivalence** is $-\varepsilon<\Delta<\varepsilon$.

To establish this claim, rule out both ways it could fail. Use one test of $H_{0L}:\Delta\le-\varepsilon$ against a larger difference and another of $H_{0U}:\Delta\ge\varepsilon$ against a smaller difference. Declare equivalence only if **both** reject.

**Why two 5% tests here?** Whenever equivalence is false, at least one of these nulls is true. Declaring equivalence would require rejecting that true null. The probability of rejecting both cannot exceed the probability of rejecting the true one, at most 0.05 for valid tests. In Section 5.18 one rejection was enough for an alarm. Here we require both.

For the approximate normal calculation, write $e>0$ for the unpooled SE. Use the same upper cutoff $c=z_{0.95}\approx1.645$ for both tests. Requiring strict passage of both boundaries gives

$$
\begin{aligned}
(\hat\Delta+\varepsilon)/e>c
&\quad\Longleftrightarrow\quad \hat\Delta-ce>-\varepsilon,\\
(\hat\Delta-\varepsilon)/e<-c
&\quad\Longleftrightarrow\quad \hat\Delta+ce<\varepsilon.
\end{aligned}
$$

This conservative endpoint convention requires the central 90% interval to lie strictly inside the tolerance band. Its two tails are 5% each. The approximation needs large independent samples with adequate counts.

| Estimate | SE | Approximate 90% interval | Within tolerance? |
|---:|---:|:---|:---|
| 0 | 0.020 | $[-0.0329,0.0329]$ | No |
| 0 | 0.003 | $[-0.004935,0.004935]$ | Yes |

Both point estimates are exactly zero, so both ordinary tests of zero give a two-sided p-value of 1. Only the second experiment has enough precision to support equivalence under the planned margin.

<!-- page -->

## 9. Exercises and full solutions

Use a fixed sample size, a two-sided test and significance level $\alpha=0.05$ unless stated otherwise. Sample independent people or items from the same population within each study. In randomized experiments assume complete records, no influence between users and one assigned version per user. Keep extra digits until the last step.

### Easy

**1. Choose the tail.** Eight readers each pick one of two machine translations, A or B, with no ties. The order is randomized independently for each reader. Seven pick B. Before the study the team chose to test whether the probability of picking B exceeds $1/2$.

Find the exact one-sided $p$-value under equal preference. Would a two-sided test give the same decision? Explain why the first number cannot be read as the probability that the two versions are equally preferred.

**2. Measure the cost of a strict rule.** A system guesses which of two answers is correct. To test the null that its chance of success is $1/2$, a team rejects in favor of a higher rate only if all five questions in a random sample are answered correctly. Find the Type I error probability. If the actual success rate is 90%, what are the power and the Type II error probability? Would a rule requiring at least four correct still meet the 5% limit?

**3. Find the right denominator.** Randomly assign 200 users to each of two writing assistants. In A, 100 users open a suggestion and 80 accept one. In B, 150 open a suggestion and 90 accept one. Only users who open a suggestion can accept one.

The planned outcome is acceptance by an assigned user. Find the change from A to B in percentage points and as a relative percentage. Repeat the calculation among those who opened a suggestion. Which comparison benefits from the random assignment? Explain the reversal.

### Medium

**4. Count label assignments.** Ten users try a voice interface. Choose five for B uniformly at random and give the rest A. Four B users and no A users finish the task. Under the sharp null that the version changes no user's outcome, list the distribution of the difference in completion rates, B minus A. Use the absolute difference to find the exact two-sided $p$-value.

**5. Compare two rates.** A randomly assigned search experiment records successful first searches for 130 of 500 users in A and 170 of 500 in B. Test equal success rates with the pooled $z$ test. You may use $\Pr(Z\ge2.7603)\approx0.00289$ for a standard normal $Z$. Find a 95% Wald interval for the difference B minus A using 1.96. Does it rule out gains below five percentage points?

<!-- page -->

### Medium, continued

**6. Score the same cases twice.** On 60 independently sampled images, two models are both correct on 44 and both wrong on six. A alone is correct on one and B alone on nine. Estimate the accuracy difference, B minus A. Test equal population accuracies using the exact conditional test for paired binary outcomes. If another 40 images with both models correct were added, how would the difference and the test statistic change? Treat this as a comparison of two fixed datasets.

**7. Budget a dashboard.** A team plans to test four measurements at each of three scheduled times in a recommendation experiment. Each look uses all users so far. Assume valid $p$-values at every fixed look. Find a common Bonferroni cutoff that keeps the chance of any false rejection at most 5%. Which of 0.003 and 0.006 would pass?

For comparison, suppose all nulls hold and the 12 tests are independent, each with a 5% false rejection probability. Find the chance of at least one false rejection and explain why the independence calculation may fail for the actual dashboard.

### Hard

**8. Recover the set of compatible means.** On five independently chosen documents, the processing times in milliseconds are

| Program | File 1 | File 2 | File 3 | File 4 | File 5 |
|:---|---:|---:|---:|---:|---:|
| A | 14 | 25 | 12 | 43 | 20 |
| B | 14 | 24 | 10 | 40 | 16 |

Assume Gaussian time savings, A minus B, of unknown mean and variance. Use a paired $t$ test with critical value 2.776 to test a mean of zero. Solve the test inequality for every proposed mean the test would retain. Would it reject a mean saving of 1 millisecond?

**9. Recruit enough users.** Plan a two-sided equal-size experiment on successful searches. Target 80% power when the true rates are 25% in A and 30% in B. Use the normal planning approximation with standard normal quantiles 1.959964 and 0.841621 for probabilities 0.975 and 0.80. Find the planned number per arm. Explain how the two standard errors enter the calculation. Would 2,000 users in total meet the planning target?

**10. Ask what survives replication.** In a stream of model proposals, 90% have no effect and 10% have a particular real effect. Each test rejects with probability 0.05 under no effect and 0.80 under that real effect. A second study tests only proposals that passed the first. Given a proposal's true state, the studies have independent outcomes and identical operating probabilities.

What fraction of proposals passing one test have no effect? What fraction passing both have no effect? Find the probability that a real effect passes both tests.

<!-- page -->

### Solution 1 · Set the direction before counting votes

**1. Choose the tail.** Let $q$ be the probability that a randomly drawn reader picks B and let $K$ count B votes. The specified comparison is $H_0$ with $q=1/2$ against $H_1$ with $q>1/2$. Under this null, the eight independent choices give $2^8=256$ equally likely vote sequences.

**Step 1. Include ties with the observed statistic.** Seven votes are evidence in the chosen direction. An even larger count of eight would also favor B. Choose the positions of the B votes to count both possibilities.

| B votes $k$ | Number of sequences | Probability under $H_0$ |
|---:|---:|---:|
| 7 | $\binom87=8$ | $8/256$ |
| 8 | $\binom88=1$ | $1/256$ |

Exactly seven votes can occur in eight ways because any one reader could cast the lone A vote. The upper-tail probability is

$$
\Pr_{1/2}(K\ge7)
=\frac{8+1}{256}
=\frac9{256}
\approx0.03516.
$$

The one-sided $p$-value is below 0.05, so **reject equal preference** under the planned rule. Including $q<1/2$ in the null would give the same answer. Lowering the chance of a B vote can only reduce the probability of seven or more such votes.

**Step 2. Check the two-sided rule.** The null mean count is $8/2=4$. Seven lies three votes away from four. A two-sided test based on distance from four includes $K=0,1,7,8$. Interchanging A and B shows that the two tails have the same probability.

$$
\Pr_{1/2}(|K-4|\ge3)
=\frac{1+8+8+1}{256}
=\frac{18}{256}\approx0.07031 .
$$

That rule would **fail to reject** at 5%. Choosing whichever rule gives the smaller number after seeing the votes changes the error probability.

**Step 3. Identify what was held fixed.** The calculation sets $q=1/2$ and asks how frequently a new panel of eight would produce such an extreme count. To assign a probability to equal preference given the votes, we would need a model for the competing hypotheses and their probabilities before the study.

<!-- page -->

### Solution 2 · Audit a decision rule under two possible truths

**2. Measure the cost of a strict rule.** Let $K$ count correct answers and $q$ be the common probability of a correct answer on an independent question. The decision to reject occurs precisely when $K=5$. We can calculate how frequently that event occurs for any chosen $q$.

**Step 1. Work under the null.** A Type I error means declaring evidence of better guessing when the actual success probability is $1/2$. The five answers must all be correct, so multiply the five independent success probabilities.

$$
\Pr_{1/2}(K=5)=(1/2)^5=\frac1{32}=0.03125.
$$

The actual Type I error probability is **3.125%**. The level of 5% is an upper limit. With only six possible counts, a rule based on a count cutoff can have an error rate distinctly below that limit.

**Step 2. Work under the specified alternative.** At $q=0.9$ the same rejection event has probability

$$
\Pr_{0.9}(K=5)
=0.9^5=0.81^2(0.9)=0.59049 .
$$

This is the **power** at that alternative. The remaining event $K\le4$ means the test fails to reject even though the alternative holds. Its probability is the Type II error probability, $1-0.59049=0.40951$.

| True rate | Reject | Fail to reject |
|---:|---:|---:|
| 0.50 | 0.03125 | 0.96875 |
| 0.90 | 0.59049 | 0.40951 |

The chance of missing even a 90% system is about 41%. A failure to reject in this experiment gives little reason to conclude that the system is simply guessing.

**Step 3. Lower the threshold by one.** Under the null, all $2^5=32$ answer patterns have probability $1/32$. Exactly four correct answers allow the single mistake to occupy any of five positions. Add the one perfect pattern to get

$$
\Pr_{1/2}(K\ge4)=\frac{\binom54+\binom55}{32}
=\frac{5+1}{32}=0.1875 .
$$

This rule would falsely reject 18.75% of the time under the null. To seek greater power while respecting the 5% limit, plan a larger study and check its new cutoff before observing any answers.

<!-- page -->

### Solution 3 · Keep the groups that randomization created

**3. Find the right denominator.** Define success as accepting at least one suggestion. A user who opens no suggestion has a recorded zero for this outcome. Let $\hat p_A$ and $\hat p_B$ denote the observed success fractions in the groups being compared.

**Step 1. Count all assigned users.** Both groups have 200 users. The recorded fractions are $\hat p_A=80/200=0.40$ and $\hat p_B=90/200=0.45$. Subtract the fractions for the absolute change and divide the change by the A fraction for the relative change.

$$
\begin{aligned}
\hat p_B-\hat p_A&=0.45-0.40=0.05,\\
\frac{\hat p_B-\hat p_A}{\hat p_A}
&=\frac{0.05}{0.40}=0.125.
\end{aligned}
$$

Acceptance rose by **5 percentage points**, a **12.5% increase** relative to A.

**Step 2. Restrict the sample to people who opened a suggestion.** The denominators change. Now the rates are $80/100=0.80$ and $90/150=0.60$. The absolute change is $0.60-0.80=-0.20$, or **$-20$ percentage points**. The relative change is $-0.20/0.80=-0.25$, a **25% decrease**.

**Step 3. Reconstruct the first result.** For either program, the ratio of acceptances to assignments factors into two fractions. The number of openers cancels.

$$
\frac{\text{accepted}}{\text{assigned}}
=\frac{\text{opened}}{\text{assigned}}
 \frac{\text{accepted}}{\text{opened}}.
$$

| Program | Fraction opening | Acceptance among openers | Overall |
|:---|---:|---:|---:|
| A | $100/200=0.50$ | 0.80 | $0.50(0.80)=0.40$ |
| B | $150/200=0.75$ | 0.60 | $0.75(0.60)=0.45$ |

The higher opening fraction in B more than offsets its lower acceptance fraction among openers. The randomized comparison uses **all assigned users**. Opening happens after assignment and the program itself may affect who opens. B might attract additional, less interested readers. The data cannot establish that switching to B would reduce acceptance among the same people who would open either version.

<!-- page -->

### Solution 4 · Shuffle assignments while keeping outcomes fixed

**4. Count label assignments.** The sharp null says that each user's completion status would be the same on either interface. On that assumption, four specific people would always complete the task and the other six would always fail. Only the assignment of people to B varies.

**Step 1. Count all possible B groups.** Five people out of ten go to B. Order inside the group does not matter. There are

$$
\binom{10}{5}=\frac{10\cdot9\cdot8\cdot7\cdot6}{5\cdot4\cdot3\cdot2\cdot1}
=\frac{30{,}240}{120}=252
$$

equally likely assignments. Once B is chosen the other five people go to A.

**Step 2. Count assignments by the number of completions in B.** Write $K$ for this count. To get $K=k$, choose $k$ of the four completers and $5-k$ of the six others. The number of choices is $\binom4k\binom6{5-k}$. The A group then has $4-k$ completions. The difference in rates is

$$
D=\frac{k}{5}-\frac{4-k}{5}=\frac{2k-4}{5}.
$$

| $k$ | Number of choices | $D$ | Probability |
|---:|---:|---:|---:|
| 0 | $1(6)=6$ | $-0.8$ | $6/252$ |
| 1 | $4(15)=60$ | $-0.4$ | $60/252$ |
| 2 | $6(20)=120$ | $0$ | $120/252$ |
| 3 | $4(15)=60$ | $0.4$ | $60/252$ |
| 4 | $1(6)=6$ | $0.8$ | $6/252$ |

The counts sum to $6+60+120+60+6=252$, so every assignment is accounted for.

**Step 3. Include both extremes.** The observed difference is $4/5-0/5=0.8$. The only values with $|D|\ge0.8$ are $-0.8$ and $0.8$. The exact $p$-value is

$$
\frac{6+6}{252}=\frac{12}{252}=\frac1{21}\approx0.04762 .
$$

The result crosses the planned 5% threshold. We **reject the sharp null**. The calculation relies on the actual random assignment procedure. It gives no estimate of which particular people would change their outcomes if switched to the other interface.

<!-- page -->

### Solution 5 · Quantify the gain behind a small p-value

**5. Compare two rates.** Write $p_A$ and $p_B$ for the population success probabilities. The null $H_0$ says $p_B=p_A$. The alternative $H_1$ says $p_B\ne p_A$. The observed rates and their difference are

$$
\hat p_A=130/500=0.26,\qquad
\hat p_B=170/500=0.34,\qquad
\hat\Delta=0.34-0.26=0.08.
$$

**Step 1. Estimate the spread assuming equality.** Under $H_0$, the 1,000 observations share a single success probability. Its pooled estimate is $(130+170)/(500+500)=300/1{,}000=0.30$. The expected counts under this fitted null are $500(0.30)=150$ successes and $500(0.70)=350$ failures per arm, large enough to support the normal approximation.

Independent arm estimates contribute separate variances. Adding them gives the variance estimate for their difference. The null standard error $s_0$ and test statistic $z$ are

$$
\begin{aligned}
s_0&=\sqrt{0.30(0.70)(1/500+1/500)}
=\sqrt{0.00084}\approx0.02898,\\
z&=\frac{0.08-0}{\sqrt{0.00084}}\approx2.7603 .
\end{aligned}
$$

**Step 2. Include both tails.** By symmetry the two-sided $p$-value is approximately $2(0.00289)=0.00578$. Since this is below 0.05, **reject equality**. B had the higher observed success rate.

**Step 3. Estimate the size of the gain.** For an interval let the two probabilities differ. Estimate each variance from its own group.

$$
\begin{aligned}
s&=\sqrt{\frac{0.26(0.74)}{500}+\frac{0.34(0.66)}{500}}
=\sqrt{\frac{0.1924+0.2244}{500}}\\
&=\sqrt{0.0008336}\approx0.02887 .
\end{aligned}
$$

The margin is $1.96s\approx0.05659$. The approximate 95% Wald interval is $[0.08-0.05659,0.08+0.05659]=[0.02341,0.13659]$.

The observed gain is **8 percentage points**, with an interval from about **2.34 to 13.66 points**. A gain of three points lies inside it. The data give evidence against equal rates while leaving gains below the five-point target plausible. The interval uses a different standard error from the pooled test, so their decisions about zero need not always agree.

<!-- page -->

### Solution 6 · Locate the evidence in the disagreements

**6. Score the same cases twice.** Each image contributes a pair of correctness indicators. The difference between the B indicator and the A indicator is $+1$ for B alone correct, $-1$ for A alone correct and zero when they agree.

**Step 1. Calculate both accuracies.**

| Outcome on one image | Count | Contribution to B minus A |
|:---|---:|---:|
| Both correct | 44 | 0 |
| A alone correct | 1 | $-1$ |
| B alone correct | 9 | $+9$ |
| Both wrong | 6 | 0 |

A is correct on $44+1=45$ images and B on $44+9=53$. The difference is $(53-45)/60=8/60\approx0.1333$, or **13.33 percentage points**.

**Step 2. Condition on ten disagreements.** Call the population probabilities of B alone and A alone being correct $b$ and $a$. Subtracting the two population accuracies cancels the probability of both being correct. Under equality, $b-a=0$. Given a disagreement, the chance that B wins is therefore

$$
\frac{b}{a+b}=\frac{b}{2b}=\frac12 ,
$$

assuming disagreements have positive probability. Conditional on ten disagreements among independent, identically distributed pairs, the number $K$ won by B has the binomial distribution with ten trials and probability $1/2$.

**Step 3. Count both tails.** The observed $K=9$ lies four above its null mean of five. The counts at least four away are 0, 1, 9 and 10. Each sequence has probability $1/2^{10}$. The exact $p$-value is

$$
\frac{\binom{10}0+\binom{10}1+\binom{10}9+\binom{10}{10}}{2^{10}}
=\frac{1+10+10+1}{1{,}024}
\approx0.02148 .
$$

Reject equality at 5% under the planned test.

**Step 4. Add agreements.** With 40 more agreements, the accuracy difference becomes $(93-85)/100=0.08$, or eight percentage points. The conditional count statistic remains nine wins out of ten disagreements, so its $p$-value stays the same. The fraction of images on which the models differ affects the size of the overall gain. The conditional test examines the direction of those differences.

<!-- page -->

### Solution 7 · Count opportunities for a false alarm

**7. Budget a dashboard.** A false rejection occurs when a test reports a difference for a measurement whose null is true. The family of planned decisions includes all four measurements at all three times, for $4(3)=12$ tests.

**Step 1. Allocate the error probability.** With an equal Bonferroni allocation, each decision uses the cutoff

$$
c=\frac{0.05}{12}=\frac{1}{240}\approx0.0041667.
$$

For each test $j$, let $F_j$ mean that the null is true and the test rejects it. A true null has $\Pr(F_j)\le c$ by the validity assumption. If a null is false, rejecting it cannot be a false rejection, so $\Pr(F_j)=0$. By the union bound,

$$
\Pr(\text{any false rejection})=
\Pr\left(\bigcup_{j=1}^{12}F_j\right)
\le\sum_{j=1}^{12}\Pr(F_j)
\le12c=0.05.
$$

This calculation remains valid when the measurements or looks are dependent. Stopping after the first rejection would still require at least one of those planned opportunities to reject.

**Step 2. Compare the reported values.** The value $0.003$ is smaller than $1/240$, so **it passes**. The value $0.006$ exceeds the cutoff, so it fails. Multiplying both values by 12 gives adjusted values of 0.036 and 0.072 respectively, with the same decisions at 0.05.

**Step 3. Check an independent benchmark.** Now drop the adjustment, assume all 12 nulls are true and give each test exactly 5% chance to reject. Each has a $1-0.05=0.95$ chance of making no false rejection. Under independence,

$$
\begin{aligned}
\Pr(\text{none})&=(0.95)^{12}\approx0.54036,\\
\Pr(\text{at least one})&=1-(0.95)^{12}\approx0.45964 .
\end{aligned}
$$

That is about **46%** for the hypothetical independent tests. In the actual experiment, a user in the first analysis contributes to the later analyses too. A user who clicks a recommendation may also spend more time in the app, linking two measurements. The probability of avoiding every false alarm then need not equal the product of the individual probabilities. The Bonferroni argument only adds probabilities and remains applicable.

<!-- page -->

### Solution 8 · Invert the paired test

**8. Recover the set of compatible means.** For document $i$, define $D_i$ as its time on A minus its time on B. A positive value means B saves time. Treat the five differences as independent Gaussian observations with common mean $\mu$ and unknown positive variance.

**Step 1. Compute the differences.** Subtract times within each column, giving $14-14=0$, $25-24=1$, $12-10=2$, $43-40=3$ and $20-16=4$. Their average is $\bar d=(0+1+2+3+4)/5=2$ milliseconds.

| Quantity | File 1 | File 2 | File 3 | File 4 | File 5 |
|:---|---:|---:|---:|---:|---:|
| Saving $d_i$ | 0 | 1 | 2 | 3 | 4 |
| $d_i-\bar d$ | $-2$ | $-1$ | 0 | 1 | 2 |
| $(d_i-\bar d)^2$ | 4 | 1 | 0 | 1 | 4 |

The squared deviations sum to ten. Estimating the mean leaves $5-1=4$ degrees of freedom. The sample variance is $s_D^2=10/4=2.5$ in squared milliseconds. The estimated standard error of the average is $s_D/\sqrt5=\sqrt{2.5/5}=1/\sqrt2$ milliseconds.

**Step 2. Test zero.** For a proposed mean $m$, calculate $t(m)=(\bar d-m)/(s_D/\sqrt5)$. At zero, this gives $t(0)=2/(1/\sqrt2)=2\sqrt2\approx2.828$. Its absolute value exceeds 2.776, so **reject zero mean saving**.

**Step 3. Solve for the other proposed means.** With rejection at $p_{\rm test}\le0.05$, retain $m$ only if $|t(m)|$ is strictly below the critical value. Multiply by the positive standard error, subtract 2 and then multiply by $-1$, reversing both inequalities.

$$
\begin{aligned}
-2.776&<(2-m)/(1/\sqrt2)<2.776\\
-2.776/\sqrt2&<2-m<2.776/\sqrt2\\
-2.776/\sqrt2-2&<-m<2.776/\sqrt2-2\\
2+2.776/\sqrt2&> m>2-2.776/\sqrt2.
\end{aligned}
$$

Read the last line from right to left. The retained set is approximately **$(0.037,3.963)$ milliseconds**. The usual paired 95% confidence interval includes both endpoints. This distinction has probability zero for testing a fixed mean with continuous data. One lies inside. Direct substitution gives $t(1)=(2-1)\sqrt2\approx1.414$, so the test fails to reject a one-millisecond saving. Other values in the interval are compatible too.

<!-- page -->

### Solution 9 · Plan for a difference worth detecting

**9. Recruit enough users.** Let $n$ be the number of users in **each** arm. The target gain is $d=0.30-0.25=0.05$. With equal group sizes, the pooled rate under the planning scenario is approximately $\bar p=(0.25+0.30)/2=0.275$.

**Step 1. Separate the two sources of scale.** The rejection threshold uses a common rate in both groups. Its standard error is approximately $a/\sqrt n$. Under the proposed alternative, the two arms have different rates and the estimated difference has standard deviation $b/\sqrt n$, where

$$
\begin{aligned}
a&=\sqrt{2\bar p(1-\bar p)}
=\sqrt{2(0.275)(0.725)}
=\sqrt{0.39875}\approx0.631467,\\
b&=\sqrt{0.25(0.75)+0.30(0.70)}
=\sqrt{0.1875+0.21}
=\sqrt{0.3975}\approx0.630476 .
\end{aligned}
$$

**Step 2. Place the threshold.** A two-sided 5% test leaves 2.5% in the upper tail under equality. Its approximate upper boundary for the observed difference is $1.959964a/\sqrt n$. We want at least 80% of results under the alternative to exceed this boundary. The lower 20th percentile under the alternative is approximately $d-0.841621b/\sqrt n$ by normal symmetry. Put the boundary at or below that percentile.

$$
\begin{aligned}
1.959964a/\sqrt n &\le d-0.841621b/\sqrt n\\
1.959964a+0.841621b &\le d\sqrt n\\
\sqrt n &\ge(1.237652+0.530622)/0.05\approx35.3655,\\
n &\ge\left(\frac{1.959964a+0.841621b}{0.05}\right)^2
\approx1{,}250.72 .
\end{aligned}
$$

The second line follows by multiplying by $\sqrt n$ and moving the term in $b$ to the left. Both sides of the third line are positive, so squaring preserves the order.

**Step 3. Round up.** Plan **1,251 users per arm**, giving $2(1{,}251)=2{,}502$ users. A total of 2,000 means just 1,000 in each arm, below the planning target. This approximation replaces the random pooled rate with a fixed value and counts only rejections in the direction of the target gain. Exact power also includes the opposite tail.

**Step 4. Check by simulation.** Start one NumPy generator with `default_rng(1809)`. For $n=1{,}000$ and then $n=1{,}251$, draw 200,000 binomial counts for A, then as many for B at the planned rates. Pair by position and apply the two-sided pooled test in Solution 5 to each experiment. The rejection fractions were 70.88% and 80.01%, respectively. With 200,000 trials at power near 0.8, the simulation standard error is about $\sqrt{0.8(0.2)/200{,}000}\approx0.00089$, or 0.09 percentage points.

<!-- page -->

### Solution 10 · Follow the proposals through two studies

**10. Ask what survives replication.** Let $N$ mean no effect and $E$ mean the specified real effect. Let $R_1$ mean rejection in the first study and $R_2$ rejection in the second study when run. The given probabilities are $\Pr(N)=0.9$ and $\Pr(E)=0.1$. A proposal is drawn at random from this stream.

**Step 1. Count first-study rejections.** Multiply the probability of each state by its rejection probability. In a stream of 100,000 proposals the expected counts are

| True state | Proposals | First rejections | Both reject |
|:---|---:|---:|---:|
| No effect | 90,000 | $90{,}000(0.05)=4{,}500$ | $4{,}500(0.05)=225$ |
| Real effect | 10,000 | $10{,}000(0.80)=8{,}000$ | $8{,}000(0.80)=6{,}400$ |
| Total | 100,000 | 12,500 | 6,625 |

The probability of a first rejection is $0.9(0.05)+0.1(0.80)=0.045+0.08=0.125$. Among first rejections, the probability of no effect is

$$
\Pr(N\mid R_1)=\frac{\Pr(N\cap R_1)}{\Pr(R_1)}
=\frac{0.045}{0.125}=\frac{4{,}500}{12{,}500}=0.36 .
$$

**Step 2. Require a second rejection.** Given the true state, the first result does not change the probability of rejection in the second study. This justifies multiplying each row by its rejection probability a second time. The probabilities of passing both and belonging to each state are

$$
\begin{aligned}
\Pr(N\cap R_1\cap R_2)&=0.9(0.05)^2=0.00225,\\
\Pr(E\cap R_1\cap R_2)&=0.1(0.80)^2=0.064 .
\end{aligned}
$$

Divide the first by their sum to obtain $0.00225/(0.00225+0.064)=225/6{,}625\approx0.03396$. The share with no effect falls from **36% to about 3.4%**.

**Step 3. Account for real effects lost.** Given $E$, the probability of passing both is $0.80(0.80)=0.64$. Only **64%** of proposals with a real effect survive both studies. These numbers depend on the assumed mix of proposals, effect size and independent replication. Knowing only that a test uses a 5% threshold cannot tell us the share of its rejections that are false.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · From assignment to a decision

**Plan.** Specify who enters, what gets randomized, the primary outcome, direction, sample size, analysis times, error budget and smallest useful change. Compare users as assigned. Protect against interference and missing outcomes.

**Ask a precise question.** The sharp null holds every person's outcome fixed. The population null $p_A=p_B$ allows individual changes. A p-value is the probability under the null of a statistic at least as extreme as observed, with ties included and the procedure specified in advance.

| Design | Useful reference |
|:---|:---|
| Count of independent B preferences | Binomial tail at the null rate |
| Fixed outcomes under a sharp null | Reassign according to the original lottery |
| Two independent binary arms | Pooled $z$ for large counts or exact conditional test |
| Same cases, two binary scores | Fair binomial on discordant pairs under equality |
| Paired iid Gaussian differences | Student $t$ on differences, $n-1$ degrees of freedom |

**Calculate.** Let $\hat p_g=k_g/n_g$ in arm $g$, $\hat\Delta=\hat p_B-\hat p_A$ and $p=(k_A+k_B)/(n_A+n_B)$. For large independent arms with enough successes and failures, test equality using

$$
z=\frac{\hat\Delta}{\sqrt{p(1-p)(1/n_A+1/n_B)}},\qquad
p_{\rm test}=2\Phi(-|z|).
$$

Estimate the effect separately. The approximate two-sided 95% interval is

$$
\hat\Delta\ \pm\ 1.96
\sqrt{\frac{\hat p_A(1-\hat p_A)}{n_A}
+\frac{\hat p_B(1-\hat p_B)}{n_B}}.
$$

**Decide.** Reject when $p_{\rm test}\le\alpha$. Type I error means rejecting a true null. Type II error means missing a specified alternative. Power is $1-\beta$, the chance of detection at that alternative. For $m$ planned opportunities to reject, a Bonferroni cutoff of $\alpha/m$ limits the chance of any false rejection for valid tests.

**Report.** Give counts, signed change in percentage points, uncertainty, test, p-value, stopping rule and any deviations. Compare the interval with the practical threshold. Failure to reject alone cannot establish equivalence.

<!-- page -->

### Mini project · Would you stop the experiment today?

The voice assistant team runs a new trial. A chart updates after every 400 users. On the third update B leads by 7.5 percentage points. A colleague wants to announce a win. **How often would this habit find a difference between equally good recognizers?**

### Step 1. Write a plan and run a synthetic trial

Recruit 4,000 independent new users from the intended audience. Randomly assign 200 in each batch of 400 to A and 200 to B. Assume users cannot affect one another. Keep both versions fixed. Each user contributes one result on their first eligible command. A reviewer who cannot see the version checks for the correct action within five seconds. Count timeouts as failures. Keep users in their assigned arms. Assume every result is available. If any records are missing in a real trial, investigate and report the gaps before drawing conclusions.

Write $p_A,p_B$ for success probabilities and assume they stay constant. Test $H_0:p_B=p_A$ against $H_1:p_B\ne p_A$ once, after all ten batches, at level 0.05. Report the estimated difference and a 95% interval. Will the evidence support a gain of at least three percentage points, enough to cover the extra cost?

```python
import numpy as np
from scipy.stats import norm

def speech_trial(seed, p_a, p_b):
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(10):
        in_b = rng.permutation(400) < 200
        chance = np.where(in_b, p_b, p_a)
        win = rng.random(400) < chance
        counts.append([win[~in_b].sum(), win[in_b].sum()])
    return np.cumsum(counts, axis=0).T

speech_n = np.arange(1, 11) * 200
speech_a, speech_b = speech_trial(1866, 0.60, 0.60)
print("Successes", speech_a, speech_b)
```

A random ordering of 0 through 399 gives exactly 200 positions with labels below 200. The mask `in_b` selects those users and `~in_b` selects the rest. A uniform draw below a user's assigned probability gives a success. The cumulative sum adds batches, and `.T` turns columns into rows, one for each arm.

We chose seed 1866 to illustrate a tempting early result under equal rates. We will use fresh simulations without selection to measure how often this happens.

<!-- page -->

### Step 2. Reconstruct the chart after the trial ends

A **look** is one opportunity to use the accumulated data to make a decision. Our plan allows only the final look. For teaching, reconstruct the ordinary two-sided test at every update. Its $p$-value treats that update as if it were the only planned look. Here $p$ alone denotes the test result. The rates carry subscripts A or B.

```python
def speech_scores(a, b, n):
    pooled = (a + b) / (2*n)
    se = np.sqrt(pooled * (1 - pooled) * 2/n)
    gap = (b - a) / n
    z = np.divide(gap, se, out=np.zeros_like(se), where=se>0)
    return z, 2 * norm.sf(np.abs(z))

speech_z, speech_p = speech_scores(
    speech_a, speech_b, speech_n
)
print("Scores", speech_z)
print("Two-sided p", speech_p)
```

Here `a` and `b` are cumulative success counts and `n` is the cumulative sample size **per arm**. When every outcome is identical, the two rates tie and the pooled SE is zero. The division then leaves the initialized zero in place. We record $p=1$ by convention. The normal approximation needs adequate counts of both outcomes. The function `norm.sf` gives the upper normal tail, which we double here.

| Batch | Users per arm | A successes | B successes | $z$ | $p$-value |
|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 113 | 119 | 0.608 | 0.5433 |
| 2 | 400 | 212 | 235 | 1.638 | 0.1015 |
| 3 | 600 | 331 | 376 | 2.640 | 0.0083 |
| 4 | 800 | 462 | 501 | 1.992 | 0.0464 |
| 5 | 1,000 | 582 | 609 | 1.230 | 0.2187 |
| 6 | 1,200 | 698 | 738 | 1.666 | 0.0958 |
| 7 | 1,400 | 825 | 864 | 1.507 | 0.1319 |
| 8 | 1,600 | 942 | 978 | 1.299 | 0.1939 |
| 9 | 1,800 | 1,072 | 1,087 | 0.510 | 0.6099 |
| 10 | 2,000 | 1,194 | 1,203 | 0.290 | 0.7715 |

At batch 3 the gap is $(376-331)/600=0.075$. Pooling gives $707/1200$ and a standard error of $\sqrt{(707/1200)(493/1200)(2/600)}\approx0.028405$. Divide to get $z\approx2.6404$. Twice the upper normal tail gives $p\approx0.00828$. By batch 10 the gap has shrunk to just nine successes in 2,000 users per arm.

<!-- page -->

### Step 3. Make the decision we promised

The last row has $p\approx0.7715>0.05$, so we do not reject equality. How large a change could these data still accommodate? First estimate each rate.

$$
\hat p_A=\frac{1194}{2000}=0.597,\qquad
\hat p_B=\frac{1203}{2000}=0.6015.
$$

The difference is $0.6015-0.597=0.0045$. For the interval we allow the rates to differ. Use each arm's rate to estimate its contribution to the variance.

$$
\begin{aligned}
\widehat{\operatorname{SE}}^2
&=\frac{0.597(0.403)+0.6015(0.3985)}{2000}\\
&=\frac{0.240591+0.23969775}{2000}
=0.000240144375,\\
\widehat{\operatorname{SE}}&\approx0.015497.
\end{aligned}
$$

```python
final_a = speech_a[-1] / speech_n[-1]
final_b = speech_b[-1] / speech_n[-1]
final_diff = final_b - final_a
final_var = final_a*(1-final_a) + final_b*(1-final_b)
final_se = np.sqrt(final_var / speech_n[-1])
speech_margin = norm.isf(0.025) * final_se
final_ci = final_diff + np.array([-1, 1]) * speech_margin
print("Effect and interval", final_diff, final_ci)
```

Index `-1` takes the last value. The function `norm.isf(0.025)` returns the positive cutoff leaving 0.025 above it. Multiply this cutoff by the estimated SE to get a margin of about 0.03037. Subtract and add the margin to form the approximate 95% interval $[-0.02587,0.03487]$. Multiply by 100 to report percentage points.

> **Report to the team.** With 2,000 users per arm, B led by 0.45 percentage points. The planned two-sided test gave $p=0.772$. The approximate 95% interval ranges from a loss of 2.59 points to a gain of 3.49 points. It includes zero and gains above our three-point cost threshold. We cannot establish that B pays for itself. Keep A for now.

An interval calculated at the first exciting update would have a different sampling rule. The usual fixed-sample coverage calculation would need to be checked again.

<!-- page -->

### Step 4. Replay the same trial under three rules

Imagine writing each rule down **before** collecting data. Each rule rejects for a sufficiently large change in either direction. A drop in success is a reason to investigate harm.

| Rule | When to test | When to reject |
|:---|:---|:---|
| Final only | Batch 10 | Final $p\le0.05$ |
| Unadjusted | Every batch | First $p\le0.05$ |
| Adjusted | Every batch | First $p\le0.005$ |

For the adjusted rule, divide the error budget by the number of planned looks. With ten looks this Bonferroni cutoff is $0.05/10=0.005$. For valid individual $p$-values, the chance of any false rejection under equality is at most the sum of the ten error probabilities, hence at most $10(0.005)=0.05$. Our $z$ test is approximate, so we will check its behavior by simulation.

```python
def speech_decisions(p):
    fixed = p[..., -1] <= 0.05
    peek = (p <= 0.05).any(axis=-1)
    adjusted = (p <= 0.05 / p.shape[-1]).any(axis=-1)
    return np.stack([fixed, peek, adjusted], axis=-1)

print("Decisions", speech_decisions(speech_p))
```

The last axis of the input holds the successive $p$-values. The dots in `p[..., -1]` retain any preceding axes. For one trial this selects the final number. For many trials it selects the last column. The method `any` tests whether at least one entry passes. The resulting three decisions appear in the table's order.

### Why we can replay a stopping rule

A **crossing** means the $p$-value has reached or fallen below the relevant cutoff. Later observations cannot undo that first crossing. We can generate all ten batches and check whether the rule **ever** rejected. A real trial using that rule would stop at the first crossing.

For the illustrative trial the results are `False, True, False`. The unadjusted rule would stop at batch 3. Its smallest $p$-value, 0.00828, is above the adjusted cutoff of 0.005. The final-only rule reaches the same decision as the adjusted one here. They can disagree in other trials.

<!-- page -->

### Step 5. Repeat the experiment in two populations

Use $R=100{,}000$ independent trials in each setting. In both, $p_A=0.60$. In the first, $p_B=0.60$ and every rejection is a false positive. In the second, $p_B=0.65$ and the rejection probability is power against a five-point improvement. We count either tail of the two-sided test. A rule for declaring **B better** would also check the sign.

### Simulate batches without storing individual users

In Step 1, conditional on any assignment, the 200 users in A have independent outcomes with common rate 0.60. Their success count therefore follows $\operatorname{Bin}(200,0.60)$. The 200 users in B are a separate independent group with count distributed as $\operatorname{Bin}(200,p_B)$. These distributions and their independence hold for every allowed assignment. Drawing the two counts directly reproduces the data our test needs.

```python
def speech_study(seed, p_b, trials):
    rng = np.random.default_rng(seed)
    shape = (trials, 10)
    a = rng.binomial(200, 0.60, size=shape).cumsum(axis=1)
    b = rng.binomial(200, p_b, size=shape).cumsum(axis=1)
    return speech_scores(a, b, speech_n)[1]

speech_R = 100_000
speech_paths = {
    "Equal": speech_study(1870, 0.60, speech_R),
    "Higher": speech_study(1871, 0.65, speech_R),
}
```

Each row represents one complete experiment. Each column starts as a fresh batch of 200 users per arm. The cumulative sum runs across columns, so look 2 uses the counts from both batches 1 and 2. The vector `speech_n` supplies the matching denominators $200,400,\ldots,2000$ for every row. The index `[1]` takes the second result of `speech_scores`, the $p$-values.

### Predict the direction of the error

The unadjusted rule has every opportunity the final test has, plus nine earlier chances. Its probability of rejecting can only increase. If ten tests were independent and each rejected 5% of the time, the chance of at least one rejection would be $1-0.95^{10}\approx0.4013$. Our looks share users, so that calculation cannot predict the actual rate. What fraction do you expect to see?

<!-- page -->

### Step 6. Measure false positives and power

Average each column of decisions across the $R$ trials. For a rejection fraction $\hat r$, its simulation standard error is $\sqrt{\hat r(1-\hat r)/R}$. The code prints counts, fractions and standard errors for equal rates first, then for the improvement.

```python
def speech_report(paths):
    decisions = speech_decisions(paths)
    rate = decisions.mean(axis=0)
    sim_se = np.sqrt(rate * (1-rate) / len(paths))
    print(decisions.sum(axis=0), rate, sim_se)

for speech_run in speech_paths.values():
    speech_report(speech_run)
```

![Each curve shows the fraction of trials that have crossed the stated cutoff by each batch. The diamond shows the single planned decision. Both panels use A at 60%. The vertical scales differ.](figures/ch18-project.png)

Under equality, the final test rejected in 4,997 trials. Unadjusted monitoring rejected in 19,018, far below the independent calculation but almost four times the planned 5% rate. The adjusted rule rejected in 2,506. The simulation SEs for these three percentages were about 0.069, 0.124 and 0.049 percentage points respectively.

At $p_B=0.65$, the counts in the same order were 90,379, 93,873 and 73,905. The unadjusted rule's higher power comes with many extra false positives. Equal division of the error budget across ten looks costs power here.

<!-- page -->

### Step 7. Find the trials on which the rules disagree

All three rules use the same rows. To estimate how much unadjusted monitoring changes the chance of rejection, subtract the final decision from the unadjusted decision **within each trial**. Count a rejection as 1 and a nonrejection as 0. Write $D_i$ for this difference in trial $i$.

```python
def speech_changes(paths):
    fixed, peek, adjusted = speech_decisions(paths).T
    extra = peek.astype(int) - fixed.astype(int)
    print("Extra", extra.sum(), extra.mean(),
          extra.std(ddof=1) / np.sqrt(len(paths)))
    print("Adjusted only", (adjusted & ~fixed).sum())
    print("Fixed only", (fixed & ~adjusted).sum())

for speech_run in speech_paths.values():
    speech_changes(speech_run)
```

The operation `.T` gives one row per rule. The conversion `astype(int)` allows subtraction. For example, `adjusted & ~fixed` marks a rejection under the adjusted rule alone when comparing it with the final test. For the unadjusted rule minus the final rule, $D_i$ is 0 or 1. A final rejection always implies an unadjusted rejection. Thus each 1 represents an early crossing that would no longer pass at the planned end.

### The cost of acting on a temporary finding

Under equality the number of extra rejections is $19{,}018-4{,}997=14{,}021$. The mean difference is $\bar D=14{,}021/100{,}000=0.14021$. Because $D_i^2=D_i$, the sum of squared deviations is $R\bar D-R\bar D^2$. Divide by $R-1$ for the sample variance, then by $R$ for the estimated variance of the average.

$$
\widehat{\operatorname{SE}}(\bar D)=
\sqrt{\frac{0.14021(1-0.14021)}{99{,}999}}
\approx0.00110.
$$

The estimated increase is 14.021 percentage points with a simulation SE of about 0.11 points. With B at 65%, the gain in power is only $(93{,}873-90{,}379)/100{,}000=0.03494$, or 3.494 points.

### Can adjustment ever catch something the final test misses?

Yes. Under equality there were 1,234 adjusted-only rejections and 3,725 final-only rejections. A very small early $p$-value can rise again. A final $p$-value between 0.005 and 0.05 can also occur with no earlier crossing. Check the counts by starting from the final rejections and swapping those cases. We get $4{,}997-3{,}725+1{,}234=2{,}506$.

<!-- page -->

### Step 8. Design a trial with one early decision

Suppose the team needs a chance to stop early and wants at least 80% power at a five-point gain. Compare one more design **for a future trial**. Check after batches 5 and 10 only. Divide 0.05 between those two looks, allowing 0.025 at each. Stop early if the first $p$-value is at most 0.025 in this two-look schedule.

```python
def speech_two(paths):
    two = paths[:, [4, 9]]
    reject_two = speech_decisions(two)[:, 2]
    early = two[:, 0] <= 0.025
    users = np.where(early, 2_000, 4_000)
    print(reject_two.mean(), early.mean(), users.mean())

for speech_run in speech_paths.values():
    speech_two(speech_run)
```

Columns 4 and 9 are the fifth and tenth looks because counting begins at zero. Passing only these columns makes the adjusted rule divide by two. Index 2 selects its decisions from the three output columns. An early stop uses $5(400)=2{,}000$ users across both arms. Reaching the end uses $10(400)=4{,}000$.

| True B rate | Reject at either look | Stop early | Mean total users |
|---:|---:|---:|---:|
| 60% | 4.242% | 2.473% | 3,950.54 |
| 65% | 86.025% | 52.768% | 2,944.64 |

At a B rate of 65%, the average enrollment is $2{,}000(0.52768)+4{,}000(1-0.52768)=2{,}944.64$. This assumes enrollment pauses at each decision and all outcomes are available then.

> **Recommendation.** With one early decision we reached the power goal in this simulation and saved about 1,055 users on average at the proposed improvement. If the team can wait, a single final test gave higher power. We checked only one null rate. Check other plausible rates before adopting this design.

### Your turn

Submit a short plan stating the population, outcome, enrollment limit, analysis times and decision rule. Change the early look to batch 2. Predict the direction of the change in average enrollment at a five-point gain, then verify it. An early stop now uses 800 users.

**Check your prediction.** Use columns 1 and 9. At a B rate of 65%, mean enrollment rises to 3,297.89. Each early stop saves more, but fewer trials stop early.

> **Next chapter.** Can we use features of a delivery to predict its duration or its chance of arriving late? Chapter 19 introduces linear and logistic regression.
