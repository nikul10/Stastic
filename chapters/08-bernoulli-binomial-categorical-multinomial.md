# Chapter 8 · Bernoulli, binomial, categorical and multinomial distributions

## 1. Why it matters in AI

A support assistant can do one of three things when a new request arrives. It can answer, ask a follow-up question or hand the request to a person. Suppose it hands off 20% of requests. A teammate offers to take two handoffs for every ten new requests.

**How often will a batch of ten need more help?** Two is the expected number of handoffs. The teammate needs the probability of getting three or more. Those are different questions, and the difference matters when a queue starts to grow.

A **trial** is one repetition of an experiment. Here one trial is the first decision on one new request. A **label** names the outcome. A **batch** is a collection of trials considered together. We can ask four questions about these decisions.

| What do we record? | One request | A batch of ten |
|:--|:--|:--|
| Only handoffs | Was it handed off? | How many handoffs? |
| All three actions | Which action? | How many of each? |

Each cell has a probability model of its own. We will build all four from the same experiment. The routing probabilities are teaching assumptions. We will also ask when those assumptions fail.

### A real example from handwriting recognition

Chapter 7's digit reader used images from [scikit-learn's handwritten digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Under one simulated review policy, the reader flagged 54 of 597 real test images for a person to check. The rest included both correct automatic readings and missed errors.

The mini project uses the reader's decisions on these images. We will draw batches of 20, count all three outcomes and determine the smallest review capacity that keeps the chance of overflow below 5% under a specified sampling rule. We will compare overflow probabilities and check whether the required capacity changes when we forbid repeated images.

> **Your goal.** Given an AI prediction task, state what one trial produces, what the batch summary keeps and which assumptions justify its distribution. Calculate a probability by hand, simulate the experiment and check it with a library.

<!-- page -->

## 2. Prerequisites and a short recap

### Probability, independence and indicators

A **random variable** assigns a number to an outcome. Its **distribution** specifies how probability is allocated among its possible values. For a discrete variable $X$, the **probability mass function** (PMF) gives $P(X=x)$, the chance of a particular value $x$.

If event $A$ has probability $p$, its complement has probability $1-p$. An **indicator** of $A$ is 1 when $A$ occurs and 0 otherwise. Chapter 7 gave its mean $p$ and variance $p(1-p)$.

Trials are **independent** here when learning earlier outcomes leaves the probabilities for the next trial unchanged, for every possible history of positive probability. We can then multiply the probabilities along a specified sequence. To combine different sequences that cannot occur together, add their probabilities.

### Counting positions

For a positive integer $n$, its **factorial** $n!$ multiplies the integers from 1 through $n$. Set $0!=1$. A **combination** is a selection that ignores the order in which we choose the positions. For integers $0\le k\le n$, the number of ways to choose $k$ positions among $n$ is

$$
\binom nk=\frac{n!}{k!(n-k)!}.
$$

Read the left side as “$n$ choose $k$.” Chapter 2 started with all $n!$ orderings, then divided out the $k!$ reorderings of the chosen positions and the $(n-k)!$ reorderings of the rest. For instance,

$$
\binom42=\frac{4!}{2!2!}=\frac{4\cdot3\cdot2\cdot1}{2\cdot2}
=\frac{24}{4}=6.
$$

### Adding counts and measuring spread

Write $E[X]$ for the probability-weighted mean and $\operatorname{Var}(X)$ for the average squared deviation from it. The **standard deviation** (SD) is the square root of the variance. For counts $X$ and $Y$ we have

$$
E[X+Y]=E[X]+E[Y].
$$

This always works for our finite counts. For independent counts we also have $\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)$. We will be careful about which counts are independent.

<!-- page -->

## 3. Intuition in plain English

### Slide a finger along a strip

Imagine a strip one meter long. Paint half of it for **answer** (A), the next three tenths for **ask** (Q) and the last two tenths for **handoff** (H). Close your eyes and put a finger down at a random position. Assume equal lengths have equal chances of being touched. A draw like this is called **uniform**.

Let $U$ be the position measured from the left as a fraction of the length. We use the interval $[0,1)$, which includes 0 and excludes 1. At a dividing line, take the color to its right. This gives every draw exactly one label.

![The strip assigns 50% of its length to A, 30% to Q and 20% to H. A draw of 0.72 lands in Q.](figures/ch08-routes.svg)

You can write down the label Q. Or, if all you care about is handoffs, write down 0. You have taken one draw and made two different records of it.

### Now make four fresh draws

Suppose the finger lands at $0.14,0.72,0.41,0.93$ in that order. Use the strip to fill the table.

| Draw | Position | Action | Handoff indicator |
|--:|--:|:--|--:|
| 1 | 0.14 | A | 0 |
| 2 | 0.72 | Q | 0 |
| 3 | 0.41 | A | 0 |
| 4 | 0.93 | H | 1 |

The sum in the last column is 1. If we tally every action instead, we get two A's, one Q and one H. We can store those counts as the ordered list $(2,1,1)$, always using the order A, Q, H.

> **Pause here.** A Q A H and H A Q A have the same counts. If someone hands you only the counts, can you tell which action came first? This lost information will explain the counting factor in our formulas.

<!-- page -->

## 4. Formal definitions

### 4.1 Bernoulli · One yes-or-no result

A **parameter** is a fixed number that specifies a model. A **Bernoulli distribution** has one parameter $p$, with $0\le p\le1$. It describes a variable $B$ that equals 1 with probability $p$ and 0 with probability $1-p$.

Write $B\sim\operatorname{Bernoulli}(p)$. The symbol $\sim$ here means “has the distribution.” The event recorded as 1 is traditionally called a **success**. This is a counting convention. We could choose a missed error as the success event even though it is undesirable.

$$
P(B=b)=
\begin{cases}
1-p & b=0,\\
p & b=1,\\
0 & \text{otherwise}.
\end{cases}
$$

For the support assistant, let $B=1$ mean a handoff. The handoff chance is $p=0.2$. The chance of no handoff is $1-p=0.8$. In terms of the strip, that 0.8 combines the first two colors, $0.5+0.3$.

### What the two numbers tell us

The parameter is a probability. The observation is an outcome. An assistant can assign a handoff probability of 0.2 to a request. After the action, the handoff indicator will be 0 or 1.

| Quantity | Meaning | Example |
|:--|:--|--:|
| $p$ | Chance of a handoff before the draw | 0.2 |
| $B$ | Indicator to be observed | 0 or 1 |
| $E[B]$ | Average indicator under the model | 0.2 |
| $\operatorname{Var}(B)$ | Spread in squared indicator units | $0.2(0.8)=0.16$ |

The endpoints are valid. If $p=0$, the result is always zero. If $p=1$, the result is always one. In both cases the variance is zero.

> **One trial is enough.** No assumption about other requests is needed to describe the handoff indicator for this one request. Assumptions about repeated draws enter when we build a batch model.

<!-- page -->

### 4.2 Binomial · A count of successes

A **binomial distribution** describes the number of successes in a fixed number of independent Bernoulli trials with a common success probability. Let $n$ be a nonnegative integer and $B_i$ the indicator on trial $i$ for $i=1,\ldots,n$. The symbol $\sum$ means add the terms.

$$
X=\sum_{i=1}^n B_i=B_1+\cdots+B_n,\qquad
X\sim\operatorname{Binomial}(n,p).
$$

For an integer $k$ between 0 and $n$, the PMF is

$$
P(X=k)=\binom nk p^k(1-p)^{n-k}.
$$

At any other value the probability is zero. Here $p^k$ means multiply $k$ copies of $p$, while $(1-p)^{n-k}$ accounts for the other trials. A factor used zero times contributes 1. This **empty product** convention also applies when the base is zero in these probability formulas.

### Check the story before using the formula

| Required for this construction | What it means for handoffs |
|:--|:--|
| A fixed $n$ | Take the next ten requests, regardless of their outcomes. |
| One of two outcomes per trial | Record handoff or no handoff. |
| One common $p$ | Each request has the same chance of handoff. |
| Independent trials | Earlier actions do not change the chances on the next request. |

For $n=10$ and $p=0.2$, $X$ can be any integer from 0 through 10. Its mean is $np=2$ and its variance is $np(1-p)=1.6$. We will derive these results in Section 5.

**Boundary checks.** With one trial, $X=B_1$ and the binomial becomes a Bernoulli. With no trials, the number of successes is zero with certainty. For $p=0$ the count is always 0, and for $p=1$ it is always $n$.

**A different stopping rule.** If you keep taking requests until the second handoff, the number of trials becomes random. The number of handoffs at the stopping time is already known. A fixed-$n$ binomial model does not describe the number of requests you had to wait.

<!-- page -->

### 4.3 Categorical · One label among several

A **category** or **class** is one possible label. A **categorical distribution** describes a single choice among $K$ classes. We take $K$ to be an integer at least 2. The classes must be mutually exclusive, so only one occurs, and exhaustive, so one must occur. Assign the labels positions $1,\ldots,K$.

A **vector** here means an ordered list of numbers. The **probability vector** $\boldsymbol p=(p_1,\ldots,p_K)$ puts the chance of class $j$ in position $j$. It obeys

$$
p_j\ge0\text{ for every }j,\qquad \sum_{j=1}^K p_j=1.
$$

Let $Y$ be the index of the chosen class. We write

$$
Y\sim\operatorname{Categorical}(\boldsymbol p),
\qquad P(Y=j)=p_j\quad (j=1,\ldots,K).
$$

An index identifies a label. It need not measure a quantity. Swapping the numbers assigned to answer and handoff changes the average index even though the support policy stays the same.

### Record a label with indicators

A **one-hot vector** is a list of zeros with a single 1 in the chosen position. Let $Z_j$ be the indicator that $Y=j$, and let $\boldsymbol Z=(Z_1,\ldots,Z_K)$. Each draw gives $\sum_j Z_j=1$.

| Label | Index $j$ | Probability $p_j$ | Observed one-hot vector |
|:--|--:|--:|:--|
| Answer (A) | 1 | 0.5 | $(1,0,0)$ |
| Ask (Q) | 2 | 0.3 | $(0,1,0)$ |
| Handoff (H) | 3 | 0.2 | $(0,0,1)$ |

Averaging each position separately gives $E[Z_j]=p_j$. The third position, for example, is a Bernoulli variable with parameter 0.2.

> **One label or many?** A photo can contain both a dog and a bicycle. Separate yes-or-no variables can record both. A single categorical label is appropriate only after you specify mutually exclusive choices, such as the one object a user clicked.

<!-- page -->

### 4.4 Multinomial · All the counts in a batch

A **multinomial distribution** describes the counts of $K$ labels in $n$ independent categorical trials with the same probability vector $\boldsymbol p$. The batch size $n$ is fixed before drawing. Let $Y_i$ be the class index on trial $i$. Write $Z_{ij}=1$ when $Y_i=j$, and zero otherwise.

The first index $i$ selects a trial, the second index $j$ a class. The total in class $j$ is $N_j=\sum_{i=1}^n Z_{ij}$. We collect the totals in a count vector.

$$
\boldsymbol N=(N_1,\ldots,N_K)
\sim\operatorname{Multinomial}(n,\boldsymbol p).
$$

For proposed counts $\boldsymbol k=(k_1,\ldots,k_K)$, each $k_j$ must be a nonnegative integer and their sum must be $n$. Otherwise the probability is zero. For valid counts the PMF is

$$
P(\boldsymbol N=\boldsymbol k)
=\frac{n!}{k_1!\cdots k_K!}\prod_{j=1}^K p_j^{k_j}.
$$

The symbol $\prod$ (capital pi) means multiply the terms. Here it expands to $p_1^{k_1}\cdots p_K^{k_K}$. A class with probability zero must have count zero. Its factor then contributes 1.

### Read the rows, then the columns

Here is the one-hot record of the strip example. In a table like this, each row sums to 1 because only one action occurs.

| Trial | Action | A | Q | H |
|--:|:--|--:|--:|--:|
| 1 | A | 1 | 0 | 0 |
| 2 | Q | 0 | 1 | 0 |
| 3 | A | 1 | 0 | 0 |
| 4 | H | 0 | 0 | 1 |
| Column totals | | **2** | **1** | **1** |

The count vector is $(2,1,1)$ and $2+1+1=4$. If we know there were two answers and one question, the four-trial total forces the last count to be one. Independent trials can produce dependent class totals.

The phrase **independent and identically distributed**, often abbreviated **i.i.d.**, summarizes the repeated-draw assumption. In this example it means each new action is drawn independently from the same three probabilities.

<!-- page -->

## 5. Derivations, step by step

### 5.1 From one draw to one indicator

Start with $0<p<1$. A Bernoulli probability can be written as a single expression for $b$ equal to 0 or 1.

$$
P(B=b)=p^b(1-p)^{1-b}.
$$

**Step 1. Check the two choices.** The exponent 1 keeps a factor. The exponent 0 turns it into 1.

$$
\begin{aligned}
P(B=1)&=p^1(1-p)^{1-1}=p(1-p)^0=p,\\
P(B=0)&=p^0(1-p)^{1-0}=1(1-p)^1=1-p.
\end{aligned}
$$

Adding gives $p+(1-p)=1$. The piecewise definition in Section 4.1 also covers $p=0$ and $p=1$ directly.

**Step 2. Find the first two moments.** A **moment** of order $r$ is the mean of the $r$th power of the variable. For $r=1$ and $r=2$, weight each possible power by the chance of that outcome.

$$
\begin{aligned}
E[B]&=0(1-p)+1p=p,\\
E[B^2]&=0^2(1-p)+1^2p=p,\\
\operatorname{Var}(B)&=E[B^2]-(E[B])^2=p-p^2=p(1-p).
\end{aligned}
$$

The equality $B^2=B$ holds for each observation because the only values are zero and one.

**Step 3. Locate the most variable Bernoulli trial.** Expand a square to see where $p(1-p)$ is largest.

$$
\begin{aligned}
\left(p-\frac12\right)^2&=p^2-p+\frac14,\\
\frac14-\left(p-\frac12\right)^2&=\frac14-p^2+p-\frac14\\
&=p-p^2=p(1-p).
\end{aligned}
$$

We subtract a nonnegative square from $1/4$. It is zero only at $p=1/2$. The variance reaches its maximum of $1/4$ there, and the SD reaches $\sqrt{1/4}=1/2$.

<!-- page -->

### 5.2 From one order to a binomial probability

Let $B_1,\ldots,B_n$ be independent Bernoulli trials with common parameter $p$. We want the probability that their sum $X$ is exactly $k$. First answer a narrower question.

**Step 1. What is the chance of one particular order?** Take four trials and the record $1,0,1,0$. By independence,

$$
\begin{aligned}
P(B_1=1,B_2=0,B_3=1,B_4=0)
&=p(1-p)p(1-p)\\
&=p^2(1-p)^2.
\end{aligned}
$$

A comma between conditions means they all hold. For any record of length $n$ with $k$ successes, there are $k$ factors of $p$ and $n-k$ factors of $1-p$. Their product is $p^k(1-p)^{n-k}$ regardless of order. Equal probabilities across trials are essential to this step.

**Step 2. How many records have the desired count?** Choose the $k$ positions for the ones. The rest must be zeros. Each choice gives a different record. With four slots and two ones the six choices give

| Positions holding ones | Record | Positions holding ones | Record |
|:--|:--|:--|:--|
| 1 and 2 | 1100 | 2 and 3 | 0110 |
| 1 and 3 | 1010 | 2 and 4 | 0101 |
| 1 and 4 | 1001 | 3 and 4 | 0011 |

In general there are $\binom nk$ records. Only one complete record can occur in a batch.

**Step 3. Add the disjoint cases.** Each term is the same, so repeated addition becomes multiplication.

$$
\begin{aligned}
P(X=k)
&=(\text{number of records})(\text{chance of one record})\\
&=\binom nk p^k(1-p)^{n-k}\\
&=\frac{n!}{k!(n-k)!}p^k(1-p)^{n-k}.
\end{aligned}
$$

For $p=0.2$ the chance of the particular record 1010 is $(0.2)^2(0.8)^2=0.04(0.64)=0.0256$. The chance of exactly two successes in any order is $6(0.0256)=0.1536$.

<!-- page -->

### 5.3 Why the binomial probabilities add to one

A probability model is **normalized** if all its masses sum to 1. We can verify the binomial formula by distributing multiplication over addition. Let $q=1-p$.

**Step 1. Expand three factors.** In each pair of parentheses, choose $p$ for a success or $q$ for a failure. Keep the ordering visible at first.

$$
\begin{aligned}
(p+q)^3&=(p+q)(p+q)(p+q)\\
&=(pp+pq+qp+qq)(p+q)\\
&=ppp+ppq+pqp+pqq\\
&\quad+qpp+qpq+qqp+qqq\\
&=p^3+3p^2q+3pq^2+q^3.
\end{aligned}
$$

The four terms on the last line represent exactly three, two, one and zero successes. The middle coefficients are 3 because three different orders give each of those two counts.

**Step 2. Use the same argument for $n$ factors.** Every term in the full expansion picks one number from every factor. Picking $p$ in $k$ positions and $q$ elsewhere produces $p^k q^{n-k}$. There are $\binom nk$ ways to make that choice.

$$
(p+q)^n=\sum_{k=0}^n\binom nk p^k q^{n-k}.
$$

This identity is the **binomial theorem**. Reading it from right to left and substituting $q=1-p$ gives

$$
\begin{aligned}
\sum_{k=0}^n P(X=k)
&=\sum_{k=0}^n\binom nk p^k(1-p)^{n-k}\\
&=(p+1-p)^n=1^n=1.
\end{aligned}
$$

**Step 3. Check with actual probabilities.** At $n=3$ and $p=0.2$, the masses for counts 0 through 3 are $0.8^3=0.512$, $3(0.2)(0.8)^2=0.384$, $3(0.2)^2(0.8)=0.096$ and $0.2^3=0.008$. Their sum is

$$
0.512+0.384+0.096+0.008=0.896+0.104=1.
$$

This check catches a missing counting factor. Without it the two middle terms would be much too small.

<!-- page -->

### 5.4 The center and spread of a binomial count

**Step 1. Add the indicators.** Keep the separate trial results visible. For each trial $i$, Section 5.1 gives $E[B_i]=p$. By linearity of expectation,

$$
\begin{aligned}
E[X]&=E[B_1+\cdots+B_n]\\
&=E[B_1]+\cdots+E[B_n]\\
&=\underbrace{p+\cdots+p}_{n\text{ terms}}=np.
\end{aligned}
$$

If the individual chances are all $p$, this mean holds even for dependent trials. The mean alone cannot establish that a count is binomial.

**Step 2. Use independence for the variance.** Independent indicators have additive variances. Each trial contributes $p(1-p)$.

$$
\begin{aligned}
\operatorname{Var}(X)
&=\operatorname{Var}(B_1)+\cdots+\operatorname{Var}(B_n)\\
&=\underbrace{p(1-p)+\cdots+p(1-p)}_{n\text{ terms}}\\
&=np(1-p),\\
\operatorname{SD}(X)&=\sqrt{np(1-p)}.
\end{aligned}
$$

For ten requests with handoff probability 0.2, the mean is $10(0.2)=2$, the variance is $10(0.2)(0.8)=1.6$ and the SD is $\sqrt{1.6}\approx1.265$ handoffs.

**Step 3. Convert the count to a fraction.** For $n>0$ write $\hat p=X/n$, read “p hat.” This is the **observed proportion**, the fraction of trials that succeeded. Chapter 7 showed that scaling a variable scales its variance by the square of the multiplier.

$$
\begin{aligned}
E[\hat p]&=\frac{1}{n}E[X]=\frac{np}{n}=p,\\
\operatorname{Var}(\hat p)&=\frac{1}{n^2}\operatorname{Var}(X)
=\frac{np(1-p)}{n^2}=\frac{p(1-p)}{n}.
\end{aligned}
$$

With ten requests the fraction has SD $\sqrt{0.16/10}\approx0.1265$. With 1,000 it has SD $\sqrt{0.16/1000}\approx0.01265$. A larger batch can have a more variable **count** and a more stable **fraction**.

<!-- page -->

### 5.5 How often will two handoff slots overflow?

Let $X$ count handoffs among ten independent requests, each with $p=0.2$. An **overflow** occurs when the count exceeds the available slots. Two slots suffice at $X=2$, so overflow means $X>2$.

**Step 1. Use the shorter sum.** The complement is $X\le2$. Its three possible counts are disjoint.

$$
P(X>2)=1-P(X\le2)=1-\big[P(X=0)+P(X=1)+P(X=2)\big].
$$

**Step 2. Compute each term.** The needed counts of positions are $\binom{10}0=1$, $\binom{10}1=10$ and $\binom{10}2=10\cdot9/2=45$. The chance of no handoff on one request is $1-0.2=0.8$.

$$
\begin{aligned}
P(X=0)&=1(0.8)^{10}=0.1073741824,\\
P(X=1)&=10(0.2)(0.8)^9=0.268435456,\\
P(X=2)&=45(0.2)^2(0.8)^8=0.301989888.
\end{aligned}
$$

**Step 3. Subtract from one.** The first two probabilities sum to $0.3758096384$. Adding the third gives $0.6777995264$. Thus

$$
P(X>2)=1-0.6777995264=0.3222004736.
$$

![Each dot marks the probability of one count. The dots to the right of the dashed line contribute to overflow. Counts near ten have tiny but positive probabilities.](figures/ch08-capacity.svg)

Two handoffs is the most likely single count. Yet in about **32.22%** of batches the team needs more than two slots. A team planning for a specific overflow limit needs the tail of the distribution, the probabilities beyond its proposed capacity.

<!-- page -->

### 5.6 The categorical formula and a one-hot observation

The strip in Section 3 works for any valid probability vector. Let $s_0=0$ and let $s_j=p_1+\cdots+p_j$ be the cumulative probability through category $j$. Then $s_K=1$.

**Step 1. Cut at the running totals.** Assign a uniform draw $U$ in $[0,1)$ to the unique category $j$ with $s_{j-1}\le U<s_j$. A uniform draw lands in a subinterval with probability equal to its length. Hence

$$
\begin{aligned}
P(Y=j)&=P(s_{j-1}\le U<s_j)\\
&=s_j-s_{j-1}\\
&=(s_{j-1}+p_j)-s_{j-1}=p_j.
\end{aligned}
$$

If $p_j=0$, both boundaries coincide. The interval is empty and no draw goes there.

**Step 2. Record the label as a one-hot vector.** For a proposed valid vector $\boldsymbol z=(z_1,\ldots,z_K)$ with a 1 in position $r$, the event $\boldsymbol Z=\boldsymbol z$ is precisely $Y=r$. Only the $r$th factor survives in the following product.

$$
P(\boldsymbol Z=\boldsymbol z)
=\prod_{j=1}^K p_j^{z_j}
=p_r^1\prod_{j\ne r}p_j^0=p_r.
$$

For Q in the assistant example, the probability is $(0.5)^0(0.3)^1(0.2)^0=1(0.3)(1)=0.3$. An invalid vector like $(1,1,0)$ has probability zero. Always check the one-hot condition before using the product.

**Step 3. Examine a single coordinate.** Position $j$ is 1 precisely when the draw falls in an interval of length $p_j$. Thus $Z_j$ is Bernoulli with

$$
E[Z_j]=p_j,\qquad \operatorname{Var}(Z_j)=p_j(1-p_j).
$$

The three coordinates for A, Q and H have means $0.5,0.3,0.2$. Their sum on any draw is exactly 1. If you tried drawing three independent indicators instead, all three could be 1 together with probability $0.5(0.3)(0.2)=0.03$. That would break the one-action rule.

<!-- page -->

### 5.7 How many orders hide behind one tally?

Take four independent actions with probabilities $0.5,0.3,0.2$ for A, Q and H. We want exactly two answers, one question and one handoff.

**Step 1. Calculate the probability of one order.** For A Q A H, multiply the four chances.

$$
P(\mathrm{AQAH})=0.5(0.3)(0.5)(0.2)=0.15(0.1)=0.015.
$$

Swapping the positions leaves the same four factors. It follows that every order giving our tally has probability 0.015.

**Step 2. Place the question, then the handoff.** There are four places for Q. After choosing one, there are three places left for H. Fill the two remaining places with A. This gives $4\cdot3\cdot1=12$ orders.

![Each row fixes the position of Q. Moving H through the three remaining positions gives three orders in each row. Every order leads to the same three counts.](figures/ch08-orders.svg)

**Step 3. Add the orders.** The twelve sequences are disjoint. Their combined probability is

$$
P(\boldsymbol N=(2,1,1))=12(0.015)=0.18.
$$

**Step 4. Check with a different placement order.** Choose the two A positions first, then the Q position, then the remaining H position. The result is

$$
\binom42\binom21\binom11=6\cdot2\cdot1=12.
$$

Both placement methods give the same twelve records. The next page generalizes this second method to any number of labels.

<!-- page -->

### 5.8 Derive the multinomial PMF

Let the desired counts be $k_1,\ldots,k_K$, adding to $n$. Each ordered sequence with those counts has probability $p_1^{k_1}\cdots p_K^{k_K}$ by independence and the common probability vector. We need to count the sequences.

**Step 1. Start with three labels.** Choose $k_1$ of $n$ slots for label 1. Choose $k_2$ of the remaining $n-k_1$ for label 2. This leaves $n-k_1-k_2=k_3$ for label 3. Call the number of arrangements $M$.

$$
\begin{aligned}
M&=\binom{n}{k_1}\binom{n-k_1}{k_2}\binom{k_3}{k_3}\\
&=\frac{n!}{k_1!(n-k_1)!}
  \frac{(n-k_1)!}{k_2!(n-k_1-k_2)!}\cdot1\\
&=\frac{n!}{k_1!k_2!(n-k_1-k_2)!}\\
&=\frac{n!}{k_1!k_2!k_3!}.
\end{aligned}
$$

The factorial of the number of remaining slots in the first denominator cancels the same factorial in the second numerator.

**Step 2. Repeat for $K$ labels.** Set $r_0=n$. Let $r_j=r_{j-1}-k_j$ be the number of slots left after placing label $j$. The last remainder $r_K$ is zero because the counts sum to $n$. The factor for placing label $j$ is $r_{j-1}!/(k_j!r_j!)$. Multiply the factors.

$$
\begin{aligned}
M&=\frac{r_0!}{k_1!r_1!}\,
   \frac{r_1!}{k_2!r_2!}\cdots
   \frac{r_{K-1}!}{k_K!r_K!}\\
&=\frac{r_0!}{k_1!\cdots k_K!\,r_K!}
=\frac{n!}{k_1!\cdots k_K!}.
\end{aligned}
$$

Every intermediate $r_j!$ cancels and $r_K!=0!=1$. This count is called the **multinomial coefficient**.

**Step 3. Combine the disjoint orders.** Multiply $M$ by the probability of one order.

$$
P(\boldsymbol N=\boldsymbol k)=
\frac{n!}{k_1!\cdots k_K!}p_1^{k_1}\cdots p_K^{k_K}.
$$

<!-- page -->

### 5.9 Check the formula by collapsing categories

**Check 1. Does the PMF sum to one?** Expand $(p_1+\cdots+p_K)^n$. Each of the $n$ factors supplies one of the $K$ labels, so each term before grouping corresponds to a complete ordered sequence. Group equal count vectors. Section 5.8 counted the number of terms in each group. Thus

$$
\begin{aligned}
\sum_{\boldsymbol k}P(\boldsymbol N=\boldsymbol k)
&=(p_1+\cdots+p_K)^n\\
&=1^n=1,
\end{aligned}
$$

where the sum runs over all valid count vectors. This is the **multinomial theorem** applied to probabilities.

**Check 2. What if there are only two labels?** Take $K=2$, $p_1=p$ and $p_2=1-p$. Once we have $k$ occurrences of the first label, the second count must be $n-k$. Substitute into the PMF.

$$
\begin{aligned}
P(N_1=k,N_2=n-k)
&=\frac{n!}{k!(n-k)!}p^k(1-p)^{n-k}\\
&=\binom nk p^k(1-p)^{n-k}.
\end{aligned}
$$

This is the binomial probability. With $n=1$, a multinomial count vector is one-hot, encoding one categorical observation. With $n=1$ and $K=2$, its first coordinate is a Bernoulli observation.

**Check 3. What if we care about a group of labels?** Let $G$ be a chosen set of class indices. Its probability on one trial is $p_G=\sum_{j\in G}p_j$ because the classes are mutually exclusive. Replace each label by 1 if it belongs to $G$ and 0 otherwise. The replacement uses only that trial's label, so independence across trials is preserved.

The resulting indicators are independent Bernoulli trials with common parameter $p_G$. Therefore

$$
\sum_{j\in G}N_j\sim\operatorname{Binomial}(n,p_G).
$$

For example, an automatic action is A or Q. Its probability is $0.5+0.3=0.8$. The number of automatic actions among ten requests is binomial with parameters 10 and 0.8. It also equals ten minus the handoff count.

<!-- page -->

### 5.10 How the class counts move together

Choose just one class $j$ in the grouping rule. Its count $N_j$ is binomial with parameters $n,p_j$. By Section 5.4,

$$
E[N_j]=np_j,\qquad \operatorname{Var}(N_j)=np_j(1-p_j).
$$

The expected counts add to $\sum_j np_j=n\sum_j p_j=n$, as they should. To study two different classes $j$ and $\ell$, we need one more calculation.

**Step 1. Recall covariance.** For variables $V$ and $W$ with means $\mu_V,\mu_W$, Chapter 7 defined covariance as the mean product of their deviations. Expand the product and take expectations.

$$
\begin{aligned}
\operatorname{Cov}(V,W)
&=E[(V-\mu_V)(W-\mu_W)]\\
&=E[VW]-\mu_WE[V]-\mu_VE[W]+\mu_V\mu_W\\
&=E[VW]-\mu_V\mu_W.
\end{aligned}
$$

**Step 2. Count pairs of positions.** The product $N_jN_\ell$ counts ordered pairs with label $j$ in the first position and label $\ell$ in the second. If there are three A's and two H's, for example, we can pair each A with either H in $3(2)=6$ ways.

A position cannot carry both labels. Of the $n$ choices for the first position, each leaves $n-1$ choices for the second. Each of these $n(n-1)$ pairs qualifies with probability $p_jp_\ell$ because distinct trials are independent. The product counts one indicator per qualifying pair. Adding their means gives

$$
E[N_jN_\ell]=n(n-1)p_jp_\ell.
$$

**Step 3. Subtract the product of the means.**

$$
\begin{aligned}
\operatorname{Cov}(N_j,N_\ell)
&=n(n-1)p_jp_\ell-(np_j)(np_\ell)\\
&=(n^2-n-n^2)p_jp_\ell=-np_jp_\ell.
\end{aligned}
$$

For a positive batch size and two positive probabilities this is negative. Each H occupies a position that cannot be A. If we generated independent binomial totals for each class, we would miss this relationship and their sum could differ from $n$.

<!-- page -->

### 5.11 Split a count after learning its total

Suppose a report says that $m$ of $n$ requests were automatic. An automatic action could be an answer or a question. How many of those $m$ were answers?

Let $a,q,h$ be the probabilities of A, Q and H. Set $s=a+q$ and assume $0<s<1$. Then $h=1-s$. Use $N_A,N_Q,N_H$ for the three counts and $T=N_A+N_Q$ for the automatic total. We want $P(N_A=r\mid T=m)$, with $0\le r\le m\le n$ and integer counts.

**Step 1. Identify the event in the numerator.** Having $r$ answers and $m$ automatic actions forces $m-r$ questions and $n-m$ handoffs. By the definition of conditional probability,

$$
P(N_A=r\mid T=m)
=\frac{P(N_A=r,N_Q=m-r,N_H=n-m)}{P(T=m)}.
$$

**Step 2. Calculate the two probabilities.** The numerator is multinomial. The denominator is binomial because A and Q are pooled into a single event of probability $s$.

$$
\begin{aligned}
P(N_A=r,N_Q=m-r,N_H=n-m)
&=\frac{n!\,a^r q^{m-r}h^{n-m}}{r!(m-r)!(n-m)!},\\
P(T=m)&=\frac{n!\,s^m h^{n-m}}{m!(n-m)!}.
\end{aligned}
$$

**Step 3. Divide and cancel.** Inverting the denominator cancels $n!$, $(n-m)!$ and $h^{n-m}$. Split $s^m$ into $s^r s^{m-r}$.

$$
\begin{aligned}
P(N_A=r\mid T=m)
&=\frac{m!}{r!(m-r)!}\frac{a^r q^{m-r}}{s^m}\\
&=\binom mr\left(\frac as\right)^r
\left(\frac qs\right)^{m-r}.
\end{aligned}
$$

Since $q/s=(s-a)/s=1-a/s$, the conditional count is binomial with $m$ trials and answer probability $a/s$. In the strip example, $a/s=0.5/0.8=5/8$. Learning that an action was automatic removes the handoff part of the strip. We measure the two remaining lengths relative to their combined length.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · One spoken word, two records

A voice assistant hears a short word. For this example suppose it assigns probabilities 0.45 to “cup,” 0.35 to “cap” and 0.20 to “cat.” Treat these three possibilities as exhaustive. Suppose the assistant **samples**, meaning it draws a candidate according to those probabilities.

What is the chance it draws “cap”? What is the chance its candidate starts with “ca”? Encode a draw of “cat” and find the variance of the indicator for the prefix “ca.”

**Step 1. Describe the single draw.** All three numbers are nonnegative. Their sum is $0.45+0.35+0.20=1$. Let $Y$ be the categorical index in the given word order.

| Word | Index | Chance | One-hot record |
|:--|--:|--:|:--|
| cup | 1 | 0.45 | $(1,0,0)$ |
| cap | 2 | 0.35 | $(0,1,0)$ |
| cat | 3 | 0.20 | $(0,0,1)$ |

Thus $P(Y=2)=0.35$. The record for “cat” is $(0,0,1)$.

**Step 2. Keep only the prefix.** A **prefix** is a beginning part of a word. Let $B=1$ if the sampled word starts with “ca” and $B=0$ otherwise. Either “cap” or “cat” qualifies. The draw cannot give both, so

$$
\begin{aligned}
P(B=1)&=P(Y=2)+P(Y=3)=0.35+0.20=0.55,\\
P(B=0)&=1-0.55=0.45.
\end{aligned}
$$

**Step 3. Calculate the spread.** The new variable is Bernoulli with $p=0.55$. Its mean is 0.55 and its variance is $0.55(1-0.55)=0.55(0.45)=0.2475$.

**Check the action rule.** If the software always chooses the most probable candidate, it chooses “cup” every time for this fixed input. The chance of outputting “cap” then becomes zero. To use a probability model for a program's output, first identify how it chooses that output.

<!-- page -->

### Example 2 · Intermediate · Does a majority vote help?

Three readers each classify an image as either a 3 or an 8. Suppose exactly one of these labels is correct. For this calculation each reader is correct with probability 0.8 and the three correctness indicators are independent. A **majority vote** takes the label chosen by at least two readers.

**Step 1. Name the count.** Let $X$ be the number of correct readers. The trial is one reader's decision, and success means a correct reading. Then $X\sim\operatorname{Binomial}(3,0.8)$. With two labels, the vote is correct exactly when $X=2$ or $X=3$.

**Step 2. Count cases with exactly two correct readers.** The single incorrect reader can be first, second or third. The probability of one particular order is $(0.8)^2(0.2)=0.64(0.2)=0.128$.

$$
P(X=2)=\binom32(0.8)^2(0.2)=3(0.128)=0.384.
$$

**Step 3. Include the case with three correct readers.** There is just one record with three successes.

$$
\begin{aligned}
P(X=3)&=(0.8)^3=0.512,\\
P(X\ge2)&=0.384+0.512=0.896.
\end{aligned}
$$

The vote raises the chance of a correct answer from 80% to 89.6% under these assumptions. The gain is $89.6-80=9.6$ percentage points.

**Step 4. Check the independence assumption.** Imagine instead that the second and third readers simply copy the first. Let $B$ be the first reader's correctness indicator. We have $X=3B$. If the first is correct all three are correct. If the first is wrong all three are wrong.

$$
P(X\ge2)=P(B=1)=0.8.
$$

The mean number correct is $3(0.8)=2.4$ under both models. The copying system cannot produce exactly two correct votes, while the independent system gives that event probability 0.384.

> **In practice.** Models trained on similar images may share mistakes, especially on ambiguous inputs. Measuring three individual success rates alone leaves the accuracy of their vote unresolved.

<!-- page -->

### Example 3 · Intermediate · How many attempts are enough?

A code generator makes independent attempts at the same task with a fixed sampling procedure. Each candidate has a 0.4 probability of passing a particular automatic check. A team wants at least a 95% chance that one or more candidates will pass. Find the smallest fixed batch size.

**Step 1. Write the complement.** For a proposed batch size $n$, let $X$ count passes. The chance of failing one check is $1-0.4=0.6$. All $n$ checks must fail for $X=0$.

$$
P(X=0)=\binom n0 (0.4)^0(0.6)^n=(0.6)^n.
$$

**Step 2. Translate the target.** We need $P(X\ge1)\ge0.95$. Replacing it by one minus the failure probability gives

$$
\begin{aligned}
1-(0.6)^n&\ge0.95,\\
1-0.95&\ge(0.6)^n,\\
(0.6)^n&\le0.05.
\end{aligned}
$$

In the second line we added $(0.6)^n$ to both sides and subtracted 0.95 from both sides.

**Step 3. Multiply until the condition holds.** Every extra independent attempt multiplies the all-fail probability by 0.6.

| $n$ | All fail | At least one passes |
|--:|--:|--:|
| 1 | 0.600000 | 0.400000 |
| 2 | 0.360000 | 0.640000 |
| 3 | 0.216000 | 0.784000 |
| 4 | 0.129600 | 0.870400 |
| 5 | 0.077760 | 0.922240 |
| 6 | 0.046656 | 0.953344 |

The all-fail probability strictly decreases, so the first qualifying row gives the minimum. Five attempts fall short. **Six attempts** give a 95.3344% chance of at least one pass.

**Check the meaning of success.** The event is passing one specified check. A program can pass that check and fail on unseen inputs. Also, if the generator reads earlier failures and changes its strategy, the common independent-trial model needs to be reconsidered.

<!-- page -->

### Example 4 · Hard · Reconstruct a support report

Use the probabilities $P(\mathrm A)=0.5$, $P(\mathrm Q)=0.3$ and $P(\mathrm H)=0.2$ for each of six independent requests. Find the chance of exactly three answers, two questions and one handoff. Then suppose we learn that there was exactly one handoff. What is the chance of that same tally now?

**Step 1. Check the counts and one order.** The counts sum to $3+2+1=6$. One matching sequence is A A A Q Q H. It has probability

$$
(0.5)^3(0.3)^2(0.2)=0.125(0.09)(0.2)=0.00225.
$$

**Step 2. Count the matching orders.** Choose three of six positions for A. Of the three positions left, choose two for Q. The last is H.

$$
\frac{6!}{3!2!1!}=\frac{720}{6\cdot2\cdot1}=60.
$$

The unconditional probability, before learning anything about the batch, is $60(0.00225)=0.135$.

**Step 3. Restrict to batches with exactly one handoff.** The number of handoffs is binomial with $n=6$ and $p=0.2$. Its probability of being one is

$$
P(N_H=1)=6(0.2)(0.8)^5=1.2(0.32768)=0.393216.
$$

Every matching tally already has one handoff. The probability of the tally and the condition together is therefore 0.135. Divide by the probability of the condition.

$$
P(N_A=3,N_Q=2\mid N_H=1)
=\frac{0.135}{0.393216}\approx0.343323.
$$

**Step 4. Check by splitting the five automatic requests.** Among automatic actions the answer probability is $0.5/0.8=5/8$ and the question probability is $0.3/0.8=3/8$. By Section 5.11,

$$
\begin{aligned}
P(N_A=3\mid N_H=1)
&=\binom53\left(\frac58\right)^3\left(\frac38\right)^2\\
&=10\frac{125}{512}\frac9{64}
=\frac{11250}{32768}\approx0.343323.
\end{aligned}
$$

The two methods agree. Learning the handoff count changes which batches remain in the denominator.

<!-- page -->

### Example 5 · Hard · Two generated words

A toy language model generates two weather words. Each **token**, a unit of text produced in one step, is either “sun” (S) or “rain” (R). The first token is S with probability 0.6. The model uses the previous word to choose the next.

| First token | Chance of S next | Chance of R next |
|:--|--:|--:|
| S | 0.8 | 0.2 |
| R | 0.3 | 0.7 |

How likely is exactly one “sun”? Could we use a binomial count if each position individually has a 0.6 chance of “sun”?

**Step 1. Multiply along each path.** For dependent events, use the multiplication rule $P(A\text{ and }B)=P(A)P(B\mid A)$ from Chapter 4. The first word is R with probability $1-0.6=0.4$.

| Sequence | Probability calculation | Number of S tokens |
|:--|:--|--:|
| SS | $0.6(0.8)=0.48$ | 2 |
| SR | $0.6(0.2)=0.12$ | 1 |
| RS | $0.4(0.3)=0.12$ | 1 |
| RR | $0.4(0.7)=0.28$ | 0 |

**Step 2. Check each position and count.** The second word is S on SS or RS, so its probability is $0.48+0.12=0.60$. Both positions individually have the same chance of S. Yet the probability of exactly one S is

$$
P(\mathrm{SR})+P(\mathrm{RS})=0.12+0.12=0.24.
$$

**Step 3. Compare with fresh independent draws.** With two independent draws from the original distribution, exactly one S would have probability

$$
\binom21(0.6)(0.4)=2(0.24)=0.48.
$$

The independent model doubles the correct answer. Seeing S first raises the chance of S next from 0.6 to 0.8. The dependence makes repeats more common.

A language model can make a categorical choice at every step while the count across the sentence fails to be binomial. The preceding text can change the next probability vector. Chapter 26 develops this idea for longer sequences.

<!-- page -->

### Example 6 · Hard · Can the same item appear twice?

A drawer contains three blue pens and two black pens. Select three pens at random. At each draw every available pen has an equal chance. Find the chance of selecting exactly two blue pens under two procedures.

**Procedure 1. Replace the pen after each draw.** Return the pen and mix thoroughly before drawing again. The blue chance remains $3/5$ and the draws are independent. For $X$ the number of blue draws,

$$
\begin{aligned}
P(X=2)&=\binom32\left(\frac35\right)^2\frac25\\
&=3\frac9{25}\frac25=\frac{54}{125}=0.432.
\end{aligned}
$$

**Procedure 2. Set each drawn pen aside.** Now we sample **without replacement**. After a blue first draw, two of the four remaining pens are blue. After a black first draw, three of the four are blue. The first result changes the next probability.

Label the five pens individually. Each ordered selection of three distinct pens has probability $(1/5)(1/4)(1/3)=1/60$. Each unordered set of three pens can arrive in $3!=6$ orders, so all sets have equal probability $6/60=1/10$.

**Step 1. Count all sets.** There are $\binom53=5\cdot4\cdot3/(3\cdot2\cdot1)=10$.

**Step 2. Count favorable sets.** There are $\binom32=3$ ways to choose two blue pens. Each allows $\binom21=2$ choices for the black pen. Multiply to obtain $3(2)=6$ sets.

**Step 3. Divide by the total.**

$$
P(X=2)=\frac{\binom32\binom21}{\binom53}=\frac{6}{10}=0.6.
$$

This count model for uniform sampling from two groups without replacement is called the **hypergeometric distribution**. We will use the same counting argument in the mini project.

> **A fast diagnostic.** If you know how many items of each type remain, ask whether the most recent draw changes those numbers. A finite collection can supply independent trials when you replace each item and draw afresh.

<!-- page -->

## 7. Python lab

### 7.1 Build a binomial PMF from scratch

Run the blocks in order or run the companion Python file. We tested Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Install the libraries with `python -m pip install numpy scipy scikit-learn`.

To compute $\binom nk$, start with $\binom n0=1$ and move from $i-1$ to $i$ selected positions. Dividing neighboring factorial formulas gives

$$
\frac{\binom ni}{\binom n{i-1}}
=\frac{n!}{i!(n-i)!}\frac{(i-1)!(n-i+1)!}{n!}
=\frac{n-i+1}{i}.
$$

The factors cancel because $i!=i(i-1)!$ and $(n-i+1)!=(n-i+1)(n-i)!$. Multiply by the numerator before dividing. Each new coefficient is an integer, so integer division `//` is exact at every step.

```python
import numpy as np

def integer(x):
    return (isinstance(x, (int, np.integer))
            and not isinstance(x, bool))

def choose(n, k):
    if not integer(n) or n < 0:
        raise ValueError("Use a nonnegative integer n.")
    if not integer(k) or k < 0 or k > n:
        return 0
    n, k = int(n), int(k)
    result = 1
    for i in range(1, k + 1):
        result = result * (n - i + 1) // i
    return result

def bin_mass(n, k, p):
    if not 0 <= p <= 1:
        raise ValueError("p must lie in [0, 1].")
    ways = choose(n, k)
    if ways == 0:
        return 0.0
    return ways * p**k * (1 - p)**(n - k)

mass = np.array([bin_mass(10, k, 0.2) for k in range(11)])
print(mass[:3], mass[3:].sum())
np.testing.assert_allclose(mass.sum(), 1)
```

The helper `integer` accepts ordinary and NumPy integers and excludes true or false values. The array `mass` stores one probability at each position from 0 through 10. The slice `mass[3:]` starts at three handoffs. Its sum is approximately 0.32220047. The final check allows tiny computer rounding differences in the total.

<!-- page -->

### 7.2 Build the multinomial PMF

Start with $n$ unfilled positions. At each class, choose its positions from the slots left and multiply by its probability raised to its count. The variable `ways` accumulates the number of orders. The variable `weight` accumulates the probability of a particular order.

```python
def probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("Use a list of at least two chances.")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Use finite probabilities in [0, 1].")
    if not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("The probabilities must sum to 1.")
    return p / p.sum()

def multi_mass(n, counts, p):
    p = probabilities(p)
    if not integer(n) or n < 0:
        raise ValueError("Use a nonnegative integer n.")
    if len(counts) != len(p):
        raise ValueError("Use one count per probability.")
    if any(not integer(k) or k < 0 for k in counts):
        return 0.0
    if sum(counts) != n:
        return 0.0
    left, ways, weight = int(n), 1, 1.0
    for k, chance in zip(counts, p):
        ways *= choose(left, k)
        weight *= chance**k
        left -= int(k)
    return ways * weight

route = [0.5, 0.3, 0.2]
print(multi_mass(4, [2, 1, 1], route))
print(multi_mass(6, [3, 2, 1], route))
```

The helper `probabilities` accepts a one-dimensional list of finite probabilities. It allows a rounding error of $10^{-12}$ in the sum, then removes that small discrepancy by dividing by the sum. Missing or excess probability beyond that tolerance raises an error.

The call `zip(counts, p)` pairs the first count with the first probability, then the second pair and so on. The results are 0.18 and approximately 0.135. The program returns zero for an impossible count vector. A probability list of the wrong length signals a data error instead.

These direct formulas are for small examples. Very large counting factors can exceed the range of a computer's floating-point numbers, and tiny products can round to zero. We will also use library functions designed for probability calculations.

<!-- page -->

### 7.3 Simulate a categorical draw and count its labels

A **simulation** uses random numbers to imitate an experiment. The strip method needs only draws between 0 and 1. For A, Q and H the running totals are $0.5,0.8,1$. Omit the last point because every draw is below 1. Two internal cuts separate the three intervals.

Python counts positions from 0. The labels A, Q and H have code values 0, 1 and 2 here, corresponding to mathematical indices 1, 2 and 3.

```python
def draw_labels(rng, p, shape):
    p = probabilities(p)
    cuts = p.cumsum()[:-1]
    u = rng.random(shape)
    return np.searchsorted(cuts, u, side="right")

def tally(labels, classes):
    columns = []
    for j in range(classes):
        columns.append((labels == j).sum(axis=1))
    return np.column_stack(columns)

rng = np.random.default_rng(808)
runs = 200_000
labels = draw_labels(rng, route, (runs, 6))
counts = tally(labels, 3)
first = labels[:, 0]
print(np.bincount(first, minlength=3) / runs)
print(counts.mean(axis=0))
assert (counts.sum(axis=1) == 6).all()
```

The method `cumsum` adds from left to right. The slice `[:-1]` removes the last total. The function `searchsorted` finds where a value belongs in the sorted list of cuts. With `side="right"` a draw exactly on a cut enters the interval to its right. For cuts $0.5,0.8$ the draw 0.72 has one cut to its left, giving code 1 for Q.

A **seed**, here 808, fixes the generator's starting state. The shape `(runs, 6)` gives one row per simulated batch and one column per request. In `tally` the comparison `labels == j` marks occurrences of label `j` with true. Summing across a row counts those occurrences. We stack the class counts side by side.

| Summary | A | Q | H |
|:--|--:|--:|--:|
| Model probability | 0.50 | 0.30 | 0.20 |
| Fraction on first draw | 0.49723 | 0.30226 | 0.20051 |
| Expected count in six | 3.0 | 1.8 | 1.2 |
| Observed average count | 2.99805 | 1.80013 | 1.20182 |

The slice `labels[:, 0]` takes the first draw from each batch. The function `bincount` counts how often each integer code occurs. Every batch must sum to six, even though its three counts vary.

<!-- page -->

### 7.4 Measure overflow, a full tally and a conditional chance

First simulate the handoff indicator directly. A uniform draw below 0.2 signals a handoff. This places the success interval at the start of the strip. Its length is the same 0.2 used for H at the end of our three-color strip.

Then reuse the six-request batches from Section 7.3 for the tally in Example 4. Each row of `counts` stores the numbers of A, Q and H in that order.

```python
handoff = rng.random((runs, 10)) < 0.2
X = handoff.sum(axis=1)
print(handoff[:, 0].mean(), X.mean(), X.var())
print((X > 2).sum(), (X > 2).mean())

match = (counts == [3, 2, 1]).all(axis=1)
one_h = counts[:, 2] == 1
print(match.sum(), match.mean(), one_h.sum())
print(match[one_h].mean())

answers = counts[:, 0]
questions = counts[:, 1]
cov = ((answers - answers.mean()) *
       (questions - questions.mean())).mean()
print(cov)
```

A **mask** is a list of true or false values. On a mask the mean is the fraction of true values. The method `all(axis=1)` requires every entry in a row to match. Indexing `match[one_h]` keeps only batches with one handoff.

| Quantity | By hand | Simulation |
|:--|--:|--:|
| Handoff on one trial | 0.200000 | 0.200810 |
| Mean count in ten | 2.000000 | 2.000455 |
| Variance of count in ten | 1.600000 | 1.598315 |
| More than two in ten | 0.322200 | 0.322835 |
| Counts $(3,2,1)$ in six | 0.135000 | 0.134140 |
| Same counts given one H | 0.343323 | 0.343025 |

Of 200,000 ten-request batches, 64,567 overflowed. In the six-request experiment 26,828 batches matched the target. Restricting the denominator to the 78,210 batches with one H gives $26828/78210\approx0.343025$.

Finally, we center the A and Q counts by subtracting their respective averages. The mean product is about $-0.90023$. The theoretical covariance is $-6(0.5)(0.3)=-0.9$.

<!-- page -->

### 7.5 Simulate the choices in the worked examples

For the words in Example 1 use code 0 for “cup,” 1 for “cap” and 2 for “cat.” A code different from zero means the word begins with “ca.”

For the vote, draw three independent correctness indicators. If the other two voters copy the first, the vote outcome is just the first column. For the code generator, draw six pass indicators and compare the first five with the full six.

```python
words = draw_labels(rng, [0.45, 0.35, 0.20], runs)
print((words == 1).mean(), (words != 0).mean())

votes = rng.random((runs, 3)) < 0.8
print((votes.sum(axis=1) >= 2).mean(), votes[:, 0].mean())

passes = rng.random((runs, 6)) < 0.4
print(passes[:, :5].any(axis=1).mean())
print(passes.any(axis=1).mean())

sun1 = rng.random(runs) < 0.6
sun2 = rng.random(runs) < np.where(sun1, 0.8, 0.3)
fresh = rng.random(runs) < 0.6
print(sun1.mean(), sun2.mean())
print((sun1 != sun2).mean(), (sun1 != fresh).mean())
```

The method `any(axis=1)` checks whether at least one entry in a row is true. The slice `:5` uses the first five attempts. Sharing those first five makes the comparison easy to interpret. An extra attempt can rescue a failed batch and cannot undo an earlier pass.

For the language model, `np.where` chooses the second-step probability after seeing the first word. The comparison `sun1 != sun2` is true precisely when one of the two words is “sun.” A fresh draw at the fixed probability 0.6 supplies the independent comparison.

| Event | By hand | Simulation |
|:--|--:|--:|
| Draw “cap” | 0.350000 | 0.348115 |
| Draw a word starting with “ca” | 0.550000 | 0.548480 |
| Correct majority, independent | 0.896000 | 0.895570 |
| Correct majority, copied | 0.800000 | 0.799210 |
| Pass at least once in five | 0.922240 | 0.922525 |
| Pass at least once in six | 0.953344 | 0.953785 |
| One “sun,” dependent | 0.240000 | 0.239095 |
| One “sun,” independent | 0.480000 | 0.480045 |

The simulated fractions of “sun” at the two dependent positions are 0.599255 and 0.598860. Both are close to 0.6. Checking the counts reveals a difference that those two individual fractions barely show.

<!-- page -->

### 7.6 Simulate sampling without replacement

For the pen drawer, keeping a list of every pen is optional because we only want the blue count. Call a blue pen **marked**. After $i$ draws suppose we have collected $b$ marked items. There are $5-i$ items left, $3-b$ of them marked. The next chance of blue is $(3-b)/(5-i)$.

We can run many drawers in parallel. The array `hits` holds one accumulated count per simulation. In the code, `total` is the initial number of objects and `marked` the initial number of marked objects.

```python
replaced = rng.random((runs, 3)) < 3/5
print((replaced.sum(axis=1) == 2).mean())

def sample_distinct(rng, runs, total, marked, n):
    if not all(integer(v) for v in [runs, total, marked, n]):
        raise ValueError("Use integer counts.")
    if runs < 1 or not 0 <= marked <= total or not 0 <= n <= total:
        raise ValueError("Inconsistent population or draw size.")
    hits = np.zeros(runs, dtype=int)
    for i in range(n):
        chance = (marked - hits) / (total - i)
        hits += rng.random(runs) < chance
    return hits

blue = sample_distinct(rng, runs, 5, 3, 3)
print((blue == 2).mean())
```

Initially every drawer has zero hits. At each step `chance` contains one probability per drawer. The comparison produces true for a new marked draw and false otherwise. Adding those values to `hits` increases the right counts by one. The loop ends after $n$ draws.

For the first step every chance is $3/5$. On the second step a drawer that already gave a blue pen uses $(3-1)/(5-1)=1/2$. A drawer that gave a black pen uses $(3-0)/(5-1)=3/4$.

| Chance of two blue pens in three draws | By hand | Simulation |
|:--|--:|--:|
| With replacement | 0.432000 | 0.432470 |
| Without replacement | 0.600000 | 0.600955 |

This is a direct simulation of the changing probabilities. The same procedure will let us compare two ways of sampling images in the mini project.

<!-- page -->

### 7.7 Check the formulas with SciPy

The library `scipy.stats` supplies distribution objects. Their `pmf` method gives the probability at a specific value. The **survival function** `sf(c)` gives $P(X>c)$. The strict inequality matches overflow when $c$ slots are available.

The library's multinomial distribution with one trial gives a categorical outcome in one-hot form. For multiple trials its `cov()` result is a square table. Entry $[i,j]$ holds the covariance of those two Python count columns. The diagonal contains their variances.

```python
from scipy import stats

binary = stats.bernoulli(0.2)
batch = stats.binom(10, 0.2)
six = stats.multinomial(n=6, p=route)
one = stats.multinomial(n=1, p=route)

np.testing.assert_allclose(binary.pmf([0, 1]), [0.8, 0.2])
np.testing.assert_allclose(batch.pmf(np.arange(11)), mass)
np.testing.assert_allclose(batch.sf(2), mass[3:].sum())
np.testing.assert_allclose(one.pmf([0, 1, 0]), 0.3)
np.testing.assert_allclose(six.pmf([3, 2, 1]), 0.135)
np.testing.assert_allclose(six.cov()[0, 1], -0.9)

conditional = six.pmf([3, 2, 1]) / stats.binom.pmf(1, 6, 0.2)
np.testing.assert_allclose(conditional,
                           stats.binom.pmf(3, 5, 5/8))
print(batch.sf(2), conditional)
```

For `batch.pmf`, the function `np.arange(11)` supplies all integer counts from 0 through 10. We check all eleven probabilities. The library and scratch formulas agree, up to rounding. The last line gives the overflow probability 0.3222004736 and the conditional probability 0.3433227539 to ten decimal places.

### Which side of the threshold?

For an integer count $X$, “at least three” means $X\ge3$, equivalently $X>2$. Thus `batch.sf(2)` is correct. Using `batch.sf(3)` would lose every batch with exactly three handoffs. The probability lost is

$$
\binom{10}{3}(0.2)^3(0.8)^7=120(0.008)(0.2097152)=0.201326592.
$$

A single index change would drop about one fifth of all batches from the estimate.

<!-- page -->

### 7.8 Use the library samplers and test the boundaries

NumPy's random generator implements all four sampling tasks. A binomial draw with $n=1$ gives a Bernoulli result. The function `choice` selects a single class index. The function `multinomial` returns a row of counts per batch.

```python
lib = np.random.default_rng(809)
single = lib.binomial(1, 0.2, size=runs)
totals = lib.binomial(10, 0.2, size=runs)
action = lib.choice(3, size=runs, p=route)
vectors = lib.multinomial(6, route, size=runs)

print(single.mean(), (totals > 2).mean())
print(np.bincount(action, minlength=3) / runs)
print((vectors == [3, 2, 1]).all(axis=1).mean())
print(stats.hypergeom.pmf(2, 5, 3, 3))
```

The library run gives 0.199280 for one handoff, 0.322360 for overflow in ten and 0.134305 for the target tally in six. The observed class fractions are $0.49867,0.30081,0.20052$. We used a different seed, so these numbers need only be close to the probabilities. For the pen problem, `hypergeom.pmf(2, 5, 3, 3)` asks for two marked draws from a population of five containing three marked items, with three draws without replacement. It returns 0.6 up to rounding.

### Checks that do not depend on luck

```python
for n in range(7):
    for k in range(n + 1):
        a = multi_mass(n, [k, n-k], [0.2, 0.8])
        np.testing.assert_allclose(a, bin_mass(n, k, 0.2))

all_masses = []
for a in range(7):
    for q in range(7 - a):
        h = 6 - a - q
        all_masses.append(multi_mass(6, [a, q, h], route))
np.testing.assert_allclose(sum(all_masses), 1)

assert bin_mass(0, 0, 0.2) == 1
assert bin_mass(3, 0, 0) == 1
assert bin_mass(3, 3, 1) == 1
assert multi_mass(3, [1, 1, 0], route) == 0
assert multi_mass(2, [0, 2], [0, 1]) == 1
assert multi_mass(2, [1, 1], [0, 1]) == 0
```

The first loop compares two-category counts with the binomial for all batch sizes up to six. The next loop visits every valid triple with sum six. Once the answer count `a` and question count `q` are chosen, the handoff count is forced. The remaining checks cover an empty batch, guaranteed outcomes, inconsistent totals and zero-probability classes.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Choosing a trial

**“The task has two labels, so I should use a binomial.”** One yes-or-no observation is Bernoulli. A binomial count needs a fixed number of independent trials with the same chance of success. Name the trial and state what the variable records before choosing a distribution.

**“The probabilities differ, so I’ll put their average into the binomial formula.”** Suppose two independent requests have handoff chances 0.1 and 0.9. Their average chance is 0.5. The probability of two handoffs is $0.1(0.9)=0.09$. Substituting a common 0.5 would give $0.5^2=0.25$. Both models predict one handoff on average.

**“Every position has the same chance, so the positions are independent.”** In the weather example both positions produced “sun” 60% of the time under the model. Learning the first result still changed the second probability. Check what would happen if the earlier outcome were revealed.

### Reading a probability vector

**“A row of probabilities is a one-hot record.”** The vector $(0.5,0.3,0.2)$ gives three chances before the draw. The vector $(0,1,0)$ says that Q occurred. If classes can overlap, first decide whether the task needs several indicators or a new set of mutually exclusive labels.

**“Each count is binomial, so I can generate them separately.”** In a multinomial sample every class draws on the same $n$ positions. Generate the shared labels and count each class, or use a multinomial sampler. Check the row sums.

### Asking for the intended event

**“Multiply by the number of orders every time.”** Multiplying individual probabilities gives the chance of one specified independent sequence. Include the counting factor when any order with the target counts qualifies. If the probabilities change with position or history, qualifying orders may have different chances. Add their probabilities individually.

**“I have fewer reviews than slots on average, so overflow is rare.”** An average gives no specific guarantee about a threshold. Calculate $P(X>c)$ for capacity $c$. Check whether repeated requests, distinct sampling or changes in traffic affect that calculation.

**“A close simulation proves the model is realistic.”** Drawing from our own assumptions checks the math and code. To test the assumptions, inspect real batches for changes in class frequencies and clusters of related observations.

<!-- page -->

## 9. Exercises and full solutions

Identify one trial and its possible outcomes. Keep probabilities exact until the last step.

### Easy

**1. Catch a smile.** A portrait shows a smile with probability $0.8$. Let $X$ equal one for a smile and zero otherwise. Name its distribution and find its mean and variance.

**2. Encode a sound.** A game plays exactly one sound. In order, bell, whistle and chime have probabilities $0.4,0.35,p_3$. Find $p_3$, encode a whistle as a one-hot vector and give its probability.

**3. Close the studio.** A studio counts successful exports. Find the count distribution for zero exports attempted. Repeat for seven independent attempts that each succeed with certainty.

### Medium

**4. Count folding bikes.** Five cyclists arrive independently. Each rides a folding bike with probability $1/5$. Find the probabilities of exactly two folding bikes and of at least one.

**5. Arrange a mosaic.** Five tiles independently show red, green or blue with probabilities $0.4,0.4,0.2$. Compare the probability of the exact sequence RRGGB with that of the same counts in any order.

**6. Check the labels.** An image model can tag each picture with sea, boat, both or neither. Can counts of the two tags across 50 pictures form a two-category multinomial? Suggest a repair.

**7. Pool habitats.** Eight map patches independently show river, lake or field with probabilities $1/6,1/3,1/2$. Water means river or lake. Find the distribution of the water count and the probability of exactly three water patches.

### Hard

**8. Split the water count.** Given exactly three water patches in Exercise 7, find the probability that exactly two show rivers. Check using the original three categories.

**9. Compare habitats.** For Exercise 7, find the variance of each water category’s count and their covariance. Explain its sign.

**10. Audit repeated frames.** Four independent clips each show a deer with probability $1/4$. Three frames from each clip all share its deer label. Find the probability of exactly three deer frames and the variance of the deer frame count. Can a binomial model with 12 trials work?

<!-- page -->

### Solutions 1–3

**1. Catch a smile.** There is one portrait and the outcome is binary. Thus $X$ is Bernoulli with $p=0.8$. The two possible values have probabilities $P(X=1)=0.8$ and $P(X=0)=1-0.8=0.2$. Weight each value by its probability.

$$
E[X]=1(0.8)+0(0.2)=0.8.
$$

Squaring either zero or one returns the same number. Consequently $X^2=X$ and $E[X^2]=0.8$. The variance is

$$
\operatorname{Var}(X)=E[X^2]-E[X]^2=0.8-0.64=0.16.
$$

The Bernoulli shortcut $p(1-p)=0.8(0.2)=0.16$ agrees. An individual portrait has a whole-number label even though the mean is fractional.

**2. Encode a sound.** One play gives one of $K=3$ categories. The categorical probabilities must sum to one. Subtract the two known probabilities to find the third.

$$
p_3=1-0.4-0.35=0.6-0.35=0.25.
$$

Use positions in the given order. A whistle occupies the second position, so its one-hot vector is $(0,1,0)$. The middle one records that a whistle occurred. The zeros rule out bell and chime on that play. This vector occurs with probability $0.35$. The probability vector $(0.4,0.35,0.25)$ describes the chances before the sound plays.

**3. Close the studio.** Write $X$ for the number of successful exports. With zero attempts the only possible record is the empty list. It contains no successes. Therefore $P(X=0)=1$ and every other count has probability zero, whatever the success probability would have been for one attempt.

With seven attempts and $p=1$, all seven must succeed. The only possible count now is seven. Thus $P(X=7)=1$ and all other counts have probability zero. Both distributions have variance zero because the count never differs from its mean. Reasoning from the possible records also avoids having to evaluate a zero raised to the zeroth power.

<!-- page -->

### Solutions 4–6

**4. Count folding bikes.** Each cyclist gives one folding bike or none. The five independent trials share $p=1/5$, so the count $X$ is binomial. A particular pair of cyclists bringing folding bikes while the other three do not has probability $(1/5)^2(4/5)^3$. There are $\binom52=5\times4/2=10$ pairs. Their cases are disjoint, giving

$$
P(X=2)=10\left(\frac15\right)^2\left(\frac45\right)^3
=\frac{10\times64}{3125}=\frac{640}{3125}=0.2048.
$$

The complement of “at least one folding bike” is “no folding bikes.” The chance of that outcome is $(4/5)^5=1024/3125$. Hence $P(X\ge1)=1-1024/3125=2101/3125=0.67232$.

**5. Arrange a mosaic.** Let R mean red, G green and B blue. Independence lets us multiply the five probabilities for the fixed sequence.

$$
P(\mathrm{RRGGB})=(0.4)^2(0.4)^2(0.2)=0.0256(0.2)=0.00512.
$$

Let $N_1,N_2,N_3$ count red, green and blue. The event $(N_1,N_2,N_3)=(2,2,1)$ includes every order of those colors. There are $5!/(2!\,2!\,1!)=120/(2\times2\times1)=30$ such orders. Each has the same five probability factors. Summing their probabilities gives $30(0.00512)=0.1536$.

**6. Check the labels.** With two multinomial categories, each picture must add one to exactly one count. A picture with both tags adds two and one with neither adds zero. Even if these effects happen to cancel in a batch, the rule fails for individual pictures.

Use four categories instead. The possibilities are sea only, boat only, both and neither. Every picture now contributes once. If the pictures give independent outcomes with the same four probabilities, the four counts follow a multinomial distribution with $n=50$. To recover the sea total, add sea only and both. To recover the boat total, add boat only and both.

<!-- page -->

### Solutions 7–8

**7. Pool habitats.** Let $N_1,N_2,N_3$ count river, lake and field patches. Each patch has one label. Because river and lake are disjoint, the chance of water is

$$
p=\frac16+\frac13=\frac16+\frac26=\frac36=\frac12.
$$

Write $X=N_1+N_2$ for the water count. Each patch now contributes one for water or zero for field. This grouping uses only that patch’s label, so the eight independent trials remain independent. Each has the same water probability. Thus $X$ is binomial with $n=8$ and $p=1/2$.

Exactly three water patches leave $8-3=5$ field patches. Choose the three water positions in $\binom83=(8\times7\times6)/(3\times2\times1)=56$ ways. This gives

$$
P(X=3)=56\left(\frac12\right)^3\left(\frac12\right)^5
=\frac{56}{256}=\frac7{32}.
$$

**8. Split the water count.** Within water, the river share is $(1/6)/(1/2)=1/3$. The lake share is $1-1/3=2/3$. For any fixed set of three water positions, the three labels split independently with these probabilities. Every choice of positions gives the same chance of two rivers, so we can calculate it without knowing the positions.

$$
P(N_1=2\mid X=3)=\binom32\left(\frac13\right)^2\frac23
=3\cdot\frac19\cdot\frac23=\frac29.
$$

Check using all three habitat counts. Three water patches with two rivers require one lake and five fields. The multinomial coefficient is $8!/(2!\,1!\,5!)=(8\times7\times6)/2=168$. Therefore

$$
P(N_1=2,N_2=1,N_3=5)
=168\left(\frac16\right)^2\frac13\left(\frac12\right)^5
=\frac{168}{3456}=\frac7{144}.
$$

Divide this joint probability by $P(X=3)$ to restrict the denominator to maps with three water patches. The ratio $(7/144)/(7/32)=32/144=2/9$ confirms the result.

<!-- page -->

### Solutions 9–10

**9. Compare habitats.** Counting one habitat against all others gives a binomial count. For river and lake the variance rule $np_j(1-p_j)$ gives

$$
\begin{aligned}
\operatorname{Var}(N_1)&=8\cdot\frac16\cdot\frac56=\frac{40}{36}=\frac{10}9,\\
\operatorname{Var}(N_2)&=8\cdot\frac13\cdot\frac23=\frac{16}9.
\end{aligned}
$$

To find the covariance, use $\operatorname{Cov}(N_1,N_2)=E[N_1N_2]-E[N_1]E[N_2]$. The product $N_1N_2$ counts ordered pairs with a river patch in the first slot and a lake patch in the second. Either slot can refer to any position on the map. The two positions must differ. There are $8\times7=56$ ordered choices. Each qualifies with probability $(1/6)(1/3)=1/18$ by independence across patches. Adding the expected contributions gives $E[N_1N_2]=56/18$. The individual means are $8/6$ and $8/3$. Thus

$$
\operatorname{Cov}(N_1,N_2)=\frac{56}{18}-\frac86\cdot\frac83
=\frac{56-64}{18}=-\frac49.
$$

The negative sign reflects competition for positions. Any patch occupied by a river is unavailable to a lake.

**10. Audit repeated frames.** Let $Y$ count clips with deer. It is binomial with $n=4$ and $p=1/4$. Each such clip adds three deer frames, so the frame count is $X=3Y$. Exactly three deer frames require exactly one deer clip.

$$
P(X=3)=P(Y=1)=4\cdot\frac14\left(\frac34\right)^3=\frac{27}{64}.
$$

The clip count has variance $4(1/4)(3/4)=3/4$. Multiplying by three multiplies variance by nine. Hence $\operatorname{Var}(X)=9(3/4)=27/4$.

Every frame has deer probability $1/4$. The expected count is $3E[Y]=3(4/4)=3$, so any 12-trial binomial model would need $12p=3$, or $p=1/4$. That model would give variance $12(1/4)(3/4)=9/4$. It would also assign positive probability to exactly one deer frame. Here the only possible counts are $0,3,6,9,12$ because the three labels within each clip always agree.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · One draw or a tally?

Choose the row by the question you want to answer. Choose the column by whether you record one draw or summarize a batch.

| Observation | One trial | Counts over $n$ trials |
|:--|:--|:--|
| Success or failure | Bernoulli | Binomial |
| One of $K$ labels | Categorical | Multinomial |

For the batch models assume a fixed nonnegative integer $n$, independent trials and the same probabilities on every trial. The labels cover every possible outcome, and each trial gives exactly one label.

### Two outcomes

Let $0\le p\le1$ be the chance of success. For an indicator $B$, $P(B=1)=p$, $P(B=0)=1-p$, $E[B]=p$ and $\operatorname{Var}(B)=p(1-p)$.

For the success count $X$ and integer $0\le k\le n$,

$$
P(X=k)=\binom nk p^k(1-p)^{n-k},\qquad
E[X]=np,\qquad \operatorname{Var}(X)=np(1-p).
$$

For $n>0$ the fraction $X/n$ has mean $p$ and variance $p(1-p)/n$. To find the chance of overflowing $c$ slots, subtract the probabilities of 0 through $c$ from 1.

### Several labels

Let $p_j\ge0$ be the chance of class $j$, with $\sum_{j=1}^K p_j=1$. One categorical observation $Y$ gives $P(Y=j)=p_j$. Its one-hot record puts a 1 in position $j$ and zeros everywhere else.

Let $\boldsymbol N$ count each class. For nonnegative integers $k_1,\ldots,k_K$ summing to $n$,

$$
P(\boldsymbol N=\boldsymbol k)
=\frac{n!}{k_1!\cdots k_K!}\prod_{j=1}^K p_j^{k_j}.
$$

- One count $N_j$ is binomial with mean $np_j$ and variance $np_j(1-p_j)$.
- For distinct classes $j,\ell$, $\operatorname{Cov}(N_j,N_\ell)=-np_jp_\ell$.
- Pool labels by adding their probabilities. To split a known group total, divide each class probability by the positive group probability.

> **Final check.** One specified order uses just the individual probability factors. A tally includes every matching order. Confirm that the proposed counts sum to the batch size and that the sampling procedure justifies the model.

<!-- page -->

### Mini project · How many reviewers should be on call?

Use Chapter 7's digit reader to plan a review queue. Each reviewer can take one image per batch. Choose the smallest number of slots that gives **less than a 5% chance of overflow** for a batch of 20 images. Prepare a short staffing recommendation that identifies your sampling assumptions.

### Step 1. Rebuild the labeled records

Continue from Section 7 with the imports and functions already defined. Use the [scikit-learn digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) in its original order. Each row stores 64 pixel values for one handwritten digit. As in Chapter 7, use the first 1,200 labeled rows to build one average image, called a **template**, for each digit. Reserve the other 597 rows for measuring outcomes.

Compare every test image with each template by adding up squared differences at the 64 pixel positions. Choose the digit with the lowest sum. A **review** is requested when the second-lowest sum minus the lowest is below 100. Only after deciding which images require review do we use the correct test labels to identify mistakes.

```python
from sklearn.datasets import load_digits

pixels, truth = load_digits(return_X_y=True)
train, test = pixels[:1200], pixels[1200:]
scores = []
for digit in range(10):
    template = train[truth[:1200] == digit].mean(axis=0)
    scores.append(((test - template)**2).sum(axis=1))

scores = np.column_stack(scores)
prediction = scores.argmin(axis=1)
ranked = np.sort(scores, axis=1)
review = (ranked[:, 1] - ranked[:, 0]) < 100
wrong = prediction != truth[1200:]

auto = ~review & ~wrong
missed = ~review & wrong
record = np.where(review, 1, np.where(wrong, 2, 0))
freq = np.array([auto.sum(), review.sum(), missed.sum()])
np.testing.assert_array_equal(np.bincount(record), freq)
p_file = freq / len(test)
print(freq, p_file)
```

In `load_digits` the option `return_X_y=True` returns the image rows and the labels separately. The loop builds one score column for each digit. The method `argmin` finds the column of the smallest score. Sorting the scores makes it easy to subtract the two smallest.

A tilde `~` reverses the truth values in a mask and `&` requires both conditions. A reviewed image enters the review group whether its prediction was correct or wrong. The last check verifies that the assigned codes reproduce the three group sizes.

<!-- page -->

### Step 2. Define the sampling experiment

For this project use the letters A, R and M for the following three outcomes. They are mutually exclusive. A missed error means the system accepted an incorrect prediction without review.

| Code | Outcome | Rows | Probability on one draw |
|--:|:--|--:|--:|
| 0 | A · Automatic and correct | 496 | $496/597\approx0.830821$ |
| 1 | R · Sent for review | 54 | $54/597\approx0.090452$ |
| 2 | M · Missed error | 47 | $47/597\approx0.078727$ |

The counts sum to $496+54+47=597$. In our first experiment, draw one row uniformly, put it back and repeat independently until we have 20 draws. The same image may appear more than once. The table gives the exact probabilities for this experiment on this file.

Use $A,R,M$ also for the three batch counts. Their total must be 20. Start by finding the probability of $A=17,R=2,M=1$. Then construct a table of probabilities for all possible pairs of review and missed-error counts.

```python
size = 20
target = [17, 2, 1]
cell = multi_mass(size, target, p_file)
print(cell, size * p_file)

grid = np.zeros((size + 1, size + 1))
for r in range(size + 1):
    for m in range(size - r + 1):
        grid[m, r] = multi_mass(size, [size-r-m, r, m], p_file)

np.testing.assert_allclose(grid.sum(), 1)
np.testing.assert_allclose(grid[1, 2], cell)
print(grid[:6, :7].sum())
```

The table `grid` has 21 rows and 21 columns. Row $m$ represents $m$ missed errors and column $r$ represents $r$ reviews. The first possible count is zero. Once $r$ is known, the largest feasible $m$ is $20-r$. The automatic count is forced to be $20-r-m$. Cells with $r+m>20$ remain zero.

The two checks require that all cells together have probability one and that the cell at row 1, column 2 matches the target. The last line sums just the cells in the next figure.

**Before looking ahead**, write the expression for the probability of the target in any order. Decide whether that probability would change if the first 17 draws had to be A, followed by two R's and one M.

<!-- page -->

### Step 3. Read the probability table

A **joint probability** is the chance that several conditions hold together. Find column 2 and row 1 below. That cell is the joint probability of exactly two reviews and one missed error. Every cell includes the implied count of automatic correct readings.

![Darker cells indicate more likely combinations. The outlined cell represents 17 automatic successes, two reviews and one missed error. The visible region contains 99.52% of the probability.](figures/ch08-project.png)

The figure covers zero through six reviews and zero through five missed errors. The displayed probabilities retain their original values. They have been rounded for reading. We will use the full table, including the small probabilities outside the figure, in the capacity calculation.

### Check the outlined cell by hand

Choose two review positions among 20 in $20(19)/2=190$ ways. Of the remaining 18 positions, choose one for the missed error. The other 17 must be automatic successes. There are $190(18)=3420$ orders.

$$
\begin{aligned}
P(A=17,R=2,M=1)
&=3420\left(\frac{496}{597}\right)^{17}
\left(\frac{54}{597}\right)^2\left(\frac{47}{597}\right)\\
&\approx0.094322.
\end{aligned}
$$

The probability of just the one specified order is the same product without the factor 3,420. It is $0.094322/3420\approx0.00002758$.

**Add whole columns.** To obtain the chance of exactly two reviews regardless of the missed errors, add down the full column at $R=2$. To find the chance of more than two reviews, add every cell in columns 3 through 20.

<!-- page -->

### Step 4. Choose capacity and simulate new batches

Summing the probability table down its rows leaves one probability per review count. We call this the **marginal distribution** of $R$, meaning the distribution of this one count with the others summed out. Section 5.9 tells us it must also equal the binomial distribution with $n=20$ and $p=54/597$.

For an integer capacity $c$ between 0 and 20, define $T(c)=P(R>c)$. We want the first capacity with $T(c)<0.05$. Use the raw image records for a separate simulation check.

```python
review_mass = grid.sum(axis=0)
tail = np.array([review_mass[c+1:].sum() for c in range(size+1)])
slots = np.flatnonzero(tail < 0.05)[0]
print(tail[2:5], slots)

project_rng = np.random.default_rng(810)
idx = project_rng.integers(0, len(test), size=(runs, size))
sample = tally(record[idx], 3)
print((sample == target).all(axis=1).mean())
print((sample[:, 1] > 2).mean(), (sample[:, 1] > slots).mean())
```

The slice `review_mass[c+1:]` begins at the first count that will not fit. At $c=20$ the slice is empty and the sum is zero. The function `flatnonzero` returns the positions of true entries. Its first result is the smallest qualifying capacity.

The generator draws independent integer positions from 0 through 596, with 20 positions in each of 200,000 rows. The array `record[idx]` looks up their codes. Our `tally` function counts the three outcomes for each batch.

### Questions for your report

1. How does the expected number of reviews compare with the chosen capacity? What is the probability of overflow with only two slots?
2. Compare the simulated frequency of the outlined cell against the probability calculated by hand. Explain why these results can differ slightly.
3. Suppose each batch must contain 20 **distinct** records. Predict which step in the model changes. Find the new capacity using the next page.
4. If a future batch contains 20 consecutive images from a single writer, which assumption would you investigate before applying either answer?

<!-- page -->

### Step 5. Forbid repeated images

Now select 20 distinct rows uniformly without replacement. The file contains 54 review rows and $597-54=543$ other rows. After a review row is drawn first, the next review chance becomes $53/596$. After any other first draw it becomes $54/596$. The draws are dependent.

For exactly $r$ reviews, choose $r$ rows from the 54 review rows and $20-r$ from the 543 others. Each selection from one group can be paired with every selection from the other. Divide by the number of equally likely sets of 20.

$$
P(R=r)=\frac{\binom{54}{r}\binom{543}{20-r}}{\binom{597}{20}},
\qquad r=0,\ldots,20.
$$

This is the same hypergeometric calculation as the pen drawer in Example 6.

```python
def distinct_mass(r):
    ways = choose(54, r) * choose(543, 20-r)
    return ways / choose(597, 20)

without = np.array([distinct_mass(r) for r in range(21)])
tail_distinct = np.array([without[c+1:].sum() for c in range(21)])
print(tail_distinct[2:5], np.flatnonzero(tail_distinct < 0.05)[0])

draws = sample_distinct(project_rng, runs, 597, 54, 20)
print((draws > 2).mean(), (draws > 4).mean())
```

In the simulation, `sample_distinct` updates the available number of review rows after each selection. Only the review count is needed, so we do not have to track the identities of all 597 rows.

### Step 6. Check both models with SciPy

```python
k = np.arange(21)
np.testing.assert_allclose(cell, stats.multinomial.pmf(
    target, n=20, p=p_file))
np.testing.assert_allclose(review_mass,
                           stats.binom.pmf(k, 20, 54/597))
np.testing.assert_allclose(tail,
                           stats.binom.sf(k, 20, 54/597))
np.testing.assert_allclose(without,
                           stats.hypergeom.pmf(k, 597, 54, 20))
np.testing.assert_allclose(tail_distinct,
                           stats.hypergeom.sf(k, 597, 54, 20))
```

The first check covers the outlined cell. The others compare every possible review count and all 21 capacities under both sampling rules. The SciPy hypergeometric arguments after the threshold are the population size, the number of review rows in the population and the batch size.

<!-- page -->

### Reference analysis · A staffing recommendation

**Expected demand.** Under independent sampling with replacement, the mean review count is $20(54/597)=1080/597\approx1.81$. The expected counts of automatic correct readings and missed errors are $20(496/597)\approx16.62$ and $20(47/597)\approx1.57$.

Without replacement, every position is still equally likely to hold any of the 597 original rows before the draw begins. Each review indicator therefore has mean $54/597$. Adding those 20 means gives the same 1.81 expected reviews. That calculation does not require independence.

**Overflow.** Let $p=54/597$. With replacement, calculate the chance of needing more than two slots by removing the first three binomial masses.

$$
\begin{aligned}
P(R>2)&=1-\big[(1-p)^{20}+20p(1-p)^{19}
+190p^2(1-p)^{18}\big]\\
&\approx1-(0.150145+0.298630+0.282131)\\
&\approx0.269094.
\end{aligned}
$$

For each extra slot subtract the probability of exactly that many reviews. Adding a third slot removes about 0.168344, leaving 0.100750. Adding a fourth removes another 0.071151, leaving about 0.029599. We use unrounded probabilities in the code.

| Slots | With replacement | Without replacement |
|--:|--:|--:|
| 2 | 26.91% | 26.77% |
| 3 | 10.07% | 9.73% |
| 4 | 2.96% | 2.72% |

**Choose four slots.** Overflow can only decrease as capacity increases. Three slots fail the 5% target under both rules, while four meet it. The two calculations lead to the same decision here.

**Simulation check.** With replacement the outlined cell appeared in 9.4625% of simulated batches, close to 9.4322%. The four-slot overflow frequencies over 200,000 batches per sampling rule were 2.8905% with replacement and 2.7550% without. A different seed can change these frequencies.

**Scope.** Both calculations describe draws from a fixed collection. A single writer may produce a cluster of similarly difficult images. I would check review counts across batches grouped by writer and compare their observed overflow rates with the predicted rates before using this plan on live requests.

> **Next chapter.** We will model a random position, a noisy measurement, a waiting time and a count of arrivals. Chapter 9 introduces the uniform, Gaussian, exponential and Poisson distributions.
