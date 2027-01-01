# Chapter 7 · Expectation and variance

## 1. Why it matters in AI

A program reads handwritten digits. It costs half a cent to run on each image. One image in ten, on average, also goes to a human reviewer for an extra 200 cents. A manager budgets **20.5 cents per image**.

A colleague checks the invoices. Every image cost either 0.5 cents or 200.5 cents. She cannot find a single charge for 20.5 cents. Should she ask the manager to revise the budget?

Before reading on, write down two different numbers. How much would you budget for 1,000 images? How much would you guess the next image will cost if you win a prize for guessing exactly right?

The **expectation**, also called the **expected value** or **mean**, is the average we get by weighting each possible value by its probability. It helps us plan the budget. The **variance** measures how far values spread around that mean by averaging squared distances. It helps explain why an individual bill can come as a surprise.

### A real example from handwriting recognition

In Chapter 6 we counted bright pixels in the [scikit-learn handwritten digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each pixel is a tiny square in the image. We counted it as bright if its intensity was at least 8 on a scale from 0 to 16. We used the count to choose images for review. But would those reviews actually catch reading mistakes?

In the mini project you will build a digit reader from 1,200 labeled images. A **label** is the correct digit recorded with an image. You will test the reader on 597 different images and compare three policies.

- Accept every automatic reading.
- Check images with more than 24 bright pixels.
- Check images when the reader's two best guesses are close.

The images and the program's mistakes are real. The prices and the assumption that a human corrects every reviewed mistake are choices for the exercise. We will calculate how much a mistake would have to cost for a review policy to pay for itself.

> **Your goal.** Starting with a probability model or a list of outcomes, calculate the average cost per prediction and its spread. Explain how the answer changes when predictions share the same source of uncertainty.

<!-- page -->

## 2. Prerequisites and a short recap

### A rule, its values and their probabilities

An **outcome** is one possible result of an experiment. An **event** is a collection of outcomes. Write $P(A)$ for the probability of event $A$. A **random variable** $X$ assigns a number to each outcome. A lowercase $x$ names a particular value. The **distribution** of $X$ tells us how probability is allocated among values or ranges.

For a discrete variable the **probability mass function** (PMF) is $p_X(x)=P(X=x)$. Write $S$ for the set of values with positive mass. The symbol $\sum$ asks us to add terms. Thus $\sum_{x\in S}p_X(x)=1$ means that all the masses together account for all the probability.

For a variable with a **probability density function** (PDF) $f_X$, probability is area. Chapter 6 built an **integral** by adding ever narrower strips. The expression $\int_a^b f_X(x)\,dx$ gives the area between the numbers $a$ and $b$, with $a<b$. The $dx$ names the variable along the horizontal axis.

### When information changes the group

A **conditional probability** uses only outcomes satisfying a condition. The symbol $\cap$ means “and.” For $P(A)>0$,

$$
P(B\mid A)=\frac{P(A\cap B)}{P(A)}.
$$

Events $A$ and $B$ are **independent** when $P(A\cap B)=P(A)P(B)$. Two random variables are independent if the same product rule holds for every pair of events specifying a range for each variable. We will say explicitly when we use independence.

### Algebra for measuring distance

For two numbers $u,v$, the difference $u-v$ has a sign. Its square is always nonnegative. We will use

$$
(u-v)^2=(u-v)(u-v)=u^2-uv-vu+v^2=u^2-2uv+v^2.
$$

The **absolute value** $|u|$ is the distance from $u$ to zero. The **square root** $\sqrt w$ of $w\ge0$ is the nonnegative number whose square is $w$. Thus $\sqrt{(-3)^2}=\sqrt9=3=|-3|$. A spread measured by a distance cannot be negative.

<!-- page -->

## 3. Intuition in plain English

### Put a probability model on a balance

Imagine a weightless ruler marked in cents. Take ten identical coins. Stack nine at 0.5 and put the last one at 200.5. Each coin stands for one tenth of the probability. The stacks represent the two possible bills. They do not require every actual group of ten images to contain one review.

Slide a pencil under the ruler. Where should it go so that the ruler stays level?

![Nine coins sit 20 cents to the left of the balance point. One coin sits 180 cents to its right. Their effects balance at 20.5 cents.](figures/ch07-balance.svg)

For equal coins, the turning effect on either side is proportional to the number of coins times their distance from the pencil. Try placing it at 20.5.

$$
\begin{aligned}
\text{Left}&=9(20.5-0.5)=9(20)=180,\\
\text{Right}&=1(200.5-20.5)=1(180)=180.
\end{aligned}
$$

The two effects match. The pencil is at the mean. The rare review pulls the balance point a long way from the usual bill.

### What if we move all ten coins to the pencil?

The ruler still balances. Now every image costs exactly 20.5 cents. The budget is unchanged, yet the next invoice is completely predictable.

This is why we need a second number. To measure spread, look at the distance of each coin from the pencil, square that distance, then average over the coins. Moving all ten to the pencil gives zero. Leaving one far away can make the average square large.

> **Try it.** Leave the pencil at 20.5 and place five coins at 10.5 and five at 30.5. Check that the ruler balances. Every distance is now 10 cents. Keep this arrangement in mind for the next comparison.

<!-- page -->

## 4. Formal definitions

### 4.1 Discrete expectation

Let $X$ be a discrete random variable with possible values $x$ in $S$ and probability masses $p_X(x)$. Its **expectation** is

$$
\mu_X=E[X]=\sum_{x\in S}x\,p_X(x).
$$

Read $\mu_X$ as “mu of X” and $E[X]$ as “the expected value of X.” Both names describe one fixed number. When the variable is clear we write $\mu$. Multiply each value by its own probability and add. The units are the units of $X$.

Let $C$ be the cost of one prediction in cents. In the opening model $P(C=0.5)=0.90$ and $P(C=200.5)=0.10$.

| Cost $c$ in cents | Mass $p_C(c)$ | Contribution $c\,p_C(c)$ |
|--:|--:|--:|
| 0.5 | 0.90 | $0.5(0.90)=0.45$ |
| 200.5 | 0.10 | $200.5(0.10)=20.05$ |
| Total | 1.00 | $20.50$ |

The price of an individual prediction can vary. Its expected cost under this model is always $E[C]=20.5$ cents.

### An average over values of a function

A **function** $g$ assigns one output $g(x)$ to each allowed input $x$. We may care about a bill determined by a count, or the square of a timing error. The new variable $g(X)$ has expectation

$$
E[g(X)]=\sum_{x\in S}g(x)\,p_X(x).
$$

Apply the rule to each input, then use that input's probability. Section 5.1 will show why this works even when the rule gives the same output for several inputs.

**When can we use these formulas?** For finite lists of finite values, the sums always exist. With an infinite list we require $\sum_{x\in S}|x|p_X(x)<\infty$ for a finite mean. For $g(X)$ apply the same test to $|g(x)|$. This prevents a result that depends on how we arrange positive and negative terms. All examples here have bounded values.

<!-- page -->

### 4.2 Variance and standard deviation

A **deviation** is the signed difference $X-\mu$ between a value and its mean. A value below the mean produces a negative deviation. A value above produces a positive one. Simply averaging the deviations gives zero because the mean is the balance point.

The **variance** of $X$ is the expected squared deviation. The **standard deviation** (SD) is the nonnegative square root of the variance.

$$
\begin{aligned}
\sigma_X^2=\operatorname{Var}(X)&=E[(X-\mu)^2],\\
\sigma_X=\operatorname{SD}(X)&=\sqrt{\operatorname{Var}(X)}.
\end{aligned}
$$

Read $\sigma_X$ as “sigma of X.” For a discrete variable the first line is $\sum_{x\in S}(x-\mu)^2p_X(x)$. We assume $E[X^2]$ is finite when discussing finite variance. The average $E[X^2]$ is called the **second moment**. It measures squared distance from zero.

### Three price plans with the same mean

![Each row balances at 20.5 cents. The fixed plan has no spread. The occasional expensive review makes the last plan the most variable.](figures/ch07-spread.svg)

For the middle plan both distances are 10 cents. Its variance is $0.5(10^2)+0.5(10^2)=100$ square cents and its SD is $\sqrt{100}=10$ cents. For the last plan, use the distances on the ruler.

$$
\begin{aligned}
\operatorname{Var}(C)&=0.9(-20)^2+0.1(180)^2\\
&=0.9(400)+0.1(32400)=360+3240=3600.
\end{aligned}
$$

The variance is 3,600 square cents. The SD is $\sqrt{3600}=60$ cents. A standard deviation describes spread in the original units. It can exceed the mean.

<!-- page -->

### 4.3 Expectation when probability is spread out

For a random variable $X$ with density $f_X$ and mean $\mu$, write

$$
\begin{aligned}
E[X]&=\int_{-\infty}^{\infty}x f_X(x)\,dx,\\
E[g(X)]&=\int_{-\infty}^{\infty}g(x)f_X(x)\,dx,\\
\operatorname{Var}(X)&=\int_{-\infty}^{\infty}(x-\mu)^2f_X(x)\,dx.
\end{aligned}
$$

The two infinite endpoints mean to include the entire number line. All our densities vanish outside finite intervals, so we can restrict the limits to those intervals. If the product inside an integral is negative, its area below the horizontal axis is subtracted. For a finite expectation, the integral with the absolute value of the quantity being averaged must be finite.

### Why the probability weight includes a width

Split the possible values into narrow strips of width $\Delta x$ (“delta x”). For a smooth density and a thin strip near $x$, the probability of the strip is approximately $f_X(x)\Delta x$. If the value of $g$ changes little within the strip, its contribution to the average is approximately

$$
g(x)\cdot f_X(x)\cdot\Delta x.
$$

Add over strips, then let their widths shrink toward zero. For our continuous functions on finite intervals this gives the integral above. A density by itself has units of probability per unit of $x$. Multiplying by $\Delta x$ supplies the probability weight.

### What if an outcome has a special point mass?

A **point mass** gives positive probability to one exact value. Suppose a timer returns exactly zero with probability $r$. Otherwise its time $T$ follows a conditional density $f$ on $[0,1]$ with area 1. We can split the average by route.

$$
E[g(T)]=r\,g(0)+(1-r)\int_0^1 g(t)f(t)\,dt.
$$

Here $0<r<1$ and $t$ is a possible time in seconds. The integral averages over the nonzero route. Its total probability is $1-r$, so we multiply by that weight. For $g(t)=t$ the first term vanishes. For a fixed service charge at time zero it may matter.

<!-- page -->

### 4.4 Conditional averages

Suppose a service handles short and long requests. We might want the mean cost of just the long ones. For an event $A$ with positive probability, the **conditional expectation** $E[X\mid A]$ averages $X$ within that event. In a discrete model,

$$
E[X\mid A]=\sum_{x\in S}x\,P(X=x\mid A).
$$

Read the bar as “given.” The conditional probabilities sum to 1 within the group. Write $\mu_A=E[X\mid A]$. The **conditional variance** measures spread around the group's own center.

$$
\operatorname{Var}(X\mid A)=E[(X-\mu_A)^2\mid A].
$$

### A small group inside a larger file

Choose one of four saved requests with equal probability. Let $X$ count the number of calls to a model. Let $A$ mean the request was long.

| Request | Length | Model calls |
|:--|:--|--:|
| 1 | Short | 1 |
| 2 | Short | 1 |
| 3 | Long | 2 |
| 4 | Long | 4 |

Before learning the length, each row has probability $1/4$. Thus

$$
E[X]=\frac{1+1+2+4}{4}=\frac84=2.
$$

Given $A$, only rows 3 and 4 remain. Each has conditional probability $(1/4)/(2/4)=1/2$. The center and spread within this group are

$$
\begin{aligned}
\mu_A&=2(1/2)+4(1/2)=1+2=3,\\
\operatorname{Var}(X\mid A)
&=(2-3)^2(1/2)+(4-3)^2(1/2)\\
&=1/2+1/2=1.
\end{aligned}
$$

> **Which center?** For the two long requests, the squared distances from the overall mean of 2 are 0 and 4. Their average is 2. The conditional variance is only 1 because it centers the same rows at 3. Section 5 will account for the extra 1.

<!-- page -->

## 5. Derivations, step by step

### 5.1 From a list to a probability model

**Step 1. Give every row the same chance.** Suppose a file contains $N$ rows. Let $x_i$ be the value in row $i$, where $i$ runs from 1 to $N$. Select one row with probability $1/N$ for each row. The variable $X$ returns its value. Chapter 1's arithmetic mean is

$$
\bar x=\frac{x_1+x_2+\cdots+x_N}{N}.
$$

**Step 2. Collect equal values.** For each distinct value $x$, write $n_x$ for the number of rows equal to $x$. The numerator contains $n_x$ copies of $x$. Their sum is $n_x x$. Use $S$ for the set of distinct values.

$$
\begin{aligned}
\bar x
&=\frac{\sum_{x\in S}n_x x}{N}\\
&=\sum_{x\in S}x\frac{n_x}{N}\\
&=\sum_{x\in S}x\,p_X(x)=E[X].
\end{aligned}
$$

The third line uses $p_X(x)=n_x/N$, because exactly $n_x$ equally likely rows return $x$. These are the file's **empirical probabilities**, the fractions actually observed. A model can instead supply probabilities for future rows, even before any arrive.

**Step 3. Give each value a new score.** Suppose we record $Y=g(X)$ and several inputs give the same score $y$. For example, both $-2$ and 2 give 4 when squared. The mass at $y$ adds the masses of all inputs mapping to it. Let $S_Y$ be the set of possible scores.

$$
\begin{aligned}
E[Y]
&=\sum_{y\in S_Y}y\,P(Y=y)\\
&=\sum_{y\in S_Y}\ \sum_{x:\,g(x)=y} y\,p_X(x)\\
&=\sum_{y\in S_Y}\ \sum_{x:\,g(x)=y} g(x)\,p_X(x)\\
&=\sum_{x\in S}g(x)\,p_X(x).
\end{aligned}
$$

The inner sum visits the inputs giving one score. The outer sum visits all scores. Every input appears exactly once. This is why we can price, square or otherwise transform each input before weighting it.

<!-- page -->

### 5.2 Why expectations add

Let $X$ and $Y$ describe the same request. They could count two kinds of work. We prove the rule on a finite set of outcomes $\Omega$. Let $\omega$ name one outcome and $w_\omega=P(\{\omega\})$ be its probability. The weights add to 1.

**Step 1. Use the same rows for both variables.** On row $\omega$ the total is $X(\omega)+Y(\omega)$. Multiply by the probability of that row. Distribute the multiplication and separate the sums.

$$
\begin{aligned}
E[X+Y]
&=\sum_{\omega\in\Omega}\big(X(\omega)+Y(\omega)\big)w_\omega\\
&=\sum_{\omega\in\Omega}\big(X(\omega)w_\omega+Y(\omega)w_\omega\big)\\
&=\sum_{\omega\in\Omega}X(\omega)w_\omega+
  \sum_{\omega\in\Omega}Y(\omega)w_\omega\\
&=E[X]+E[Y].
\end{aligned}
$$

No step asked whether the two kinds of work occur together. This is the addition part of **linearity of expectation**. It applies to any finite number of variables with finite expectations, including dependent ones.

**Step 2. Change the scale and add a fixed charge.** Let $a$ and $b$ be fixed real numbers. Pull them outside the sums.

$$
\begin{aligned}
E[aX+b]
&=\sum_{\omega\in\Omega}\big(aX(\omega)+b\big)w_\omega\\
&=a\sum_{\omega\in\Omega}X(\omega)w_\omega+b\sum_{\omega\in\Omega}w_\omega\\
&=aE[X]+b(1)=aE[X]+b.
\end{aligned}
$$

The same splitting and scaling rules work for integrals because each approximating sum has these properties and the finite limits preserve them.

**Step 3. Check what happens to deviations.** Write $\mu=E[X]$. Set $a=1$ and $b=-\mu$.

$$
E[X-\mu]=E[X]-\mu=\mu-\mu=0.
$$

Averaging signed deviations erases the spread. The cancellation happens even when the observations are far apart.

<!-- page -->

### 5.3 Indicators turn probabilities into counts

For an event $A$, its **indicator** $I_A$ is a random variable that equals 1 when $A$ occurs and 0 otherwise. Let $p=P(A)$. The other outcome has probability $1-p$.

**Step 1. Average the two possible numbers.**

$$
E[I_A]=1\cdot p+0\cdot(1-p)=p.
$$

An average of zeros and ones is the fraction of ones. An expected indicator is a probability.

**Step 2. Compute its variance from the definition.** The two deviations from $p$ are $1-p$ and $-p$. Square, weight and factor.

$$
\begin{aligned}
\operatorname{Var}(I_A)
&=p(1-p)^2+(1-p)(0-p)^2\\
&=p(1-p)^2+(1-p)p^2\\
&=p(1-p)\big((1-p)+p\big)\\
&=p(1-p)(1)=p(1-p).
\end{aligned}
$$

At $p=0$ or $p=1$ there is no uncertainty, so this expression correctly gives zero.

**Step 3. Count events across a batch.** Let $A_i$ mean image $i$ needs review in a batch of $n$ images. The number reviewed is $K=I_{A_1}+\cdots+I_{A_n}$. Each image contributes one precisely when it needs attention.

$$
\begin{aligned}
E[K]&=E[I_{A_1}]+\cdots+E[I_{A_n}]\\
&=P(A_1)+\cdots+P(A_n).
\end{aligned}
$$

If every image has review probability $p$, the sum is $np$. For $n=1000$ and $p=0.10$ the expected count is 100. With a charge of 0.5 cents per image plus 200 cents per review, the total bill $B$ in cents is

$$
\begin{aligned}
B&=1000(0.5)+200K=500+200K,\\
E[B]&=500+200E[K]=500+200(100)=20500.
\end{aligned}
$$

The opening budget is **205 dollars**. This calculation still holds if reviews tend to arrive together. Whether 205 dollars will usually cover the bill is a different question.

<!-- page -->

### 5.4 Two ways to calculate variance

**Step 1. Expand the square around the mean.** Let $\mu=E[X]$ and assume the second moment is finite. Use linearity and keep in mind that $\mu$ is fixed.

$$
\begin{aligned}
\operatorname{Var}(X)
&=E[(X-\mu)^2]\\
&=E[X^2-2\mu X+\mu^2]\\
&=E[X^2]-2\mu E[X]+E[\mu^2]\\
&=E[X^2]-2\mu\cdot\mu+\mu^2\\
&=E[X^2]-2\mu^2+\mu^2\\
&=E[X^2]-\mu^2=E[X^2]-(E[X])^2.
\end{aligned}
$$

The **mean of the squares** minus the **square of the mean** leaves the variance. You can check the order by remembering that a variance cannot be negative.

**Step 2. Scale and shift the variable.** Let $Y=aX+b$ for constants $a,b$. From Section 5.2 its mean is $a\mu+b$. Subtract it.

$$
Y-E[Y]=aX+b-(a\mu+b)=aX-a\mu=a(X-\mu).
$$

Every deviation has been multiplied by $a$. Now square and average.

$$
\begin{aligned}
\operatorname{Var}(Y)
&=E[(a(X-\mu))^2]\\
&=E[a^2(X-\mu)^2]\\
&=a^2 E[(X-\mu)^2]=a^2\operatorname{Var}(X).
\end{aligned}
$$

**Step 3. Take the nonnegative root.**

$$
\operatorname{SD}(Y)=\sqrt{a^2\operatorname{Var}(X)}
=|a|\sqrt{\operatorname{Var}(X)}=|a|\operatorname{SD}(X).
$$

A fixed charge shifts every bill and its mean by the same amount. The spread stays unchanged. When converting cents to dollars, multiply every cost by $1/100$. The SD scales by $1/100$ and the variance by $(1/100)^2=1/10000$. Thus 3,600 square cents equals 0.36 square dollars and 60 cents equals 0.60 dollars.

<!-- page -->

### 5.5 When can we add variances?

Let $X$ and $Y$ have finite variances. Write $U=X-E[X]$ and $V=Y-E[Y]$ for their centered values. Both have mean zero.

**Step 1. Center the sum.** Linearity tells us that

$$
(X+Y)-E[X+Y]=X+Y-E[X]-E[Y]=U+V.
$$

**Step 2. Keep the product term.** The square of $U+V$ contains two copies of $UV$.

$$
\begin{aligned}
\operatorname{Var}(X+Y)&=E[(U+V)^2]\\
&=E[U^2+2UV+V^2]\\
&=E[U^2]+2E[UV]+E[V^2]\\
&=\operatorname{Var}(X)+\operatorname{Var}(Y)+2E[UV].
\end{aligned}
$$

The average product $E[UV]$ is called **covariance**. Matching signs contribute positive products and opposite signs contribute negative ones. Larger deviations carry more weight, so the sign of the average alone cannot tell us how often signs match. We will study it in Chapter 11.

**Step 3. See what independence buys us.** If $X$ and $Y$ are independent, subtracting fixed numbers leaves $U$ and $V$ independent. In a finite model, for every possible pair $u,v$, we have $P(U=u,V=v)=p_U(u)p_V(v)$. The comma denotes both events occurring. Sum over all pairs, keeping $u$ fixed in the inner sum.

$$
\begin{aligned}
E[UV]&=\sum_u\sum_v uv\,P(U=u,V=v)\\
&=\sum_u\sum_v uv\,p_U(u)p_V(v)\\
&=\sum_u u\,p_U(u)\left(\sum_v v\,p_V(v)\right)\\
&=\left(\sum_u u\,p_U(u)\right)E[V]\\
&=E[U]E[V]=0\cdot0=0.
\end{aligned}
$$

Putting this into Step 2 gives $\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)$. The same rule holds for independent continuous variables with finite variances.

> **Exact condition.** Variances add for two variables precisely when their covariance is zero. Independence guarantees this. If $Y=X$ instead, then $E[UV]=E[U^2]=\operatorname{Var}(X)$, and the variance of $2X$ is four times that of $X$.

<!-- page -->

### 5.6 Totals and averages across a batch

Suppose $X_1,\ldots,X_n$ are independent costs, with the same mean $\mu$ and variance $\sigma^2$. Define the **total** $S_n$ and the **sample mean** $\bar X_n$ for a run of $n$ predictions.

$$
S_n=X_1+\cdots+X_n,\qquad \bar X_n=S_n/n.
$$

**Step 1. Find the expected values.** Add the means and then divide by $n$. No independence is needed here.

$$
\begin{aligned}
E[S_n]&=E[X_1]+\cdots+E[X_n]=n\mu,\\
E[\bar X_n]&=\frac1n E[S_n]=\frac{n\mu}{n}=\mu.
\end{aligned}
$$

**Step 2. Find the variance of the total.** Here independence means that learning all the previous costs leaves the next cost’s distribution unchanged. In particular, each new cost is independent of the previous total. The variance addition rule therefore applies at every step.

$$
\begin{aligned}
\operatorname{Var}(S_1)&=\sigma^2,\\
\operatorname{Var}(S_2)&=\sigma^2+\sigma^2=2\sigma^2,\\
\operatorname{Var}(S_3)&=2\sigma^2+\sigma^2=3\sigma^2.
\end{aligned}
$$

After adding all $n$ terms we have $\operatorname{Var}(S_n)=n\sigma^2$. Taking a square root gives $\operatorname{SD}(S_n)=\sqrt n\,\sigma$.

**Step 3. Scale the total into a mean.** Dividing by $n$ multiplies each deviation by $1/n$. Its square acquires a factor $1/n^2$.

$$
\begin{aligned}
\operatorname{Var}(\bar X_n)
&=\left(\frac1n\right)^2\operatorname{Var}(S_n)
=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n},\\
\operatorname{SD}(\bar X_n)&=\sqrt{\frac{\sigma^2}{n}}
=\frac{\sigma}{\sqrt n}.
\end{aligned}
$$

For independent bills with SD 60 cents each, the mean of 100 bills has SD $60/\sqrt{100}=6$ cents. The total has SD $60\sqrt{100}=600$ cents. Averaging makes the per-image figure more stable while the total bill can vary by a larger amount.

<!-- page -->

### 5.7 Which single prediction minimizes squared error?

A **loss** assigns a numerical penalty to a prediction. Suppose the true value is $X$ and we must announce the same number $a$ each time. Under **squared error loss** the penalty is $(X-a)^2$. We want the smallest possible expected penalty $L(a)=E[(X-a)^2]$.

**Step 1. Separate two distances.** Add and subtract the mean $\mu$.

$$
X-a=X-\mu+\mu-a=(X-\mu)+(\mu-a).
$$

**Step 2. Square and average.** The second distance is fixed. Pull it outside the expectation and use $E[X-\mu]=0$.

$$
\begin{aligned}
L(a)&=E[(X-\mu)^2+2(X-\mu)(\mu-a)+(\mu-a)^2]\\
&=E[(X-\mu)^2]+2(\mu-a)E[X-\mu]+(\mu-a)^2\\
&=\operatorname{Var}(X)+2(\mu-a)(0)+(\mu-a)^2\\
&=\operatorname{Var}(X)+(a-\mu)^2.
\end{aligned}
$$

**Step 3. Find the lowest point.** Variance is fixed. The other term is nonnegative and becomes zero only at $a=\mu$. Thus the best constant prediction under this loss is the mean, and its expected loss equals the variance.

![For the opening bills the best constant forecast is 20.5 cents. Moving 20 cents either way adds 400 square cents of expected error.](figures/ch07-loss.svg)

For the opening guessing game, exact guesses earn the prize. Guess 0.5 cents to win 90% of the time. Guessing 20.5 cents wins zero times. The best prediction depends on how we score it.

<!-- page -->

### 5.8 Combining groups · The law of total expectation

Suppose every request belongs to exactly one of $m$ groups. Let $A_j$ be the event that a request is in group $j$, with $j=1,\ldots,m$. Each group has a positive probability $w_j=P(A_j)$. The weights sum to one. Define $\mu_j=E[X\mid A_j]$, the mean in that group.

**Step 1. Split each possible value across the groups.** A request with $X=x$ must belong to one group. Since the groups are disjoint, we can add their contributions. Use the multiplication rule for each.

$$
\begin{aligned}
P(X=x)
&=\sum_{j=1}^{m}P(\{X=x\}\cap A_j)\\
&=\sum_{j=1}^{m}P(A_j)P(X=x\mid A_j)\\
&=\sum_{j=1}^{m}w_jP(X=x\mid A_j).
\end{aligned}
$$

**Step 2. Multiply by $x$ and sum.** In a finite table, adding by rows or by columns gives the same total. Switch the order to bring together all contributions from each group.

$$
\begin{aligned}
E[X]&=\sum_x xP(X=x)\\
&=\sum_x x\sum_{j=1}^{m}w_jP(X=x\mid A_j)\\
&=\sum_{j=1}^{m}w_j\left(\sum_x xP(X=x\mid A_j)\right)\\
&=\sum_{j=1}^{m} w_j\mu_j.
\end{aligned}
$$

This is the **law of total expectation**. For groups with conditional densities, the same weighting applies, with an integral for each group mean.

**Step 3. Check the four requests from Section 4.4.** The two short requests both made one call, so their mean is 1. The two long requests made three calls on average. Each group has half the rows. Combining them gives $0.5(1)+0.5(3)=2$ calls, matching the direct calculation.

> **What changes with unequal groups?** Suppose short requests make up 90% of a new file while both group means stay fixed. The mean becomes $0.9(1)+0.1(3)=1.2$ calls. Giving both groups equal weight would still return 2.

<!-- page -->

### 5.9 Combining groups · The law of total variance

How much variation comes from differences **within** groups, and how much comes from differences **between** their centers? Keep the groups, weights and means from Section 5.8. Write $\mu=E[X]$ for the overall mean and $v_j=\operatorname{Var}(X\mid A_j)$ for group $j$'s variance.

**Step 1. Average squared distances from the overall mean.** The law of total expectation applies to any quantity with a finite expectation. Apply it to $(X-\mu)^2$.

$$
\begin{aligned}
\operatorname{Var}(X)
&=E[(X-\mu)^2]\\
&=\sum_{j=1}^m w_j E[(X-\mu)^2\mid A_j].
\end{aligned}
$$

**Step 2. Work inside one group.** In group $j$, split the distance at its mean, $X-\mu=(X-\mu_j)+(\mu_j-\mu)$. Squaring and averaging inside that group gives

$$
\begin{aligned}
E[(X-\mu)^2\mid A_j]
&=E[(X-\mu_j)^2\mid A_j]\\
&\quad+2(\mu_j-\mu)E[X-\mu_j\mid A_j]\\
&\quad+(\mu_j-\mu)^2\\
&=v_j+2(\mu_j-\mu)(\mu_j-\mu_j)+(\mu_j-\mu)^2\\
&=v_j+(\mu_j-\mu)^2.
\end{aligned}
$$

This is the squared prediction error identity from Section 5.7, with the overall mean used to predict a member of the group.

**Step 3. Put the groups back together.** Substitute into Step 1 and distribute the weights. This gives the **law of total variance**.

$$
\operatorname{Var}(X)=
\underbrace{\sum_{j=1}^m w_jv_j}_{\text{within groups}}
+
\underbrace{\sum_{j=1}^m w_j(\mu_j-\mu)^2}_{\text{between group means}}.
$$

For the four requests, the within-group contribution is $0.5(0)+0.5(1)=0.5$. The between-group contribution is $0.5(1-2)^2+0.5(3-2)^2=1$. The total is $1.5$ calls squared.

Check directly. The deviations of $1,1,2,4$ from 2 are $-1,-1,0,2$. The average square is $(1+1+0+4)/4=6/4=1.5$. Within the long group, the extra 1 from Section 4.4 is exactly $(3-2)^2$.

<!-- page -->

### 5.10 A little calculus · Areas under powers

To average a continuous time we will need areas under $x^2$ and $x^3$ from 0 to 1. We can derive both with the narrow rectangles from Chapter 6. The key is to trap the true area between two sums that get arbitrarily close.

**Step 1. Start with $x^2$.** Cut $[0,1]$ into $n$ equal strips. Each width is $h=1/n$. Let $a$ and $b$ be the left and right ends of one strip. Because $0\le a<b$, the area under $x^2$ in that strip lies between $ha^2$ and $hb^2$. We will find another number between the same two bounds.

**Step 2. Factor the difference of cubes.** Multiply out the right side to see the cancellation.

$$
\begin{aligned}
(b-a)(b^2+ab+a^2)
&=b^3+ab^2+a^2b-ab^2-a^2b-a^3\\
&=b^3-a^3.
\end{aligned}
$$

Since $b-a=h$, divide both sides by 3. The average of $b^2,ab,a^2$ lies between $a^2$ and $b^2$ because $a^2\le ab\le b^2$. Therefore

$$
ha^2\ \le\ \frac{b^3-a^3}{3}
=h\,\frac{b^2+ab+a^2}{3}\ \le\ hb^2.
$$

**Step 3. Add the strips.** The right end of each strip is the left end of the next. Label the endpoints $x_0=0,x_1,\ldots,x_n=1$. In the middle sum every interior cube appears once with each sign.

$$
\frac{(x_1^3-x_0^3)+(x_2^3-x_1^3)+\cdots+(x_n^3-x_{n-1}^3)}{3}
=\frac{1^3-0^3}{3}=\frac13.
$$

The upper rectangle sum minus the lower one is the sum of $h(b^2-a^2)$ over the strips. The same cancellation leaves $h(1^2-0^2)=h=1/n$.

The true area and $1/3$ both lie between the two sums. Their distance is at most $1/n$, however large $n$ becomes. The only possible distance is zero. We have proved

$$
\int_0^1 x^2\,dx=\frac13.
$$

<!-- page -->

### From squares to cubes

**Step 4. Repeat with $x^3$.** Use the same strip endpoints $a,b$ and width $h=b-a$. A difference of fourth powers factors twice.

$$
\begin{aligned}
b^4-a^4&=(b^2-a^2)(b^2+a^2)\\
&=(b-a)(b+a)(b^2+a^2)\\
&=h(b^3+ab^2+a^2b+a^3).
\end{aligned}
$$

All four terms inside the parentheses lie between $a^3$ and $b^3$. Their average lies there too. Multiply by $h$.

$$
ha^3\le\frac{b^4-a^4}{4}\le hb^3.
$$

Across all strips the fourth powers cancel at interior endpoints. The middle sum is $(1^4-0^4)/4=1/4$. The two rectangle sums differ by $h(1^3-0^3)=1/n$. As the gap shrinks to zero, the area must equal $1/4$.

$$
\int_0^1 x^3\,dx=\frac14.
$$

**Step 5. Record the four areas we need.** A height of 1 gives a unit square. A height of $x$ gives a triangle. The last two areas are the ones we just derived.

| Height on $[0,1]$ | Area | Reason |
|:--|:--|:--|
| $1$ | $1$ | Unit square |
| $x$ | $1/2$ | Half the unit square |
| $x^2$ | $1/3$ | Difference of cubes |
| $x^3$ | $1/4$ | Difference of fourth powers |

For the nonnegative integer powers $r=0,1,2,3$ in this chapter, the area rule is $\int_0^1 x^r\,dx=1/(r+1)$, with the first row interpreted as a constant height of 1.

**Use the rule in pieces.** Scaling a height scales every rectangle by the same factor. Adding heights adds the corresponding rectangle areas. For example,

$$
\int_0^1 (3x^2+2x)\,dx
=3\int_0^1 x^2\,dx+2\int_0^1 x\,dx
=3(1/3)+2(1/2)=2.
$$

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Count attempts and price the work

An image reader sometimes tries again after an unclear reading. Let $X$ count attempts on one image. It takes 1, 2 or 4 attempts with probabilities 0.6, 0.3 and 0.1. Find the mean and variance. Then suppose a supplier charges $x^2$ cents for a job with $x$ attempts. What is the average charge?

**Step 1. Check the model.** All probabilities are nonnegative and $0.6+0.3+0.1=1$. Use one row per possible count. The last two columns multiply by the same probability.

| $x$ | $p_X(x)$ | $x\,p_X(x)$ | $x^2p_X(x)$ |
|--:|--:|:--|:--|
| 1 | 0.6 | $1(0.6)=0.6$ | $1(0.6)=0.6$ |
| 2 | 0.3 | $2(0.3)=0.6$ | $4(0.3)=1.2$ |
| 4 | 0.1 | $4(0.1)=0.4$ | $16(0.1)=1.6$ |

**Step 2. Add down each column.**

$$
\begin{aligned}
E[X]&=0.6+0.6+0.4=1.6,\\
E[X^2]&=0.6+1.2+1.6=3.4,\\
\operatorname{Var}(X)&=3.4-1.6^2=3.4-2.56=0.84.
\end{aligned}
$$

The mean is 1.6 attempts. The variance is 0.84 attempts squared and the SD is $\sqrt{0.84}\approx0.917$ attempts.

**Step 3. Check using deviations.** Subtract 1.6 from each count to get $-0.6,0.4,2.4$. Square and weight.

$$
0.6(0.36)+0.3(0.16)+0.1(5.76)
=0.216+0.048+0.576=0.84.
$$

**Step 4. Price each job.** The fee is $g(X)=X^2$ cents, so the expected fee is $E[X^2]=3.4$ cents. Pricing the average count gives only $g(1.6)=2.56$ cents. The numerical gap is exactly the variance because this pricing rule squares its input. The rare four-attempt jobs contribute 1.6 cents to the average fee all by themselves.

<!-- page -->

### Example 2 · Intermediate · When is a review worth buying?

In Chapter 5 an inspection camera raised 585 flags in a teaching batch. Of those flagged parts, 90 were defective. Select one flagged part uniformly. A perfect inspection costs 200 cents. Shipping an unchecked defective part costs 1,000 cents. Shipping a good part costs nothing extra.

Which choice gives the lower expected extra cost? What do we give up by choosing it?

**Step 1. Use the right group.** We already know the part was flagged. Write $p$ for its probability of a defect.

$$
p=\frac{90}{585}=\frac{2}{13},\qquad 1-p=\frac{11}{13}.
$$

**Step 2. Compare the mean costs.** Let $I$ be the indicator of a defect. The unchecked cost is $U=1000I$ cents. The inspection cost is a constant $R=200$ cents, which includes any correction.

$$
\begin{aligned}
E[U]&=1000E[I]=1000(2/13)=2000/13\approx153.85,\\
E[R]&=200.
\end{aligned}
$$

With these prices and this objective, skipping the check saves $200-2000/13=600/13\approx46.15$ cents on average per flagged part.

**Step 3. Compare the spread.** The inspection bill never changes, so its variance is zero. For the unchecked bill, apply the indicator variance and square the scale.

$$
\begin{aligned}
\operatorname{Var}(U)&=1000^2p(1-p)\\
&=1000000(2/13)(11/13)=22000000/169,\\
\operatorname{SD}(U)&=1000\sqrt{22}/13\approx360.80\text{ cents}.
\end{aligned}
$$

Skipping inspection leaves a chance $2/13$ of a 1,000-cent loss. Anyone requiring a hard ceiling of 200 cents must account for that possibility.

**Step 4. Find the decision boundary.** Let $L$ be the cost in cents of a missed defect. Inspecting is cheaper on average when $200<(2/13)L$. Multiply by 13, then divide by 2 to get $2600<2L$, hence $1300<L$. At 1,300 cents the two means tie. Safety requirements or other consequences would need to enter the decision separately.

<!-- page -->

### Example 3 · Intermediate · A batch shares one decision

Return to the opening cost model. Each image costs 0.5 cents plus 200 cents if reviewed. A batch contains 100 images. Compare two ways of routing the images. In the first, each is independently sent for review with probability 0.10. In the second, a single decision sends the whole batch for review with probability 0.10.

**Step 1. Start with one image.** Let $I$ indicate review. In both systems $C=0.5+200I$, with $E[I]=0.1$ and $\operatorname{Var}(I)=0.1(0.9)=0.09$.

$$
\begin{aligned}
E[C]&=0.5+200(0.1)=20.5,\\
\operatorname{Var}(C)&=200^2(0.09)=40000(0.09)=3600.
\end{aligned}
$$

**Step 2. Use independence in the first system.** Let $B$ be the total cost and $M=B/100$ the cost per image in this batch.

$$
\begin{aligned}
E[B]&=100(20.5)=2050\text{ cents},\\
\operatorname{Var}(B)&=100(3600)=360000\text{ square cents},\\
\operatorname{SD}(B)&=\sqrt{360000}=600\text{ cents},\\
\operatorname{SD}(M)&=600/100=6\text{ cents}.
\end{aligned}
$$

**Step 3. Use the shared decision in the second system.** All costs are identical within the batch, so $B=100C$ and $M=C$. The batch costs either $100(0.5)=50$ or $100(200.5)=20050$ cents.

$$
\begin{aligned}
E[B]&=100E[C]=2050\text{ cents},\\
\operatorname{Var}(B)&=100^2(3600)=36000000\text{ square cents},\\
\operatorname{SD}(B)&=100(60)=6000\text{ cents},\\
\operatorname{SD}(M)&=6000/100=60\text{ cents}.
\end{aligned}
$$

The two systems have the same mean bill of 20.50 dollars per batch. Their total SDs are 6 and 60 dollars. One shared decision makes the batch total ten times as variable when measured by SD.

<!-- page -->

### Example 4 · Hard · Explain a service's timing variation

A service sends 75% of requests to a fast route and the other 25% to a slow route. Fast requests take 8 or 12 milliseconds with equal chances. Slow ones take 26 or 34 milliseconds with equal chances. Let $X$ be the response time in milliseconds. A millisecond is one thousandth of a second.

**Step 1. Summarize each route.** For the fast route the mean is $(8+12)/2=10$. The deviations are $-2$ and $2$, giving variance $(4+4)/2=4$. For the slow route the mean is $(26+34)/2=30$. The deviations are $-4$ and $4$, giving variance $(16+16)/2=16$.

**Step 2. Find the overall mean.** Weight the two group means by the proportions of requests.

$$
\mu=0.75(10)+0.25(30)=7.5+7.5=15.
$$

**Step 3. Separate two sources of spread.**

$$
\begin{aligned}
\text{Within}&=0.75(4)+0.25(16)=3+4=7,\\
\text{Between}&=0.75(10-15)^2+0.25(30-15)^2\\
&=0.75(25)+0.25(225)=18.75+56.25=75,\\
\operatorname{Var}(X)&=7+75=82.
\end{aligned}
$$

The SD is $\sqrt{82}\approx9.06$ milliseconds. Even if the time on each route became perfectly predictable at its existing mean, the between-group variance of 75 square milliseconds would remain.

**Step 4. Check with the four possible times.** The two fast times each have probability $0.75/2=0.375$. The two slow times each have probability $0.25/2=0.125$. Measure every deviation from 15.

| Time | Deviation | Probability times squared deviation |
|--:|--:|--:|
| 8 | $-7$ | $0.375(49)=18.375$ |
| 12 | $-3$ | $0.375(9)=3.375$ |
| 26 | $11$ | $0.125(121)=15.125$ |
| 34 | $19$ | $0.125(361)=45.125$ |

Adding the last column gives $18.375+3.375+15.125+45.125=82$. Both approaches account for exactly the same spread.

<!-- page -->

### Example 5 · Hard · Average a continuous waiting time

Recall the timer from Chapter 6. The numerical time $T$ in seconds has density $f_T(t)=2t$ on $0\le t\le1$, zero elsewhere. Find its mean, variance and SD. Does the mean fall above or below the middle of the interval?

**Step 1. Check the density.** It is nonnegative on the interval and has area $\int_0^1 2t\,dt=2(1/2)=1$. It assigns more weight to later times than to equally wide stretches near zero. Predict a mean above 0.5 seconds.

**Step 2. Weight each time by its density.** Only values between 0 and 1 contribute. Use the square area derived in Section 5.10.

$$
\begin{aligned}
E[T]&=\int_0^1 t f_T(t)\,dt\\
&=\int_0^1 t(2t)\,dt\\
&=2\int_0^1 t^2\,dt=2\cdot\frac13=\frac23.
\end{aligned}
$$

**Step 3. Weight the square of each time.** We square the time while keeping its probability weight the same.

$$
\begin{aligned}
E[T^2]&=\int_0^1 t^2 f_T(t)\,dt\\
&=\int_0^1 t^2(2t)\,dt\\
&=2\int_0^1 t^3\,dt=2\cdot\frac14=\frac12.
\end{aligned}
$$

**Step 4. Subtract the squared mean and take the square root.**

$$
\begin{aligned}
\operatorname{Var}(T)&=\frac12-\left(\frac23\right)^2
=\frac12-\frac49=\frac9{18}-\frac8{18}=\frac1{18},\\
\operatorname{SD}(T)&=\sqrt{\frac1{18}}\approx0.2357\text{ seconds}.
\end{aligned}
$$

The mean of $2/3\approx0.667$ seconds is above the midpoint, as predicted. It need not be the time by which half the requests finish. The cumulative distribution function from Chapter 6 is $F_T(t)=P(T\le t)=t^2$ on $[0,1]$. At the mean this gives $(2/3)^2=4/9$, about 44.44% of requests.

<!-- page -->

### Example 6 · Hard · A speedup that increases spread

A **cache** stores previous answers for reuse. Suppose 20% of requests find a stored answer and take zero extra computing time. For the other 80%, the time follows Example 5. Let $W$ be the extra time in seconds across all requests. Will the cache reduce both the mean and the variance?

**Step 1. Combine the two routes.** For stored answers, both the time and its square are zero. For fresh answers, the mean is $2/3$ and the second moment is $1/2$. Apply total expectation twice.

$$
\begin{aligned}
E[W]&=\frac15(0)+\frac45\left(\frac23\right)=\frac8{15},\\
E[W^2]&=\frac15(0^2)+\frac45\left(\frac12\right)=\frac25.
\end{aligned}
$$

**Step 2. Calculate the variance.**

$$
\begin{aligned}
\operatorname{Var}(W)
&=\frac25-\left(\frac8{15}\right)^2\\
&=\frac25-\frac{64}{225}=\frac{90-64}{225}=\frac{26}{225}.
\end{aligned}
$$

The mean falls from about 0.667 to 0.533 seconds, while the variance rises from $1/18\approx0.0556$ to $26/225\approx0.1156$ square seconds.

**Step 3. Explain the increase.** Inside the stored group the variance is zero. Inside the fresh group it remains $1/18$. The route means differ by $2/3$ of a second. Separate the two contributions.

$$
\begin{aligned}
\text{Within}&=\frac15(0)+\frac45\left(\frac1{18}\right)
=\frac2{45}=\frac{10}{225},\\
\text{Between}&=\frac15\left(0-\frac8{15}\right)^2
+\frac45\left(\frac{10}{15}-\frac8{15}\right)^2\\
&=\frac15\frac{64}{225}+\frac45\frac4{225}
=\frac{64+16}{1125}=\frac{16}{225}.
\end{aligned}
$$

The sum is $(10+16)/225=26/225$. The cache creates a group at zero, far from the fresh requests' mean. The service is faster on average and the individual times are more dispersed. Both statements can hold at once.

<!-- page -->

## 7. Python lab

### 7.1 Calculate weighted moments from scratch

Run the Python blocks in order or run the companion script. We used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. You can install the libraries with `python -m pip install numpy scipy scikit-learn`.

Pass two lists to `moments`. In position $i$, store a possible value and its probability. The function returns the mean, variance and standard deviation in that order. It computes variance by centering each value first.

```python
import numpy as np

def moments(values, probabilities):
    x = np.asarray(values, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if x.ndim != 1 or p.shape != x.shape or x.size == 0:
        raise ValueError("Use matching nonempty lists.")
    if not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError("Values and weights must be finite.")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be in [0, 1].")
    if not np.isclose(p.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Probabilities must add to one.")
    mean = (p * x).sum()
    variance = (p * (x - mean)**2).sum()
    return mean, variance, np.sqrt(variance)

costs = np.array([0.5, 200.5])
prob = np.array([0.9, 0.1])
print(moments(costs, prob))
```

A NumPy **array** holds values at indexed positions. Here `ndim` counts dimensions, `shape` records their lengths, and `size` counts entries. We need two one-dimensional arrays of the same nonzero length. We check that all numbers are finite, each probability is valid and the total is within $10^{-12}$ of one. The small allowance covers rounding in computer arithmetic.

In `p * x` multiplication pairs entries at the same position. Subtracting `mean` from `x` shifts every entry by that number. The operation `**2` squares each shifted value separately.

The result for the opening bills is $(20.5,3600,60)$. The first and last numbers are in cents. The middle one is in square cents.

> **Try an invalid model.** On a separate line, call `moments([1, 2], [0.4, 0.4])`. It raises a `ValueError` because 20% of the probability is missing. Decide what the missing outcome represents before continuing.

<!-- page -->

### 7.2 Calculate moments from observations

In a data file a repeated value may occur many times. We can keep the original rows and give each of the $N$ entries weight $1/N$. The next function expects a nonempty list or array of finite observations. It computes the mean and the average squared deviation directly.

```python
def describe(sample):
    x = np.asarray(sample, dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Use a nonempty sample of finite values.")
    center = x.sum() / x.size
    variance = ((x - center)**2).sum() / x.size
    return center, variance, np.sqrt(variance)

attempts = np.array([1, 2, 4])
weights = np.array([0.6, 0.3, 0.1])
print(moments(attempts, weights))
print(moments(attempts**2, weights)[0])

flag_cost = moments([0, 1000], [11/13, 2/13])
print(flag_cost)
np.testing.assert_allclose(flag_cost[0], 2000/13)
np.testing.assert_allclose(flag_cost[1], 22000000/169)
```

### Read the answers

The first call with attempts returns approximately $(1.6,0.84,0.9165)$. The second call keeps the probabilities and changes the possible charges to $1^2,2^2,4^2$. Position `[0]` of the returned result holds the mean, 3.4 cents. This checks Example 1.

For the flagged part in Example 2, the unchecked cost has mean 153.8462 cents, variance 130,177.5148 square cents and SD 360.8012 cents, rounded to four decimal places.

The command `np.testing.assert_allclose` compares calculated numbers up to a small numerical tolerance. It raises an error if the values disagree too much. Here the formulas and the probability table describe exactly the same model, so their results should agree apart from rounding.

### Why the divisor is the number of entries

We are describing the probability distribution obtained by choosing a row uniformly. Every row gets weight $1/N$. This also describes a completed simulation run. Estimating a larger population's variance from a random sample is a different task. Chapter 1 derived the divisor $N-1$ for that purpose under independent sampling from the same distribution.

<!-- page -->

### 7.3 Simulate individual bills

A **simulation** generates observations by imitating the choices in a model. A **seed** fixes the starting state of a random number generator. Use the same seed and run the blocks in order to reproduce the tables.

The call `rng.random(n)` makes $n$ draws spread uniformly over the interval from 0 up to 1. A draw below 0.10 signals a review. The comparison produces an array of true and false values. In the price formula, true contributes 1 and false contributes 0.

```python
rng = np.random.default_rng(707)
n = 500_000
review = rng.random(n) < 0.10
bills = 0.5 + 200 * review
print(review.sum(), describe(bills))
for forecast in [0.5, 20.5, 40.5]:
    errors = (bills - forecast)**2
    expected = moments((costs - forecast)**2, prob)[0]
    print(forecast, expected, errors.sum() / n)
```

The generator sent 49,863 of the 500,000 images to review. The observed review rate was $49863/500000=0.099726$, slightly below 0.10. The mean cost in cents was $0.5+200(0.099726)=20.4452$.

| Quantity | Probability model | Simulation |
|:--|--:|--:|
| Mean in cents | 20.5000 | 20.4452 |
| Variance in square cents | 3,600.0000 | 3,591.2290 |
| SD in cents | 60.0000 | 59.9269 |

### Test the constant forecasts

For each forecast, the loop first scores every simulated bill. It also scores the two possible costs and weights their errors by the exact probabilities. All losses in the next table are in square cents.

| Forecast in cents | Expected squared error | Simulated average |
|--:|--:|--:|
| 0.5 | 4,000 | 3,989.040 |
| 20.5 | 3,600 | 3,591.232 |
| 40.5 | 4,000 | 3,993.424 |

The model gives equal losses for the outside forecasts, both 20 cents from the mean. In the simulation the sample mean is a little below 20.5. As a result the forecast 0.5 is slightly closer to that sample mean than 40.5 is. This explains the small difference between their observed losses.

<!-- page -->

### 7.4 Simulate batches with different kinds of dependence

Each of 40,000 batches contains 100 images. First use a separate random number for each image. Then use one random number per batch. Keep the individual probability of review at 0.10 in both experiments.

```python
batches = 40_000
size = 100
decisions = rng.random((batches, size)) < 0.10
separate = 0.5 * size + 200 * decisions.sum(axis=1)
shared = size * (0.5 + 200 * (rng.random(batches) < 0.10))

for total in [separate, shared]:
    average = total / size
    print(describe(total))
    print(describe(average))
    np.testing.assert_allclose(describe(average)[2],
                               describe(total)[2] / size)
```

The shape `(batches, size)` makes a table with one batch per row and one image per column. The sum along `axis=1` counts reviews across each row. Every batch pays the same $100(0.5)=50$ cents for automatic processing. Each review adds 200 cents.

In the second experiment, a single true or false decision sets the cost of all 100 images in that batch. The code multiplies the one-image bill by the batch size. Dividing each total by the size then gives an average cost per image for that batch.

| Quantity in cents | Separate decisions | Shared decision |
|:--|--:|--:|
| Predicted mean total | 2,050.00 | 2,050.00 |
| Observed mean total | 2,050.645 | 2,013.500 |
| Predicted SD of total | 600.00 | 6,000.00 |
| Observed SD of total | 598.87 | 5,951.02 |
| Predicted SD of average | 6.00 | 60.00 |
| Observed SD of average | 5.99 | 59.51 |

The shared system made only 40,000 random decisions. The other made $40000(100)=4000000$. In this run the shared system sent 3,927 batches for review, below the model's expected 4,000. Each change of one batch adds 100 reviews at once. This helps explain its larger departure from the predicted mean.

> **Two kinds of checks.** The SD of batch averages must equal the SD of batch totals divided by 100 on the very same data. Agreement between the simulated SD and the model's SD is approximate because the run is finite.

<!-- page -->

### 7.5 Simulate the time models

For Example 4, first choose the route. Independently generate a sign with equal chances of $-1$ and $+1$. On the fast route, adding twice that sign to 10 gives 8 or 12 milliseconds. On the slow route, adding four times the sign to 30 gives 26 or 34 milliseconds.

For Example 5, Chapter 6 showed that if $U$ is a uniform draw on $[0,1]$, then $\sqrt U$ has the timer distribution. Indeed, for $0\le t\le1$, $P(\sqrt U\le t)=P(U\le t^2)=t^2$. The slope of that cumulative probability is $2t$, the desired density. For Example 6, use a fresh decision to set 20% of the times to zero on average.

```python
fast = rng.random(n) < 0.75
sign = np.where(rng.random(n) < 0.5, -1, 1)
response = np.where(fast, 10 + 2*sign, 30 + 4*sign)
print(describe(response))

fresh = np.sqrt(rng.random(n))
hit = rng.random(n) < 0.20
extra = np.where(hit, 0, fresh)
print(describe(fresh))
print(describe(extra))

group = moments([8, 12, 26, 34], [0.375, 0.375, 0.125, 0.125])
np.testing.assert_allclose(group[:2], [15, 82])
```

The function `np.where` chooses the second argument wherever the condition is true and the third argument elsewhere. The final two lines check Example 4 by evaluating the full distribution over the four times directly.

| Model | Calculated mean | Simulated mean | Calculated variance | Simulated variance |
|:--|--:|--:|--:|--:|
| Two routes | 15 | 14.988908 | 82 | 81.964469 |
| Fresh | 0.666667 | 0.666331 | 0.055556 | 0.055709 |
| With cache | 0.533333 | 0.532681 | 0.115556 | 0.115571 |

The first row uses milliseconds and square milliseconds. The last two use seconds and square seconds. Compare the last two rows directly. The time saved on cache hits pulls the average down and increases the spread.

**Try a change.** Predict the answers when every request finds a stored answer. Change `0.20` to `1.00` and rerun from the seed. Every extra time is now zero, so both the mean and variance are zero. Restore the original probability for the rest of the lab.

<!-- page -->

### 7.6 Check the distributions with SciPy

SciPy can compute moments from a supplied probability model. The function `rv_discrete` creates a discrete distribution from lists of possible values and probabilities. We represent a review by the integer 0 or 1 and convert its moments to cents afterward.

The function `triang` builds a triangular density. A lower endpoint of 0, width 1 and peak at the right endpoint give the timer density $2t$ over $[0,1]$. The method `moment(2)` returns the second moment about zero.

```python
from scipy import stats

attempt_law = stats.rv_discrete(values=(attempts, weights))
review_law = stats.rv_discrete(values=([0, 1], prob))
timer_law = stats.triang(c=1, loc=0, scale=1)

def library_moments(law):
    return law.mean(), law.var(), law.std()

np.testing.assert_allclose(library_moments(attempt_law),
                           moments(attempts, weights))
np.testing.assert_allclose(attempt_law.moment(2), 3.4)

m, v, s = library_moments(review_law)
np.testing.assert_allclose([0.5 + 200*m, 200**2*v, 200*s],
                           moments(costs, prob))

np.testing.assert_allclose(library_moments(timer_law),
                           [2/3, 1/18, np.sqrt(1/18)])
cached_mean = 0.8 * timer_law.mean()
cached_var = 0.8 * timer_law.moment(2) - cached_mean**2
np.testing.assert_allclose([cached_mean, cached_var],
                           [8/15, 26/225])
```

For the review indicator, the library returns a mean of 0.1, a variance of 0.09 and an SD of 0.3. The price formula adds 0.5 cents to the scaled mean. The variance picks up $200^2$ and the SD picks up 200.

The last three lines weight the fresh time's first two moments by 0.8. The cache hits contribute zero to both. All checks pass for the four distributions and calculations above.

> **Watch the order.** Weight the second moments before subtracting the square of the combined mean. Weighting the variances alone omits the between-group variation, which is substantial for this cache.

<!-- page -->

### 7.7 Check the data summaries with NumPy

The library functions `np.mean`, `np.var` and `np.std` compute the summaries of a collection of numbers. The defaults divide by the number of entries, matching `describe`. The loop checks every simulated data array named in the first line.

```python
for data in [bills, separate, shared, response, fresh, extra]:
    reference = (np.mean(data), np.var(data), np.std(data))
    np.testing.assert_allclose(describe(data), reference)

large = np.array([1e9 - 1, 1e9 + 1])
print(np.mean(large**2) - np.mean(large)**2)
print(describe(large)[1], np.var(large))
```

### Why center first in code?

The two entries of `large` are one unit below and one unit above a billion. The notation `1e9` means $10^9$. Write $b=10^9$. The mean is $b$ and the variance calculated from deviations is $((-1)^2+1^2)/2=1$.

Algebra says the shortcut should give the same result. Expand the squares before subtracting.

$$
\begin{aligned}
E[X^2]&=\frac{(b-1)^2+(b+1)^2}{2}\\
&=\frac{b^2-2b+1+b^2+2b+1}{2}\\
&=\frac{2b^2+2}{2}=b^2+1,\\
E[X^2]-(E[X])^2&=(b^2+1)-b^2=1.
\end{aligned}
$$

On the tested system, the first print for `large` gave **0.0**. The centered calculation and `np.var` both gave **1.0**. What went wrong?

A **floating-point number** stores only a limited number of significant digits. Near $10^{18}$, adjacent representable numbers in NumPy's usual 64-bit floating-point format are more than one unit apart. The tiny extra 1 is lost before the subtraction. Subtracting two nearly equal rounded numbers then erases the answer.

For these data, centering first leaves the small deviations $-1$ and 1 exactly representable. Their squares are easy to average. Use the shortcut for algebra and a centered calculation for routine numerical work.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Choosing the wrong average

**“The expected value is the most likely result.”** The **mode** is a value with the greatest probability in a discrete distribution. Our most likely bill is 0.5 cents. The mean of 20.5 cents is impossible on one invoice. Use the mode for an exact guessing prize and the mean for a constant forecast scored by squared error.

**“We can price the average job to find the average price.”** This always works for a rule $g(x)=ax+b$ with fixed $a,b$. For a rule like $g(x)=x^2$ the gap between the two calculations equals the variance. Apply the pricing rule to each possible value before averaging.

**“The average of two group means is the overall mean.”** If group sizes differ, give each group the fraction of requests it serves. The same warning applies to variances, with one extra step. Add the spread between group means as well.

### Interpreting a measure of spread

**“A standard deviation is a maximum error.”** In the opening example the SD is 60 cents. The expensive bill is 180 cents above the mean, three SDs away, and it occurs 10% of the time. To find the probability of a specific bill exceeding a limit, use the distribution.

**“Changing units multiplies variance by the same factor as the costs.”** Doubling every cost doubles every deviation. Squaring then makes each term four times as large. Always write the squared units next to a variance.

**“An average of 100 observations always has one tenth the SD.”** That calculation assumes independent observations with the same variance, or conditions giving the same cancellation of product terms. One duplicated observation repeated 100 times gives exactly the original value.

### Checking code against mathematics

**“The two variance formulas must agree in software.”** The algebra uses exact arithmetic. Computers can lose small differences near large numbers. Subtract the mean first when computing spread.

**“Every variance calculation should divide by $N-1$.”** For a specified probability model, weight squared deviations by their probabilities. For a uniform draw from $N$ rows those weights are $1/N$. State what the rows represent before selecting a divisor.

<!-- page -->

## 9. Exercises and full solutions

Keep units visible. When you use independence, say where it enters the calculation.

### Easy

**1. Count the repeats.** Five recorded lectures contain $1,1,4,4,5$ diagrams. Choose one lecture uniformly. Find the mean and variance of its diagram count.

**2. Measure storage.** A daily upload uses $X=0,3,6$ gigabytes with probabilities $0.2,0.5,0.3$, respectively. Calculate $E[X]$ and $E[X^2]$.

**3. Check a scale.** A scale’s error $D$ is $-2$ grams with probability $1/4$ and $2$ grams otherwise. Find its mean, variance and standard deviation using deviations.

### Medium

**4. Track capacity.** A drive starts with 24 gigabytes free. It stores three identical copies of one upload from Exercise 2. Find the mean, variance and standard deviation of the remaining space.

**5. Price the excess.** The first three gigabytes in Exercise 2 are free. Each extra gigabyte costs two dollars. Compare the expected daily charge with the charge for the expected volume.

**6. Count badges.** A tutor awards one badge for finishing a lesson and another for finishing it perfectly. Of all learners, 80% finish and 30% finish perfectly. Use indicators to find the expected badge count per learner.

**7. Average measurements.** Four sensors each have error with mean zero and standard deviation 6 meters. Find the standard deviation of their average error if the errors are independent. Repeat if all four share exactly the same error.

### Hard

**8. Predict occupancy.** A lab has two occupants with probability $0.6$ and five otherwise. Find the constant prediction minimizing expected squared error. What if the display requires a whole number?

**9. Model position.** A mark’s position $X$ along a strip has density $2(1-x)$ on $[0,1]$, zero elsewhere. Check normalization, then find its mean and variance.

**10. Separate sources of variation.** A library’s books are 75% fiction. Page counts have mean 200 and variance 400 within fiction, mean 280 and variance 900 within nonfiction. Find the overall mean and variance for a uniformly chosen book.

<!-- page -->

### Solutions 1–3

**1. Count the repeats.** Let $X$ count diagrams in the selected lecture. Each lecture has probability $1/5$. Two lectures contribute the value 1, two contribute 4 and one contributes 5. Thus $p_X(1)=2/5$, $p_X(4)=2/5$ and $p_X(5)=1/5$. The mean is

$$
E[X]=1\cdot\frac25+4\cdot\frac25+5\cdot\frac15
=\frac{2+8+5}{5}=3.
$$

Subtracting three from the original counts gives $-2,-2,1,1,2$. Their squares are $4,4,1,1,4$. Thus $\operatorname{Var}(X)=(4+4+1+1+4)/5=14/5=2.8$ diagrams squared. The five lectures form the whole population of interest, so the divisor is five. Giving each distinct count equal weight would lose the repetitions.

**2. Measure storage.** Multiply each volume by its probability to find the mean. For the second calculation, square each volume before weighting it. The probabilities stay unchanged.

$$
\begin{aligned}
E[X]&=0(0.2)+3(0.5)+6(0.3)=0+1.5+1.8=3.3,\\
E[X^2]&=0^2(0.2)+3^2(0.5)+6^2(0.3)\\
&=0+9(0.5)+36(0.3)=4.5+10.8=15.3.
\end{aligned}
$$

The first result is in gigabytes and the second in gigabytes squared. Squaring the mean instead gives $3.3^2=10.89$, a different quantity.

**3. Check a scale.** The positive error has probability $1-1/4=3/4$. The mean error is $(-2)(1/4)+2(3/4)=(-2+6)/4=1$ gram. The deviations from this mean are $-2-1=-3$ and $2-1=1$ grams. Weight their squares.

$$
\operatorname{Var}(D)=\frac14(-3)^2+\frac34(1)^2
=\frac94+\frac34=\frac{12}4=3.
$$

The variance is 3 grams squared. The standard deviation is $\sqrt3\approx1.73$ grams. This measures spread around the mean error of one gram.

<!-- page -->

### Solutions 4–6

**4. Track capacity.** Each of the three copies consumes the same $X$ gigabytes. Write $Y=24-3X$ for the remaining space in gigabytes. Exercise 2 gives both quantities needed for the variance shortcut.

$$
\begin{aligned}
\operatorname{Var}(X)&=E[X^2]-E[X]^2=15.3-10.89=4.41,\\
E[Y]&=24-3E[X]=24-3(3.3)=24-9.9=14.1.
\end{aligned}
$$

The fixed 24 cancels when we subtract the mean. Each deviation becomes $Y-E[Y]=-3(X-E[X])$. Squaring multiplies each squared deviation by nine. Thus $\operatorname{Var}(Y)=9(4.41)=39.69$ gigabytes squared and the standard deviation is $\sqrt{39.69}=6.3$ gigabytes. A one-gigabyte increase in uploaded data leaves three fewer gigabytes free. This explains both the reversal in direction and the factor of three in the standard deviation.

**5. Price the excess.** Write $g(x)$ for the charge in dollars on $x$ gigabytes. For $x\le3$ the charge is zero. For $x>3$ it is $2(x-3)$. Thus $g(0)=g(3)=0$ and $g(6)=2(6-3)=6$. The two calculations give

$$
\begin{aligned}
E[g(X)]&=0(0.2)+0(0.5)+6(0.3)=1.80,\\
g(E[X])&=g(3.3)=2(3.3-3)=0.60.
\end{aligned}
$$

Pricing the mean understates the expected charge by $1.80-0.60=1.20$ dollars per day. A day with no upload earns no credit against a later day’s excess.

**6. Count badges.** Let $I$ equal one for finishing and zero otherwise. Let $J$ equal one for finishing perfectly and zero otherwise. The badge count is $I+J$. For an indicator, multiplying the failure probability by zero leaves only the success probability in the mean.

$$
E[I+J]=E[I]+E[J]=0.80+0.30=1.10.
$$

Knowing that $J=1$ guarantees $I=1$, raising the completion probability from $0.80$ to one. The indicators are dependent. Linearity still applies. As a check, 30% earn two badges, $80\%-30\%=50\%$ earn one and 20% earn none. This gives $2(0.30)+1(0.50)+0(0.20)=1.10$ badges per learner.

<!-- page -->

### Solutions 7–8

**7. Average measurements.** Let $D_i$ be the error of sensor $i$, where $i$ runs from 1 to 4. Each variance is the square of its standard deviation, $6^2=36$ meters squared. Let $M=(D_1+D_2+D_3+D_4)/4$ be the average error.

For independent errors the variance of their sum is the sum of their variances. This is where we use independence. Dividing the sum by four divides its variance by $4^2=16$.

$$
\begin{aligned}
\operatorname{Var}(M)&=\frac{36+36+36+36}{16}=\frac{144}{16}=9,\\
\sqrt{\operatorname{Var}(M)}&=\sqrt9=3\text{ meters}.
\end{aligned}
$$

For identical errors, write $D$ for the single shared error. Then $M=(D+D+D+D)/4=4D/4=D$. Its standard deviation remains 6 meters. In both cases the mean is $(0+0+0+0)/4=0$. With a shared error, every sensor is off by the same amount in the same direction, so averaging cannot reduce that error.

**8. Predict occupancy.** Write $X$ for occupancy and $a$ for a constant prediction. A prediction incurs squared error $(X-a)^2$. The chance of five occupants is $1-0.6=0.4$. Expand the weighted squared errors, then complete the square.

$$
\begin{aligned}
E[(X-a)^2]
&=0.6(2-a)^2+0.4(5-a)^2\\
&=0.6(a^2-4a+4)+0.4(a^2-10a+25)\\
&=0.6a^2-2.4a+2.4+0.4a^2-4a+10\\
&=a^2-6.4a+12.4\\
&=(a-3.2)^2-3.2^2+12.4\\
&=(a-3.2)^2+2.16.
\end{aligned}
$$

The square cannot be negative. It equals zero when $a-3.2=0$, so $a=3.2$ minimizes the loss at $2.16$. This agrees with $E[X]=2(0.6)+5(0.4)=1.2+2=3.2$. A constant prediction can lie between possible outcomes.

For a whole number choose the closest integer to $3.2$. Three is only $0.2$ away, while four is $0.8$ away and any other integer is farther. The best integer prediction is three, with expected squared error $0.2^2+2.16=0.04+2.16=2.20$.

<!-- page -->

### Solutions 9–10

**9. Model position.** On $[0,1]$ the density $2(1-x)$ is nonnegative. Use the power rule $\int_0^1 x^r\,dx=1/(r+1)$ for the nonnegative integer powers $r$ below. Section 5.10 derived the four areas we need for powers from 0 through 3. First verify that the total area is one.

$$
\int_0^1 2(1-x)\,dx=2\left(1-\frac12\right)=1.
$$

Multiply the density by $x$ for the mean and by $x^2$ for the mean square.

$$
\begin{aligned}
E[X]&=2\int_0^1(x-x^2)\,dx=2\left(\frac12-\frac13\right)=\frac13,\\
E[X^2]&=2\int_0^1(x^2-x^3)\,dx=2\left(\frac13-\frac14\right)=\frac16,\\
\operatorname{Var}(X)&=\frac16-\left(\frac13\right)^2=\frac3{18}-\frac2{18}=\frac1{18}.
\end{aligned}
$$

The density favors the left end of the strip, consistent with a mean below the midpoint.

**10. Separate sources of variation.** Let $X$ count pages. Nonfiction has weight $1-0.75=0.25$. The overall mean is $E[X]=0.75(200)+0.25(280)=150+70=220$ pages.

The total variance combines variation within groups with variation between group means. First weight the two within-group variances.

$$
0.75(400)+0.25(900)=300+225=525.
$$

Next find the deviations of the group means from 220. Fiction gives $200-220=-20$ pages and nonfiction gives $280-220=60$ pages. Weight their squares.

$$
0.75(-20)^2+0.25(60)^2=0.75(400)+0.25(3600)=300+900=1200.
$$

Adding the two contributions gives $\operatorname{Var}(X)=525+1200=1725$ pages squared. Reporting only 525 would ignore how far apart the two groups are. Here the difference between the group means accounts for more variation than the spread within the groups.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Average first, then measure spread

For a variable $X$, let $\mu=E[X]$ and $\sigma^2=\operatorname{Var}(X)$. Assume finite second moments. Let $g$ be a function with finite expectation, $p$ the probability mass function and $f$ the probability density when one exists.

| Model | Mean of $g(X)$ |
|:--|:--|
| Discrete, over all possible values $x$ | $E[g(X)]=\sum_x g(x)p(x)$ |
| With a density on the real line | $E[g(X)]=\int_{-\infty}^{\infty}g(x)f(x)\,dx$ |
| Uniform draw from $N$ rows | $E[g(X)]=\frac1N\sum_{i=1}^N g(x_i)$ |

Use $g(x)=x$ for the mean, $g(x)=x^2$ for the second moment and $g(x)=(x-\mu)^2$ for variance. For a mixed distribution, add the contributions of point masses and the density.

$$
\operatorname{Var}(X)=E[(X-\mu)^2]=E[X^2]-\mu^2,\qquad
\operatorname{SD}(X)=\sqrt{\operatorname{Var}(X)}.
$$

### Change costs or combine them

For fixed numbers $a,b$ and variables $X,Y$,

$$
\begin{aligned}
E[aX+b]&=a\mu+b,\\
\operatorname{Var}(aX+b)&=a^2\sigma^2,\qquad
\operatorname{SD}(aX+b)=|a|\sigma,\\
E[X+Y]&=E[X]+E[Y].
\end{aligned}
$$

- For independent $X,Y$, add their variances to get the variance of their sum. For $n$ independent costs each with SD $\sigma$, the total has SD $\sqrt n\,\sigma$ and the average has SD $\sigma/\sqrt n$.
- An indicator of an event with probability $q$ has mean $q$ and variance $q(1-q)$. Add the means of indicators to get an expected count.
- For groups with weights $w_j$, means $\mu_j$ and variances $v_j$, combine the means as $\mu=\sum_j w_j\mu_j$. The overall variance is $\sum_j w_jv_j+\sum_j w_j(\mu_j-\mu)^2$.

### Decide what a good prediction means

The expected squared error of a fixed forecast $a$ is $\sigma^2+(a-\mu)^2$. Its minimum occurs at $a=\mu$. For a different loss, calculate the expected loss of each action before choosing.

> **Final check.** Record the units. Variance has squared units. The mean and SD use the original units. Label any independence assumption and check whether your data support it.

<!-- page -->

### Mini project · Should a person check this prediction?

A team can send up to 10% of its images for human review. Which images are worth checking? You will build a simple digit reader, choose reviews using two different rules and compare both with automatic processing alone.

Use the [scikit-learn digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Keep its original order. Use the first 1,200 images as the **training set**, the examples used to build the reader. Reserve the last 597 as the **test set**, the examples on which we will measure performance. Each test image gets probability $1/597$ in our cost calculations.

### Step 1. Build an average image for each digit

A **template** is a reference image. For each digit from 0 through 9, gather its training images. Average the first pixel over the group, then the second and so on. These 64 mean values form the template for that digit.

For a miniature example, suppose two images of the same digit have three pixel values each, $(2,8,4)$ and $(4,6,8)$. The template is

$$
\left(\frac{2+4}{2},\frac{8+6}{2},\frac{4+8}{2}\right)=(3,7,6).
$$

Section 5.7 explains why this template is useful. At each position the mean minimizes the sum of squared differences from the training pixels there.

```python
from sklearn.datasets import load_digits

digits = load_digits()
train = digits.data[:1200]
train_labels = digits.target[:1200]
test = digits.data[1200:]
test_labels = digits.target[1200:]
templates = []
for digit in range(10):
    examples = train[train_labels == digit]
    template = examples.sum(axis=0) / len(examples)
    templates.append(template)

print(train.shape, test.shape)
```

Continue from the Python lab so that NumPy and our functions are available. The array `digits.data` stores each image as a row of 64 pixel values. The array `digits.target` has the corresponding labels. The shapes printed are `(1200, 64)` and `(597, 64)`.

The comparison `train_labels == digit` selects the rows for one digit. Summing along `axis=0` adds down each pixel column. Divide by the number of selected images. We have a template for every digit because all ten occur in the training set.

<!-- page -->

### Step 2. Score each image against every template

For each pixel, subtract the template value from the input value, square the difference and add over positions. Write $x_j$ for pixel $j$ of the input and $t_{dj}$ for pixel $j$ in the template for digit $d$. The **score** for digit $d$ is

$$
s_d=\sum_{j=1}^{64}(x_j-t_{dj})^2.
$$

Smaller scores mean closer matches. In the three-pixel example, an input $(4,6,5)$ compared with $(3,7,6)$ gives $(4-3)^2+(6-7)^2+(5-6)^2=1+1+1=3$. Pick the digit with the smallest score. Break any exact tie in favor of the smaller digit.

The **gap** is the second-smallest score minus the smallest. A small gap means two templates are almost equally close. We will test whether it helps find mistakes.

```python
scores = []
for template in templates:
    difference = test - template
    scores.append((difference**2).sum(axis=1))

scores = np.column_stack(scores)
predicted = scores.argmin(axis=1)
ranked = np.sort(scores, axis=1)
gap = ranked[:, 1] - ranked[:, 0]
bright = (test >= 8).sum(axis=1)

policies = {
    "Automatic": np.zeros(len(test), dtype=bool),
    "Bright": bright > 24,
    "Close": gap < 100,
}
```

Subtracting one template from `test` subtracts its 64 entries from every image row. Summing along `axis=1` adds across the pixels. The function `column_stack` puts the ten score lists side by side. Each row now has ten scores in digit order. The method `argmin` returns the position of the smallest score, which is the predicted digit.

Sorting each row gives the two smallest scores in positions 0 and 1. The three rules mark no images, images with more than 24 bright pixels, or images with a gap below 100. As in Chapter 6, a bright pixel has value at least 8. We chose 100 for illustration after exploring several cutoffs on these images. The gap measures a difference in squared distances. It has no direct probability interpretation.

<!-- page -->

### Step 3. Attach a bill to each prediction

Only now compare predictions with the test labels. For this exercise a reviewer always returns the correct answer. Every image incurs exactly one of these costs.

| Outcome | Cost in cents |
|:--|--:|
| Unchecked and correct | 0.5 |
| Reviewed, regardless of the initial prediction | $0.5+200=200.5$ |
| Unchecked and wrong | $0.5+1000=1000.5$ |

Assume the 1,000 cents covers all consequences of an uncorrected error. An image that gets reviewed avoids that charge, even if the automatic reader was initially wrong. The prices are hypothetical.

```python
wrong = predicted != test_labels
print(wrong.sum())
prices = np.array([0.5, 200.5, 1000.5])
for name, check in policies.items():
    bill = 0.5 + np.where(check, 200, 1000 * wrong)
    counts = np.array([(bill == c).sum() for c in prices])
    summary = moments(prices, counts / len(bill))
    print(name, counts, np.round(summary, 2))
    print("Reviews", check.sum(), "caught", (check & wrong).sum())
    np.testing.assert_allclose(summary, describe(bill))
    assert counts.sum() == len(test)
```

The comparison `predicted != test_labels` marks each original mistake. For a reviewed image, `np.where` adds 200 cents. For every other image it adds 1,000 times the mistake indicator. The operation `check & wrong` selects mistakes that go to review.

Every bill must fall into exactly one of the three rows in the price table. We compute the mean, variance and SD from the three possible bills and their observed probabilities. Then we verify them against the individual rows with `describe`.

### Questions for your report

1. How many errors does the automatic reader make? How many does each review rule catch? Check that both rules stay within the 10% limit on these 597 images.
2. Compute the mean and SD for the small-gap policy by hand. Which policy has the lowest mean? Does it also have the lowest spread?
3. Let $L$ be the cost of an uncorrected mistake in cents. At what $L$ would each rule cost the same as automatic processing? Name one assumption that could change your recommendation.

<!-- page -->

### Step 4. Check the reader with a library

Scikit-learn provides a **nearest centroid classifier**. A classifier chooses a label for an input. A centroid here is a class's average image. The library uses the square root of our sum of squared differences to measure distance. Taking the square root preserves the order of nonnegative scores, so both methods choose the same nearest digit.

Three pixel columns never change in the training data. In any such column every template has the same value. For a particular test image, including that pixel adds exactly the same squared difference to every digit's score. Removing it leaves the ranking and the gap unchanged.

```python
from sklearn.neighbors import NearestCentroid

keep = train.max(axis=0) > train.min(axis=0)
reader = NearestCentroid()
reader.fit(train[:, keep], train_labels)
np.testing.assert_allclose(reader.centroids_,
                           np.array(templates)[:, keep])
np.testing.assert_array_equal(reader.predict(test[:, keep]),
                              predicted)
print(keep.sum())
```

A column is kept if its largest training value exceeds its smallest. The code prints 61. The notation `train[:, keep]` selects every row and only the retained columns. The method `fit` builds the templates from the training examples. The method `predict` returns the labels chosen for the test images.

The library templates match the corresponding 61 columns of the hand-built templates. The two methods agree on **all 597 predictions**. Both can still make mistakes because they use the same basic rule.

### Reference analysis · Review counts

The automatic reader gets 526 of the 597 digits right. This leaves $597-526=71$ mistakes. A 10% budget allows at most 59 reviews because $0.10(597)=59.7$ and we can check only whole images.

| Policy | Reviews | Mistakes caught | Mistakes left |
|:--|--:|--:|--:|
| Automatic only | 0 | 0 | 71 |
| More than 24 bright pixels | 46 | 1 | $71-1=70$ |
| Gap below 100 | 54 | 24 | $71-24=47$ |

The two review fractions are $46/597\approx7.71\%$ and $54/597\approx9.05\%$. Both fit. Of the 54 small-gap reviews, $54-24=30$ are checks of correct predictions. They still incur the review fee.

<!-- page -->

### Reference analysis · Mean and spread

Let $Z$ be the additional cost beyond the fixed 0.5 cents. Under the small-gap rule, 54 reviews add 200 cents each and 47 unchecked mistakes add 1,000 cents each. The remaining $597-54-47=496$ images add zero.

$$
\begin{aligned}
E[Z]&=\frac{496(0)+54(200)+47(1000)}{597}
=\frac{10800+47000}{597}=\frac{57800}{597},\\
E[Z^2]&=\frac{54(200^2)+47(1000^2)}{597}
=\frac{2160000+47000000}{597}=\frac{49160000}{597}.
\end{aligned}
$$

The full cost is $C=0.5+Z$. A constant changes the mean and leaves the variance unchanged. Keep the exact fractions until the final rounding.

$$
\begin{aligned}
E[C]&=0.5+57800/597\approx97.32\text{ cents},\\
\operatorname{Var}(C)&=\frac{49160000}{597}-\left(\frac{57800}{597}\right)^2
\approx72971.45\text{ square cents},\\
\operatorname{SD}(C)&=\sqrt{\operatorname{Var}(C)}\approx270.13\text{ cents}.
\end{aligned}
$$

![The left panel compares mean bills. The right compares the spread across individual bills. Here D counts bright pixels. The two panels use different vertical scales.](figures/ch07-project.png)

To reproduce the other means, the automatic policy adds $71(1000)$ cents across the file. The bright-pixel rule adds $46(200)+70(1000)=79200$ cents. Divide each by 597 and add 0.5. The means are 119.43 and 133.16 cents. Their variances are 104,784.11 and 102,735.45 square cents respectively.

The small-gap policy has both the lowest mean and the lowest SD on this file. The bright-pixel rule has a slightly smaller SD than automatic processing but a higher mean. Looking at only one of the two measures would hide that tradeoff.

<!-- page -->

### Reference analysis · When does review pay?

Suppose the charge for one unchecked error changes from 1,000 cents to $L$ cents. Hold the predictions, selection rules and 200-cent review fee fixed. Write $r$ for the number reviewed and $k$ for the number of mistakes those reviews correct.

**Step 1. Cancel shared costs.** All policies pay $597(0.5)$ for running the reader. Automatic processing leaves 71 errors. Review leaves $71-k$. Subtract the automatic total from the review total.

$$
\begin{aligned}
\text{Extra cost}&=597(0.5)+200r+(71-k)L\\
&\quad-\big(597(0.5)+71L\big)\\
&=200r+71L-kL-71L=200r-kL.
\end{aligned}
$$

**Step 2. Find the break-even price.** When the totals agree the extra cost is zero. For $k>0$, solve $200r-kL=0$ to get $kL=200r$, hence $L=200r/k$. With no corrections and positive review fees, a policy that sends any images for review cannot save money under this model.

| Policy | Break-even cost per mistake |
|:--|:--|
| Bright pixels | $200(46)/1=9200$ cents, or 92 dollars |
| Small gap | $200(54)/24=450$ cents, or 4.50 dollars |

**Step 3. Make a recommendation.** At $L=1000$, the small-gap rule adds $200(54)-1000(24)=10800-24000=-13200$ cents. That saves **132 dollars** on this file. The bright-pixel rule adds $200(46)-1000(1)=8200$ cents, a cost increase of 82 dollars.

I would choose the small-gap rule for these images and prices. In use, reviewers may miss errors or introduce new ones. The test images also come from one fixed split of a single collection. Since these results helped us select a rule, they may overstate its future savings. Evaluate the chosen rule on fresh labeled images. Recheck the review fraction and measure the actual time, fees and corrections there.

> **Stage 1 complete.** We can now follow an outcome to a random variable, assign probabilities and summarize its consequences. Chapter 8 gives names to the models behind a single yes-or-no decision, a count of such decisions and choices among several labels.
