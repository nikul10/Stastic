# Chapter 15 · Maximum likelihood estimation (MLE)

## 1. Why it matters in AI

You are building a **recommender**, a program that chooses items to show people. A new article has appeared on five screens. Each appearance is an **impression**. A 1 means the reader clicked within a minute. A 0 means the minute passed without a click.

| Impression | 1 | 2 | 3 | 4 | 5 |
|:---|---:|---:|---:|---:|---:|
| Click recorded | 1 | 0 | 0 | 1 | 0 |

Two clicks in five impressions give an observed **click-through rate** of $2/5=0.40$. Suppose every impression gives an independent chance $p$ of a click. A colleague suggests setting $p$ to 0.40. Why should counting clicks and dividing by five select the best value? What does “best” mean here?

Imagine two programs. One clicks at random with chance 0.40 each time. The other uses 0.80. Which program would reproduce **all five outcomes in their observed order** more often? The second program produces plenty of clicks. It also has to account for three misses.

**Maximum likelihood estimation** (MLE) chooses the allowed setting that gives the observed record the greatest probability in this example. We will derive the answer, measure how much better it fits than other settings and see what happens when every impression is a miss.

### A real use of click probabilities

In [*Ad Click Prediction: a View from the Trenches*](https://doi.org/10.1145/2487575.2488200), H. Brendan McMahan and colleagues described predicting clicks for Google's advertising system. Their model used information about each impression to produce individual probabilities. We will begin with one probability shared by every impression. The rule for scoring a click or a miss will carry over when each impression gets its own prediction.

> **Your goal.** Given a data record, write down how a model could generate it. Find the setting that fits it best, justify the maximum and check the resulting predictions on fresh observations.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Turn an observation into a probability

A **model** is a mathematical description of how observations might arise. A **parameter** is a quantity that specifies a member of the model. In our click model that quantity is $p$, a number from 0 to 1. A **trial** is one opportunity to observe an outcome.

Use a capital letter $X_i$ for the outcome of trial $i$ before we see it and a lowercase $x_i$ for its recorded value. A **Bernoulli** trial takes two values. For this chapter, success means a click and failure means a miss.

$$
P_p(X_i=1)=p,\qquad P_p(X_i=0)=1-p.
$$

The subscript on $P_p$ tells us which setting supplies the probabilities. For example, $P_{0.7}(X_i=0)=1-0.7=0.3$.

**Independence** means that knowing the outcomes of any other trials gives no extra information about this trial under the model. **Identically distributed** means that all trials use the same distribution. Together these conditions give an **iid** sample. We take the number $n$ of impressions as fixed before observing the clicks.

The **chain rule of probability** multiplies the probability of the first event by each successive conditional probability given the history so far. For two trials with the first event of positive probability,

$$
\begin{aligned}
P_p(X_1=1,X_2=0)
&=P_p(X_1=1)P_p(X_2=0\mid X_1=1)\\
&=p(1-p) \quad\text{under independence}.
\end{aligned}
$$

At $p=0.7$ this is $0.7(0.3)=0.21$. Reversing the order gives $0.3(0.7)=0.21$ under the same assumptions.

**A check before multiplying.** If a single reader clicks the article, a second impression to that person may be less appealing. A shared value of $p$ for the two impressions alone cannot justify multiplying the two probabilities. We also need independence or a model for how the second chance changes.

<!-- page -->

### 2.2 Count, multiply and average

Let $x=(x_1,\ldots,x_n)$ denote an ordered list. The symbol $\sum$ means to add the indicated terms. The symbol $\prod$ means to multiply them. For numbers $a_1,\ldots,a_n$,

$$
\sum_{i=1}^n a_i=a_1+\cdots+a_n,\qquad
\prod_{i=1}^n a_i=a_1\times\cdots\times a_n.
$$

For the five impressions, the number of clicks is $k=\sum_{i=1}^5 x_i=1+0+0+1+0=2$. Each miss contributes a 1 to the sum of the $1-x_i$ values. Thus the miss count is $\sum_i(1-x_i)=\sum_i 1-\sum_i x_i=n-k=3$. We omit the limits when all observations are included.

The **sample mean** is the sum divided by the number observed. Using capitals for the random quantities gives a useful distinction from Chapter 14.

| Before observation | After observation |
|:---|:---|
| Count $K=\sum_i X_i$ | Count $k=2$ |
| Rule $\bar X=K/n$ | Result $\bar x=2/5=0.4$ |

An **estimator** is a rule for turning a random sample into a guess about a parameter. An **estimate** is its value for a particular record. To describe performance, imagine collecting many independent samples at the same true parameter.

The **expectation** $E[T]$ is the probability-weighted average of a random quantity $T$. Its **variance** $\operatorname{Var}(T)=E[(T-E[T])^2]$ measures spread. If $T$ estimates $p$, its **bias** is $E[T]-p$. Its **standard error** is $\sqrt{\operatorname{Var}(T)}$.

For a Bernoulli variable, $E[X_i]=1p+0(1-p)=p$. Since $X_i^2=X_i$, its variance is $E[X_i^2]-(E[X_i])^2=p-p^2=p(1-p)$. Chapter 11 showed that variances of independent quantities add. Multiplying a quantity by a constant multiplies its variance by the square of that constant.

### A quick check with two impressions

If $p=0.5$, the four pairs 00, 01, 10 and 11 each have probability $1/4$. Their click fractions are 0, 0.5, 0.5 and 1. The average of those fractions is $(0+0.5+0.5+1)/4=0.5$. Their variance is

$$
\frac{(0-0.5)^2+0^2+0^2+(1-0.5)^2}{4}=\frac{0.5}{4}=0.125.
$$

The standard error is $\sqrt{0.125}\approx0.354$. That describes variation across possible two-impression samples.

<!-- page -->

### 2.3 Replace products with sums

For a positive input $u$, the **natural logarithm** $\ln u$ is the power to which we raise $e\approx2.71828$ to obtain $u$. The **exponential** $\exp(t)=e^t$ reverses this operation. Thus $\ln 1=0$, $\ln e=1$ and $\ln(e^t)=t$. Python's `np.log` computes the natural logarithm.

To see what a logarithm does to a product, write $a=e^r$ and $b=e^s$ for positive $a,b$. Then $r=\ln a$, $s=\ln b$ and

$$
ab=e^r e^s=e^{r+s}
\quad\Longrightarrow\quad
\ln(ab)=r+s=\ln a+\ln b.
$$

Repeating this rule $m$ times gives $\ln(a^m)=m\ln a$ for positive whole numbers $m$. Also $\ln(a/b)=\ln a-\ln b$ because $a=(a/b)b$. Taking $a=(\sqrt a)^2$ gives $\ln\sqrt a=\tfrac12\ln a$.

| Input $u$ | 0.01 | 0.10 | 0.50 | 1 | 2 |
|:---|---:|---:|---:|---:|---:|
| $\ln u$ | $-4.6052$ | $-2.3026$ | $-0.6931$ | 0 | 0.6931 |

The natural logarithm is **strictly increasing**. Larger positive inputs give larger outputs. Chapter 9 showed that the change from $\ln a$ to $\ln b$ for $0<a<b$ is the area under $1/u$ from $a$ to $b$. That area is positive. Thus the same choice wins whether we compare positive products or their logs.

### What happens at zero?

No finite power of $e$ is zero. As $u$ approaches 0 from above, $\ln u$ decreases without bound. We will assign an impossible record the comparison score $-\infty$, read “minus infinity.” It ranks below every finite score. If an outcome occurs zero times, simply omit its contribution. This avoids trying to evaluate $\ln 0$ for an event that never occurred.

### Check the arithmetic both ways

A program assigns probabilities 0.5, 0.1 and 0.2 to three independent observed outcomes. The product is $0.5(0.1)(0.2)=0.01$. The logarithm of this product is about $-4.6052$. Now add three logarithms.

$$
\ln0.5+\ln0.1+\ln0.2\approx-0.6931-2.3026-1.6094=-4.6051.
$$

The difference in the last digit comes from rounding the numbers before adding. Keeping full precision until the last step gives the same result to four decimal places.

<!-- page -->

### 2.4 Read a maximum from the slope

A **function** $g$ assigns a height $g(t)$ to an allowed input $t$. A change $h\ne0$ in the input gives average slope $[g(t+h)-g(t)]/h$. The **derivative** is the limiting slope as the step shrinks to zero, when this limit exists.

$$
g'(t)=\frac{d}{dt}g(t)=\lim_{h\to0}\frac{g(t+h)-g(t)}h.
$$

For $g(t)=t^2$ the numerator is $(t+h)^2-t^2=2th+h^2$. Divide by $h$ to obtain $2t+h$. As $h$ shrinks, the slope approaches $2t$. A constant has zero change. Adding functions adds their changes, and multiplying by a constant scales their changes by the same factor.

**How to use the sign.** For a continuous slope, the change in height over an interval is the signed area under the slope, by Chapter 9. A positive slope throughout the interior gives a rise. A negative one gives a fall. If the function rises all the way to a point and falls everywhere after it, that point beats every other point in the interval.

Try $g(t)=6t-t^2$ on $[0,5]$, where square brackets include the ends. The derivative is $6-2t$. It is positive for $t<3$, zero at 3 and negative for $t>3$. The maximum height is $g(3)=18-9=9$. We can check without calculus by writing $g(t)=9-(t-3)^2$.

### When to look for a zero slope

At a smooth maximum with room on both sides, all sufficiently small changes in height are zero or negative. Dividing by a positive step gives a slope at most zero. Dividing by a negative step gives a slope at least zero. If both sides approach the same number, it must be zero.

This argument needs both sides. On $[0,2]$ the very same $g$ has slope at least 2 everywhere. Its best allowed point is the right end, 2. A zero derivative can also mark a minimum, as $t^2$ shows at zero. Always check which way the function moves.

> **Try changing the interval.** Where is the same $g(t)=6t-t^2$ largest if $4\le t\le6$? Its slope $6-2t$ is at most $6-8=-2$, so the height falls throughout. Choose the left end, $t=4$, with $g(4)=24-16=8$. The location that wins depends on which choices are allowed.

<!-- page -->

### 2.5 Slopes we will need

**The logarithm.** From the area picture, $[\ln(t+h)-\ln t]/h$ is the average height of $1/u$ between $t$ and $t+h$ for $t>0$ and small nonzero $h$. As the interval shrinks, the height approaches $1/t$. Therefore $(\ln t)'=1/t$.

**A function inside a function.** If $u$ changes by $\Delta u=u(t+h)-u(t)$ and $g$ changes by $\Delta g=g(u(t+h))-g(u(t))$, then for $\Delta u\ne0$,

$$
\frac{\Delta g}{h}=\frac{\Delta g}{\Delta u}\frac{\Delta u}{h}.
$$

For differentiable functions the factors approach $g'(u(t))$ and $u'(t)$. When $\Delta u=0$, the left side is zero too, so we may use $g'(u(t))$ for the first factor on those steps. This is the **chain rule of calculus**. It gives, for $0<p<1$,

$$
\frac{d}{dp}\ln(1-p)=\frac{1}{1-p}\frac{d}{dp}(1-p)
=\frac{-1}{1-p}.
$$

**The reciprocal.** For $v>0$ and small enough $h$,

$$
\frac{1/(v+h)-1/v}{h}=\frac{v-(v+h)}{h v(v+h)}
=-\frac{1}{v(v+h)}\ \longrightarrow\ -\frac1{v^2}.
$$

### Try a two-term function

Let $g(p)=\ln p+2\ln(1-p)$. Add the slopes and scale the second one by 2.

$$
g'(p)=\frac1p-\frac{2}{1-p}
=\frac{1-p-2p}{p(1-p)}=\frac{1-3p}{p(1-p)}.
$$

The denominator is positive inside $(0,1)$, where parentheses exclude the endpoints. The numerator changes from positive to negative at $p=1/3$. That is where $g$ reaches its highest value. We now have the tools to explain why this same calculation arises when fitting a click model.

<!-- page -->

## 3. Intuition in plain English

### 3.1 A machine with a hidden dial

Picture a machine with a dial marked from 0 to 1. Each press lights a lamp with the chance shown on the dial. A screen hides the dial. You watch five presses. The lamp lights on presses one and four. You can build a copy and set its dial anywhere.

Set the copy to 0.8. It lights up easily, but every dark press costs a factor of 0.2. Set it to 0.2 and darkness is easy, but getting both lights becomes expensive. Which setting gives your copy the best chance of matching the five presses exactly?

Call the chance of reproducing this fixed record the **likelihood** $L(p)$ of a candidate setting $p$. The five independent presses give five factors.

$$
L(p)=p(1-p)(1-p)p(1-p)=p^2(1-p)^3.
$$

![Start at a proposed click rate on the horizontal axis. Read up to find the probability of the fixed five outcomes. The tallest point has horizontal coordinate 0.4.](figures/ch15-likelihood.svg)

The height at 0.4 is only 0.03456. Even the best copy reproduces the exact pattern on about 3.46% of runs. There are many other ways for the lamp to light. The **setting** 0.4 and the **height** 0.03456 answer different questions.

<!-- page -->

### 3.2 Read the same table in two directions

Suppose the machine is pressed only twice. There are four ordered records, written 00, 01, 10 and 11. At $p=0.2$ their probabilities are $0.8^2$, $0.8(0.2)$, $0.2(0.8)$ and $0.2^2$. Filling in two more settings gives the table.

| Setting $p$ | 00 | 01 | 10 | 11 | Row sum |
|:---|---:|---:|---:|---:|---:|
| 0.2 | 0.64 | **0.16** | 0.16 | 0.04 | 1 |
| 0.5 | 0.25 | **0.25** | 0.25 | 0.25 | 1 |
| 0.8 | 0.04 | **0.16** | 0.16 | 0.64 | 1 |

**Read across.** Fix a setting. The four possible records cannot occur together and one must occur. Their probabilities sum to 1. For example, at $p=0.5$, exactly one light has probability $0.25+0.25=0.50$.

**Read down.** Fix the observed record 01. The three likelihoods are 0.16, 0.25 and 0.16. The middle setting wins among the three options. Adding the entries gives $0.16+0.25+0.16=0.57$. There is no rule requiring the column to sum to 1.

### Would dividing by 0.57 help?

It would give numbers summing to 1. Interpreting them as conditional probabilities for the three settings would assume that each setting was equally likely before seeing the record. For a comparison, suppose a factory ships these three settings in proportions 0.8, 0.1 and 0.1. Among 1,000 machines we would expect roughly

$$
800(0.16)=128,\quad 100(0.25)=25,\quad 100(0.16)=16
$$

matches to 01. Among the matches, the first setting would be the most common. By Bayes' theorem its conditional probability is $128/(128+25+16)=128/169\approx0.757$.

> **Two questions.** Which machine most readily produces this record? Which machine most likely produced it, given the mix shipped? Only the second question uses the shipping proportions.

<!-- page -->

### 3.3 The same estimate can carry different evidence

Compare 2 clicks in 5 impressions with 40 clicks in 100. Both have rate 0.4. Should the alternative $p=0.6$ look equally competitive in both cases?

To see the shape clearly, divide each curve by its own highest value. This **relative likelihood** gives the best setting height 1. A height of 0.5 means that the record is half as likely under the proposed setting as under the best one.

![All three records have a click fraction of 0.4. The dots compare the alternative 0.6 to the peak as the number of independent impressions grows.](figures/ch15-evidence.svg)

For the short record, $0.6^2(0.4)^3=0.02304$. Divide by $0.4^2(0.6)^3=0.03456$ to get $2/3$. For 8 clicks and 12 misses, the powers are four times as large. The ratio becomes $(2/3)^4=16/81\approx0.1975$. With 40 clicks and 60 misses the ratio is $(2/3)^{20}\approx0.000301$.

A report containing only “40%” hides that difference. Ask for the counts and for the source of independence. Copying five rows twenty times would create an equally long file without creating any new observations.

<!-- page -->

## 4. Formal definitions

### 4.1 Specify what could be observed

Let $\theta$ (theta) stand for one unknown number or a list of unknown numbers. The **parameter space** $\Theta$ (capital theta) is the set of permitted settings. The **sample space** $\mathcal X$ is the set of possible records across the model. A **statistical model** assigns a distribution $P_\theta$ on that space to each $\theta$ in $\Theta$.

For $n$ binary trials, $\Theta=[0,1]$ and $\mathcal X=\{0,1\}^n$, the $2^n$ ordered lists of zeros and ones. If the recorder saves only the count, the sample space becomes $\{0,1,\ldots,n\}$.

A model is **identifiable** if two distinct settings always produce different distributions of observable data. The click model is identifiable because $P_p(X_1=1)=p$. Two settings may still give the same likelihood for one record, as 0.2 and 0.8 did for 01.

### An example of missing information

Suppose a page is visible with chance $a$, and conditional on visibility it is clicked with chance $b$. A hidden page cannot receive a click. With only the final click indicator saved,

$$
P(\text{click})=a b+(1-a)0=ab.
$$

For independent impressions, $(a,b)=(0.5,0.4)$ and $(0.8,0.25)$ both yield iid Bernoulli trials with probability 0.2. They assign equal probabilities to **every** observed sequence. More final indicators alone cannot separate them. Recording visibility would supply another observation.

| Decision | Our initial choice |
|:---|:---|
| What counts as one trial? | One displayed impression |
| What is recorded? | Click within one minute, yes or no |
| Which settings are possible? | All $p$ from 0 through 1 |
| How are trials related? | Independent, same $p$ |
| What determines the length? | Fixed $n\ge1$ before observation |

We assume complete recording under this rule. If the system discards misses, the distribution of the saved file changes.

<!-- page -->

### 4.2 Define the likelihood for a record

Let $X$ now denote the entire random record and $x$ the record observed. Fix the observation method. For each $\theta$ let $f_\theta$ be the **joint probability mass function** for discrete observations or the **joint probability density** for continuous ones. “Joint” means that all components are described together. Use the same units and the same definition of density across the comparison.

The **likelihood function** for this record is

$$
L(\theta\,;x)=f_\theta(x),\qquad \theta\in\Theta.
$$

The semicolon keeps the candidate setting on the left and the fixed record on the right. We write $L(\theta)$ when the record is clear. For discrete data this is $P_\theta(X=x)$. For continuous data it is a density evaluated at $x$.

### Why a density works

For a continuous time $T$, the probability of any one exact time is zero. An instrument instead reports a narrow interval of width $d$. At a point $x$ where the density is continuous, the area over that interval is approximately the height $f_\theta(x)$ times $d$. For two independent readings with that resolution and the same one-reading density $g_\theta$,

$$
P_\theta(\text{both readings in their bins})
\ \approx\ g_\theta(x_1)d\,g_\theta(x_2)d
=d^2 g_\theta(x_1)g_\theta(x_2).
$$

For fixed resolution this common positive factor cancels in ratios. The approximation improves as the bins shrink at continuity points. Use actual bin probabilities when rounding is substantial or a boundary cuts through a bin.

A density can exceed 1. If times are uniform between 0 and 0.2 seconds, the density inside is $1/0.2=5$ per second. A bin of width 0.01 seconds entirely inside has probability $5(0.01)=0.05$. In milliseconds the height becomes $1/200=0.005$ per millisecond and the width 10. Their product is unchanged.

> **Keep the observation fixed.** Comparing a density in seconds with one in milliseconds, or an ordered record with a count, mixes different scales.

<!-- page -->

### 4.3 Name the maximum and its location

A **global maximum** is a value at least as large as every other allowed value of a function. A **local maximum** need only beat or tie all sufficiently nearby alternatives. The **maximum likelihood estimate** $\hat\theta$ (theta hat) is any permitted setting satisfying

$$
L(\hat\theta\,;x)\ge L(\theta\,;x)
\quad\text{for every }\theta\in\Theta.
$$

The symbol $\arg\max$ collects all inputs attaining the greatest height. The symbol $\max$ gives the height itself. The symbol $\in$ means “belongs to.”

$$
\hat\theta\in\underset{\theta\in\Theta}{\arg\max}\ L(\theta\,;x),
\qquad
L(\hat\theta\,;x)=\max_{\theta\in\Theta}L(\theta\,;x).
$$

We will write an equality for the estimate when there is just one maximizing input. **Maximum likelihood estimation** is the procedure. A **maximum likelihood estimator** is a rule that takes a sample to such an input, with a specified tie rule if needed. The abbreviation MLE is used for all three.

### Three reasons to inspect the allowed settings

- **A tie.** For the record 01, if only 0.2 and 0.8 are available, both have likelihood 0.16. Either is an MLE. A device could be programmed to choose the smaller setting on a tie.
- **A missing limit.** If a single click is observed and $0<p<1$, then $L(p)=p$. For any allowed $p$, the value $(1+p)/2$ lies strictly between $p$ and 1 and fits better. No allowed input reaches the limiting height 1.
- **An impossible record.** If the device can only produce all zeros or all ones, 01 has probability zero at every setting. Although all heights tie, the model cannot explain the data. Check the record and revise the model before reporting a fit.

A maximum may also fail to exist because the height can grow without bound. We will see how this happens with a Gaussian model.

<!-- page -->

### 4.4 Move to a sum that a computer can evaluate

The **log-likelihood** $\ell$ (lowercase script L) is the natural logarithm of the likelihood. For independent observations with individual mass functions or densities $f_{\theta,i}$,

$$
\begin{aligned}
L(\theta)&=\prod_{i=1}^n f_{\theta,i}(x_i),\\
\ell(\theta)&=\ln L(\theta)
=\ln\left(\prod_{i=1}^n f_{\theta,i}(x_i)\right)
=\sum_{i=1}^n\ln f_{\theta,i}(x_i).
\end{aligned}
$$

The index $i$ lets distributions differ. For iid data every factor uses the same function. An observed zero factor gives $L=0$ and we set $\ell=-\infty$ as in Section 2.3.

A **loss** is a cost we seek to minimize. The **negative log-likelihood** (NLL) is $-\ell$. Its average per observation is $-\ell/n$ for $n>0$. The best settings agree because for any two finite positive likelihoods $L(a)$ and $L(b)$,

$$
\begin{aligned}
L(a)>L(b)
&\iff \ln L(a)>\ln L(b)\\
&\iff -\ell(a)<-\ell(b)\\
&\iff -\ell(a)/n<-\ell(b)/n.
\end{aligned}
$$

Here $\iff$ means each statement implies the other. Negation reverses the inequality, and division by a positive number preserves it. Equality stays equality at every step.

### What a factor can change

If $c(x)>0$ depends only on the data, multiplying every likelihood by $c(x)$ shifts every log-likelihood by $\ln c(x)$. Thus the best setting is unchanged. A factor involving $\theta$ generally changes the comparison.

For two candidates $a,b$ with $L(b)>0$, their **likelihood ratio** is $L(a)/L(b)$. When both are positive, $\ln[L(a)/L(b)]=\ell(a)-\ell(b)$. Common factors cancel. A ratio of 3 says the observed record has three times the mass or density at $a$ as at $b$.

<!-- page -->

### 4.5 What changes when predictions use context?

A **feature** is information available to the predictor, such as the page position of an item. Let $z_i$ denote the features of impression $i$. We will treat the whole list $z$ as fixed and model the click outcomes **conditional** on those features.

Suppose a rule with setting $\theta$ assigns $q_i=q_\theta(z_i)$ to a click. The corresponding chance of a miss is $1-q_i$. If outcomes are independent given these features, the **conditional likelihood** is

$$
L(\theta\,;x\mid z)
=\prod_{i:\,x_i=1} q_i
 \ \prod_{i:\,x_i=0}(1-q_i).
$$

The colon under a product means to include only indices satisfying the condition. A product with no factors is 1, the number that leaves any other product unchanged.

**Two predictions.** Suppose a top item gets $q_1=0.7$ and a bottom one gets $q_2=0.2$. For the record $(1,0)$ the likelihood is $0.7(1-0.2)=0.56$. For $(0,1)$ it is $(1-0.7)0.2=0.06$. Both have one click. The assignment of clicks to positions now matters.

### What if each outcome depends on earlier ones?

With discrete observations, the probability chain rule always lets us multiply probabilities given the preceding history, along histories of positive probability. For three clicks or misses, suppressing fixed features in the notation,

$$
\begin{aligned}
P_\theta(x_1,x_2,x_3)
&=P_\theta(x_1)P_\theta(x_2\mid x_1)
   P_\theta(x_3\mid x_1,x_2).
\end{aligned}
$$

Here $P_\theta(x_i\mid x_1,\ldots)$ abbreviates the chance of the particular recorded outcome given the recorded past. A zero-probability prefix makes the whole record impossible. Using a conditional factor for each step is also how we will score an ordered sequence of words in Chapter 26.

> **Before fitting.** Name any inputs treated as fixed. Then ask which previous outcomes could affect the next factor. This determines which probabilities belong in the product.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Build the likelihood one impression at a time

Assume $n\ge1$ fixed, iid Bernoulli trials, a common unknown $p\in[0,1]$ and an ordered record $x$. For a single trial and $0<p<1$ we can write both cases with one expression.

| Observed $x_i$ | $p^{x_i}$ | $(1-p)^{1-x_i}$ | Product |
|:---|:---|:---|:---|
| 1 | $p^1=p$ | $(1-p)^0=1$ | $p$ |
| 0 | $p^0=1$ | $(1-p)^1=1-p$ | $1-p$ |

Independence supplies the first equality below. We then collect like bases, add their powers, and use the count $k=\sum_{i=1}^n x_i$.

$$
\begin{aligned}
L(p)
&=\prod_{i=1}^n P_p(X_i=x_i)\\
&=\prod_{i=1}^n\big[p^{x_i}(1-p)^{1-x_i}\big]\\
&=\left(\prod_{i=1}^n p^{x_i}\right)
  \left(\prod_{i=1}^n (1-p)^{1-x_i}\right)\\
&=p^{\sum_i x_i}(1-p)^{\sum_i (1-x_i)}\\
&=p^k(1-p)^{n-k}.
\end{aligned}
$$

At $p=0$ or $p=1$, just multiply the factors in the last column of the table. Count zero occurrences as an empty product of 1. This handles the endpoints without needing to raise zero to the power zero.

For $(1,0,0,1,0)$ the running product at $p=0.4$ can be checked by hand.

| Trial | Outcome | Factor | Probability of the record so far |
|---:|---:|---:|---:|
| 1 | 1 | 0.4 | $0.4$ |
| 2 | 0 | 0.6 | $0.4(0.6)=0.24$ |
| 3 | 0 | 0.6 | $0.24(0.6)=0.144$ |
| 4 | 1 | 0.4 | $0.144(0.4)=0.0576$ |
| 5 | 0 | 0.6 | $0.0576(0.6)=0.03456$ |

<!-- page -->

### 5.2 What if we only saved the count?

A **statistic** is any quantity calculated from the observations alone. The number of clicks $K$ is a statistic. The probability of observing a count $k$ adds the probabilities of all ordered lists with exactly $k$ ones.

Choose the $k$ click positions out of $n$. Chapter 2 counted the choices as

$$
\binom nk=\frac{n!}{k!(n-k)!},
$$

where $n!=n(n-1)\cdots 1$ and $0!=1$. Every such list has the same probability $p^k(1-p)^{n-k}$ under our iid assumption. Different lists are mutually exclusive. Thus the count has the binomial probability

$$
P_p(K=k)=\binom nk p^k(1-p)^{n-k}.
$$

For $k=2$ and $n=5$, the multiplier is $5!/(2!\,3!)=5(4)/2=10$. At $p=0.4$ the ordered list has probability 0.03456, while the event $K=2$ has probability $10(0.03456)=0.3456$. The multiplier is the same at every $p$, so it cannot change the MLE.

### Has the order told us anything about the rate?

For any particular $x$ containing $k$ ones, the event $X=x$ implies $K=k$. If $P_p(K=k)>0$, conditional probability gives

$$
\begin{aligned}
P_p(X=x\mid K=k)
&=\frac{P_p(X=x,\ K=k)}{P_p(K=k)}\\
&=\frac{p^k(1-p)^{n-k}}{\binom nk p^k(1-p)^{n-k}}
=\frac{1}{\binom nk}.
\end{aligned}
$$

The answer contains no $p$. A statistic is **sufficient** for a parameter if the distribution of the full record given that statistic no longer depends on the parameter. With $n$ known, $K$ is sufficient here. Order can still help us challenge the iid assumption. A long uninterrupted run of clicks might reveal a change in traffic that the count hides.

<!-- page -->

### 5.3 Solve for the best interior rate

First assume both kinds of outcomes occur, so $0<k<n$. At $p=0$ every click is impossible. At $p=1$ every miss is impossible. Both endpoint likelihoods are zero. An interior setting such as $1/2$ gives a positive value.

**Step 1. Take logs for $0<p<1$.** The product rule for logarithms and then the power rule give

$$
\begin{aligned}
\ell(p)&=\ln\big[p^k(1-p)^{n-k}\big]\\
&=\ln(p^k)+\ln\big((1-p)^{n-k}\big)\\
&=k\ln p+(n-k)\ln(1-p).
\end{aligned}
$$

**Step 2. Differentiate, holding the observations fixed.** The derivative of the log-likelihood with respect to a parameter is called the **score** for that parameter. In our case,

$$
\begin{aligned}
\ell'(p)
&=k\frac1p+(n-k)\frac{-1}{1-p}\\
&=\frac{k}{p}-\frac{n-k}{1-p}\\
&=\frac{k(1-p)-p(n-k)}{p(1-p)}\\
&=\frac{k-kp-np+pk}{p(1-p)}
=\frac{k-np}{p(1-p)}.
\end{aligned}
$$

**Step 3. Find the only possible smooth interior maximum.** Here $p(1-p)>0$. Multiplying by it neither introduces a solution nor removes one.

$$
\ell'(p)=0
\iff k-np=0
\iff np=k
\iff p=\frac{k}{n}.
$$

The numerator compares the observed count $k$ to the model's expected count $np$. Indeed, $E_p[K]=\sum_i E_p[X_i]=\sum_i p=np$. At the candidate optimum, the model expects as many clicks as we observed. That agreement alone does not prove a maximum.

<!-- page -->

### 5.4 Prove the maximum and handle the endpoints

**Step 4. Check the direction on both sides.** The denominator of the score stays positive. Since $n>0$, the sign is determined by $k-np$.

| Candidate | Numerator | What the log-likelihood does |
|:---|:---|:---|
| $0<p<k/n$ | $k-np>0$ | Increases as $p$ rises |
| $p=k/n$ | $k-np=0$ | Has a horizontal tangent |
| $k/n<p<1$ | $k-np<0$ | Decreases as $p$ rises |

A tangent here is the line with the same local slope as the curve. The change of sign proves a unique global maximum inside the interval. The endpoints were already ruled out. Taking logs preserved the winner.

**Step 5. Revisit the cases excluded in Step 1.**

- If $k=0$, the record contains only misses. The likelihood $(1-p)^n$ decreases from 1 to 0 as $p$ goes from 0 to 1. Its maximum occurs at $0=k/n$.
- If $k=n$, the likelihood $p^n$ increases from 0 to 1. Its maximum occurs at $1=k/n$.

Thus for every record with $n\ge1$ on the closed parameter space $[0,1]$,

$$
\boxed{\hat p=\frac{k}{n}},\qquad
\widehat P=\frac{K}{n}=\frac1n\sum_{i=1}^n X_i .
$$

Here $\widehat P$ denotes the random estimator before observing $K$. We use $\hat p$ for its observed value. For the article, $\hat p=2/5=0.4$.

### If the allowed range is smaller

Suppose an application requires $a\le p\le b$ with $0\le a<b\le1$. When $k/n<a$ the likelihood is already falling over the whole allowed range, so choose $a$. When $k/n>b$ it is still rising, so choose $b$. Otherwise keep $k/n$. In one formula the result is $\min(b,\max(a,k/n))$.

For an open range the limiting answer may be excluded. In particular, all misses have no MLE on $(0,1)$. Moving closer to zero keeps improving the fit.

<!-- page -->

### 5.5 Evaluate the estimator over repeated records

Chapter 14 distinguished fitting one sample from evaluating a rule across samples. Keep the true click probability $p$ fixed. Collect $n$ fresh iid impressions each time. Since $E_p[X_i]=p$,

$$
\begin{aligned}
E_p[\widehat P]
&=E_p\left[\frac1n\sum_i X_i\right]
=\frac1n\sum_i E_p[X_i]
=\frac{np}{n}=p .
\end{aligned}
$$

The bias is $p-p=0$. Scale the variance by $1/n^2$ and use independence to add the variances.

$$
\begin{aligned}
\operatorname{Var}_p(\widehat P)
&=\frac1{n^2}\operatorname{Var}_p\left(\sum_i X_i\right)\\
&=\frac1{n^2}\sum_i p(1-p)
=\frac{np(1-p)}{n^2}=\frac{p(1-p)}{n}.
\end{aligned}
$$

The standard error is $\sqrt{p(1-p)/n}$. If the **true** $p$ is 0.4, this is $\sqrt{0.24/5}\approx0.2191$ for five impressions and $\sqrt{0.24/100}\approx0.0490$ for 100. Multiplying sample size by 20 divides standard error by $\sqrt{20}$.

To show **consistency**, we want the probability of missing $p$ by at least any fixed tolerance $\varepsilon>0$ to approach zero. The squared error is at least $\varepsilon^2$ on that event and nonnegative elsewhere. Averaging gives

$$
\begin{aligned}
\varepsilon^2 P_p(|\widehat P-p|\ge\varepsilon)
&\le E_p[(\widehat P-p)^2]=\frac{p(1-p)}n,\\
P_p(|\widehat P-p|\ge\varepsilon)
&\le\frac{p(1-p)}{n\varepsilon^2}
\le\frac{1}{4n\varepsilon^2}\longrightarrow0 .
\end{aligned}
$$

The last bound follows from $p(1-p)=1/4-(p-1/2)^2\le1/4$. The calculation proves a property of this particular estimator under these assumptions. Other MLEs can have bias.

<!-- page -->

### 5.6 Why a larger sample produces a sharper peak

The **second derivative** $\ell''(p)$ is the derivative of the slope. It measures how quickly that slope changes. Work with $0<k<n$ and $0<p<1$. The reciprocal rule gives $(1/p)'=-1/p^2$. The chain rule gives

$$
\frac{d}{dp}\frac1{1-p}
=-\frac1{(1-p)^2}(-1)=\frac1{(1-p)^2}.
$$

Consequently,

$$
\ell''(p)=\frac{d}{dp}\left(\frac{k}{p}-\frac{n-k}{1-p}\right)
=-\frac{k}{p^2}-\frac{n-k}{(1-p)^2}<0.
$$

The slope is decreasing. At the peak, substitute $k=n\hat p$ and $n-k=n(1-\hat p)$. The **observed information** in this one-parameter model is $-\ell^{\prime\prime}(p)$. Evaluate it at the fitted value.

$$
\begin{aligned}
-\ell''(\hat p)
&=\frac{n\hat p}{\hat p^2}
+\frac{n(1-\hat p)}{(1-\hat p)^2}\\
&=\frac{n}{\hat p}+\frac{n}{1-\hat p}\\
&=\frac{n(1-\hat p)+n\hat p}{\hat p(1-\hat p)}
=\frac{n}{\hat p(1-\hat p)}.
\end{aligned}
$$

At the same interior fraction, doubling $n$ doubles this measure of sharpness. For the three records in Figure 2 it equals $5/0.24$, $20/0.24$ and $100/0.24$.

The reciprocal is $\hat p(1-\hat p)/n$, the variance formula in Section 5.5 with $p$ replaced by its estimate. This is called a **plug-in estimate**. The equality here follows by direct algebra for the Bernoulli model.

> **Boundary warning.** Five misses give $\hat p=0$. Plugging in zero suggests no variation. If the true chance is 0.2, five misses occur with probability $0.8^5=0.32768$ and the true standard error is $\sqrt{0.16/5}\approx0.179$. The interior curvature calculation does not apply at that endpoint.

<!-- page -->

### 5.7 Fit a different rate for each group

Suppose each impression belongs to a known group $g$, with $g$ running from 1 to $G$. Group membership is available before prediction. Let $n_g$ be the number of impressions in group $g$, $k_g$ the number of clicks and $p_g$ the unknown chance of a click. Assume independent trials given the groups. Every $p_g$ may vary freely from 0 to 1.

Gather factors for the same group in the likelihood from Section 4.5. The log of the product is a sum.

$$
\begin{aligned}
L(p_1,\ldots,p_G)&=\prod_{g=1}^G p_g^{k_g}(1-p_g)^{n_g-k_g},\\
\ell(p_1,\ldots,p_G)&=\sum_{g=1}^G
\big[k_g\ln p_g+(n_g-k_g)\ln(1-p_g)\big].
\end{aligned}
$$

Each term involves just one adjustable rate. With $n_g>0$, Section 5.4 guarantees that the term for group $g$ is largest at $\hat p_g=k_g/n_g$. Adding the separate inequalities gives

$$
\sum_g \ell_g(p_g)\le\sum_g\ell_g(\hat p_g),
$$

where $\ell_g$ denotes the contribution of group $g$. All separate maxima can be reached together. If $n_g=0$, the term is an empty sum, equal to zero for every setting. There is no unique estimate for that group.

### What if we insist on one shared rate?

Set every $p_g=p$. Adding the counts gives $k=\sum_g k_g$ and $n=\sum_g n_g$. For nonempty groups,

$$
\hat p=\frac{\sum_g k_g}{n}
=\sum_g\frac{n_g}{n}\frac{k_g}{n_g}
=\sum_g\frac{n_g}{n}\hat p_g .
$$

The single estimate weights groups by their numbers of impressions. A model with separate rates can always match the shared fit by using that one value everywhere. Its best likelihood on the data used to fit the rates can therefore only increase or stay the same. The same guarantee does not hold for fresh data.

<!-- page -->

### 5.8 A log inequality for comparing whole distributions

Suppose each observation is one of several mutually exclusive labels, such as “read,” “save” or “dismiss.” A probability assigned to one label leaves less available for the others. We cannot maximize the terms separately as in Section 5.7. We will use one small mathematical tool to compare **all** allowed alternatives at once.

For any positive number $u$, define $h(u)=u-1-\ln u$. Its slope has a simple sign.

$$
h'(u)=1-0-\frac1u=\frac{u-1}{u}.
$$

For $0<u<1$ the numerator is negative and the denominator is positive. For $u>1$ both are positive. The function decreases up to 1 and increases after 1. It reaches its unique minimum at 1, where $h(1)=1-1-\ln1=0$.

Thus $u-1-\ln u\ge0$. Adding $\ln u$ to both sides gives

$$
\boxed{\ln u\le u-1\quad(u>0)}
$$

with equality only for $u=1$.

| $u$ | $\ln u$ | $u-1$ | Gap $(u-1)-\ln u$ |
|---:|---:|---:|---:|
| 0.5 | $-0.6931$ | $-0.5$ | 0.1931 |
| 1 | 0 | 0 | 0 |
| 2 | 0.6931 | 1 | 0.3069 |

### Why this inequality is useful

Let $r>0$ be an observed fraction, and let $q>0$ be a proposed probability for that label. Substituting $u=q/r$ and multiplying both sides by $r$ gives

$$
r\ln(q/r)\le r(q/r-1)=q-r.
$$

The left side measures the change in average log-likelihood contributed by this label when we replace $r$ by $q$. The right side is a simple difference. If the observed fractions and proposed probabilities each sum to 1, the differences sum to zero. That will give an upper bound on the total gain.

<!-- page -->

### 5.9 Fit two or more possible labels

In a **categorical model**, each trial produces one of $J$ labels. The parameters $q_1,\ldots,q_J$ are nonnegative and sum to 1. Take $n\ge1$ iid observations and write $c_j$ for the count of label $j$. Write $r_j=c_j/n$ for its observed fraction. These counts sum to $n$, so the fractions sum to 1.

Let $A$ collect the labels with $c_j>0$. The ordered record contains exactly $c_j$ factors of $q_j$ for each such label. Therefore

$$
L(q)=\prod_{j\in A}q_j^{c_j},
\qquad \ell(q)=\sum_{j\in A}c_j\ln q_j.
$$

The candidate $q=r$ gives every observed label a positive probability. Any setting assigning zero to an observed label has zero likelihood and loses. For every remaining setting, compare its log-likelihood with the one at $r$.

$$
\begin{aligned}
\frac{\ell(q)-\ell(r)}{n}
&=\sum_{j\in A}\frac{c_j}n(\ln q_j-\ln r_j)\\
&=\sum_{j\in A}r_j\ln(q_j/r_j)\\
&\le\sum_{j\in A}(q_j-r_j)\\
&=\sum_{j\in A}q_j-1\le0.
\end{aligned}
$$

The first inequality is Section 5.8 applied term by term. The second follows because the total probability available for observed labels is at most 1. To tie, we need $q_j=r_j$ for every observed label. Those probabilities already use the entire budget of 1. Unseen labels must receive zero. The unique MLE is

$$
\boxed{\hat q_j=c_j/n\quad\text{for every }j.}
$$

If the recorder stores only the counts, the **multinomial** model from Chapter 8 adds the number of possible orders, $n!/\prod_j c_j!$, as a multiplier. It leaves the maximizing probabilities unchanged. Setting $J=2$ yields a second proof of the click result without differentiating the click likelihood.

<!-- page -->

### 5.10 Count arrivals in equal time windows

A **Poisson** variable counts events in a fixed window. Let $Y_i$ count requests received in minute $i$, and suppose $n\ge1$ counts are independent with the same mean $\lambda$ (lambda) per minute. Every recorded $y_i$ must be a nonnegative integer. For $\lambda>0$ its mass is $e^{-\lambda}\lambda^{y_i}/y_i!$. At $\lambda=0$ let all probability fall on zero.

Put $s=\sum_i y_i$, the total number of arrivals. Multiply the masses and combine the exponential factors and powers.

$$
\begin{aligned}
L(\lambda)
&=\prod_{i=1}^n \frac{e^{-\lambda}\lambda^{y_i}}{y_i!}\\
&=\frac{(e^{-\lambda})^n\lambda^{\sum_i y_i}}{\prod_i y_i!}
=\frac{e^{-n\lambda}\lambda^s}{\prod_i y_i!},\\
\ell(\lambda)&=-n\lambda+s\ln\lambda-\sum_i\ln(y_i!).
\end{aligned}
$$

Each factorial depends only on the observations. Its contribution to the derivative is zero. For $\lambda>0$,

$$
\ell'(\lambda)=-n+\frac{s}{\lambda}=
\frac{s-n\lambda}{\lambda}.
$$

If $s>0$, the likelihood vanishes at zero. The sign of the derivative is positive for $\lambda<s/n$ and negative for $\lambda>s/n$. The unique maximizing mean is therefore $\hat\lambda=s/n$. For $s=0$, the record consists of zeros and $L(\lambda)=e^{-n\lambda}$. This is largest at zero on $[0,\infty)$, again giving $s/n$.

### Which units have we estimated?

If each window spans five minutes, $s/n$ estimates arrivals per **five** minutes. Under a constant arrival rate divide by 5 to obtain $s/(5n)$ per minute. For windows of unequal length we must put the recorded length into each mass. Exercise 5 derives the resulting rule.

<!-- page -->

### 5.11 Measure time until an event

An **exponential** waiting time $T$ with rate $\lambda>0$ has density $\lambda e^{-\lambda t}$ at $t\ge0$ and zero below 0. The rate has units of events per unit time. Chapter 9 showed that the mean wait is $1/\lambda$. Suppose $t_1,\ldots,t_n$ are complete, independent waits with this same distribution.

Write $s=\sum_i t_i$ for total time observed. If $s>0$,

$$
\begin{aligned}
L(\lambda)
&=\prod_{i=1}^n\lambda e^{-\lambda t_i}
=\lambda^n\exp\left(-\lambda\sum_i t_i\right)
=\lambda^n e^{-\lambda s},\\
\ell(\lambda)
&=\ln(\lambda^n)+\ln(e^{-\lambda s})
=n\ln\lambda-\lambda s,\\
\ell'(\lambda)&=\frac n\lambda-s=\frac{n-\lambda s}{\lambda}.
\end{aligned}
$$

The slope vanishes precisely when $n-\lambda s=0$. Adding $\lambda s$ to both sides and dividing by $s$ gives $\lambda=n/s$. The slope is positive below this value and negative above it. Thus

$$
\boxed{\hat\lambda=\frac n{\sum_i t_i}=\frac1{\bar t}} .
$$

If all recorded times equal zero, the density likelihood $\lambda^n$ grows without bound. Real clocks often round tiny positive times to zero. The probability of landing in a recorded time bin may be a better description of that measurement.

### Fitting a rate or a mean

Let $m=1/\lambda$ denote the mean wait. Every positive $m$ corresponds to exactly one positive $\lambda$, and conversely. The likelihood in terms of $m$ is $L_m(m)=L(1/m)$. Since $L(1/m)\le L(\hat\lambda)$ for every $m>0$, the maximizing mean is $\hat m=1/\hat\lambda=s/n$.

This is **invariance under a one-to-one change of parameter**. Relabeling the same models leaves the winning distribution unchanged. No extra factor appears because we have only changed the labels on the dial. We still score the same observations in the same units.

<!-- page -->

### 5.12 Start a Gaussian fit with two unknowns

A camera estimates the location of a point. Its signed errors in pixels might cluster around a small offset, with a spread we also need to learn. Model $n\ge1$ independent errors $x_1,\ldots,x_n$ by a common **Gaussian** distribution. Its parameters are a mean $\mu$ (mu), any real number, and a variance $v=\sigma^2>0$. The standard deviation is $\sigma=\sqrt v$.

From Chapter 9, a single density at $x_i$ is

$$
f_{\mu,v}(x_i)=\frac{1}{\sqrt{2\pi v}}
\exp\left(-\frac{(x_i-\mu)^2}{2v}\right),
$$

where $\pi\approx3.14159$ is the circle constant. Define the sum of squared deviations from a proposed mean as $Q(\mu)=\sum_i(x_i-\mu)^2$. Combine the $n$ identical factors outside the exponentials and add the exponents inside them.

$$
\begin{aligned}
L(\mu,v)
&=\prod_{i=1}^n\left[
\frac1{\sqrt{2\pi v}}\exp\left(-\frac{(x_i-\mu)^2}{2v}\right)
\right]\\
&=\frac1{(\sqrt{2\pi v})^n}
\exp\left(-\frac{Q(\mu)}{2v}\right).
\end{aligned}
$$

Take logs using $\ln(1/a)=-\ln a$, $\ln(\sqrt a)=\tfrac12\ln a$ and $\ln(\exp(t))=t$.

$$
\begin{aligned}
\ell(\mu,v)
&=-n\ln\sqrt{2\pi v}-\frac{Q(\mu)}{2v}\\
&=-\frac n2\ln(2\pi v)-\frac{Q(\mu)}{2v}\\
&=-\frac n2\ln(2\pi)-\frac n2\ln v-\frac{Q(\mu)}{2v}.
\end{aligned}
$$

The first term never changes during this fit. The second term penalizes making the variance very large. The final term penalizes placing the mean far from the data, especially when the variance is small. Dropping the term containing $\ln v$ would remove one side of that balance.

<!-- page -->

### 5.13 Find the best mean for every variance

Hold $v$ fixed at any positive value. The only term involving $\mu$ is $-Q(\mu)/(2v)$. Since $1/(2v)>0$, a smaller $Q(\mu)$ produces a larger log-likelihood.

Add and subtract the sample mean $\bar x$ inside each deviation. Use the identity $(a+b)^2=a^2+2ab+b^2$ and collect the common factors.

$$
\begin{aligned}
Q(\mu)
&=\sum_i[(x_i-\bar x)+(\bar x-\mu)]^2\\
&=\sum_i (x_i-\bar x)^2
 +2\sum_i (x_i-\bar x)(\bar x-\mu)
 +\sum_i(\bar x-\mu)^2\\
&=\sum_i (x_i-\bar x)^2
 +2(\bar x-\mu)\sum_i(x_i-\bar x)
 +n(\bar x-\mu)^2.
\end{aligned}
$$

The middle sum vanishes because

$$
\sum_i(x_i-\bar x)=\sum_i x_i-\sum_i\bar x
=n\bar x-n\bar x=0.
$$

The first sum is $Q(\bar x)$. Consequently,

$$
Q(\mu)=Q(\bar x)+n(\bar x-\mu)^2\ge Q(\bar x)
$$

with equality only for $\mu=\bar x$. We have proved $\hat\mu=\bar x$ for **every** choice of $v>0$. Substituting it cannot hurt our search for the best pair.

### A connection to predicting numbers

A **residual** is an observation minus its prediction. Suppose a program predicts a value $m_i$ for each case, and conditional on the inputs the residuals are independent Gaussian variables with mean 0 and the same fixed variance $v$. Replace $\mu$ in each density by $m_i$. The only part of the NLL that changes with those predictions is

$$
\frac{1}{2v}\sum_i(x_i-m_i)^2 .
$$

Minimizing this quantity gives the **least squares** rule, which minimizes the sum of squared residuals. Chapter 19 will let the predictions vary along a fitted line. The assumption of common variance is why each squared residual receives the same weight here.

<!-- page -->

### 5.14 Find the best variance and check existence

Set $Q=Q(\bar x)$, now a fixed nonnegative number. The log-likelihood at the best mean for each variance is called the **profile log-likelihood** for $v$. Write it as $g(v)$.

$$
g(v)=-\frac n2\ln(2\pi)-\frac n2\ln v-\frac Q2\frac1v .
$$

Apply the logarithm and reciprocal derivatives from Section 2.5.

$$
\begin{aligned}
g'(v)
&=0-\frac n2\frac1v-\frac Q2\left(-\frac1{v^2}\right)\\
&=-\frac{n}{2v}+\frac{Q}{2v^2}
=\frac{Q-nv}{2v^2}.
\end{aligned}
$$

**If the readings differ**, $Q>0$. The denominator is positive. The numerator starts positive, equals zero at $v=Q/n$ and turns negative. The maximum over $v>0$ therefore occurs at $Q/n$. For every allowed pair we have

$$
\ell(\mu,v)\le \ell(\bar x,v)=g(v)\le g(Q/n)=\ell(\bar x,Q/n).
$$

This proves a joint global maximum. The estimates are

$$
\boxed{\hat\mu=\bar x,\qquad
\hat v=\frac1n\sum_i(x_i-\bar x)^2,\qquad
\hat\sigma=\sqrt{\hat v}.}
$$

The last result uses the one-to-one correspondence between positive variances and positive standard deviations.

**If all readings are identical**, $Q=0$ at their common value. Now $g(v)=-\tfrac n2\ln(2\pi v)$. Replacing $v$ by $v/2$ increases $g$ by $(n/2)\ln 2>0$. Repeated halving increases the log-likelihood without bound. No positive variance maximizes it. This includes the case of just one reading.

A sensor with limited resolution can give many identical readings. Before treating these as exact continuous data, ask how the measurements were rounded.

<!-- page -->

### 5.15 Why the Gaussian MLE divides by the sample size

Under the continuous Gaussian model with $v>0$ and $n\ge2$, getting all identical observations has probability zero. For repeated-sample calculations, define the variance rule $V_n=\sum_i(X_i-\bar X)^2/n$ even on that exceptional event.

To find $E[V_n]$, apply the identity in Section 5.13 at the true mean $\mu$, now using random samples. Move the last term to the other side.

$$
n V_n=\sum_i(X_i-\mu)^2-n(\bar X-\mu)^2.
$$

Since $E[X_i]=\mu$, each squared term in the sum has expectation $v$. The sample mean also has expectation $\mu$. Independence implies

$$
E[(\bar X-\mu)^2]=\operatorname{Var}(\bar X)
=\frac1{n^2}\sum_i \operatorname{Var}(X_i)
=\frac{nv}{n^2}=\frac vn .
$$

Take expectations of both sides, divide by $n$ and subtract the target.

$$
\begin{aligned}
nE[V_n]&=nv-n(v/n)=nv-v=(n-1)v,\\
E[V_n]&=\frac{n-1}{n}v,\\
\operatorname{Bias}(V_n)&=\frac{n-1}{n}v-v
=\frac{(n-1)v-nv}{n}=-\frac vn .
\end{aligned}
$$

The estimate with divisor $n-1$ is $S^2=nV_n/(n-1)$. Its expectation is $[n/(n-1)][(n-1)/n]v=v$. Both formulas now have an explanation.

| Question | Variance rule for a sample with spread |
|:---|:---|
| Which setting maximizes the Gaussian likelihood? | Divide by $n$. |
| Which rule averages to $v$ over iid samples? | Divide by $n-1$. |

Fitting the mean used the same data to reduce the squared deviations. If we already knew $\mu$, the average $\sum_i(X_i-\mu)^2/n$ would be unbiased because each term has expectation $v$.

<!-- page -->

### 5.16 Check whether the parameter changes the possible data

The **support** here is the region where a specified mass function or density is positive. For a uniform measurement on $[0,b]$ with unknown $b>0$, use density $1/b$ on the closed interval and zero elsewhere. The upper boundary now moves when $b$ changes.

Suppose $n$ independent readings are nonnegative, with sample maximum $m=\max_i x_i>0$. A single reading above $b$ makes the entire product zero. Otherwise there are $n$ factors of $1/b$.

$$
L(b)=
\begin{cases}
0 & 0<b<m,\\
1/b^n & b\ge m.
\end{cases}
$$

For $b\ge m$, increasing $b$ increases its positive power $b^n$ and decreases the reciprocal. Thus the best allowed setting with positive likelihood is the smallest one in that region, $\hat b=m$.

![For the readings 1, 2 and 4, the open circle at zero excludes that height at 4. The filled point gives the actual likelihood there. The dashed vertical line marks the jump.](figures/ch15-endpoint.svg)

For $b>m$, the log-likelihood is $-n\ln b$ with derivative $-n/b<0$. A search for zero slope would miss the maximum completely.

**An endpoint subtlety.** Changing a density at one point leaves interval probabilities unchanged. If we used $x<b$ in the density, the same distribution would give a likelihood approaching its best value as $b$ decreases toward $m$ from above, without reaching it. Our closed-end convention matters for this calculation. For rounded readings, use bin probabilities.

<!-- page -->

### 5.17 Why log loss rewards an honest prediction

Suppose one fresh impression has true click probability $p$, with $0<p<1$. You must announce a probability $q$ before seeing the result. The **log loss** is the negative log of the probability you assigned to the outcome that occurred. For $0<q<1$, the expected loss $R(q)$ is

$$
R(q)=p(-\ln q)+(1-p)(-\ln(1-q)).
$$

If $q$ is 0 or 1, an outcome of positive probability incurs infinite loss. For interior $q$, differentiate with the true $p$ fixed.

$$
\begin{aligned}
R'(q)
&=-\frac{p}{q}+\frac{1-p}{1-q}\\
&=\frac{-p(1-q)+q(1-p)}{q(1-q)}\\
&=\frac{-p+pq+q-qp}{q(1-q)}
=\frac{q-p}{q(1-q)}.
\end{aligned}
$$

This slope is negative for $q<p$, zero at $q=p$ and positive above it. So **the true probability uniquely minimizes expected log loss**. If $p=0$, only the miss cost matters and $q=0$ wins. If $p=1$, only the click cost matters and $q=1$ wins.

### What we can calculate from a training log

The training log is the sample used to fit the model. In it we know only the sample frequency $k/n$. For one shared prediction $q$, its mean loss is

$$
\begin{aligned}
-\ell(q)/n
&=-\frac{k}{n}\ln q-\frac{n-k}{n}\ln(1-q)\\
&=-\bar x\ln q-(1-\bar x)\ln(1-q).
\end{aligned}
$$

It has the same form as $R(q)$ with $p$ replaced by $\bar x$. That is why fitting by maximum likelihood gives the best log loss **on this sample**.

A site with a true rate of 0.2 occasionally sees five misses. The empirical rule then gives $q=0$, with training loss zero. Its expected loss on another impression is infinite. A good scoring rule can reward honest probabilities even while a short sample gives a poor estimate of them.

<!-- page -->

### 5.18 A numerical search when one rate controls two chances

A click recorder works on every impression in channel A. In channel B it independently saves just half of actual clicks. It never invents a click. We know these recording probabilities. Assume the same true click chance $p$ on every independent impression. The **recorded** click chances are $p$ and $p/2$. Each impression still creates a row, including one with an unsaved click.

A recorded miss in B has two possible explanations. The reader did not click, or the reader clicked and the recorder missed it. Add their probabilities.

$$
P(\text{recorded miss in B})=(1-p)+p(1/2)=1-p/2.
$$

Suppose A has one recorded click and two recorded misses, while B has one recorded click and one recorded miss. Multiply the factors for the fixed records. For $0<p<1$,

$$
\begin{aligned}
L(p)&=p(1-p)^2(p/2)(1-p/2)
=\frac{p^2(1-p)^2(2-p)}4,\\
\ell(p)&=2\ln p+2\ln(1-p)+\ln(2-p)-\ln4,\\
\ell'(p)&=\frac2p-\frac{2}{1-p}-\frac1{2-p}.
\end{aligned}
$$

As $p$ rises, the first term falls. The denominators of the two subtracted fractions decrease, so the subtracted quantities grow. The entire score decreases continuously. At $p=0.4$ the score is $5-10/3-5/8=25/24>0$. At $0.5$ it is $4-4-2/3=-2/3<0$. There is exactly one zero between the two. Both endpoints of $[0,1]$ give likelihood zero.

### Bisection

**Bisection** repeatedly cuts an interval in half. Start with a left endpoint $a$ of positive score and a right endpoint $b$ of negative score. Evaluate at $m=(a+b)/2$.

1. If $\ell'(m)>0$, the peak lies to the right. Replace $a$ by $m$.
2. If $\ell'(m)<0$, the peak lies to the left. Replace $b$ by $m$.
3. If the score is zero, return $m$.

After $j$ cuts the interval has width $(b_{\rm start}-a_{\rm start})/2^j$. The midpoint misses the root by at most half this width in exact arithmetic. We will use this guarantee to check a numerical optimizer. The justification relies on the score changing sign and being continuous and strictly decreasing here.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Which click rate goes on the dashboard?

Take the article record $(1,0,0,1,0)$. Assume iid impressions and $p\in[0,1]$. Compare 0.2, 0.4 and 0.8. Would checking those three rates alone establish the answer among **all** possible rates?

**Step 1. Build the table.** Two clicks contribute $p^2$ and three misses contribute $(1-p)^3$.

| $p$ | $p^2$ | $(1-p)^3$ | $L(p)$ | $\ln L(p)$ |
|---:|---:|---:|---:|---:|
| 0.2 | 0.04 | 0.512 | 0.02048 | $-3.88831$ |
| 0.4 | 0.16 | 0.216 | 0.03456 | $-3.36506$ |
| 0.8 | 0.64 | 0.008 | 0.00512 | $-5.27460$ |

For the middle row, $2\ln 0.4+3\ln0.6\approx2(-0.91629)+3(-0.51083)\approx-3.36507$, with the final digit affected by rounding. Carrying full precision gives the table value of $-3.36506$, the largest log-likelihood here.

**Step 2. Quantify the advantage.** Divide the largest likelihood by each alternative.

$$
\frac{0.03456}{0.02048}=\frac{27}{16}=1.6875,
\qquad
\frac{0.03456}{0.00512}=\frac{27}4=6.75.
$$

Those ratios compare the same observed list under different settings. A ratio of 6.75 says nothing by itself about the probability that 0.4 is the true rate.

**Step 3. Check the rest of the interval.** The table only compares three candidates. For the full interval the score is

$$
\frac2p-\frac3{1-p}=\frac{2(1-p)-3p}{p(1-p)}
=\frac{2-5p}{p(1-p)}.
$$

It changes from positive to negative at $p=2/5$, and both endpoints give likelihood zero. Report **2 clicks in 5 impressions, fitted rate 40%**. Reporting the count as well as the estimate lets the dashboard reader see how little data support the fit.

<!-- page -->

### Example 2 · Easy · An article nobody clicked

During a separate trial, six readers all miss a link. An engineer wants to use the fitted probability in a system that charges log loss on future impressions. Compare the ordinary fit with a policy that only allows $0.1\le p\le0.9$.

**Step 1. Fit the observed record.** Each of the six misses contributes $1-p$, so $L(p)=(1-p)^6$. It falls as $p$ increases. On the full interval choose $p=0$, giving $1^6=1$. Under the policy choose the smallest allowed rate, $p=0.1$. Its likelihood is

$$
0.9^6=(0.9^3)^2=0.729^2=0.531441.
$$

On the open interval $0<p<1$, neither endpoint is available. Halving any candidate increases the miss probability, so no maximum is attained.

**Step 2. Keep the original fits and score a new click.** Suppose reader seven clicks. The original full-range prediction charges $-\ln0=+\infty$ by our loss convention. The constrained prediction charges $-\ln0.1=\ln10\approx2.30259$.

| Prediction | Cost of a new miss | Cost of a new click |
|---:|---:|---:|
| 0 | $-\ln1=0$ | $+\infty$ |
| 0.1 | $-\ln0.9\approx0.10536$ | $-\ln0.1\approx2.30259$ |

**Step 3. Update after scoring.** Once the seventh outcome is part of the training log, $k=1$ and $n=7$. The new likelihood is $p(1-p)^6$. Its maximum is at $1/7\approx0.14286$, inside both closed ranges. We cannot use that improved prediction to claim a lower cost on the click we just saw.

**Step 4. Interpret the constraint.** If the true rate had been 0.1 all along, six initial misses would have occurred about 53% of the time. A fitted zero is entirely compatible with such a sample. The lower limit of 0.1 is a policy choice. The data alone did not select it.

<!-- page -->

### Example 3 · Medium · Fit three actions in a reading app

Suppose a reader's first action on a new page is read (R), save (S) or dismiss (D). Six independent visitors produce R, S, R, D, S, R. Assume the same probabilities for all visitors. How much does fitting the three probabilities improve on giving each action probability $1/3$?

**Step 1. Count and fit.** The counts are 3, 2 and 1. Let $a,b,c$ denote the respective probabilities. Then

$$
L(a,b,c)=a b a c b a=a^3b^2c,\qquad a+b+c=1.
$$

By Section 5.9 the fitted probabilities are $3/6=1/2$, $2/6=1/3$ and $1/6$. They sum to $(3+2+1)/6=1$.

**Step 2. Compare the fixed record.**

$$
\begin{aligned}
L_{\text{fit}}&=(1/2)^3(1/3)^2(1/6)
=\frac{1}{8\cdot9\cdot6}=\frac1{432},\\
L_{\text{equal}}&=(1/3)^6=1/729,\\
\frac{L_{\text{fit}}}{L_{\text{equal}}}
&=\frac{729}{432}=\frac{27}{16}=1.6875.
\end{aligned}
$$

**Step 3. Recover the probability of the count table.** Choose three R positions in $\binom63=20$ ways. Choose two S positions among the remaining three in $\binom32=3$ ways. The last position must be D. There are $20(3)=60$ possible orders. Their total fitted probability is $60/432=5/36\approx0.13889$. The equal-probability model gives $60/729$. The factor of 60 cancels from the ratio.

**Step 4. Check one fresh visitor.** A new dismissal costs $-\ln(1/6)=\ln6$ with the fit and $\ln3$ with equal probabilities. The fitted rule pays $\ln6-\ln3=\ln2\approx0.69315$ extra for this outcome. The training advantage alone cannot tell us which rule will perform better tomorrow.

<!-- page -->

### Example 4 · Medium · Requests per minute or minutes per request?

Two monitoring systems measure a service. The first counts arrivals in three separate one-minute windows. The second measures four complete waits between arrivals. Analyze each log separately under its stated model.

**Step 1. Count log.** The independent Poisson counts are 1, 2 and 3. Let $\lambda$ be the average count per minute. Multiply the three masses.

$$
\begin{aligned}
L_{\text{count}}(\lambda)
&=\frac{e^{-\lambda}\lambda}{1!}
\frac{e^{-\lambda}\lambda^2}{2!}
\frac{e^{-\lambda}\lambda^3}{3!}
=\frac{e^{-3\lambda}\lambda^6}{12},\\
\ell'_{\text{count}}(\lambda)
&=-3+\frac6\lambda=\frac{6-3\lambda}{\lambda}.
\end{aligned}
$$

The score changes from positive to negative at $6/3=2$. A zero rate cannot generate the observed counts. The MLE is **2 arrivals per minute**.

**Step 2. Waiting-time log.** The independent exponential waits in minutes are $1/4,1/4,1/2,1$. The total is $(1+1+2+4)/4=2$ minutes. The four density factors contribute four powers of the rate.

$$
\begin{aligned}
L_{\text{time}}(\lambda)
&=\lambda^4 e^{-\lambda(1/4+1/4+1/2+1)}
=\lambda^4 e^{-2\lambda},\\
\ell'_{\text{time}}(\lambda)
&=\frac4\lambda-2=\frac{4-2\lambda}{\lambda}.
\end{aligned}
$$

Again the score changes from positive to negative at 2. The fitted mean wait is $1/2$ minute, or **30 seconds**.

**Step 3. Compare units.** The two logs happen to give the same estimated rate. With waits in seconds, the total would be $15+15+30+60=120$ seconds. The estimate $4/120=1/30$ per second becomes $60/30=2$ per minute. One result is based on a probability mass, the other on a joint density. Comparing their raw heights would not tell us which monitor is better.

<!-- page -->

### Example 5 · Medium · Estimate a camera offset and spread

A camera reports signed errors of $-1,1,3$ pixels on independent measurements. Assume a common Gaussian distribution with unknown mean and variance. What is the fitted offset? Why do two common software settings produce different estimates of spread?

**Step 1. Fit the mean.** The sum is $-1+1+3=3$, so $\hat\mu=3/3=1$ pixel. The fitted residuals are $-2,0,2$. The sum of squared residuals is $Q=(-2)^2+0^2+2^2=8$. As a check, forcing the offset to zero would yield $(-1)^2+1^2+3^2=11$. Section 5.13 predicts the increase $3(1-0)^2=3$.

**Step 2. Fit the variance.** At the best offset,

$$
\ell(1,v)=-\frac32\ln(2\pi v)-\frac4v,\qquad
\frac{d}{dv}\ell(1,v)=\frac{8-3v}{2v^2}.
$$

The derivative is positive until $8-3v=0$ and negative afterward. Thus $\hat v=8/3$ pixels squared and $\hat\sigma=\sqrt{8/3}\approx1.633$ pixels.

**Step 3. Compare with the unbiased variance.** Dividing by $3-1=2$ gives $s^2=8/2=4$ pixels squared. Is the likelihood really lower there? Cancel the common term $-\tfrac32\ln(2\pi)$ in the difference.

$$
\begin{aligned}
\ell(1,8/3)-\ell(1,4)
&=-\tfrac32\ln(8/3)-\tfrac{4}{8/3}
 +\tfrac32\ln4+\tfrac44\\
&=\tfrac32\ln(3/2)-\tfrac32+1\\
&\approx1.5(0.405465)-0.5=0.10820.
\end{aligned}
$$

This positive difference confirms the MLE fits better. Across repeated samples of three, however, the MLE of variance averages only $2v/3$. A software option that changes the divisor changes which question we answer. Unbiasedness of the variance estimate also does not imply unbiasedness of its square root.

<!-- page -->

### Example 6 · Hard · How much does rounding matter?

Three independent measurements are uniform on $[0,b]$. The screen shows 1, 2 and 4. We have two possible descriptions of what the screen reports.

**Step 1. Treat the readings as exact.** With our closed-interval density the likelihood is zero below $b=4$ and $1/b^3$ from 4 onward. It peaks at 4, with height $1/64$.

**Step 2. Suppose instead the instrument rounds to the nearest integer.** A displayed 4 corresponds to the interval $[3.5,4.5)$. With a continuous distribution the treatment of exact halfway points makes no difference. For $b\le3.5$, that interval has zero available length. For $3.5<b<4.5$, both earlier bins, $[0.5,1.5)$ and $[1.5,2.5)$, have full width 1, but the final bin has width $b-3.5$. Divide each available length by $b$ and multiply.

$$
L_{\text{rounded}}(b)=
\begin{cases}
0 & 0<b\le3.5,\\
(b-3.5)/b^3 & 3.5<b<4.5,\\
1/b^3 & b\ge4.5.
\end{cases}
$$

**Step 3. Maximize on each piece.** On the middle piece,

$$
\begin{aligned}
\ell(b)&=\ln(b-3.5)-3\ln b,\\
\ell'(b)&=\frac1{b-3.5}-\frac3b
=\frac{b-3(b-3.5)}{b(b-3.5)}
=\frac{10.5-2b}{b(b-3.5)}.
\end{aligned}
$$

The denominator is positive and the numerator exceeds $10.5-9=1.5$. The middle piece rises up to 4.5, where its limiting value matches $1/4.5^3$. The last piece decreases. The rounded-data MLE is **4.5**.

**Step 4. Verify the change.** Under rounding, $b=4$ assigns probability $0.5/64=0.0078125$ to the record. At $b=4.5$ the probability is $1/4.5^3\approx0.010974$. A larger interval helps because it now includes the whole final bin. Knowing how the device records data changed the estimate.

<!-- page -->

### Example 7 · Hard · Recover clicks from two recording systems

Use the two channels from Section 5.18. Channel A records every click and observed 1 in 3. Channel B independently records each actual click with probability one half and observed 1 in 2. The fraction of recorded clicks is $2/5=0.4$. What common **actual** click probability best fits both logs?

**Step 1. Bisect.** The score $s(p)=2/p-2/(1-p)-1/(2-p)$ was positive at 0.4 and negative at 0.5. At the first midpoint, $s(0.45)=2/0.45-2/0.55-1/1.55\approx0.16292>0$. Keep the right half. Continue the same calculation.

| Cut | Midpoint | Score | Interval retained |
|---:|---:|---:|:---|
| 1 | 0.45 | 0.16292 | $[0.45,0.5]$ |
| 2 | 0.475 | $-0.25474$ | $[0.45,0.475]$ |
| 3 | 0.4625 | $-0.04701$ | $[0.45,0.4625]$ |
| 4 | 0.45625 | 0.05763 | $[0.45625,0.4625]$ |
| 5 | 0.459375 | 0.00523 | $[0.459375,0.4625]$ |

**Step 2. Check by algebra.** Multiply the zero-score equation by the positive product $p(1-p)(2-p)$. Expand and complete the square.

$$
\begin{aligned}
0&=2(1-p)(2-p)-2p(2-p)-p(1-p)\\
&=4-6p+2p^2-4p+2p^2-p+p^2\\
&=5p^2-11p+4,\\
0&=100p^2-220p+80\quad\text{(multiply by 20)},\\
41&=100p^2-220p+121=(10p-11)^2.
\end{aligned}
$$

So $10p-11=\pm\sqrt{41}$, giving $p=(11\pm\sqrt{41})/10$. The plus sign yields a value above 1. The smaller root is approximately **0.45969**, inside our last interval. The score changes from positive to negative there.

The model predicts recorded probabilities of about 0.45969 in A and 0.22984 in B. Treating a missed recording as certain evidence of no actual click would have answered the wrong question.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Write a log-likelihood from scratch

Run the code blocks in order or use the companion Python file. Install both libraries with `python -m pip install numpy scipy`. The reported run used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. Our first function takes a list of binary outcomes and a single candidate probability. It checks the inputs before evaluating the formula.

```python
import numpy as np

x = np.array([1, 0, 0, 1, 0])

def click_loglik(y, p):
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("Need a nonempty list")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Outcomes must be 0 or 1")
    if not 0 <= p <= 1:
        raise ValueError("Probability outside [0, 1]")
    k = int(y.sum())
    misses = y.size - k
    if p == 0:
        return 0.0 if k == 0 else -np.inf
    if p == 1:
        return 0.0 if misses == 0 else -np.inf
    return k * np.log(p) + misses * np.log1p(-p)

for p in (0.2, 0.4, 0.8):
    ll = click_loglik(x, p)
    print(p, np.exp(ll), ll, -ll / x.size)

assert click_loglik([0, 0], 0) == 0
assert click_loglik([1, 1], 1) == 0
assert click_loglik([1, 0], 0) == -np.inf
assert click_loglik([0, 1], 1) == -np.inf
```

`ndim` counts array dimensions. The test with `|` accepts a value if it is zero or one. The endpoint cases are evaluated before either log. The function `log1p(t)` evaluates $\ln(1+t)$ accurately even for tiny $t$, when the computer might round $1+t$ to 1.

For $p=0.4$, the three computed quantities after $p$ are 0.03456, $-3.36506$ and 0.67301. They are the likelihood, log-likelihood and mean loss. Each `assert` stops execution if the stated check fails in an ordinary Python run.

<!-- page -->

### 7.2 Find a peak and see why products fail

A **grid search** evaluates a list of candidates. Here `linspace` includes both ends in 1,001 equally spaced values, so consecutive probabilities differ by $1/1{,}000=0.001$. The method `argmax` returns the index of the first maximum. Use that index to look up the probability.

```python
grid = np.linspace(0, 1, 1001)
values = np.array([click_loglik(x, p) for p in grid])
winner = grid[values.argmax()]
print("Grid", winner, values.max())

long_record = np.tile(x, 400)
for p in (0.4, 0.6):
    factors = np.where(long_record == 1, p, 1-p)
    print(p, factors.prod(), click_loglik(long_record, p))

gap = (click_loglik(long_record, 0.4)
       - click_loglik(long_record, 0.6))
print("Log ratio", gap, 400 * np.log(1.5))
assert np.isclose(gap, 400 * np.log(1.5))
```

The grid gives $p=0.4$ and log-likelihood $-3.365058$. The exact MLE lies on this grid. For one click in three impressions, even a grid this fine would miss $1/3$ exactly. A grid gives the best of the points we checked.

### Why take logs before multiplying?

`tile` repeats the five outcomes 400 times to make a numerical test of length 2,000. This copies a pattern for arithmetic practice. It supplies no new evidence about the original article. The function `where` selects the probability of the actual outcome at each position.

| Candidate | Product on this computer | Sum of logs |
|---:|---:|---:|
| 0.4 | 0.0 | $-1346.02333$ |
| 0.6 | 0.0 | $-1508.20938$ |

The mathematical products are positive, yet both fall below the range of positive numbers these arrays can represent. This is **underflow**. Logging the zero results after multiplication cannot recover the ranking. Compute with logs from the beginning.

For one block the likelihood ratio is $0.03456/0.02304=1.5$. The long record has ratio $1.5^{400}$ and log ratio $400\ln1.5\approx162.18604$. Subtracting the two log-likelihoods gives the same answer. `isclose` permits small numerical rounding differences.

<!-- page -->

### 7.3 Build the hidden-dial experiment

A draw $U$ uniform on $[0,1)$ satisfies $P(U<p)=p$ for $0\le p\le1$. That follows from the length of $[0,p)$. Generate one independent draw per impression. Convert the result of $U<p$ into a number, 1 for true and 0 for false.

```python
rng = np.random.default_rng(1501)
runs = 100_000
for p in (0.2, 0.4, 0.8):
    u = rng.random((runs, x.size))
    draws = (u < p).astype(int)
    match = np.all(draws == x, axis=1)
    two = draws.sum(axis=1) == 2
    prob = p**2 * (1 - p)**3
    print(p, match.mean(), two.mean(), prob, 10 * prob)
    for observed, target in [(match, prob), (two, 10*prob)]:
        se = np.sqrt(target * (1 - target) / runs)
        assert abs(observed.mean() - target) < 5 * se
```

The **seed** 1501 initializes the random number generator for repeatability. Each of the 100,000 rows holds five impressions. In `draws == x`, NumPy compares every row against the same five outcomes. With `axis=1`, `all` requires all five comparisons within a row to be true. Summing a row instead lets us check the count alone.

| $p$ | Match in order | Exact | Any two clicks | Exact |
|---:|---:|---:|---:|---:|
| 0.2 | 0.02063 | 0.02048 | 0.20478 | 0.20480 |
| 0.4 | 0.03338 | 0.03456 | 0.34392 | 0.34560 |
| 0.8 | 0.00559 | 0.00512 | 0.05090 | 0.05120 |

The middle setting reproduced the exact list 3,338 times. The expected number is $100{,}000(0.03456)=3{,}456$. The difference is ordinary simulation variation.

### How close should a simulation be?

Each match indicator is Bernoulli with probability equal to the exact target $t$. The simulated fraction has standard error $\sqrt{t(1-t)/100{,}000}$. At $t=0.03456$ this is about 0.000578. The observed discrepancy $0.03456-0.03338=0.00118$ is about 2.04 such standard errors. We allow five in this reproducible code check. This is a check on the simulator, separate from uncertainty about a real article.

<!-- page -->

### 7.4 Repeat the entire fit

In the preceding experiment we fixed a target record and watched how often it occurred. Now fix the **true probability** at 0.4. Give each row its own fitted value. This simulates repeated estimation when we know the answer.

```python
truth = 0.4
for n in (5, 20, 100):
    u = rng.random((runs, n))
    estimates = (u < truth).sum(axis=1) / n
    center = estimates.sum() / runs
    sd = np.sqrt(((estimates - center)**2).sum() / runs)
    target = np.sqrt(truth * (1 - truth) / n)
    no_click = (estimates == 0).mean()
    print(n, center, sd, target, no_click, (1-truth)**n)
    assert abs(center - truth) < 5 * target / np.sqrt(runs)
    assert abs(sd / target - 1) < 0.02
```

For each sample size, the code sums every row of Boolean outcomes and divides by $n$. For the spread across runs, it subtracts the average fit, squares those differences, averages them and takes the square root.

| Impressions $n$ | Average fit | Simulated SD | Theoretical SE | Runs with no clicks |
|---:|---:|---:|---:|---:|
| 5 | 0.40100 | 0.21926 | 0.21909 | 7,642 |
| 20 | 0.40025 | 0.10994 | 0.10954 | 3 |
| 100 | 0.39984 | 0.04890 | 0.04899 | 0 |

The theoretical standard error uses the true rate. The first assertion checks the mean of 100,000 independent fits, whose standard error is smaller by $\sqrt{100{,}000}$. The second requires the simulated spread to be within 2% of the theoretical one in this run.

### What happened to the boundary estimates?

All $n$ trials must be misses for $\hat p=0$. The exact probability is $(1-0.4)^n=0.6^n$. For $n=5$, this is 0.07776, close to $7{,}642/100{,}000$. For $n=20$, the expected number of such rows is $100{,}000(0.6^{20})\approx3.66$. For $n=100$, the event still has positive probability, about $6.53\times10^{-23}$. Seeing no occurrences in 100,000 trials makes sense.

<!-- page -->

### 7.5 Program a search using only the slope

Use the score for the two-channel click recorder in Example 7. The function `bisect_peak` takes another function as its first input. It requires a continuous, strictly decreasing slope with a zero inside the starting interval. Checking endpoint signs helps catch a bad starting interval. Section 5.18 supplied the mathematical argument about the shape.

```python
def score(p):
    return 2 / p - 2 / (1-p) - 1 / (2-p)

def bisect_peak(slope, a, b, steps):
    if not (a < b and slope(a) > 0 and slope(b) < 0):
        raise ValueError("Check the endpoints")
    for _ in range(steps):
        mid = (a + b) / 2
        value = slope(mid)
        if value == 0:
            return mid
        if value > 0:
            a = mid
        else:
            b = mid
    return (a + b) / 2

root = bisect_peak(score, 0.4, 0.5, 32)
exact = (11 - np.sqrt(41)) / 10
print("Bisection", root, exact, score(root))
assert abs(root - exact) < 2e-11
```

We obtained 0.459687576268 from bisection and 0.459687576257 from the quadratic equation. The computed slope at the numerical answer was about $-1.94\times10^{-10}$.

**A check independent of the quadratic formula.** The initial interval has width $0.5-0.4=0.1$. Each of the 32 iterations divides the current width by 2. In exact arithmetic the maximum possible midpoint error is

$$
\frac{0.1}{2\cdot2^{32}}
=\frac{0.1}{8{,}589{,}934{,}592}
\approx1.16\times10^{-11}.
$$

The assertion allows $2\times10^{-11}$ to leave room for computer rounding. If the slope never crosses zero, this function refuses the starting interval. The appropriate next step is to examine the allowed endpoints and the shape of the objective.

<!-- page -->

### 7.6 Fit Gaussian errors and measure the bias

Write the estimator using sums. Reject an empty list, a nonfinite observation or a sample with every value identical. The last case has no maximizing positive variance.

```python
def normal_fit(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Need finite measurements")
    if np.all(y == y[0]):
        raise ValueError("No positive variance maximizes L")
    center = y.sum() / y.size
    v = ((y - center)**2).sum() / y.size
    return center, v

errors = np.array([-1., 1., 3.])
print("Camera", normal_fit(errors))
z = rng.normal(loc=1, scale=2, size=(runs, 3))
means = z.sum(axis=1) / 3
sums = ((z - means[:, None])**2).sum(axis=1)
print("Mean and variances", means.mean(),
      (sums / 3).mean(), (sums / 2).mean())
np.testing.assert_allclose(
    [(sums / 3).mean(), (sums / 2).mean()],
    [8/3, 4], rtol=0.02
)
```

For the camera in Example 5 the result is $(1,2.66667)$, a mean in pixels and a variance in pixels squared. For the simulation, `normal` generates independent Gaussian measurements. The argument `scale=2` supplies the standard deviation. Thus the true variance is $2^2=4$.

`means[:, None]` turns a list of row means into one column. Subtracting it from the measurement table subtracts each row's own mean from all three entries of that row. The operation is called **broadcasting**.

| Reported quantity | Average across runs | Expected average |
|:---|---:|---:|
| Estimated mean | 1.00481 | 1 |
| Variance with divisor 3 | 2.67572 | $(2/3)4=8/3$ |
| Variance with divisor 2 | 4.01358 | 4 |

The two variance estimates use exactly the same measurements. Their ratio is $2/3$ whenever the sum of squares is positive. The simulated averages display the difference predicted in Section 5.15.

<!-- page -->

### 7.7 Simulate waits and rounded observations

For an exponential rate of 2, the probability of waiting at most $t$ is $1-e^{-2t}$ for $t\ge0$. Set this equal to a uniform draw $u$ and solve for $t$.

$$
u=1-e^{-2t}\iff e^{-2t}=1-u\iff -2t=\ln(1-u)
\iff t=-\tfrac12\ln(1-u).
$$

Since the transformation is increasing, its result is at most $t$ exactly when $u\le1-e^{-2t}$. That happens with the required probability. We will use four such waits per fit. In a separate experiment, generate three uniform readings between 0 and 4.5 and round them to whole numbers.

```python
u = rng.random((runs, 4))
waits = -np.log1p(-u) / 2
estimated_rates = 4 / waits.sum(axis=1)
print("Waiting", waits.mean(), estimated_rates.mean(),
      1 / waits.mean())

v = rng.random((runs, 3))
rounded = np.floor(4.5 * v + 0.5)
seen = np.all(rounded == [1, 2, 4], axis=1)
prob_rounded = 1 / 4.5**3
print("Rounded", seen.mean(), prob_rounded)
se = np.sqrt(prob_rounded * (1-prob_rounded) / runs)
assert abs(seen.mean() - prob_rounded) < 5 * se
```

**Round before counting.** The function `floor` returns the greatest integer at most its input. Adding 0.5 first rounds nonnegative values to the nearest integer, breaking ties upward. The displayed triple $(1,2,4)$ appeared in 0.01155 of runs. Example 6 predicts $1/4.5^3\approx0.010974$.

**Inspect the rates.** The mean of all waits was 0.50070, close to the true 0.5. Taking its reciprocal gave 1.99721. Taking a separate reciprocal of each row mean and then averaging gave **2.66126**. Inverting and averaging in the opposite order made a large difference.

For a small illustration, imagine two sample means of 0.25 and 0.75. Their average is 0.5, with reciprocal 2. Their reciprocals average $(4+4/3)/2=8/3$. A short average wait can produce a very large rate. We can work out exactly what to expect from four waits.

<!-- page -->

### 7.8 Explain the unexpected average rate

Here is a short calculation with areas, using the joint density idea from Chapter 10. For independent exponential waits of rate $\lambda$, write $S_j=T_1+\cdots+T_j$ for the total of $j$ waits. Let $f_j(s)$ be its density at $s>0$. We start with $f_1(s)=\lambda e^{-\lambda s}$.

A **density** gives probability by area. The integral sign $\int_a^b h(u)\,du$ adds strips of height $h(u)$ and tiny width $du$ from $a$ to $b$. For a nonnegative variable with density $f$, the average of a nonnegative function $g$ is $\int_0^\infty g(s)f(s)\,ds$. The upper limit $\infty$ means to let the right endpoint grow without bound.

**Add one wait.** If the first $j$ waits total $u$, reaching a combined value near $s$ requires the next wait to be near $s-u$. Its conditional density is $f_1(s-u)$ by independence. Average this density over all possible $u$ using $f_j(u)$. Only $0\le u\le s$ can contribute, since waits are nonnegative.

$$
f_{j+1}(s)=\int_0^s f_j(u) f_1(s-u)\,du.
$$

This operation is called **convolution**. It is the continuous version of adding the probabilities of all pairs that give a specified sum. Applying it to two waits gives

$$
\begin{aligned}
f_2(s)
&=\int_0^s \lambda e^{-\lambda u}
               \lambda e^{-\lambda(s-u)}\,du\\
&=\lambda^2e^{-\lambda s}\int_0^s 1\,du
=\lambda^2s e^{-\lambda s}.
\end{aligned}
$$

In the second line the exponents add to $-\lambda u-\lambda s+\lambda u=-\lambda s$. The remaining area is a rectangle of height 1 and width $s$.

For the next step we need $\int_0^s u\,du=s^2/2$ and $\int_0^s u^2\,du=s^3/3$. By the area rule from Chapter 9, evaluate functions with derivatives $u$ and $u^2$ at the endpoints and subtract. Those functions are $u^2/2$ and $u^3/3$, respectively, and both vanish at zero.

<!-- page -->

### 7.9 A shortcut for the reciprocal of a sum

Use the previous page twice more. First, with two waits already accumulated,

$$
\begin{aligned}
f_3(s)
&=\int_0^s\lambda^2u e^{-\lambda u}
    \lambda e^{-\lambda(s-u)}\,du\\
&=\lambda^3 e^{-\lambda s}\int_0^s u\,du
=\frac{\lambda^3s^2 e^{-\lambda s}}2.
\end{aligned}
$$

Then include the fourth wait.

$$
\begin{aligned}
f_4(s)
&=\int_0^s\frac{\lambda^3u^2 e^{-\lambda u}}2
   \lambda e^{-\lambda(s-u)}\,du\\
&=\frac{\lambda^4 e^{-\lambda s}}2\int_0^s u^2\,du
=\frac{\lambda^4s^3 e^{-\lambda s}}6.
\end{aligned}
$$

**Spot the earlier density.** The MLE for the rate is $4/S_4$. Inside its expectation, cancel a power of $s$ and factor out all but the density of three waits.

$$
\frac4s f_4(s)
=\frac{4\lambda^4s^2e^{-\lambda s}}6
=\frac{4\lambda}3\frac{\lambda^3s^2e^{-\lambda s}}2
=\frac{4\lambda}3 f_3(s).
$$

Every probability density has total area 1. The calculation therefore ends without any further integration.

$$
E\left[\frac4{S_4}\right]
=\int_0^\infty\frac4s f_4(s)\,ds
=\frac{4\lambda}3\int_0^\infty f_3(s)\,ds
=\frac{4\lambda}3 .
$$

For $\lambda=2$ this predicts $8/3\approx2.66667$, close to the simulated 2.66126. The bias is $4\lambda/3-\lambda=\lambda/3$. Multiplying the fitted rate by $3/4$ would remove this bias for four waits. The unbiased estimate would be $3/S_4$, while $4/S_4$ still maximizes the likelihood.

<!-- page -->

### 7.10 Compare with SciPy's discrete distributions

SciPy provides `pmf` for a probability mass and `logpmf` for its logarithm. Start with the individual Bernoulli trials. Compare the sum of their log masses to our function, including settings that make our mixed record impossible.

```python
from scipy.stats import bernoulli, binom, multinomial

for p in (0, 0.2, 0.4, 0.8, 1):
    terms = bernoulli.logpmf(x, p)
    np.testing.assert_allclose(terms.sum(), click_loglik(x, p))

ordered = bernoulli.pmf(x, 0.4).prod()
counted = binom.pmf(2, 5, 0.4)
print("Binary", ordered, counted)
assert np.isclose(counted, 10 * ordered)

freq = np.array([3, 2, 1])
probs = freq / freq.sum()
actions = multinomial.pmf(freq, n=6, p=probs)
print("Actions", probs, actions)
assert np.isclose(actions, 5/36)
```

`assert_allclose` compares numbers up to small numerical errors. The first loop also verifies that both implementations give minus infinity when a recorded outcome gets probability zero.

| Library calculation | Result | Interpretation |
|:---|---:|:---|
| Product of five Bernoulli masses | 0.03456 | Fixed list of outcomes |
| Binomial mass for 2 out of 5 | 0.34560 | Any order of two clicks |
| Multinomial mass for counts 3, 2, 1 | 0.13889 | Any order with those totals |

The third result uses the fitted probabilities from Example 3. Each action count is divided by the total count, 6. The library includes the number of orders in the mass, reproducing $60/432=5/36$.

### An easy mistake to detect with this test

Suppose an implementation uses a binomial mass for the whole count and multiplies by the number of orders once more. At $p=0.4$ it would report $10(0.3456)=3.456$ for the count event. A discrete probability cannot exceed 1. In this case the mistaken factor is constant in $p$, so a test that checks **only the winning setting** could pass even though the reported probabilities are wrong.

<!-- page -->

### 7.11 Ask a library to find the peak

An **optimizer** is an algorithm that searches for an input with a small or large function value. SciPy's `minimize_scalar` handles one numerical input. We minimize NLL, so lower is better. The bounded method searches between two given limits. The option `xatol` asks for a small absolute tolerance in the input.

```python
from scipy.optimize import minimize_scalar

def two_channel_nll(p):
    return -(click_loglik([1, 0, 0], p)
             + click_loglik([1, 0], p/2))

opt = minimize_scalar(two_channel_nll, bounds=(0, 1),
                      method="bounded",
                      options={"xatol": 1e-12})
print("Optimizer", opt.success, opt.x, opt.fun)
assert opt.success and abs(opt.x - root) < 1e-7

def fit_clicks(y):
    result = minimize_scalar(
        lambda p: -click_loglik(y, p),
        bounds=(0, 1), method="bounded"
    )
    if not result.success:
        raise RuntimeError(result.message)
    candidates = [0.0, result.x, 1.0]
    return max(candidates, key=lambda p: click_loglik(y, p))

for y in (x, [0]*6, [1]*6):
    print("With endpoints", fit_clicks(y), np.mean(y))
    assert abs(fit_clicks(y) - np.mean(y)) < 1e-5
```

The fitted rate is 0.45968757. It agrees with bisection to within $10^{-7}$. We used probabilities $p$ and $p/2$ for recorded clicks in the two channels. This test compares an optimizer using function values with our own code using a derivative.

The expression `lambda p: ...` creates a one-input Python function. The `key` argument scores each proposed setting. The bounded search may return an interior point close to an endpoint. Including both endpoints explicitly gives estimates near 0.4000015, exactly 0 and exactly 1 for our three records. Numerical success by itself cannot establish global optimality. Our earlier slope argument justifies the search for these models.

<!-- page -->

### 7.12 Check the continuous fits and the observation rule

In SciPy, `fit` often returns a **location** (horizontal shift) and a **scale** (horizontal stretch). Their meanings depend on the distribution. The option `floc=0` fixes the shift at zero for our exponential and uniform models. For the Poisson mean, use the same bounded search as before. The interval $[0,10]$ contains the known interior solution of Example 4.

```python
from scipy.stats import expon, norm, poisson, uniform

counts = np.array([1, 2, 3])
times = np.array([0.25, 0.25, 0.5, 1.0])
readings = np.array([1., 2., 4.])

pfit = minimize_scalar(
    lambda rate: -poisson.logpmf(counts, rate).sum(),
    bounds=(0, 10), method="bounded"
)
assert pfit.success
_, mean_wait = expon.fit(times, floc=0)
mu, sigma = norm.fit(errors)
_, upper = uniform.fit(readings, floc=0)
results = [pfit.x, 1/mean_wait, mu, sigma**2, upper]
print("Library", results)
np.testing.assert_allclose(results, [2, 2, 1, 8/3, 4],
                           atol=1e-5)

def rounded_likelihood(b):
    model = uniform(loc=0, scale=b)
    hi = model.cdf(readings + 0.5)
    lo = model.cdf(readings - 0.5)
    return (hi - lo).prod()

for b in (3.5, 4.0, 4.5, 5.0):
    print("Bins", b, rounded_likelihood(b))
```

The first three fits give a Poisson mean of 2, exponential rate of 2 and Gaussian mean of 1 with variance $8/3$. The exponential scale is the mean wait, so take its reciprocal. The Gaussian scale is the standard deviation, so square it. The uniform scale is the width, equal to the upper endpoint 4 only because the lower end is fixed at zero.

The cumulative distribution function `cdf(t)` gives the chance of a reading at most $t$. Subtracting the values at the bin edges gives the bin probability. The four rounded likelihoods are $0$, $0.0078125$, $0.010974$ and $0.008$. The largest occurs at $b=4.5$, as Example 6 proved.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Be precise about what a likelihood measures

**“The data give a 3.456% chance that the rate is 40%.”** Look back at the five-outcome table. The number 0.03456 is the probability of that particular record **assuming** $p=0.4$. It describes the random clicks at a given rate. To assign probabilities to competing rates given the clicks, we also need a distribution over the rates before observing the clicks. That will be the subject of Chapter 16.

**“The fitted likelihood is tiny. The model must be useless.”** Imagine a fair binary device and 100 independent readings. Every particular list has probability $(1/2)^{100}\approx7.89\times10^{-31}$. One of those lists still has to happen. Compare plausible models on the same records. To investigate a possible defect, specify a feature such as the longest run of ones and compare it with repeated simulations from the proposed model.

**“The count and the list have different probabilities, so they must have different MLEs.”** The factor $\binom nk$ changes the probability, but it is fixed across settings in the iid model. Context can change this conclusion. In Section 4.5 a top click and a bottom miss had probability 0.56, while swapping the labels gave 0.06. A total of one click hides the distinction between those two outcomes.

**“A density above one makes my loss invalid.”** A time uniform on the first 0.2 seconds has density 5 per second. Its one-reading negative log density is $-\ln5\approx-1.609$. Negative values can occur for continuous data. For discrete outcomes, the probability cannot exceed 1, so the corresponding loss cannot be negative. Always report the units for continuous data.

**“Every constant in the formula can be dropped.”** Ask what will change during the search. In a Gaussian fit, $\ln(2\pi)$ stays fixed. The term $\ln v$ stays fixed if we fit only the mean at a known variance. It changes as soon as variance is also fitted. Restore any omitted terms before reporting an actual probability or density.

> **Diagnostic.** Point to the thing that could vary before the record was observed. Then point to what varies while we fit the model. The first is the data. The second is the proposed parameter.

<!-- page -->

### 8.2 Check the model, the search and the prediction

**“A row is a trial.”** A phone retries sending the same event three times. All three rows share one outcome. Entering three independent factors would cube its likelihood contribution. Use an event identifier to remove duplicates, or model how one event produces multiple records. Repeated measurements from a single reader also require care even when each row is genuine.

**“I can recover the click rate from a file containing only clicks.”** Eight recorded clicks could come from 10 displays or 10,000. If the recorder saves no impression total, the denominator is missing. If it misses clicks, we also need information about that process. Document the impression count, the time window and how unrecorded outcomes arise.

**“The derivative is zero, so the fit is finished.”** The derivative of $(t-2)^2$ is $2(t-2)$ and vanishes at the minimum. At the opposite extreme, the uniform endpoint example has a maximum at a jump. Check what values are permitted, inspect changes of direction and compare all candidate maxima. When the region extends indefinitely, check what happens as a parameter grows.

**“A numerical routine returned a value, so a finite MLE exists.”** Fit a Gaussian to three identical numbers. A routine with a minimum variance of $10^{-6}$ may report that limit. Lower the minimum to $10^{-9}$ and the fit improves again. Each answer describes a constrained search. The unrestricted positive-variance model has no maximum.

**“MLEs are automatically unbiased.”** The click fraction is unbiased under the iid model. The fitted Gaussian variance averages too low. With four exponential waits the fitted rate averages too high. Calculate the expectation of the estimator for the model at hand or study repeated simulated fits.

**“The training winner should go live.”** A model with a separate probability for each impression can fit every training outcome perfectly by assigning it probability 1. That rule says nothing about a new impression. Hold back independent examples, fit without their labels and score those predictions before deciding which model to use.

> **A practical test.** Ask whether each proposed prediction could actually be calculated at the moment the recommendation is shown. A feature that contains the eventual click supplies the answer after the decision.

<!-- page -->

## 9. Exercises and full solutions

In each fit, write down what was observed and which parameter values are allowed. If you find a point with zero slope, explain why it gives the highest likelihood. Try the problems before turning to the solutions.

### Easy

**1. Read the record.** Four independent displays of an ad have the same click probability $p$. Write 1 for a click and 0 for a miss. The record is $(1,1,0,1)$. Find the maximum likelihood estimate of $p$ on $[0,1]$. How many times as likely is this record at the fitted rate as at $p=1/2$? Repeat the comparison if the record says only “three clicks in four displays.”

**2. Handle an empty count.** A second ad receives no clicks in four independent displays with common rate $p$. Fit $p$ first on $[0,1]$ and then on $(0,1)$. For each domain, say whether a maximum exists. If the true rate were $0.1$, how often would four displays yield no clicks? Compare the true standard error of the sample proportion with the value obtained by inserting the fitted rate on $[0,1]$.

**3. Predict a new label.** An inbox assistant sorts messages into work, personal and other. In five iid messages the true labels occur three, two and zero times, respectively. Fit a categorical model allowing zero probabilities. The next message belongs to “other.” What negative log-likelihood does the fitted model incur for that message?

### Medium

**4. Choose a setting.** A small device can store only two possible click rates, $0.05$ and $0.16$. You see one click and nine misses in ten iid trials. Find the MLE if every rate in $[0,1]$ were available. Which device setting is closer to this estimate? Which has greater likelihood? Keep at least four decimal places when comparing log-likelihoods.

**5. Account for unequal hours.** Two independent observation windows last one hour and three hours. A detector counts three events in the first window and one in the second. Assume a constant rate $\lambda>0$ in events per hour. The count in a window of length $t$ hours has a Poisson distribution with mean $\lambda t$.

Write the joint likelihood. Find the rate that maximizes it and compare with the ordinary average of the two observed hourly rates. Explain which average gives each hour equal influence.

<!-- page -->

### Medium, continued

**6. Check the fitted spread.** Three independent measurement errors in pixels come from the same Gaussian distribution with unknown mean $\mu$ and variance $v>0$. The errors are $-1,2,2$. Find the MLEs of $\mu$ and $v$. Compare with the unbiased estimate of variance. What happens to the maximum likelihood fit if all three errors are 2?

**7. Compare two prediction rules.** A site displays ads in two positions, A and B. Given the positions, assume independent clicks. One rule fits a common rate. A second fits a separate rate for each position. Both use only the training data.

| Position | Clicks in four training displays | Clicks in two fresh displays |
|:---|---:|---:|
| A | 1 | 1 |
| B | 3 | 1 |

Fit both rules with rates in $[0,1]$. Which assigns higher probability to the observed training sequence? Keeping those estimates fixed, which assigns higher probability to the fresh sequence? Score the individual clicks and misses in their observed order. The table gives all the counts you need.

### Hard

**8. Correct an endpoint.** Two independent measurements $X_1,X_2$ are uniform on $[0,b]$ with $b>0$. For a positive sample maximum $M$, show why the MLE is $M$. Find the bias and an unbiased multiple of $M$. Start by finding the probability that both measurements are at most $m$. For the area calculation, Chapter 7 gives $\int_0^1 u^2\,du=1/3$.

**9. Use the timeouts.** Four requests have iid exponential completion times of rate $\lambda>0$ per second. A fixed timer stops observation of each request at four seconds. Two requests finish at 1 and 3 seconds. The other two are still running when their timers expire. What probability does each timeout contribute? Estimate $\lambda$ and compare with dropping both timeouts. What if all four requests time out?

**10. Diagnose a faulty logger.** Each display independently produces a click with probability $p$. The logger records each click independently with probability $r$ and never invents clicks. Only the recorded indicators are visible. Three of twelve displays show recorded clicks. With $p,r\in[0,1]$, find all maximizing pairs. Now suppose an engineer independently establishes that $r=0.20$. Which $p$ maximizes the likelihood?

<!-- page -->

### Solutions 1–2 · The data and the allowed rates

**1. Read the record.** For the ordered record, multiply the probabilities of the four independent outcomes. With $k=3$ clicks in $n=4$ displays, the Bernoulli formula gives $\hat p=k/n=3/4$.

$$
\begin{aligned}
L(p)&=p\cdot p\cdot(1-p)\cdot p=p^3(1-p),\\
L(3/4)&=(3/4)^3(1/4)=27/256,\\
L(1/2)&=(1/2)^3(1/2)=1/16,\\
\frac{L(3/4)}{L(1/2)}&=\frac{27}{256}\cdot16=\frac{27}{16}=1.6875.
\end{aligned}
$$

If we know only the count, the single miss could occupy any of four positions. These possibilities are disjoint and each has probability $L(p)$. Adding them gives the count likelihood $4L(p)$.

$$
\frac{4L(3/4)}{4L(1/2)}=\frac{4}{4}\cdot\frac{27}{16}=\frac{27}{16}.
$$

The count is four times as probable as the specified sequence under either candidate rate. Since the factor four is constant in $p$, the maximizing rate also stays at $3/4$.

**2. Handle an empty count.** Every outcome contributes a factor of $1-p$. The likelihood is $(1-p)^4$. Increasing $p$ decreases this nonnegative base and therefore decreases its fourth power.

On $[0,1]$, the smallest possible rate is 0. The likelihood there is $(1-0)^4=1$, the largest value it can have. Thus $\hat p=0$.

On $(0,1)$, pick any allowed $p$. The rate $p/2$ is also allowed and is smaller. Hence

$$
(1-p/2)^4>(1-p)^4.
$$

Every proposed rate can be improved. The likelihood approaches 1 as $p$ approaches 0 from above, but no allowed rate attains 1. There is **no MLE** on this open interval.

For a true rate of $0.1$, the probability of four misses is $(1-0.1)^4=0.9^4=0.6561$. Four misses are quite plausible at that rate.

With four trials and true rate $0.1$, the standard error of the sample proportion is

$$
\sqrt{\frac{p(1-p)}4}=\sqrt{\frac{0.1(0.9)}4}
=\sqrt{0.0225}=0.15.
$$

Inserting the fitted rate of zero gives $\sqrt{0(1-0)/4}=0$. That estimate misses all the variation across repeated samples in this example.

<!-- page -->

### Solutions 3–4 · Zero probabilities and a short list of choices

**3. Predict a new label.** Write $p_W,p_P,p_O$ for the probabilities of work, personal and other. They are nonnegative and sum to one. For a given ordering of the labels there are three factors of $p_W$, two of $p_P$ and none of $p_O$. The likelihood is $p_W^3p_P^2$.

At a maximum both $p_W$ and $p_P$ must be positive. Otherwise the likelihood would be zero, while assigning half to each gives a positive value. Any positive $p_O$ could then be transferred to $p_W$, raising the likelihood. Thus $\hat p_O=0$ and $p_P=1-p_W$ at the best fit.

The remaining expression $p_W^3(1-p_W)^2$ has the form of a Bernoulli likelihood for three successes in five trials. The fitted probabilities are

$$
(\hat p_W,\hat p_P,\hat p_O)
=\left(\frac35,1-\frac35,0\right)
=\left(\frac35,\frac25,0\right).
$$

For a new message labeled “other,” the predicted probability is zero. As a positive probability $q$ approaches zero, $\ln q$ decreases without bound. By that limiting convention, the negative log-likelihood is **$+\infty$**. Even a single such prediction gives infinite total loss on the new messages.

**4. Choose a setting.** The unrestricted estimate is $\hat p=1/10=0.10$. The distances to the available settings are $0.10-0.05=0.05$ and $0.16-0.10=0.06$. The closer setting is **0.05**.

The one click contributes $\ln p$ and the nine misses each contribute $\ln(1-p)$. Add them to score each candidate.

$$
\begin{aligned}
\ell(0.05)&=\ln(0.05)+9\ln(0.95)\\
&\approx -2.995732-0.461640\approx-3.45737,\\
\ell(0.16)&=\ln(0.16)+9\ln(0.84)\\
&\approx-1.832581-1.569180\approx-3.40176.
\end{aligned}
$$

The second score is higher, so the MLE among the two available settings is **0.16**. The likelihood falls more steeply on the low side in this comparison. Rounding the unrestricted estimate to the nearest setting would miss the winner.

Check by multiplying the probabilities directly. The two likelihoods are $0.05(0.95)^9\approx0.03151$ and $0.16(0.84)^9\approx0.03331$. The second value wins again.

<!-- page -->

### Solution 5 · Combine observations of different lengths

**5. Account for unequal hours.** For a Poisson count $X$ with mean $\lambda t$, the probability of observing $x$ events is

$$
P(X=x)=\frac{e^{-\lambda t}(\lambda t)^x}{x!}.
$$

**Step 1. Keep the time in each mean.** Use $t=1$ and $x=3$ for the first window. Use $t=3$ and $x=1$ for the second. Independence lets us multiply.

$$
\begin{aligned}
L(\lambda)
&=\frac{e^{-\lambda}\lambda^3}{3!}
  \cdot\frac{e^{-3\lambda}(3\lambda)}{1!}\\
&=\frac{3}{6}\lambda^{3+1}e^{-\lambda-3\lambda}
=\frac12\lambda^4 e^{-4\lambda}.
\end{aligned}
$$

**Step 2. Find the peak.** The log turns the product into a sum. The constant $\ln(1/2)$ disappears when we take the derivative.

$$
\begin{aligned}
\ell(\lambda)&=\ln(1/2)+4\ln\lambda-4\lambda,\\
\ell'(\lambda)&=\frac4\lambda-4
=\frac{4-4\lambda}{\lambda}.
\end{aligned}
$$

The denominator is positive. The numerator is zero when $4=4\lambda$, giving $\lambda=1$. It is positive below 1 and negative above 1, so the log-likelihood rises and then falls. The estimate is **one event per hour**.

**Step 3. Compare the averages.** The first rate is $3/1=3$ events per hour. The second is $1/3$ event per hour. Giving the two windows equal weight produces

$$
\frac12\left(3+\frac13\right)=\frac12\left(\frac{10}3\right)=\frac53.
$$

There are four hours in total. Weighting each rate by the share of hours it represents gives

$$
\frac14(3)+\frac34\left(\frac13\right)=\frac34+\frac14=1.
$$

This equals the fitted rate, $(3+1)/(1+3)=1$. The first window covers only one hour. A plain average of the rates would give that single busy hour half the influence.

<!-- page -->

### Solution 6 · What happens as the variance shrinks?

**6. Check the fitted spread.** Use the Gaussian MLE formulas for three observations with positive sample spread. The best mean is the ordinary average.

$$
\hat\mu=\frac{-1+2+2}{3}=\frac33=1\ \text{pixel}.
$$

**Step 1. Center and square.** The deviations from the fitted mean are $-1-1=-2$, $2-1=1$ and $2-1=1$. Their squared sum is

$$
Q=(-2)^2+1^2+1^2=4+1+1=6.
$$

**Step 2. Compare two estimates.** Maximum likelihood uses divisor $n=3$. The unbiased estimate uses $n-1=2$.

$$
\hat v=\frac Q3=\frac63=2,\qquad
s^2=\frac Q{3-1}=\frac62=3.
$$

Both values are in pixels squared. To see why the rules differ, repeat the experiment under the model with true variance $v$. Chapter 14 showed that the expected squared sum about the sample mean is $(n-1)v$. Here that is $2v$, so

$$
E[Q/3]=2v/3,\qquad E[Q/2]=2v/2=v.
$$

The MLE has bias $2v/3-v=-v/3$. This compares averages over repeated samples. We cannot tell from the three observed errors which variance estimate is closer to the truth.

**Step 3. Try three identical errors.** Put $\mu=2$. All deviations are zero, so the exponential in each Gaussian density equals $e^0=1$. For any $v>0$ the product of the three densities becomes

$$
L(2,v)=\left(\frac1{\sqrt{2\pi v}}\right)^3.
$$

Replacing $v$ by $v/4$ halves the square root in the denominator, which multiplies each density by 2 and the product by $2^3=8$. We can repeat this operation as often as we like. The likelihood grows without bound, while every allowed pair $(\mu,v)$ has a finite likelihood.

There is **no maximizing pair** in this model. Substituting $Q=0$ into the usual variance formula would give $v=0$, outside the allowed domain.

<!-- page -->

### Solution 7 · Fit once and keep the predictions fixed

**7. Compare two prediction rules.** The positions are given. A click contributes its fitted probability and a miss contributes one minus that probability. Multiply across displays. Their order within each position does not affect the product because the same rate applies throughout that position.

**Step 1. Fit on the training displays.** There are $1+3=4$ clicks in $4+4=8$ displays. The common estimate is $\hat p=4/8=1/2$. For the separate rule we can maximize each position's part of the product independently. The estimates are $\hat p_A=1/4$ and $\hat p_B=3/4$.

**Step 2. Score the training sequence.** Under the common rule, all eight observed results have probability $1/2$. The product is

$$
L_{\text{common}}=(1/2)^8=\frac1{256}=\frac{256}{65536}.
$$

Under the separate rule at A, the observed click has probability $1/4$ and each of the three misses has probability $3/4$. At B, each of the three clicks has probability $3/4$ and the miss has probability $1/4$.

$$
\begin{aligned}
L_{\text{separate}}
&=\left[\frac14\left(\frac34\right)^3\right]
  \left[\left(\frac34\right)^3\frac14\right]\\
&=\frac{27}{256}\cdot\frac{27}{256}
=\frac{729}{65536}.
\end{aligned}
$$

Since $729>256$, the separate rule wins on training data. It could always have matched the common rule by setting its two probabilities equal.

**Step 3. Score the fresh sequence.** Each position has one click and one miss. Keep the original rates. Write $P_{\text{common}}$ and $P_{\text{separate}}$ for the probabilities of this particular fresh sequence.

$$
\begin{aligned}
P_{\text{common}}&=(1/2)^4=1/16=16/256,\\
P_{\text{separate}}&=(1/4)(3/4)(3/4)(1/4)
=(3/16)^2=9/256.
\end{aligned}
$$

The **common rule** wins on the fresh displays. Each position now has an observed click fraction of $1/2$, exactly the common prediction. Four new results give us one comparison, too little to conclude that the two positions really have equal click rates.

<!-- page -->

### Solution 8 · Estimate the edge of a uniform distribution

**8. Correct an endpoint.** Write $M=\max(X_1,X_2)$ for the larger of the two measurements. Let $m$ denote the observed maximum. Assume both observations are nonnegative and $m>0$.

**Step 1. Check which endpoints are possible.** For $0<b<m$, at least one observation is outside $[0,b]$, so the likelihood is zero. For $b\ge m$, each density is $1/b$ and the joint density is $1/b^2$. It decreases as $b$ increases. The smallest allowed endpoint containing both observations is $m$. With the specified closed interval, $\hat b=m$.

**Step 2. Find the distribution of the maximum.** Now hold the true $b$ fixed and imagine taking new samples. For any $0\le m\le b$, the fraction of the interval from 0 to $m$ is $m/b$. The maximum is at most $m$ exactly when both measurements are at most $m$. By independence,

$$
P(M\le m)=P(X_1\le m)P(X_2\le m)=\frac mb\frac mb=\frac{m^2}{b^2}.
$$

This cumulative probability is zero below 0 and one above $b$. Inside the interval its derivative gives the density $f_M(m)=2m/b^2$.

**Step 3. Average the possible maxima.** Weight each value by its density and integrate.

$$
E[M]=\int_0^b m\frac{2m}{b^2}\,dm=\frac2{b^2}\int_0^b m^2\,dm.
$$

To evaluate the area, set $m=bu$ with $0\le u\le1$. Each strip of width $du$ has width $dm=b\,du$ on the original scale. Its height is $m^2=b^2u^2$. Thus

$$
\int_0^b m^2\,dm=b^2 b\int_0^1 u^2\,du=\frac{b^3}{3},
\qquad E[M]=\frac2{b^2}\frac{b^3}3=\frac{2b}3.
$$

**Step 4. Correct the bias.** The bias is $2b/3-b=-b/3$. For a constant $c$, the expected value of $cM$ is $2cb/3$. Setting this equal to $b$ and dividing by the positive $b$ gives $2c/3=1$, so $c=3/2$.

The rule **$3M/2$** is unbiased. It allows room above the largest observation. In a particular sample it can overshoot the true endpoint.

For example, let $b=6$. The mean of the sample maxima is $2(6)/3=4$. Multiplying by $3/2$ restores the mean to 6. A sample with maximum 5 gives a corrected estimate of $3(5)/2=7.5$, even though every observation is at most 6.

<!-- page -->

### Solution 9 · A timeout still carries information

**9. Use the timeouts.** A time is **right-censored** when we know it exceeds a cutoff and lack its exact value. Let $T$ denote the completion time for a request. An exponential time with rate $\lambda$ has cumulative probability $P(T\le t)=1-e^{-\lambda t}$ for $t\ge0$. Each timeout therefore contributes

$$
P(T>4)=1-P(T\le4)=1-(1-e^{-4\lambda})=e^{-4\lambda}.
$$

**Step 1. Match each factor to what was observed.** For an exact completion at time $t$ we use the density $\lambda e^{-\lambda t}$. The two unfinished requests contribute the probabilities above. Because the timers are fixed in advance and the requests are independent, the likelihood for the four records is

$$
\begin{aligned}
L(\lambda)
&=(\lambda e^{-\lambda})(\lambda e^{-3\lambda})
   (e^{-4\lambda})(e^{-4\lambda})\\
&=\lambda^2 e^{-(1+3+4+4)\lambda}
=\lambda^2 e^{-12\lambda}.
\end{aligned}
$$

**Step 2. Maximize.** Take the natural log, differentiate and check the sign.

$$
\begin{aligned}
\ell(\lambda)&=2\ln\lambda-12\lambda,\\
\ell'(\lambda)&=2/\lambda-12=(2-12\lambda)/\lambda.
\end{aligned}
$$

The derivative is zero when $12\lambda=2$. It is positive below that point and negative above it. Hence $\hat\lambda=2/12=1/6$ per second. The two completions supply the numerator and **all twelve seconds of observation** supply the denominator.

**Step 3. Drop the timeouts and see what changes.** Keeping only the first two factors gives $\lambda^2 e^{-4\lambda}$. The derivative of its log is $2/\lambda-4$, which changes from positive to negative at $\lambda=2/4=1/2$ per second. This gives a rate three times as large. Dropping timeouts systematically excludes long waits.

If we instead treated the timeouts as completions at four seconds, the two extra factors of $\lambda$ would give $\lambda^4e^{-12\lambda}$. The log derivative $4/\lambda-12$ changes from positive to negative at $4/12=1/3$. That procedure would count two completions we never saw.

**Step 4. Let all requests time out.** The likelihood becomes $(e^{-4\lambda})^4=e^{-16\lambda}$. Its log has derivative $-16$ everywhere. As $\lambda$ decreases toward zero, the likelihood increases toward 1. The rate must be positive, so no maximum is attained.

<!-- page -->

### Solution 10 · Which part of the process can we learn?

**10. Diagnose a faulty logger.** A recorded click requires an actual click and successful recording. Write $q$ for the probability of a recorded click. When $p>0$, the multiplication rule gives

$$
q=P(\text{click})P(\text{recorded}\mid\text{click})=pr.
$$

At $p=0$, clicks are impossible and $q=0=pr$ still holds. A recorded zero can come from a miss or a lost click. The total probability is $(1-p)+p(1-r)=1-p+p-pr=1-pr$.

**Step 1. Fit the observable rate.** Three recorded clicks leave $12-3=9$ recorded zeros. For the observed sequence the likelihood is

$$
L(p,r)=(pr)^3(1-pr)^9=q^3(1-q)^9.
$$

Every $q$ between 0 and 1 is attainable, for instance by choosing $p=q$ and $r=1$. The Bernoulli MLE gives $\hat q=3/12=1/4$.

**Step 2. Recover every maximizing pair.** We need $pr=1/4$. Neither factor can be zero. Solving for the recording probability gives $r=1/(4p)$. To have $r\le1$ we need $1\le4p$, or $p\ge1/4$. Together with $p\le1$ this gives all solutions.

$$
\frac14\le p\le1,\qquad r=\frac1{4p}.
$$

For example, $(p,r)=(1/4,1),(1/2,1/2),(1,1/4)$ give exactly the same distribution for every sequence of recorded indicators. The data can identify the product. Learning the individual factors requires extra information about the process, even if the log grows much longer.

**Step 3. Use the engineer's measurement.** With $r=0.20$, the accessible recorded rate is $q=0.20p$, so $0\le q\le0.20$. Aiming at $q=0.25$ would require $p=0.25/0.20=1.25$, which is impossible. For $0<q\le0.20$, differentiate the log-likelihood as a function of $q$.

$$
\ell'(q)=\frac3q-\frac9{1-q}
=\frac{3(1-q)-9q}{q(1-q)}
=\frac{3-12q}{q(1-q)}.
$$

The denominator is positive and $3-12q\ge3-12(0.20)=0.60>0$. The likelihood rises on that range and is zero at $q=0$. Its largest accessible value occurs at $q=0.20$, giving **$\hat p=0.20/0.20=1$**.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Find and check a maximum

**Fix the record.** Let $x$ be the observed data, $\theta$ the proposed setting and $\Theta$ the allowed settings. The likelihood $L(\theta\,;x)=f_\theta(x)$ uses the joint mass or density of the observations under that setting. For independent observations, multiply the individual factors. For dependent ones, use the appropriate conditional factors.

**Optimize.** Logs preserve the ranking of positive values. A zero likelihood gets log score $-\infty$. The same $\hat\theta$ that maximizes $L$ minimizes the mean negative log-likelihood $-\ell/n$. With independent observations,

$$
\ell(\theta)=\sum_i\ln f_{\theta,i}(x_i),\qquad
\hat\theta\in\underset{\theta\in\Theta}{\arg\max}\ \ell(\theta).
$$

**For clicks**, all $n$ independent impressions share chance $p$ and $k$ yield clicks. For $0<p<1$,

$$
L(p)=p^k(1-p)^{n-k},\quad
\ell'(p)=\frac{k-np}{p(1-p)},\quad
\hat p=\frac kn\ \text{on }[0,1].
$$

The slope is positive below the fit and negative above it. All misses give 0 and all clicks give 1. The count likelihood includes a constant multiplier $\binom nk$. The estimator is unbiased with standard error $\sqrt{p(1-p)/n}$.

| Model for $n$ iid observations | Maximum likelihood estimate |
|:---|:---|
| Categorical, label counts $c_j$ | $\hat q_j=c_j/n$, allowing zeros |
| Poisson, equal windows | Mean count per window $\bar y$ |
| Exponential, complete waits, $\bar t>0$ | Rate $1/\bar t$ |
| Gaussian, data with positive spread | $\hat\mu=\bar x$, $\hat v=\sum_i(x_i-\bar x)^2/n$ |
| Uniform on $[0,b]$, positive maximum | $\hat b=\max_i x_i$ with closed endpoints |

**Check the search.** A smooth interior optimum has zero slope. Also inspect endpoints, jumps, ties and limits. A maximum may fail to exist. Confirm the recording rule, including rounding and missing outcomes.

**Check the prediction.** A click costs $-\ln q$ and a miss costs $-\ln(1-q)$ for prediction $q$. A zero probability for an observed event gives infinite loss. Freeze fitted probabilities, then evaluate on fresh observations. A larger model can improve training loss while making new predictions worse.

<!-- page -->

### Mini project · Should a recommender learn 16 click rates?

A learning site recommends a lesson to each visitor. An **impression** is one display of the recommendation. Record 1 for a click and 0 for a miss. Before the click, the site knows whether the visitor is new or returning and which of eight computers, called **servers**, delivered the page. Should we use both facts to predict the next click?

We will fit three models on **training data**, compare them on fresh **validation data** and then evaluate our choice once on untouched **test data**. Decide in advance to favor lower mean log loss, the average negative natural log of the probability assigned to each observed outcome.

### Step 1. Make a click log with a known answer

Use synthetic data so we can check our reasoning. Each of the 16 combinations of visitor type and server is a **cell**. Give each cell 40 independent impressions, each from a different visitor. A new visitor clicks with probability 0.15 and a returning visitor with probability 0.45. Servers have no effect. Keep this design and these probabilities fixed for all three datasets.

```python
import numpy as np

click_rng = np.random.default_rng(1515)
true_rates = np.array([0.15, 0.45])

def impressions(per_cell):
    u = click_rng.random((2, 8, per_cell))
    return (u < true_rates[:, None, None]).astype(int)

train = impressions(40)
print(train.sum(axis=2))
```

The seed 1515 reproduces this illustration. The three positions in the array shape count visitor types, servers and impressions per cell. The two `None` entries let NumPy reuse each type’s probability across its servers and impressions. Comparing each uniform draw with that probability produces one Bernoulli outcome.

Summing over the last dimension, `axis=2`, gives the training clicks.

| Visitor type | A | B | C | D | E | F | G | H | Total |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| New | 3 | 5 | 6 | 10 | 5 | 2 | 9 | 4 | 44 |
| Returning | 22 | 14 | 20 | 28 | 22 | 23 | 16 | 15 | 160 |

Server D has the most clicks in each row. Would you trust that pattern on another day?

<!-- page -->

### Step 2. Fit three models to the same 640 impressions

Each model divides the training log into groups. For independent impressions, the likelihood is a product of one factor per group. Each factor uses only that group’s rate. Maximizing each factor separately therefore maximizes their product. Divide the clicks in each group by its number of impressions.

**Pooled.** Use one rate for everyone. We have $44+160=204$ clicks in $2\times8\times40=640$ impressions.

$$
\hat p_{\text{all}}=204/640=0.31875.
$$

**Visitor.** Give each visitor type its own rate. Each row has $8\times40=320$ impressions.

$$
\hat p_{\text{new}}=44/320=0.1375,\qquad
\hat p_{\text{returning}}=160/320=0.5.
$$

**Visitor and server.** Fit a separate rate in each of the 16 cells. For new visitors on D we get $10/40=0.25$. On F we get $2/40=0.05$. The model predicts a fivefold difference between two servers we programmed to behave identically.

```python
clicks = train.sum(axis=2)
rows, servers, m = train.shape
overall = clicks.sum() / train.size
by_type = clicks.sum(axis=1) / (servers * m)
by_cell = clicks / m

fits = {
    "Pooled": np.full(clicks.shape, overall),
    "Visitor": np.repeat(by_type[:, None], servers, axis=1),
    "Visitor and server": by_cell,
}
print(overall, by_type, by_cell)
```

The dictionary `fits` stores three tables with two rows and eight columns each. The variable `m` counts impressions per cell. The function `full` fills all cells with the pooled rate. The function `repeat` copies each visitor rate across the eight columns. The last model keeps all 16 separate estimates.

> **Check your work.** None of the three fits uses the true rates. Only the simulator knows them. Freeze all three tables before generating the validation data.

<!-- page -->

### Step 3. Check the training loss by hand

Let $q$ be a predicted click probability. A click costs $-\ln q$ and a miss costs $-\ln(1-q)$. For the 40 new visitors on D, the separate estimate is $q=0.25$. There were 10 clicks and $40-10=30$ misses, so the mean loss in this cell is

$$
\begin{aligned}
\frac{10(-\ln 0.25)+30(-\ln 0.75)}{40}
&\approx\frac{10(1.386294)+30(0.287682)}{40}\\
&\approx0.562335.
\end{aligned}
$$

For the visitor model, sum the costs for 44 new visitors who clicked, $320-44=276$ new visitors who missed and 320 returning visitors. For returning visitors, both outcomes get probability 0.5.

$$
\begin{aligned}
&\frac{-44\ln 0.1375-276\ln 0.8625-320\ln 0.5}{640}\\
&\qquad\approx\frac{87.30178+40.82596+221.80710}{640}
\approx0.546773.
\end{aligned}
$$

```python
def mean_loss(y, rates):
    q = rates[:, :, None]
    assigned = np.where(y == 1, q, 1 - q)
    if np.any(assigned == 0):
        return np.inf
    return -np.log(assigned).mean()

training = {}
for name, rates in fits.items():
    training[name] = mean_loss(train, rates)
    print(name, training[name])
```

In `mean_loss`, the array `y` lists the observed clicks and misses. The table `rates` holds the predicted click probabilities. Adding one dimension to this table lets NumPy use the same prediction for every impression in a cell. The function `where` picks the probability of each actual outcome. If even one outcome received probability zero, the likelihood of the whole record is zero. We return positive infinity for the loss without trying to compute $\ln 0$.

The pooled, visitor and 16-rate training losses are 0.625924, 0.546773 and 0.525369. The last model could always copy the visitor model by setting all rates within a row equal. Maximizing over the extra choices can only improve or tie its training score.

<!-- page -->

### Step 4. Let fresh impressions choose the model

Generate 4,000 more impressions in each of the 16 cells. Use the same 64,000 fresh observations to compare all three frozen fits. The larger validation sample helps us see how each table predicts new outcomes. Leave all the fitted rates unchanged.

```python
validation = impressions(4_000)
held_out = {}
for name, rates in fits.items():
    held_out[name] = mean_loss(validation, rates)
    print(name, training[name], held_out[name])
choice = min(held_out, key=held_out.get)
print("Selected", choice)
```

The argument `key=held_out.get` tells `min` to compare model names by looking up their losses. The smallest validation loss wins.

![Each line follows one fitted table from training to validation. Lower points indicate lower mean loss. Circles around the winning points show where the ranking changes.](figures/ch15-project.png)

Adding the server reduces training loss by about $0.5468-0.5254=0.0214$. On fresh impressions it costs about $0.5856-0.5618=0.0238$ per impression. This is **overfitting**. The extra rates capture accidental patterns in the training log that hurt prediction on new data.

We select the two visitor rates. Because the validation data helped make this choice, we reserve a separate sample for the final report.

<!-- page -->

### Step 5. Check the decision against the simulator

A real team rarely knows the true click probabilities. Here we can use them to answer a precise question. **For these fixed fitted tables, what loss should we expect on new traffic with the same mix of cells?**

In one cell, let $p$ be the true click probability and $q$ the frozen prediction. Write $C$ for the loss on one new impression. First suppose $0<q<1$. Average the two possible costs using their true probabilities.

| Outcome | Probability | Loss | Contribution to the expectation |
|:---|---:|---:|---:|
| Click | $p$ | $-\ln q$ | $-p\ln q$ |
| Miss | $1-p$ | $-\ln(1-q)$ | $-(1-p)\ln(1-q)$ |

For a new visitor on D, the 16-rate model predicts $q=0.25$ while $p=0.15$. The expected cost of a fresh impression is

$$
\begin{aligned}
E[C]&=-p\ln q-(1-p)\ln(1-q)\\
&=-0.15\ln 0.25-0.85\ln 0.75\\
&\approx0.207944+0.244530=0.452474.
\end{aligned}
$$

Each cell supplies $1/16$ of the traffic, so average the 16 expectations. All true rates here are strictly between zero and one. A prediction of zero or one therefore risks infinite loss with positive probability.

```python
def expected_loss(rates):
    if np.any((rates == 0) | (rates == 1)):
        return np.inf
    p = true_rates[:, None]
    loss = -p * np.log(rates) - (1-p) * np.log(1-rates)
    return loss.mean()

for name, rates in fits.items():
    print(name, expected_loss(rates))
```

| Fit | Validation loss | Expected loss on fresh traffic |
|:---|---:|---:|
| Pooled | 0.613902 | 0.611683 |
| Visitor | 0.561807 | 0.558249 |
| Visitor and server | 0.585646 | 0.581471 |

The exact comparison confirms the ranking for these tables. A different training sample would produce different tables.

<!-- page -->

### Step 6. Measure the cost of splitting a group

Why did fitting each server separately hurt here? Consider a new visitor. For every server, the true click probability is $p=0.15$. The separate estimate uses 40 observations. The shared visitor estimate uses 320 observations with the same probability. Both are unbiased for 0.15.

For the random fitted fraction $\widehat P$ from $n$ independent impressions, the standard error is the standard deviation of the estimates across repeated training logs. Using the Bernoulli variance gives

$$
\begin{aligned}
\operatorname{SE}(\widehat P)&=\sqrt{\frac{p(1-p)}{n}}
=\sqrt{\frac{0.15(0.85)}{n}}=\sqrt{\frac{0.1275}{n}},\\
\sqrt{0.1275/40}&\approx0.05646,\\
\sqrt{0.1275/320}&\approx0.01996.
\end{aligned}
$$

The standard error ratio is $\sqrt{(0.1275/40)/(0.1275/320)}=\sqrt8\approx2.83$. The server estimate varies almost three times as much.

Simulate 100,000 new training logs for just the new visitors. Each row of `hits` holds eight independent binomial counts, one per server. Compare the estimate for server A alone with the estimate using all eight.

```python
check_rng = np.random.default_rng(1516)
hits = check_rng.binomial(40, 0.15, size=(100_000, 8))
one_rate = hits[:, 0] / 40
shared_rate = hits.sum(axis=1) / 320
for estimates, n in [(one_rate, 40), (shared_rate, 320)]:
    se = np.sqrt(0.15 * 0.85 / n)
    print(n, estimates.mean(), estimates.std(), se)
    assert abs(estimates.std() / se - 1) < 0.02
```

| Training group | Simulated mean | Simulated SD | Theoretical SE |
|:---|---:|---:|---:|
| Server A alone | 0.14993 | 0.05634 | 0.05646 |
| All eight servers | 0.15001 | 0.01990 | 0.01996 |

The assertion checks agreement to within 2% of each theoretical SE for this run. Pooling across servers reduces spread because they share the same true rate. Pooling across visitor types would lose the difference between 0.15 and 0.45.

<!-- page -->

### Step 7. Look for a prediction that rules out a click

What if one cell contains 40 misses? The fitted rate in that cell is zero. The model assigns probability one to every training outcome there, so the training loss in the cell is zero. A single future click would produce infinite loss.

For new visitors, one miss has probability $1-0.15=0.85$. The 40 independent impressions in one cell give

$$
P(\text{no clicks on a given server})=0.85^{40}\approx0.0015023.
$$

A given server sees at least one click with probability $1-0.85^{40}$. All eight servers have independent counts. Multiply the eight probabilities and take the complement.

$$
\begin{aligned}
P(\text{all eight see a click})&=(1-0.85^{40})^8,\\
P(\text{at least one sees no clicks})&=1-(1-0.85^{40})^8\\
&\approx0.011955.
\end{aligned}
$$

Reuse the simulated logs from Step 6. Test each count for equality to zero. Calling `any(axis=1)` marks a row if at least one of its eight counts is zero.

```python
zero = (hits == 0).any(axis=1)
print(zero.mean(), 1 - (1 - 0.85**40)**8)

test_rate = np.array([[0.0]])
miss = np.array([[[0]]])
click = np.array([[[1]]])
assert mean_loss(miss, test_rate) == 0
assert mean_loss(click, test_rate) == np.inf
```

The simulation gives 0.01169, close to the calculated probability of about 1.20%. The two assertions check how our scoring function handles a zero rate on one miss and on one click.

This changes the interpretation of Step 5. Its finite expectations apply to the particular fits we observed. Across **all possible training logs**, even a small positive chance of infinite loss makes the overall expected log loss infinite. For example, server A could see all 40 new visitors miss in training and the first new visitor click in validation. This event has probability $0.85^{40}(0.15)>0$ and gives the 16-rate model infinite validation loss.

Even combining all eight servers leaves a positive chance of no clicks among 320 new visitors. That chance is much smaller, $0.85^{320}$, yet a zero estimate still carries this risk.

<!-- page -->

### Step 8. Report a prediction on untouched data

The chosen table predicts 0.1375 for new visitors and 0.5 for returning visitors. Keep those numbers fixed. Generate the final test sample and score only the selected model. This sample plays no part in deciding which table to use.

```python
test = impressions(4_000)
test_score = mean_loss(test, fits[choice])
print(test.sum(axis=(1, 2)))
print(choice, test.size, test_score)
```

There are $8\times4{,}000=32{,}000$ impressions for each visitor type. Of the new visitors, 4,714 clicked and $32{,}000-4{,}714=27{,}286$ missed. Both outcomes for returning visitors receive probability 0.5. Check the result with the same arithmetic as in Step 3.

$$
\begin{aligned}
&\frac{-4{,}714\ln 0.1375-27{,}286\ln 0.8625-32{,}000\ln 0.5}
{64{,}000}\\
&\qquad\approx\frac{35{,}570.054}{64{,}000}\approx0.555782.
\end{aligned}
$$

> **Example report.** We recommend separate click rates for new and returning visitors. This model had the lowest validation loss of the three. It scored 0.5558 per impression on 64,000 independent test impressions. The test traffic was evenly split between new and returning visitors. In this simulation the server had no effect.

The score describes a particular fitted predictor on a particular traffic mix. If the site starts attracting mostly new visitors, the average loss will give more weight to new visitors. Later traffic may also have different click probabilities within each group.

### Your turn

Change `train = impressions(40)` to `train = impressions(400)`. Run the project from the beginning. The separate simulation in Steps 6 and 7 remains a reference for the original 40-impression cells. Submit a table of the new training and validation losses, the chosen model’s test score and one sentence explaining how the server estimates changed.

Before running, predict the new standard error for a new visitor cell. Increasing the count tenfold divides the standard error by $\sqrt{10}$, giving $0.05646/\sqrt{10}\approx0.01785$.

> **Next chapter.** Can we allow for a future click after 40 misses? Chapter 16 introduces prior distributions and maximum a posteriori estimation (MAP) to combine information available before the log with the likelihood from the observed clicks.
