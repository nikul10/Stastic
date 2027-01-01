# Chapter 16 · Prior distributions and maximum a posteriori estimation (MAP)

## 1. Why it matters in AI

A learning site has shown a new lesson to 40 visitors. Nobody clicked. Its **recommender**, the program that chooses lessons, must now predict whether visitor 41 will click.

A display is called an **impression**. Suppose each impression gives an independent chance $p$ of a click. Chapter 15 chose the rate that gave the observed record the largest probability. For 40 misses that probability is $(1-p)^{40}$, which is largest at $p=0$. If the program takes this fit literally, a single future click is impossible according to its forecast.

The team has also seen many launches. Some lessons got off to a slow start and later attracted readers. How can we use that experience without pretending that this lesson has already received clicks?

### Three numbers for one record

A **prior distribution** describes uncertainty about $p$ before using the current record. A **posterior distribution** describes what remains uncertain after combining that prior with the record. We will choose an illustrative prior, explain what it says and derive these three answers.

| Question after 40 misses | Answer in our example |
|:---|---:|
| Which rate best fits the record alone? | 0% |
| Where is the updated curve for the rate highest? | 2.17% |
| What chance should we give the next click under this model? | 4.17% |

The last two answers depend on our prior. They differ even though they use exactly the same information.

### A real example from AI

In *TrueSkill: A Bayesian Skill Rating System* (2006, *Advances in Neural Information Processing Systems* 19), Ralf Herbrich, Tom Minka and Thore Graepel described a way to infer players' skills from game results. A new player starts with substantial uncertainty about skill. Results update the skill estimates and their uncertainty. This helps explain why a win by a newcomer can change a rating more than a win by a long-established player. Our click model uses the same idea of updating uncertainty with new evidence.

> **Your goal.** Combine prior information with observed clicks, locate the peak of the updated distribution and decide when that peak answers the question you actually need to answer.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Read a likelihood from a click record

A **parameter** is a quantity that sets how a model behaves. Our parameter is the chance $p$ of a click, with $0\le p\le1$. A **Bernoulli trial** returns 1 with probability $p$ and 0 with probability $1-p$. We use 1 for a click and 0 for a miss. Fix the number of trials $n$ before observing the outcomes.

Use $X_i$ for the uncertain outcome of impression $i$ and $x_i$ for the observed outcome. For a specified $p$, suppose trials are **independent and identically distributed** (iid). Every trial has the same rate, and learning the results of other trials would not change its chance at that fixed rate.

Let $x=(x_1,\ldots,x_n)$ be the ordered record and $k=\sum_{i=1}^n x_i$ its click count. Before observing it we write the random count as $K=\sum_{i=1}^n X_i$. Each click contributes one factor $p$. Each of the $n-k$ misses contributes $1-p$. The **likelihood** $L(p)$ compares settings by the probabilities they give to the same record.

$$
L(p)=p^k(1-p)^{n-k}.
$$

When a count is zero we omit its factors. For example, a record containing only misses has likelihood $(1-p)^n$ even at $p=0$.

Chapter 15 derived the **maximum likelihood estimate** (MLE), the setting that makes this likelihood largest. For $n>0$ on the closed interval $[0,1]$, the answer is $\hat p_{\mathrm{MLE}}=k/n$. A hat denotes an estimate.

### The article from Chapter 15

Keep the same data so we can see what a prior changes.

| Impression | 1 | 2 | 3 | 4 | 5 |
|:---|---:|---:|---:|---:|---:|
| Observed click $x_i$ | 1 | 0 | 0 | 1 | 0 |

Here $k=1+0+0+1+0=2$ and $n-k=5-2=3$. We get $L(p)=p^2(1-p)^3$ and $\hat p_{\mathrm{MLE}}=2/5=0.4$. At that setting the record has probability $0.4^2(0.6)^3=0.16(0.216)=0.03456$. This is a probability for the five outcomes given a rate. We now want to learn about the rate given those outcomes.

<!-- page -->

### 2.2 Turn a joint table around

Write $\Pr(A)$ for the probability of an event $A$. The **conditional probability** of $A$ given $B$ restricts attention to cases where $B$ occurs. Provided $\Pr(B)>0$,

$$
\Pr(A\mid B)=\frac{\Pr(A\cap B)}{\Pr(B)} .
$$

The intersection $A\cap B$ means both events occur. If both conditioning probabilities are positive, the same intersection can be calculated in two orders.

$$
\Pr(A\mid B)\Pr(B)=\Pr(A\cap B)=\Pr(B\mid A)\Pr(A).
$$

Divide both sides by $\Pr(B)$ to get **Bayes' theorem** from Chapter 5.

$$
\Pr(A\mid B)=\frac{\Pr(B\mid A)\Pr(A)}{\Pr(B)} .
$$

Suppose 80% of incoming articles belong to a quiet group with click chance 0.1, and the rest to a popular group with click chance 0.5. Pick an article at random and show it once. Multiply each group share by the corresponding chance of the outcome.

| Article | Click | Miss | Total |
|:---|---:|---:|---:|
| Quiet | $0.8(0.1)=0.08$ | $0.8(0.9)=0.72$ | 0.80 |
| Popular | $0.2(0.5)=0.10$ | $0.2(0.5)=0.10$ | 0.20 |
| Total | 0.18 | 0.82 | 1 |

The total click probability is $0.08+0.10=0.18$. Adding the contributions from mutually exclusive, exhaustive possibilities is the **law of total probability**. Given that a click occurred, the chance the article is popular becomes

$$
\frac{\Pr(\text{popular and click})}{\Pr(\text{click})}
=\frac{0.10}{0.18}=\frac59\approx0.556 .
$$

Before the click only one article in five belonged to the popular group. Among clicked articles that group supplies over half. A single observation can change which explanation is most probable.

<!-- page -->

### 2.3 Distinguish an area, a height and an average

A **discrete** uncertain quantity assigns probability mass to individual values. A **continuous** quantity with a density assigns probability to intervals by area. Let $P$ be an uncertain rate and $p$ a possible value of that rate. We use $\Pr$ for the probability operation so we can reserve $P$ for the quantity itself.

A **probability density** $f(p)$ for $P$ is nonnegative with total area 1. For $0\le l<u\le1$,

$$
\Pr(l<P<u)=\int_l^u f(p)\,dp .
$$

The integral adds narrow strips of height $f(p)$ and width $dp$ as $p$ runs from $l$ to $u$. For a density, one point has width zero and hence probability zero. Including or excluding the ends leaves the area unchanged.

**Example.** Let $f(p)=2p$ on $[0,1]$ and zero outside. Its graph is a triangle of base 1 and height 2, so its area is $(1)(2)/2=1$. For $0\le t\le1$ the area up to $t$ is $t(2t)/2=t^2$. In particular,

$$
\Pr(0.5<P<0.8)=0.8^2-0.5^2=0.64-0.25=0.39.
$$

The height at 0.8 is 1.6. The probability of the exact value 0.8 is zero.

### Averages over possible rates

The **expectation** $E[g(P)]$ averages a function of $P$ using probability weights. Use a sum for distinct possibilities $p_j$ of mass $w_j$, or an integral for a density $f$.

$$
E[g(P)]=\sum_j w_j g(p_j)
\quad\text{or}\quad
E[g(P)]=\int_0^1 g(p) f(p)\,dp .
$$

The **mean** is $m=E[P]$. The **variance** is the average squared distance from that mean. Expanding the square and using $E[P]=m$ gives

$$
\operatorname{Var}(P)=E[P^2]-2mE[P]+m^2=E[P^2]-m^2.
$$

Its square root is the **standard deviation**. When we condition on data $x$, we write $E[P\mid x]$ and use the updated probability weights or density in the same formulas.

<!-- page -->

### 2.4 Read a maximum from logs and slopes

The **natural logarithm** $\ln t$ is the power to which $e\approx2.71828$ must be raised to give $t>0$. The exponential $\exp(s)=e^s$ reverses this operation. For positive $u,v$, the rule $e^r e^s=e^{r+s}$ gives

$$
\ln(uv)=\ln u+\ln v,\qquad \ln(u^r)=r\ln u.
$$

The log is strictly increasing. Thus comparing positive heights or their logs gives the same winner. A zero height can be given log score $-\infty$, below every finite score. An unbounded height needs separate attention.

A **derivative** $g'(t)$ gives the local slope of a function $g$. Average the change in height over a nonzero step $h$ and let the step approach zero.

$$
g'(t)=\lim_{h\to0}\frac{g(t+h)-g(t)}{h}.
$$

Changes add and scale, so slopes do too. Constants have slope zero. Chapter 15 showed that $(\ln t)'=1/t$ and $(t^2)'=2t$. For an inside function $u(t)$, the **chain rule** multiplies the outside slope evaluated at $u(t)$ by the inside slope $u'(t)$. In particular,

$$
\frac{d}{dp}\ln(1-p)=\frac{1}{1-p}(-1)=-\frac1{1-p}.
$$

On an interval where a function has a continuous positive derivative it increases. A negative derivative gives a decrease. A rise followed by a fall establishes a peak. Always check the endpoints too.

### Practice on the original record

For $0<p<1$, the log-likelihood of two clicks and three misses has slope

$$
\frac{d}{dp}[2\ln p+3\ln(1-p)]
=\frac2p-\frac3{1-p}
=\frac{2-2p-3p}{p(1-p)}
=\frac{2-5p}{p(1-p)} .
$$

The denominator is positive. The numerator changes sign from positive to negative at $p=2/5$. Both endpoints give zero likelihood. This proves the MLE we used on page 2. Soon an extra log term will move the peak.

<!-- page -->

### 2.5 Two calculus tools for densities

**Powers.** For $t>0$ and a real number $r$, use $t^r=e^{r\ln t}$. Recall from Chapter 9 that $(e^t)'=e^t$. We can see this by differentiating $\ln(e^t)=t$. The chain rule gives $(e^t)'/e^t=1$. Multiply by $e^t$ to get the result. Now differentiate the expression for $t^r$.

$$
\frac{d}{dt}t^r=e^{r\ln t}\frac{r}{t}=t^r\frac{r}{t}=rt^{r-1}.
$$

**Products.** If $u$ and $v$ change by $\Delta u$ and $\Delta v$ during a step $h$, the change in their product is

$$
(u+\Delta u)(v+\Delta v)-uv=u\Delta v+v\Delta u+\Delta u\Delta v.
$$

Divide by $h$. The first two terms approach $uv'$ and $vu'$. The last becomes $(\Delta u/h)\Delta v$, which approaches zero for differentiable functions. This gives the **product rule** $(uv)'=u'v+uv'$.

### From slope back to area

The **fundamental theorem of calculus** says that integrating a continuous slope gives the change in height. If $F'(p)=f(p)$, then

$$
\int_l^u f(p)\,dp=F(u)-F(l).
$$

For $r>-1$, $F(p)=p^{r+1}/(r+1)$ has derivative $p^r$ for $p>0$. As the lower limit approaches zero, $p^{r+1}$ approaches zero. Thus

$$
\int_0^1 p^r\,dp=\frac{1^{r+1}}{r+1}-0=\frac1{r+1}.
$$

When a curve grows without bound at an endpoint, this limiting procedure defines its area, if finite. For instance, $r=-1/2$ gives area 2 even though $1/\sqrt p$ becomes arbitrarily large near zero.

**Check Section 2.3.** With density $2p$, the mean is $\int_0^1 p(2p)\,dp=2/3$. The curve reaches its greatest height at 1. Already the average and the peak are different.

<!-- page -->

## 3. Intuition in plain English

### 3.1 A bag of hidden dials

Imagine 100 machines. Each has a hidden dial giving the chance of a light on each press. Given the dial, the presses are independent. Ninety machines have a dial set to $1/4$ and ten have it set to $3/4$. Pick one at random. You press its button once and see a light. Which setting would you guess?

A useful way to think about the problem is to repeat the whole experiment. Imagine 400 people, each picking independently from the same collection, with replacement. On average 360 get the low setting and 40 the high one. Each presses once. The following diagram gives **expected counts** over many repetitions of this experiment.

![Follow the two branches that produced a light. The low setting contributes 90 of the 120 expected lights.](figures/ch16-dials.svg)

Given a light, the chance of a high setting is $30/120=1/4$. The other three quarters come from low settings. The high setting is three times as good at producing a light, yet the low setting began nine times as common.

The **mode** of a discrete distribution is a value with the greatest probability. After seeing the light, the mode is the low setting. Choosing the mode of the posterior is called **maximum a posteriori estimation**, abbreviated **MAP**. The Latin phrase *a posteriori* here refers to what we conclude after seeing the evidence.

### Would you forecast another light at 25%?

The machine could still be either kind. Weight each setting's chance of another light by how likely that setting is now.

$$
\frac34\left(\frac14\right)+\frac14\left(\frac34\right)
=\frac3{16}+\frac3{16}=\frac38=0.375 .
$$

If the two kinds of wrong guess cost the same, the best guess about the dial is $1/4$. The chance of another light from this same machine is $3/8$. Both answers follow from the same group of 120 lights in the diagram.

<!-- page -->

### 3.2 Give the dial a continuous range

Suppose the dial can take any value between zero and one. Imagine starting with a long row of narrow bins, each covering the same small width of the dial. Put more machines in bins that you think are more plausible before a press. Now keep only the machines that produce the observed sequence of lights and dark presses.

For a bin near $p$, the share expected to survive is approximately the likelihood $L(p)$. Multiply the starting share by that survival fraction. Then divide by the total share that survived so the new shares sum to 1.

With enough machines and sufficiently narrow bins, a plot of the shares per unit width approaches a density curve. A **beta distribution** is a family of curves on the unit interval. The two numbers inside its name control its shape. For the article with two clicks and three misses, start with the blue curve below. We will derive both curves in Section 5.

![The blue prior favors lower rates. The orange line marks the best fit to the record alone. Multiplying the prior by the likelihood and normalizing gives the green posterior, with its peak at 3/11.](figures/ch16-update.svg)

The starting density peaks at $1/6\approx0.167$. The observed fraction is $2/5=0.4$. The updated peak sits at $3/11\approx0.273$. The shift toward larger rates reflects the clicks. The prior still influences the answer because we have only five impressions.

**How to read the peak.** For equal, very narrow bins, the tallest part of a smooth curve gives the most probability per unit of width. A wider bin elsewhere may contain more total probability. Always read probabilities from areas.

<!-- page -->

### 3.3 The peak, the balance point and the next visitor

Imagine cutting a shape from cardboard along the green curve and the horizontal axis. Assume the cardboard has uniform thickness and weight per unit of area.

- The **mode** is the horizontal position of the tallest part.
- The **mean** is where the cutout balances left to right on a narrow support.
- An **interval probability** is the fraction of the cardboard between two vertical cuts.

These questions can give very different information. A long tail on the right can pull the balance point to the right of the peak. In Figure 2 the peak is near 0.273, but the balance point is near 0.308.

### Which number goes into a prediction?

Return to the hidden machines. Suppose we could put a tag on every machine still in contention. A tag says how likely **that machine** is to light up on its next press. Press each surviving machine once more. The expected fraction of lights is the average of the tags, counting each survivor once.

For the article, the next impression plays the role of that extra press. A rate of 0.1 contributes less chance of a click than a rate of 0.8, even if the two rates receive the same weight. We average the rate using the updated weights. Section 5 proves that this gives the posterior mean.

| Decision | Quantity to use |
|:---|:---|
| Guess which of two machines we drew, with equal cost for either mistake | More probable machine |
| Locate the highest density per unit of click probability | Posterior mode on the $p$ scale |
| Predict a click on one more comparable impression | Posterior mean of the rate |
| Find the chance the rate exceeds 0.25 | Posterior area above 0.25 |

> **Check the setup.** A machine that changes its dial after each press requires a different model. The next-click calculation here assumes one shared rate for past and future impressions of this article.

<!-- page -->

## 4. Formal definitions

### 4.1 What is uncertain and what is assumed?

A **Bayesian model** specifies a distribution for an uncertain parameter and a distribution for the observations given that parameter. Write $\Theta$ (capital theta) for the uncertain parameter, $\theta$ for a possible value and $\mathcal T$ for the set of possible values. This chapter usually takes $\Theta=P$, the unknown click probability. The model describes uncertainty about a rate that may stay fixed throughout an experiment.

Write $X$ for the complete random record and $x$ for its observed value. The **prior** specifies weights on $\mathcal T$ before using $x$. For discrete choices write $\pi_j=\Pr(\Theta=\theta_j)$. For a continuous parameter write $\pi(\theta)$ for its prior density. Here $\pi$ is a name for a function or a weight. We will distinguish it from the circle constant in the Gaussian formula.

The **observation model** tells us how to generate $X$ for each proposed setting. Write $f(x\mid\theta)$ for the probability mass or density of the record. Keeping $x$ fixed, the likelihood is $L(\theta)=f(x\mid\theta)$.

### What “before” means

All probabilities can incorporate earlier information, such as an article's topic or results from similar past articles. For readability we leave this background out of the formulas. State it before looking at the outcomes to be analyzed. For example, a platform might group lessons by language and estimate prior shapes from a separate archive.

| Design decision | Running assumption |
|:---|:---|
| What shares a rate? | Impressions of the same article |
| What counts as a click? | Click within one minute |
| What is known before fitting? | Article group, planned number of impressions |
| How is the record collected? | Every click and miss is saved |
| What connects the trials? | One rate $P$, independent outcomes given $P$ |
| What will be forecast? | One more comparable impression |

Our numerical priors are teaching choices. A real deployment needs evidence that the archive and current articles are comparable. A changed audience can make yesterday's prior misleading.

<!-- page -->

### 4.2 Evidence and posterior probabilities

The **joint distribution** describes the parameter and observations together. For a discrete parameter its contribution at setting $j$ and data $x$ is $\pi_j L(\theta_j)$. This is the starting mass times the chance or density of seeing the data under that setting.

The **evidence**, also called the **marginal likelihood** or **prior predictive** mass or density of the record, averages the likelihood over the prior. Write it as $m(x)$. The **posterior** gives the conditional distribution of the parameter after seeing $x$.

| Parameter | Evidence $m(x)$ | Posterior mass or density |
|:---|:---|:---|
| Discrete | $\sum_j \pi_j L(\theta_j)$ | $\Pr(\Theta=\theta_j\mid x)=\dfrac{\pi_j L(\theta_j)}{m(x)}$ |
| Continuous | $\int_{\mathcal T}\pi(t)L(t)\,dt$ | $f(\theta\mid x)=\dfrac{\pi(\theta)L(\theta)}{m(x)}$ |

The letter $t$ is a **dummy variable**. It runs through all parameter values in the integral, leaving the proposed value $\theta$ free on the right. We use $\mid x$ as shorthand for conditioning on the record $X=x$. Assume the prior has total mass or area 1 and $0<m(x)<\infty$.

### What the denominator does

**Normalizing** means dividing by the total to obtain weights summing or integrating to 1. For the hidden dial, the two unnormalized weights after one light are $0.9(0.25)=0.225$ and $0.1(0.75)=0.075$. Their sum is $0.3$. Division gives $0.75$ and $0.25$.

For one fixed record $m(x)$ is the same under every candidate value of $\theta$ in the model. We write

$$
f(\theta\mid x)\ \propto\ L(\theta)\pi(\theta).
$$

The sign $\propto$ means “is proportional to.” Here the omitted positive multiplier is $1/m(x)$. We can drop it when locating the peak. We need it, or an equivalent normalization, to compute an area. When comparing different priors, their evidences can also differ.

<!-- page -->

### 4.3 Define a MAP estimate carefully

For a **discrete** parameter, any value with largest posterior mass is a MAP estimate. For a **continuous** parameter, choose a scale and a density on that scale. A MAP estimate is a value where this density attains its largest height.

The notation $\arg\max$ means the set of inputs achieving a function's greatest value. The symbol $\in$ means “belongs to.” On the chosen scale,

$$
\hat\theta_{\mathrm{MAP}}\in
\underset{\theta\in\mathcal T}{\arg\max}\ f(\theta\mid x)
=\underset{\theta\in\mathcal T}{\arg\max}\ L(\theta)\pi(\theta).
$$

Use posterior **mass** in the discrete case. For positive factors the equivalent log expression is

$$
\ln f(\theta\mid x)=\ln L(\theta)+\ln\pi(\theta)-\ln m(x).
$$

Taking the log preserves the ordering. Since $\ln m(x)$ is fixed during this search, maximize $\ln L(\theta)+\ln\pi(\theta)$. Where the prior is a positive constant over the whole allowed range, the MLE and MAP solutions coincide on that range.

### A convention for boundaries

Continuous probabilities depend on areas. Changing a density at one isolated point has no effect on those areas but could change which point is tallest. We use the smooth density specified inside the interval and extend it to a closed boundary by its finite one-sided limit when that limit exists.

- If a curve has a flat top, report all maximizers or specify a tie rule.
- If it grows without bound near an endpoint, we say there is **no attained finite density maximum**. Some software calls the singular endpoint a mode. We will describe that behavior explicitly.
- If an interval excludes its best limiting point, there may be no maximizer on that interval.

For continuous $P$, $\Pr(P=\hat p_{\mathrm{MAP}}\mid x)=0$, just as for any other specified point. The claim is about density **per unit of the chosen coordinate**. A change of coordinate can move the peak. We will calculate that change in Section 5.

<!-- page -->

### 4.4 A family of priors for probabilities

The notation $P\sim\operatorname{Beta}(a,b)$ means that $P$ follows a **beta distribution** with two positive **shape parameters** $a$ and $b$. Its density inside the unit interval is

$$
\pi(p)=\frac{p^{a-1}(1-p)^{b-1}}{\mathrm B(a,b)},\qquad
\mathrm B(a,b)=\int_0^1 t^{a-1}(1-t)^{b-1}\,dt .
$$

The **beta function** $\mathrm B(a,b)$ gives the area under the numerator. It is positive and finite. Near 0, the factor $(1-t)^{b-1}$ is bounded and $t^{a-1}$ has finite area because $a-1>-1$. Near 1, use $u=1-t$ and the same argument with $b-1>-1$. Away from the ends the product is continuous and bounded. Dividing by this area makes the density integrate to 1.

The shape parameters are **hyperparameters**, numbers setting the prior distribution of another parameter. Throughout our calculations we take them as given. They need not be integers.

| Shapes | Numerator | Shape of the curve |
|:---|:---|:---|
| $a=b=1$ | 1 | Flat on the unit interval |
| $a=2,\ b=1$ | $p$ | Rises toward 1 |
| $a=1,\ b=3$ | $(1-p)^2$ | Falls toward 0 |
| $a=b=2$ | $p(1-p)$ | Symmetric hill |
| $a=2,\ b=6$ | $p(1-p)^5$ | Hill nearer 0 |
| $a=b=1/2$ | $1/\sqrt{p(1-p)}$ | Unbounded at both ends |

### Normalize one by hand

For $\operatorname{Beta}(2,2)$ the area under $t(1-t)=t-t^2$ is

$$
\mathrm B(2,2)=\int_0^1 t\,dt-\int_0^1t^2\,dt
=\frac12-\frac13=\frac16 .
$$

The density is $6p(1-p)$. At $p=1/2$ it reaches $6(1/2)(1/2)=1.5$. This height above one is entirely consistent with total area one.

<!-- page -->

### 4.5 Summaries and predictions

A **point estimate** reports one number for the unknown parameter. Given data $x$, two such choices for a continuous rate are the posterior mode and the **posterior mean**

$$
\bar p_{\mathrm{post}}=E[P\mid x]=\int_0^1 p f(p\mid x)\,dp .
$$

We will use $\bar p_{\mathrm{post}}$ only for the updated mean. The sample average of past clicks is $\bar x=k/n$. These quantities can differ even when both are sensible estimates.

The **posterior variance** measures remaining uncertainty about the rate within this model.

$$
\operatorname{Var}(P\mid x)=
\int_0^1(p-\bar p_{\mathrm{post}})^2 f(p\mid x)\,dp.
$$

Now let $Y$ denote a new observation. The **posterior predictive distribution** describes $Y$ given the existing data. Average the distribution of $Y$ over the posterior for the parameter. If $Y$ is binary,

$$
\Pr(Y=1\mid x)
=\int_0^1\Pr(Y=1\mid P=p,x)f(p\mid x)\,dp .
$$

When $Y$ is one more conditionally independent click at the same rate, the chance inside the integral equals $p$. The integral is then precisely $\bar p_{\mathrm{post}}$. Section 5 will also consider two future clicks, where the average of a square matters.

### Keep the sources of variation separate

| Quantity | What varies? |
|:---|:---|
| Likelihood $L(p)$ | Proposed rate, with this record fixed |
| Sampling distribution of $K/n$ at $p$ | Data from repeated samples at a fixed rate |
| Posterior $f(p\mid x)$ | Plausible rates given the fixed record |
| Predictive distribution of $Y$ | Next outcome given the fixed record |

A site can have many observations and know its rate almost exactly, yet still be uncertain about a single visitor. If the rate is known to be 0.5, the uncertainty about the parameter has vanished. The next visitor is equally likely to click or miss.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 From Bayes' theorem to posterior odds

Suppose there are $J$ possible settings $\theta_1,\ldots,\theta_J$ and the record is discrete. Write $H_j$ for the event that setting $j$ is the true one, $\pi_j=\Pr(H_j)$ and $L_j=\Pr(X=x\mid H_j)$. Assume each listed setting has positive prior mass. Exactly one setting applies. The joint probability of the record and setting $j$ is $L_j\pi_j$. Add over all settings to obtain $m(x)=\sum_{i=1}^J L_i\pi_i$.

With $m(x)>0$, the definition of conditional probability gives

$$
\Pr(H_j\mid X=x)
=\frac{\Pr(H_j,X=x)}{\Pr(X=x)}
=\frac{L_j\pi_j}{\sum_{i=1}^J L_i\pi_i}.
$$

To compare settings $j$ and $h$, take the ratio of their probabilities. This ratio is called the **odds** of $j$ against $h$. For $L_h>0$,

$$
\begin{aligned}
\frac{\Pr(H_j\mid x)}{\Pr(H_h\mid x)}
&=\frac{L_j\pi_j/m(x)}{L_h\pi_h/m(x)}\\
&=\frac{L_j\pi_j}{L_h\pi_h}
=\frac{L_j}{L_h}\frac{\pi_j}{\pi_h}.
\end{aligned}
$$

In words, **posterior odds equal likelihood ratio times prior odds**. The evidence cancels.

For the high dial against the low dial in Section 3.1, the prior odds are $0.1/0.9=1/9$. A light multiplies them by $0.75/0.25=3$, giving posterior odds $1/3$. With just two possibilities and posterior probability $r$ for high, the odds are $r/(1-r)$. Solve $r/(1-r)=1/3$ to get $3r=1-r$, then $4r=1$, then $r=1/4$.

What would two more lights do? Conditional independence at a fixed setting means each supplies another factor 3. The odds become $(1/3)(3)(3)=3$. Now $r=3(1-r)$ gives $4r=3$ and $r=3/4$. The MAP setting has changed.

<!-- page -->

### 5.2 Obtain the continuous posterior from interval probabilities

For a continuous rate $P$, the joint probability of any one exact rate and a discrete record is zero. Instead start with an interval $I$ of rates. By the rule of total probability, integrate the likelihood $L(p)=\Pr(X=x\mid P=p)$ weighted by the original prior density over $I$.

$$
\Pr(P\in I,\ X=x)=\int_I L(p)\pi(p)\,dp .
$$

Taking $I=[0,1]$ gives the total probability of the record,

$$
m(x)=\Pr(X=x)=\int_0^1 L(t)\pi(t)\,dt .
$$

For $m(x)>0$ divide the first probability by the second. Since the denominator does not depend on the variable $p$, bring it inside the integral.

$$
\begin{aligned}
\Pr(P\in I\mid X=x)
&=\frac{\Pr(P\in I,X=x)}{\Pr(X=x)}\\
&=\frac{\int_I L(p)\pi(p)\,dp}{m(x)}
=\int_I\frac{L(p)\pi(p)}{m(x)}\,dp .
\end{aligned}
$$

The function inside produces the right probabilities for every interval. It is therefore a posterior density. Its total area is $m(x)/m(x)=1$.

### What if the observation is also continuous?

Let $X$ be a measured value with a density. For a continuous parameter, multiply the conditional measurement density by the prior density to obtain the joint density $f(x,\theta)=f(x\mid\theta)\pi(\theta)$. Integrating over $\theta$ removes that variable and gives the marginal measurement density $m(x)$. The conditional density rule from Chapter 10 now gives

$$
f(\theta\mid x)=\frac{f(x,\theta)}{m(x)}
=\frac{f(x\mid\theta)\pi(\theta)}{m(x)} .
$$

This is the same calculation with density heights for the observations. The resulting posterior still gives **areas** for intervals of the parameter. We will use this form when we estimate a camera's unknown average error from continuous measurements.

<!-- page -->

### 5.3 Multiply the beta prior by the click likelihood

Suppose $P\sim\operatorname{Beta}(a,b)$ with $a,b>0$. Conditional on $P=p$, take $n$ independent impressions with the same rate. Observe an ordered list $x$ with $k$ clicks and $n-k$ misses. Start with the two factors, gather powers of each base and add the exponents.

$$
\begin{aligned}
L(p)\pi(p)
&=p^k(1-p)^{n-k}\frac{p^{a-1}(1-p)^{b-1}}{\mathrm B(a,b)}\\
&=\frac{p^{k+a-1}(1-p)^{n-k+b-1}}{\mathrm B(a,b)}\\
&=\frac{p^{A-1}(1-p)^{B-1}}{\mathrm B(a,b)},
\end{aligned}
$$

where $A=a+k$ and $B=b+n-k$. The plain letter $B$ is the second updated shape. The upright function $\mathrm B(\cdot,\cdot)$ computes an area. Integrate to find the evidence.

$$
m(x)=\frac{\int_0^1 t^{A-1}(1-t)^{B-1}\,dt}{\mathrm B(a,b)}
=\frac{\mathrm B(A,B)}{\mathrm B(a,b)} .
$$

Now divide the product by $m(x)$. The starting normalizer cancels.

$$
\begin{aligned}
f(p\mid x)
&=\frac{p^{A-1}(1-p)^{B-1}}{\mathrm B(a,b)}
   \frac{\mathrm B(a,b)}{\mathrm B(A,B)}\\
&=\frac{p^{A-1}(1-p)^{B-1}}{\mathrm B(A,B)}.
\end{aligned}
$$

Recognize another beta density. We have shown

$$
\boxed{P\mid x\sim\operatorname{Beta}(a+k,\ b+n-k).}
$$

A prior family is **conjugate** for a likelihood if the posterior remains in the same family after updating. Here a click increases the first shape by one and a miss increases the second by one. This lets us store an entire updated distribution in two numbers.

<!-- page -->

### 5.4 Compute beta areas from two identities

We need to evaluate beta functions to calculate probabilities and averages. Start with any $a,b>0$. The first identity splits the original integrand using $1=t+(1-t)$.

$$
\begin{aligned}
\mathrm B(a,b)
&=\int_0^1 t^{a-1}(1-t)^{b-1}[t+(1-t)]\,dt\\
&=\int_0^1 t^a(1-t)^{b-1}\,dt
+\int_0^1 t^{a-1}(1-t)^b\,dt\\
&=\mathrm B(a+1,b)+\mathrm B(a,b+1).
\end{aligned}
$$

For the second identity, let $g(t)=t^a(1-t)^b$. The product rule and the minus sign from differentiating $1-t$ give

$$
g'(t)=a t^{a-1}(1-t)^b-b t^a(1-t)^{b-1}.
$$

Because $a,b>0$, $g$ tends to zero at each endpoint. Integrate the derivative from 0 to 1, taking limits from inside if needed. Both integrals are finite by Section 4.4.

$$
\begin{aligned}
0&=g(1)-g(0)=\int_0^1 g'(t)\,dt\\
&=a\,\mathrm B(a,b+1)-b\,\mathrm B(a+1,b).
\end{aligned}
$$

Write $U=\mathrm B(a+1,b)$ and $V=\mathrm B(a,b+1)$. We now know $U+V=\mathrm B(a,b)$ and $aV=bU$. Substitute $V=\mathrm B(a,b)-U$.

$$
a\mathrm B(a,b)-aU=bU
\quad\Longrightarrow\quad
a\mathrm B(a,b)=(a+b)U.
$$

Divide by $a+b$ for $U$, then subtract $U$ from $\mathrm B(a,b)$ for $V$.

$$
\boxed{\begin{aligned}
\mathrm B(a+1,b)&=\frac{a}{a+b}\mathrm B(a,b),\\
\mathrm B(a,b+1)&=\frac{b}{a+b}\mathrm B(a,b).
\end{aligned}}
$$

These identities work for positive real shapes, including fractions. Each tells us exactly how the area changes when one shape increases by one.

<!-- page -->

### 5.5 A hand calculation of the evidence

For a positive integer $b$, replace $t$ by $1-u$ in $\mathrm B(1,b)$. As $t$ rises from 0 to 1, $u$ falls from 1 to 0. The change $dt=-du$ reverses the limits.

$$
\mathrm B(1,b)=\int_0^1(1-t)^{b-1}\,dt
=\int_0^1 u^{b-1}\,du=\frac1b.
$$

With $b$ fixed, increase the first shape from 1 to the integer $a$, using the first identity of Section 5.4 at each step. For $a\ge2$,

$$
\begin{aligned}
\mathrm B(a,b)
&=\frac1b\frac1{b+1}\frac2{b+2}\cdots\frac{a-1}{b+a-1}\\
&=\frac{(a-1)!}{b(b+1)\cdots(b+a-1)}
=\frac{(a-1)!(b-1)!}{(a+b-1)!}.
\end{aligned}
$$

In the product, include one factor $j/(b+j)$ for each $j=1,\ldots,a-1$. The factorial $r!$ multiplies the integers 1 through $r$, with $0!=1$. The final formula also works when $a=1$.

### Use the article data

Choose $a=2,b=6$. With two clicks and three misses, $A=2+2=4$ and $B=6+3=9$. Apply the recurrence directly.

$$
\begin{aligned}
\mathrm B(2,6)&=\frac16\frac17=\frac1{42},\\
\mathrm B(4,9)&=\frac19\frac1{10}\frac2{11}\frac3{12}
=\frac6{11{,}880}=\frac1{1{,}980},\\
m(x)&=\frac{1/1{,}980}{1/42}=\frac{42}{1{,}980}=\frac7{330}.
\end{aligned}
$$

Before seeing the article, this model gave its particular ordered record probability $7/330\approx0.02121$. There are $\binom52=5(4)/2=10$ orders with two clicks. If only the count is recorded, the evidence is $10(7/330)=7/33$. The likelihood also gains the factor 10, so the posterior is identical.

<!-- page -->

### 5.6 Derive the interior MAP estimate

For updated shapes $A>1$ and $B>1$, the posterior is zero at both endpoints and positive inside. Drop the constant $-\ln\mathrm B(A,B)$ from its logarithm and call the remaining function $h(p)$.

$$
h(p)=(A-1)\ln p+(B-1)\ln(1-p).
$$

Differentiate with respect to $p$, using the chain rule from Section 2.4.

$$
\begin{aligned}
h'(p)&=\frac{A-1}{p}-\frac{B-1}{1-p}\\
&=\frac{(A-1)(1-p)-(B-1)p}{p(1-p)}\\
&=\frac{A-1-(A-1)p-(B-1)p}{p(1-p)}\\
&=\frac{A-1-(A+B-2)p}{p(1-p)} .
\end{aligned}
$$

Inside the interval the denominator is positive. Set the numerator to zero and solve for $p$.

$$
A-1=(A+B-2)p
\quad\Longrightarrow\quad
p=\frac{A-1}{A+B-2}.
$$

Here $A+B-2=(A-1)+(B-1)>A-1>0$, so the candidate lies strictly between 0 and 1. The numerator of the slope is positive to its left and negative to its right. This is the unique global maximum.

Finally $A+B-2=a+k+b+n-k-2=a+b+n-2$. Substitute the counts.

$$
\boxed{\hat p_{\mathrm{MAP}}=\frac{A-1}{A+B-2}
=\frac{a+k-1}{a+b+n-2}.}
$$

**Check the three markers in Figure 2.** Before observing clicks, the same derivation gives prior mode $(2-1)/(2+6-2)=1/6$. The observed likelihood peaks at $2/5$. The updated density $1{,}980p^3(1-p)^8$ peaks at $(4-1)/(4+9-2)=3/11$.

The subtractions by one come from the two exponents in the beta density. The next section explains why the formula can fail if either exponent is zero or negative.

<!-- page -->

### 5.7 Classify boundary cases before dividing

Write the posterior shape as $p^{A-1}(1-p)^{B-1}$ times a positive constant. Look at each factor as the rate approaches an endpoint.

**Left boundary.** As $p$ decreases toward 0, $(1-p)^{B-1}$ approaches 1. The other factor $p^{A-1}$ approaches 0 for $A>1$, equals 1 for $A=1$ and grows without bound for $0<A<1$.

**Right boundary.** As $p$ increases toward 1, $p^{A-1}$ approaches 1. The factor $(1-p)^{B-1}$ now determines the behavior in the same way using $B$.

| Updated shapes | Density on the unit interval | MAP with our convention |
|:---|:---|:---|
| $A>1,\ B>1$ | Rises and then falls | $(A-1)/(A+B-2)$ |
| $A=1,\ B>1$ | Decreases as $p$ rises | 0 |
| $A>1,\ B=1$ | Increases as $p$ rises | 1 |
| $A=B=1$ | Constant | Every $p\in[0,1]$ |
| $A<1$ or $B<1$ | Unbounded at one or both ends | No finite maximum |

In the middle rows with one shape equal to 1, only one positive power remains. Its direction of change proves the endpoint result. With both shapes equal to 1, the shortcut formula would divide zero by zero.

### A zero slope can locate a valley

Take $A=B=1/2$. The density is proportional to $1/\sqrt{p(1-p)}$. Since

$$
p(1-p)=\frac14-(p-1/2)^2,
$$

the denominator is largest at $p=1/2$. The density is **smallest** there and grows without bound at both ends. Substituting into the interior shortcut gives $(-1/2)/(-1)=1/2$, exactly the wrong point.

> **Safe order.** Compute $A$ and $B$ first. Inspect the shape conditions, then choose the applicable rule. A finite probability distribution can have a density with no finite peak.

<!-- page -->

### 5.8 Derive the posterior mean and variance

For $P\mid x\sim\operatorname{Beta}(A,B)$ with $A,B>0$, multiplying the density by $p$ raises the first exponent by one. Using the first identity in Section 5.4,

$$
\begin{aligned}
E[P\mid x]
&=\int_0^1 p\,\frac{p^{A-1}(1-p)^{B-1}}{\mathrm B(A,B)}\,dp\\
&=\frac{\mathrm B(A+1,B)}{\mathrm B(A,B)}
=\frac{A}{A+B}.
\end{aligned}
$$

For the second moment $E[P^2\mid x]$, raise that exponent by two. Insert the intermediate area $\mathrm B(A+1,B)$ and cancel.

$$
\begin{aligned}
E[P^2\mid x]
&=\frac{\mathrm B(A+2,B)}{\mathrm B(A,B)}\\
&=\frac{\mathrm B(A+2,B)}{\mathrm B(A+1,B)}
 \frac{\mathrm B(A+1,B)}{\mathrm B(A,B)}\\
&=\frac{A+1}{A+B+1}\frac A{A+B}.
\end{aligned}
$$

Let $S=A+B$ for the next few lines. Subtract the square of the mean and use a common denominator.

$$
\begin{aligned}
\operatorname{Var}(P\mid x)
&=\frac{A(A+1)}{S(S+1)}-\frac{A^2}{S^2}\\
&=\frac{A(A+1)S-A^2(S+1)}{S^2(S+1)}\\
&=\frac{A^2S+AS-A^2S-A^2}{S^2(S+1)}\\
&=\frac{A(S-A)}{S^2(S+1)}
=\frac{AB}{(A+B)^2(A+B+1)} .
\end{aligned}
$$

These formulas apply even to unbounded beta densities. For our article, the mean is $4/(4+9)=4/13\approx0.30769$. The variance is $36/(13^2\cdot14)=18/1183\approx0.01522$. Its square root is about 0.12335, or 12.34 percentage points. The peak at $3/11\approx0.27273$ alone would not communicate that spread.

<!-- page -->

### 5.9 How much influence does the prior have?

Assume $a,b>1$ so that the prior and posterior peaks are interior. Let $p_0=(a-1)/(a+b-2)$ be the prior mode and $w=a+b-2$ its weight in the MAP calculation. With $n>0$, put $\bar x=k/n$. Then $a-1=wp_0$ and $k=n\bar x$, so

$$
\begin{aligned}
\hat p_{\mathrm{MAP}}
&=\frac{(a-1)+k}{(a+b-2)+n}
=\frac{wp_0+n\bar x}{w+n}\\
&=\frac{w}{w+n}p_0+\frac{n}{w+n}\bar x.
\end{aligned}
$$

The coefficients are nonnegative and sum to 1. Thus the MAP lies between the prior mode and the sample rate. Moving an estimate toward a reference value is called **shrinkage**. Subtract $\bar x$ to see the size and direction of the movement.

$$
\hat p_{\mathrm{MAP}}-\bar x
=\frac{wp_0+n\bar x-(w+n)\bar x}{w+n}
=\frac{w}{w+n}(p_0-\bar x).
$$

At $n=w$ the two inputs receive equal weight. If the prior stays fixed, $w/(w+n)$ approaches zero as $n$ increases.

### The mean uses a different pair of weights

Put $s=a+b$ and $m_0=a/s$. Then $a=sm_0$. The formula from Section 5.8 becomes

$$
\bar p_{\mathrm{post}}=\frac{a+k}{a+b+n}
=\frac{s}{s+n}m_0+\frac{n}{s+n}\bar x .
$$

For the example $\operatorname{Beta}(2,6)$ prior and $k=2,n=5$,

| Summary | Reference | Prior weight | Updated answer |
|:---|---:|---:|---:|
| Mode | $1/6$ | $6$ | $(1+2)/(6+5)=3/11$ |
| Mean | $1/4$ | $8$ | $(2+2)/(8+5)=4/13$ |

Numbers that act like extra counts in an estimating formula are sometimes called **pseudocounts**. Always specify the formula. The mode uses $a-1,b-1$. The mean uses $a,b$. Neither pair represents newly observed visitors.

<!-- page -->

### 5.10 Choose prior shapes and test their influence

Start with a target mode $p_0$ between zero and one and a positive weight $w$. Solve the equations from the preceding page in reverse.

$$
a-1=wp_0,\qquad b-1=w-(a-1)=w(1-p_0).
$$

Thus $a=1+wp_0$ and $b=1+w(1-p_0)$. Choosing $p_0=1/6$ and $w=6$ gives $a=2,b=6$. Keeping that mode but taking $w=30$ gives $a=6,b=26$.

![Each dot or square uses a possible integer count with 40% clicks. The curves join the points to show how the MAP changes as more impressions carry the same observed fraction.](figures/ch16-strength.svg)

At five impressions, the two MAP estimates are $(1+2)/(6+5)=3/11$ and $(5+2)/(30+5)=7/35=0.2$. At 100, they are $41/106\approx0.3868$ and $45/130\approx0.3462$. A stronger prior keeps the fit nearer its starting mode. Both move toward the common sample rate.

**Specify the quantity you actually know.** These priors have different means, $2/8=0.25$ and $6/32=0.1875$. To hold a mean $m_0$ fixed instead, choose the total $s>0$ and use $a=sm_0,\ b=s(1-m_0)$. Section 5.8 gives prior variance $m_0(1-m_0)/(s+1)$ after dividing $ab$ by $s^2(s+1)$. Larger $s$ at a fixed mean gives less spread.

<!-- page -->

### 5.11 Update in batches without counting anything twice

Suppose an article has the same unknown click probability across two periods. Let $(k_1,n_1)$ and $(k_2,n_2)$ record the clicks and impressions from each period. Assume the two batches are independent conditional on $P$.

**First batch.** Apply Section 5.3 to the prior $\operatorname{Beta}(a,b)$. The updated shapes are $a_1=a+k_1$ and $b_1=b+n_1-k_1$.

**Second batch.** Use the full first posterior as the new prior. Add only the second batch's counts.

$$
\begin{aligned}
a_2&=a_1+k_2=a+k_1+k_2,\\
b_2&=b_1+n_2-k_2\\
&=b+n_1-k_1+n_2-k_2\\
&=b+(n_1+n_2)-(k_1+k_2).
\end{aligned}
$$

These are exactly the shapes from updating once with the combined counts. They also give the same answer if the batches change order.

### Keep more than the fitted rate

Suppose two analysts send an updated mean of 0.25. One analyst holds $\operatorname{Beta}(2,6)$, the other $\operatorname{Beta}(20,60)$. A new click leads to different forecasts.

| Previous distribution | Updated distribution | New mean |
|:---|:---|---:|
| $\operatorname{Beta}(2,6)$ | $\operatorname{Beta}(3,6)$ | $3/9\approx0.3333$ |
| $\operatorname{Beta}(20,60)$ | $\operatorname{Beta}(21,60)$ | $21/81\approx0.2593$ |

A lone point estimate discarded how much information lay behind it.

### A tempting shortcut

Let $L_1$ and $L_2$ be the two likelihoods. Multiplying two posteriors each built separately from the same original prior yields a curve proportional to $[L_1\pi][L_2\pi]=L_1L_2\pi^2$. That uses the prior twice. Sequential updating yields $L_2[L_1\pi]=L_1L_2\pi$, as required. This also explains why reusing the current data to choose the prior can overstate the evidence.

<!-- page -->

### 5.12 Forecast one click and then two

Let $Y_1$ and $Y_2$ be the next two outcomes, each a Bernoulli trial. Conditional on the same $P=p$, assume they are independent of each other and of the observed record $x$. The posterior is $\operatorname{Beta}(A,B)$. Use $S=A+B$ again.

For one visitor, the only factor inside the predictive average is $p$. For two clicks together, conditional independence gives $p\cdot p=p^2$. Average using Section 5.8.

$$
\begin{aligned}
\Pr(Y_1=1\mid x)&=E[P\mid x]=\frac{A}{S},\\
\Pr(Y_1=1,Y_2=1\mid x)
&=E[P^2\mid x]=\frac{A(A+1)}{S(S+1)}.
\end{aligned}
$$

Why can't we just square $A/S$? Subtract the proposed shortcut from the correct answer.

$$
\begin{aligned}
&E[P^2\mid x]-(E[P\mid x])^2\\
&\qquad=\operatorname{Var}(P\mid x)=\frac{AB}{S^2(S+1)}>0.
\end{aligned}
$$

Knowing that the first visitor clicked tells us something about the shared rate and therefore about the second visitor. The two trials are independent **given** $P$. After we average over the same uncertain $P$, they are positively associated.

### Check by updating after one click

Under $\operatorname{Beta}(4,9)$, the first click has chance $4/13$. If it happens, the posterior becomes $\operatorname{Beta}(5,9)$ and the next click has chance $5/14$. Multiply along the path.

$$
\Pr(\text{both click}\mid x)
=\frac4{13}\frac5{14}=\frac{10}{91}\approx0.10989.
$$

Squaring the original chance gives $16/169\approx0.09467$. Their difference is $18/1183\approx0.01522$, precisely the posterior variance.

If each new trial drew its own independent rate from the same distribution, seeing the first outcome would give no information about the second rate. In that different model, multiplying the two marginal chances would be correct.

<!-- page -->

### 5.13 Predict the number of future clicks

Suppose we want the probability of exactly $j$ clicks in the next $r$ impressions, where $0\le j\le r$ and $r$ is fixed. Write $C$ for this future count. Given $P=p$, each order with $j$ clicks has probability $p^j(1-p)^{r-j}$. There are $\binom rj=r!/[j!(r-j)!]$ such orders. Average over the posterior.

$$
\begin{aligned}
\Pr(C=j\mid x)
&=\int_0^1 \binom rj p^j(1-p)^{r-j}
  \frac{p^{A-1}(1-p)^{B-1}}{\mathrm B(A,B)}\,dp\\
&=\frac{\binom rj}{\mathrm B(A,B)}
  \int_0^1 p^{A+j-1}(1-p)^{B+r-j-1}\,dp\\
&=\binom rj\frac{\mathrm B(A+j,B+r-j)}{\mathrm B(A,B)} .
\end{aligned}
$$

This distribution is called the **beta-binomial**. It is a binomial count averaged over a beta-distributed rate. To get the prior predictive count before collecting any data, replace $A,B$ by $a,b$.

### Two future impressions for the article

For $A=4,B=9$, follow the possible paths. After one miss, the new shapes are 4 and 10. After a click they are 5 and 9. Both give total shape 14.

| Clicks | Orders | Probability given the current record |
|---:|:---:|:---|
| 0 | 00 | $(9/13)(10/14)=90/182$ |
| 1 | 01 or 10 | $(9/13)(4/14)+(4/13)(9/14)=72/182$ |
| 2 | 11 | $(4/13)(5/14)=20/182$ |

The numerators add to $90+72+20=182$, so the probabilities sum to one. Their weighted average count is

$$
0\frac{90}{182}+1\frac{72}{182}+2\frac{20}{182}
=\frac{112}{182}=\frac8{13}.
$$

The two indicators each have mean $4/13$. Means add even without independence, giving the same answer $2(4/13)=8/13$.

<!-- page -->

### 5.14 Choose an estimate by the cost of a mistake

A **loss function** assigns a numerical cost to a decision and its outcome. A **Bayes decision** minimizes the posterior average of that cost. A different cost can lead to a different decision even with identical data.

**Guess a discrete setting.** Charge 0 for a correct guess and 1 for any mistake. The average loss of choosing setting $j$ is

$$
0\Pr(H_j\mid x)+1[1-\Pr(H_j\mid x)]=1-\Pr(H_j\mid x).
$$

The largest posterior mass gives the smallest loss. This is the discrete MAP rule. With a continuous density, an exact guess has probability zero, so this same exact-match loss is 1 for every guess.

**Estimate a continuous rate.** Let $d$ be the number we report. Charge $(P-d)^2$ and write $m=E[P\mid x]$. Add and subtract $m$.

$$
\begin{aligned}
E[(P-d)^2\mid x]
&=E[((P-m)+(m-d))^2\mid x]\\
&=E[(P-m)^2\mid x]+2(m-d)E[P-m\mid x]\\
&\quad+(m-d)^2\\
&=\operatorname{Var}(P\mid x)+(m-d)^2.
\end{aligned}
$$

The cross term vanishes because $E[P-m\mid x]=m-m=0$. The variance term stays fixed as $d$ changes. The remaining square has its unique minimum at $d=m$. Thus **squared error selects the posterior mean**.

**Predict a binary outcome.** Charge $(Y-d)^2$ for a forecast $d$ of a future click $Y$. Since $Y^2=Y$ and $E[Y\mid x]=m$,

$$
\begin{aligned}
E[(Y-d)^2\mid x]
&=m-2dm+d^2\\
&=m-m^2+(d^2-2dm+m^2)\\
&=m(1-m)+(d-m)^2 .
\end{aligned}
$$

Again choose $d=m$. The unavoidable part is now $m(1-m)$, the variance of a binary outcome, in place of the posterior variance of the rate. Our mini project will measure this predictive loss.

<!-- page -->

### 5.15 What does the continuous mode tell us?

Suppose we are rewarded for estimating a rate within a tolerance $\delta>0$. A report $d$ succeeds when $|P-d|\le\delta$. Its success probability is

$$
\Pr(|P-d|\le\delta\mid x)
=\int_{\max(0,d-\delta)}^{\min(1,d+\delta)} f(p\mid x)\,dp .
$$

The endpoints keep the interval inside $[0,1]$. For a fixed interior $d$ and sufficiently small $\delta$, the full width is $2\delta$. Divide by the width to obtain the average height of the density over the interval. For a continuous density at $d$,

$$
\lim_{\delta\to0^+}
\frac{1}{2\delta}\int_{d-\delta}^{d+\delta} f(p\mid x)\,dp
=f(d\mid x).
$$

The notation $\delta\to0^+$ means that $\delta$ approaches zero through positive values. The equality holds because on a sufficiently short interval all heights can be made as close as we wish to the height at $d$.

So the mode indicates where very small, equal-width intervals have the highest local concentration. For a specified nonzero tolerance, compare **interval areas** directly.

### Check a boundary example

The density $f(p)=2p$ on $[0,1]$ has mode 1. Take tolerance $\delta=0.1$. A report of 1 covers only $[0.9,1]$ inside the parameter space. A report of 0.9 covers $[0.8,1]$. Since the area up to $t$ is $t^2$,

$$
\begin{aligned}
\Pr(|P-1|\le0.1)&=1-0.9^2=1-0.81=0.19,\\
\Pr(|P-0.9|\le0.1)&=1-0.8^2=1-0.64=0.36.
\end{aligned}
$$

A report slightly below the mode captures almost twice as much probability. The choice of error tolerance has units, too. A tolerance of 0.1 on the probability scale means ten percentage points. A tolerance on another scale generally defines a different set of acceptable answers.

<!-- page -->

### 5.16 Express the same uncertainty in log odds

For $0<p<1$, the **odds** of a click against a miss are $p/(1-p)$. The **log odds**, also called the **logit**, are $z=\ln[p/(1-p)]$. This maps the open probability interval onto the whole real line. To reverse it, exponentiate and solve for $p$.

$$
e^z=\frac p{1-p}
\ \Longrightarrow\ e^z-pe^z=p
\ \Longrightarrow\ e^z=p(1+e^z)
\ \Longrightarrow\ p(z)=\frac{e^z}{1+e^z}.
$$

To find how a small width changes, first differentiate $z=\ln p-\ln(1-p)$.

$$
\frac{dz}{dp}=\frac1p+\frac1{1-p}
=\frac{1-p+p}{p(1-p)}=\frac1{p(1-p)}>0.
$$

The log odds increase strictly with $p$. Composing the transformations gives $z(p(z))=z$. Applying the chain rule gives $(dz/dp)(dp/dz)=1$. Divide by $dz/dp$ to obtain $dp/dz=p(1-p)$ at $p=p(z)$.

### Preserve probability while the axis stretches

Call the transformed uncertain quantity $Z=\ln[P/(1-P)]$. Its **cumulative distribution function** is the probability $F_Z(z)=\Pr(Z\le z\mid x)$. Label the posterior density on the original scale $f_P$. Because the transformation increases,

$$
F_Z(z)=\Pr(P\le p(z)\mid x)=\int_0^{p(z)}f_P(t)\,dt.
$$

Differentiate the area using the fundamental theorem and then the chain rule for the changing upper limit.

$$
f_Z(z)=F_Z'(z)=f_P(p(z))\frac{dp}{dz}=f_P(p)\,p(1-p).
$$

The factor $dp/dz$ converts a small width in $z$ into the corresponding width in $p$. Near $p=0.5$ the factor is 0.25, while near $p=0.1$ it is 0.09. Equal widths on the new axis cover unequal widths on the old one. This change in width explains the adjustment to the density heights.

<!-- page -->

### 5.17 Locate both density peaks

For a beta posterior $\operatorname{Beta}(A,B)$ multiply the old density by the width factor from Section 5.16.

$$
f_Z(z)=\frac{p^{A-1}(1-p)^{B-1}}{\mathrm B(A,B)}p(1-p)
=\frac{p^A(1-p)^B}{\mathrm B(A,B)},\qquad p=p(z).
$$

Since $z$ and $p$ correspond one to one, maximize this new height by varying $p$. Its log has derivative with respect to $p$ given by

$$
\frac A p-\frac B{1-p}
=\frac{A(1-p)-Bp}{p(1-p)}
=\frac{A-(A+B)p}{p(1-p)} .
$$

The sign changes from positive to negative at $p=A/(A+B)$. Its odds are $[A/(A+B)]/[B/(A+B)]=A/B$. The mode on the log odds scale is therefore $\hat z=\ln(A/B)$.

![These are two views of one distribution. The left peak is at 3/11. The right peak is at log odds ln(4/9), corresponding to a probability of 4/13. Each vertical axis measures density in its own units.](figures/ch16-coordinates.svg)

Here the transformed mode happens to map back to the original mean. This equality comes from the beta powers and this particular transformation. Probabilities of corresponding events always agree, for example $\Pr(P\le1/2\mid x)=\Pr(Z\le0\mid x)$.

In Chapter 15 the MLE survived a one-to-one relabeling. The likelihood only evaluates the data at a proposed parameter. A posterior **density** also measures probability per unit of the parameter, which changes when we stretch its axis.

<!-- page -->

### 5.18 A Gaussian model for an unknown offset

A camera reports signed errors $x_1,\ldots,x_n$ in pixels. A positive error means the measured position lies to the right of the true one. Let $\mu$ be the unknown **offset**, the mean error. Given $\mu$, the errors are independent Gaussian observations of mean $\mu$ and known variance $\sigma^2>0$.

Our prior for the offset is Gaussian with center $m_0$ and variance $\tau^2>0$. Write $\mathcal N(m,v)$ for a Gaussian with mean $m$ and variance $v$. In this calculation a bare $\pi$ in a Gaussian constant is the circle constant. Label the prior density $g_0$.

$$
g_0(\mu)=\frac1{\sqrt{2\pi\tau^2}}
\exp\left(-\frac{(\mu-m_0)^2}{2\tau^2}\right).
$$

Multiplying the $n$ measurement densities gives the likelihood

$$
L(\mu)=\left(\frac1{\sqrt{2\pi\sigma^2}}\right)^n
\exp\left(-\frac{\sum_i(x_i-\mu)^2}{2\sigma^2}\right).
$$

To combine the two, put $\bar x=\sum_i x_i/n$ and split the sum of squared deviations. Add and subtract the sample mean inside each square.

$$
\begin{aligned}
\sum_i(x_i-\mu)^2
&=\sum_i[(x_i-\bar x)+(\bar x-\mu)]^2\\
&=\sum_i(x_i-\bar x)^2+2(\bar x-\mu)\sum_i(x_i-\bar x)\\
&\quad+n(\bar x-\mu)^2.
\end{aligned}
$$

The middle sum is $\sum_i x_i-n\bar x=0$. The first term has no $\mu$. Multiply $L(\mu)$ by $g_0(\mu)$, add the exponents and remove all positive factors that stay constant as $\mu$ varies.

$$
f(\mu\mid x)\propto
\exp\left[-\frac12\left\{
\frac{n}{\sigma^2}(\mu-\bar x)^2+
\frac1{\tau^2}(\mu-m_0)^2\right\}\right].
$$

One square pulls the offset toward the data average. The other pulls it toward the prior center. The coefficients determine how far the estimate moves.

<!-- page -->

### 5.19 Complete the square to get the full posterior

A **precision** is the reciprocal of a positive variance. Write $u=n/\sigma^2$ for the precision of the sample mean, whose variance given $\mu$ is $\sigma^2/n$. Write $v=1/\tau^2$ for the prior precision. Expand the expression in braces on the preceding page.

$$
\begin{aligned}
u(\mu-\bar x)^2+v(\mu-m_0)^2
&=u(\mu^2-2\mu\bar x+\bar x^2)\\
&\quad+v(\mu^2-2\mu m_0+m_0^2)\\
&=(u+v)\mu^2-2(u\bar x+vm_0)\mu\\
&\quad+u\bar x^2+vm_0^2 .
\end{aligned}
$$

Set $c=u+v$ and $m=(u\bar x+vm_0)/c$. Now $cm=u\bar x+vm_0$. Add and subtract $cm^2$ to turn the terms involving $\mu$ into one square.

$$
\begin{aligned}
c\mu^2-2cm\mu
&=c\mu^2-2cm\mu+cm^2-cm^2\\
&=c(\mu-m)^2-cm^2.
\end{aligned}
$$

All terms outside $c(\mu-m)^2$ are fixed with respect to $\mu$. The posterior density is proportional to

$$
\exp\left[-\frac c2(\mu-m)^2\right]
=\exp\left[-\frac{(\mu-m)^2}{2(1/c)}\right].
$$

This is exactly the shape of a Gaussian of mean $m$ and variance $1/c$. The factor that gives it total area 1 is $1/\sqrt{2\pi(1/c)}$. Thus

$$
\boxed{\mu\mid x\sim\mathcal N\left(
\frac{n\bar x/\sigma^2+m_0/\tau^2}{n/\sigma^2+1/\tau^2},
\ \frac1{n/\sigma^2+1/\tau^2}\right).}
$$

The exponent is greatest at $\mu=m$ because the square vanishes only there. This posterior's mean and MAP agree. Adding independent information increases precision. Here $1/(u+v)$ is smaller than either $1/u$ or $1/v$ because both precisions are positive.

<!-- page -->

### 5.20 Recognize a prior in a training objective

An **objective** is a function a learning algorithm tries to minimize or maximize. To find a MAP estimate by minimization, take the negative logarithm of the posterior and remove constants independent of the parameter. This leaves a negative log-likelihood plus a **penalty**, a cost from the negative log prior.

For the camera model, the cost up to an additive constant is

$$
J(\mu)=\frac1{2\sigma^2}\sum_i(x_i-\mu)^2+
       \frac1{2\tau^2}(\mu-m_0)^2 .
$$

Multiplying by a fixed positive number preserves the minimizer. Multiply by $2\sigma^2$ to obtain

$$
2\sigma^2 J(\mu)=\sum_i(x_i-\mu)^2+
\underbrace{\frac{\sigma^2}{\tau^2}}_{\lambda_{\rm sum}}(\mu-m_0)^2.
$$

Dividing the **entire** expression by $n$ gives the equivalent average-loss version.

$$
\frac{2\sigma^2}{n}J(\mu)=
\frac1n\sum_i(x_i-\mu)^2+
\underbrace{\frac{\sigma^2}{n\tau^2}}_{\lambda_{\rm average}}(\mu-m_0)^2.
$$

The symbol $\lambda$ denotes a penalty coefficient. Its value for the average loss is $\lambda_{\rm sum}/n$. For $n=10$, $\sigma^2=9$ and $\tau^2=4$, this changes $9/4=2.25$ into $9/40=0.225$. Reusing 2.25 after averaging would make the prior ten times as influential relative to the data term.

### From one offset to many model weights

A **weight** is an adjustable number in a prediction rule. Suppose $d$ weights $w_1,\ldots,w_d$ have independent Gaussian priors with mean zero and variance $\tau^2$. Independence makes the joint prior a product. Taking its negative log adds the individual penalties, giving $\sum_{j=1}^d w_j^2/(2\tau^2)$ up to a constant.

This squared-weight cost is called an **L2 penalty**. Adding a penalty to constrain the fit is called **regularization**. Chapter 21 studies its effect on prediction. The correspondence here assumes a specified likelihood, a fixed prior variance and the matching loss scale.

<!-- page -->

### 5.21 Check a prior before collecting a new batch

The numbers $a,b$ can be hard to judge in isolation. A **prior predictive check** asks what observable outcomes would be common if the prior and sampling model described the process. Compare those implications with independent experience or domain knowledge.

For a new article let $K$ count clicks in $n$ impressions. With a $\operatorname{Beta}(2,6)$ prior, Section 5.13 gives

$$
\Pr(K=0)=\binom n0\frac{\mathrm B(2,6+n)}{\mathrm B(2,6)}.
$$

Since $\binom n0=1$ and $\mathrm B(2,b)=1/[b(b+1)]$, this simplifies to

$$
\Pr(K=0)=\frac{1/[(6+n)(7+n)]}{1/42}
=\frac{42}{(6+n)(7+n)} .
$$

| Initial impressions $n$ | Chance of no clicks under the prior |
|---:|---:|
| 4 | $42/(10\cdot11)\approx0.38182$ |
| 10 | $42/(16\cdot17)\approx0.15441$ |
| 40 | $42/(46\cdot47)\approx0.01943$ |

A reader might instead use the prior mean of $1/4$ as though every article had this exact chance. That would predict $(3/4)^{40}\approx0.0000101$ for 40 misses. Why the difference? Our beta prior allows a population with many ordinary articles and some extremely low-rate ones. Those low-rate articles contribute heavily to long sequences of misses.

### Questions to ask a team

If a team says nearly every comparable lesson receives a click within four impressions, the predicted 38% with no clicks deserves investigation. Ask whether the archive includes unclicked articles, whether the audience has changed and whether the definition of an impression is the same.

**Sensitivity analysis** means repeating a calculation with other plausible assumptions and checking how much the conclusion changes. Section 5.10 varied the prior weight. In the mini project we will keep the old prior but change the audience that produces the data.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Pick a setting for a detector

A detector comes in three versions. On independent test images containing a fault, they detect it with probabilities $1/4$, $1/2$ or $3/4$. The warehouse ships these versions in proportions $6/10$, $3/10$ and $1/10$. A randomly drawn detector succeeds twice and misses once, in that order. Estimate its setting and predict another detection.

**Step 1. Evaluate three likelihoods.** The record has probability $p^2(1-p)$. At $p=1/4$ this equals $(1/4)^2(3/4)=3/64$. The other rows follow by the same multiplication.

| $p$ | Prior | Likelihood | Product | Posterior |
|---:|---:|---:|---:|---:|
| $1/4$ | $6/10$ | $3/64$ | $18/640$ | $18/51$ |
| $1/2$ | $3/10$ | $8/64$ | $24/640$ | $24/51$ |
| $3/4$ | $1/10$ | $9/64$ | $9/640$ | $9/51$ |

**Step 2. Normalize.** Sum the products. The evidence is $(18+24+9)/640=51/640$. Divide each product by this value. For example, the middle posterior mass is $(24/640)/(51/640)=24/51=8/17$.

**Step 3. Name the winners.** Among the allowed settings, $3/4$ gives the largest likelihood, $9/64$. The MAP is **$1/2$**, with the largest posterior mass. Its mass is less than half because the other two choices together receive $(18+9)/51=27/51$. Having the largest share need not mean having a majority.

**Step 4. Predict another detection.** The same detector will be used. Include all three settings in the weighted average.

$$
\begin{aligned}
\Pr(\text{next detection}\mid x)
&=\frac{18}{51}\frac14+\frac{24}{51}\frac12+\frac9{51}\frac34\\
&=\frac{18+48+27}{204}
=\frac{93}{204}=\frac{31}{68}\approx0.456 .
\end{aligned}
$$

An unknown stock mix would leave the likelihood comparison intact. The MAP and forecast both depend on the mix we assume.

<!-- page -->

### Example 2 · Easy · Return to the lesson with 40 misses

Use the illustrative $\operatorname{Beta}(2,6)$ prior. Assume every impression was recorded and visitor 41 has the same chance of clicking as earlier visitors.

**Step 1. Write the record.** With $k=0$ and $n=40$, $L(p)=(1-p)^{40}$. This is largest at zero, giving the MLE of 0.

**Step 2. Include the prior.** Multiply the powers. The posterior density is proportional to

$$
(1-p)^{40}\,p^{2-1}(1-p)^{6-1}
=p(1-p)^{45}.
$$

The exponents are one less than the shapes, so the updated distribution is $\operatorname{Beta}(2,46)$. Both shapes exceed one.

**Step 3. Locate the highest point.**

$$
\hat p_{\mathrm{MAP}}
=\frac{2-1}{2+46-2}=\frac1{46}\approx0.02174.
$$

The mode has moved down from the prior value $1/6$. Even after 40 misses the prior's factor $p$ keeps the posterior density at zero when $p=0$.

**Step 4. Forecast the next impression.**

$$
\Pr(Y=1\mid x)=E[P\mid x]
=\frac2{2+46}=\frac1{24}\approx0.04167.
$$

The forecast is about **4.17%**. The peak sits below the mean because the density extends much farther to the right of its peak than to the left.

**Step 5. Check both possible updates.** If the next visitor clicks, the shapes become $(3,46)$, giving mean $3/49$. A miss gives $(2,47)$ and mean $2/49$. Average tomorrow's possible means using today's forecast.

$$
\frac1{24}\frac3{49}+\frac{23}{24}\frac2{49}
=\frac{3+46}{24\cdot49}=\frac1{24}.
$$

The mean can rise or fall after the next impression. Given today's information, its average over the two possibilities is exactly today's mean. This is a useful arithmetic check on a sequential update.

<!-- page -->

### Example 3 · Medium · Is the underlying click rate above one half?

For the original article, two of five visitors clicked. With the prior $\operatorname{Beta}(2,6)$, the posterior density is $1{,}980p^3(1-p)^8$. A manager wants the probability that the underlying rate exceeds one half. This is a question about an interval of rates.

**Step 1. Write the area.** Substitute $u=1-p$. At $p=1/2$, $u=1/2$. At $p=1$, $u=0$. Since $dp=-du$ we can reverse the bounds.

$$
\begin{aligned}
\Pr(P>1/2\mid x)
&=1{,}980\int_{1/2}^1 p^3(1-p)^8\,dp\\
&=1{,}980\int_0^{1/2}(1-u)^3u^8\,du.
\end{aligned}
$$

**Step 2. Expand the smaller power.** Multiplying $(1-2u+u^2)(1-u)$ gives $1-3u+3u^2-u^3$. Multiply by $u^8$ and use the power integral.

$$
\begin{aligned}
&1{,}980\int_0^{1/2}(u^8-3u^9+3u^{10}-u^{11})\,du\\
&\quad=1{,}980\left[
\frac{u^9}{9}-\frac{3u^{10}}{10}+\frac{3u^{11}}{11}
-\frac{u^{12}}{12}\right]_0^{1/2}.
\end{aligned}
$$

The brackets mean the value at the upper endpoint minus the value at the lower endpoint. Each power at zero vanishes.

**Step 3. Use a common denominator.** Multiplying 1,980 into the four terms produces the coefficients 220, 594, 540 and 165. Put every term over $2^{12}=4{,}096$.

$$
\frac{220(8)-594(4)+540(2)-165}{4{,}096}
=\frac{1{,}760-2{,}376+1{,}080-165}{4{,}096}
=\frac{299}{4{,}096}.
$$

The posterior chance of a rate above half is about **7.30%**. The probability of a click by one new reader is $4/13\approx30.77\%$. The manager's question concerns the underlying rate, while the second question concerns one outcome.

<!-- page -->

### Example 4 · Medium · Turn an archive summary into a prior

Suppose a separate historical study estimates that the underlying rates of comparable articles have mean 0.30 and standard deviation 0.10. Assume the reported spread describes variation in true rates across articles, after accounting for noise in the recorded fractions. Choose a beta prior with these two moments and update it with 12 clicks in 20 impressions.

**Step 1. Recover the total shape.** The target variance is $0.10^2=0.01$. Put $m_0=0.30$ and $s=a+b$. Use the variance formula from Section 5.10.

$$
0.01=\frac{0.30(1-0.30)}{s+1}
=\frac{0.21}{s+1}.
$$

Multiply by $s+1$ to get $0.01(s+1)=0.21$. Dividing by $0.01$ gives $s+1=21$, so $s=20$. In general the solution is $s=m_0(1-m_0)/v_0-1$ for a target variance $v_0$. To keep $s>0$, we need $0<v_0<m_0(1-m_0)$.

**Step 2. Recover the two shapes.** Since $a/s=0.30$,

$$
a=20(0.30)=6,\qquad b=20-6=14.
$$

This method of choosing parameters to match supplied averages and spreads is called **moment matching**.

**Step 3. Update the prior.** The new record has $20-12=8$ misses. The posterior is $\operatorname{Beta}(6+12,14+8)=\operatorname{Beta}(18,22)$.

| Quantity | Calculation | Value |
|:---|:---|---:|
| MLE | $12/20$ | 0.6000 |
| MAP | $(18-1)/(18+22-2)=17/38$ | 0.4474 |
| Predictive chance | $18/(18+22)$ | 0.4500 |

**Step 4. Check the answer.** The prior total and new sample size are both 20. The posterior mean must therefore be halfway between 0.30 and 0.60. It is. For the mode the prior weight is $20-2=18$, and its starting point is $5/18$. Those differences explain why the MAP is close to, but distinct from, the forecast.

<!-- page -->

### Example 5 · Medium · Correct a camera's offset

Return to the signed errors $-1,1,3$ pixels from Chapter 15. This time a separate instrument study gives a known measurement variance of 4 pixels squared. Our prior for the unknown offset is $\mathcal N(0,1)$ in pixel units. Conditional on the offset, the three errors are independent Gaussian measurements.

**Step 1. Compute the two precisions.** The observed mean is $(-1+1+3)/3=1$ pixel. The variance of that mean given the offset is $4/3$. Its precision is $3/4$. The prior precision is $1/1=1$. The total precision is $3/4+1=7/4$.

**Step 2. Combine the two centers.** The posterior variance is the reciprocal $4/7$. The posterior mean is

$$
m=\frac{(3/4)(1)+(1)(0)}{3/4+1}
=\frac{3/4}{7/4}=\frac37\approx0.429\ \text{pixels}.
$$

The posterior is $\mathcal N(3/7,4/7)$, so the MAP is also $3/7$. The prior has pulled the estimate more than halfway from 1 toward zero.

**Step 3. Check by minimizing a penalty.** Here $\sigma^2/\tau^2=4$. Write the sum of residual squares and add $4\mu^2$.

$$
\begin{aligned}
C(\mu)&=(-1-\mu)^2+(1-\mu)^2+(3-\mu)^2+4\mu^2\\
&=(1+2\mu+\mu^2)+(1-2\mu+\mu^2)\\
&\quad+(9-6\mu+\mu^2)+4\mu^2\\
&=11-6\mu+7\mu^2.
\end{aligned}
$$

The derivative $C'(\mu)=-6+14\mu$ is negative below $6/14$ and positive above it. The minimizer is $6/14=3/7$, confirming the posterior calculation.

**Step 4. Audit a coding choice.** Using the average residual square with penalty $4\mu^2$ would give the same minimizer as using the sum with penalty $12\mu^2$. The cost then becomes $11-6\mu+15\mu^2$, minimized at $6/30=0.2$. To preserve the intended prior with an average loss, use coefficient $4/3$.

<!-- page -->

### Example 6 · Hard · A recorder loses some clicks

A program always saves one row per impression. It records half of actual clicks at random and never invents one. Assume independent impressions and independent recording decisions, with the recording chance known exactly. Put a $\operatorname{Beta}(2,2)$ prior on the **actual** click rate $p$. Three impressions produce the recorded list $(1,0,0)$.

**Step 1. Model the recorder.** A recorded click requires an actual click and successful recording, giving $p/2$. A recorded miss can arise from no click or from an unsaved click, giving $(1-p)+p/2=1-p/2$.

The evidence we saw is a sequence of recorded indicators. Its likelihood is

$$
L(p)=\frac p2\left(1-\frac p2\right)^2
=\frac{p(2-p)^2}{8}.
$$

**Step 2. Combine with the prior.** The prior density is $6p(1-p)$. Ignoring the positive constant $6/8$, the posterior is proportional to

$$
h(p)=p^2(1-p)(2-p)^2.
$$

The extra factor $(2-p)^2$ prevents a simple beta update for $p$. Using one click and two ordinary misses would assume perfect recording.

**Step 3. Differentiate the log.** For $0<p<1$,

$$
\begin{aligned}
\frac{d}{dp}\ln h(p)
&=\frac2p-\frac{1}{1-p}-\frac2{2-p}\\
&=\frac{2(1-p)(2-p)-p(2-p)-2p(1-p)}
 {p(1-p)(2-p)} .
\end{aligned}
$$

Expand the numerator and complete the square.

$$
\begin{aligned}
2(2-3p+p^2)-(2p-p^2)-(2p-2p^2)
&=4-10p+5p^2\\
&=5(p-1)^2-1.
\end{aligned}
$$

The roots satisfy $(p-1)^2=1/5$, so $p=1\pm1/\sqrt5$. Only the smaller root is allowed. The numerator decreases from 4 to $-1$ on the unit interval and the denominator stays positive inside it. Both endpoints give zero density. The MAP is $1-1/\sqrt5\approx0.55279$.

<!-- page -->

### Continue the recorder example · Forecast both outcomes

**Step 4. Normalize the curve.** To predict the next actual click, we need the posterior mean. Expand the polynomial first.

$$
\begin{aligned}
h(p)&=p^2(1-p)(4-4p+p^2)\\
&=p^2(4-4p+p^2-4p+4p^2-p^3)\\
&=4p^2-8p^3+5p^4-p^5 .
\end{aligned}
$$

Call the area under this polynomial $H$. Integrate each term from 0 to 1.

$$
H=\frac43-\frac84+\frac55-\frac16
=\frac{8-12+6-1}{6}=\frac16 .
$$

Thus the density is $h(p)/H=6h(p)$. The evidence of the observed list includes the earlier constant and equals $(6/8)H=1/8$.

**Step 5. Calculate the mean.** Multiplying the polynomial by $p$ raises the four powers by one. Integrate and divide by $H$.

$$
\begin{aligned}
E[P\mid x]
&=6\int_0^1(4p^3-8p^4+5p^5-p^6)\,dp\\
&=6\left(\frac44-\frac85+\frac56-\frac17\right)\\
&=6\left(\frac{210-336+175-30}{210}\right)
=\frac{19}{35}\approx0.54286 .
\end{aligned}
$$

**Step 6. Name the event being forecast.** For the next visitor, the posterior chance of an actual click is $19/35$. The chance that a click is **recorded** is half of that, $19/70\approx0.27143$. The recorder's next zero may still hide a real click.

A shortcut that adds one observed click and two observed misses directly to the prior would give $\operatorname{Beta}(3,4)$, with mean $3/7\approx0.42857$. That shortcut models a different observation process. Losing conjugacy here costs us a few lines of algebra, and we can still compute the exact posterior.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Rebuild the discrete table in NumPy

Run the blocks in order or run the companion Python file. The command `python -m pip install numpy scipy` installs the dependencies. These results used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. We will first calculate and simulate with NumPy, then check against SciPy.

In Example 1 the same three settings compete after each observation. Keep one array entry per setting. Start every likelihood at 1 because no factors have been multiplied yet.

```python
import numpy as np

settings = np.array([0.25, 0.50, 0.75])
weights = np.array([0.6, 0.3, 0.1])
record = np.array([1, 1, 0])
likelihood = np.ones(settings.size)
for bit in record:
    factor = settings if bit == 1 else 1 - settings
    likelihood *= factor

joint = weights * likelihood
evidence = joint.sum()
posterior = joint / evidence
print("Likelihood", likelihood)
print("Evidence and probabilities", evidence, posterior)
print("MLE and MAP", settings[likelihood.argmax()],
      settings[posterior.argmax()])
print("Prediction", (posterior * settings).sum())
np.testing.assert_allclose(posterior, [6/17, 8/17, 3/17])
```

At each step, `factor` holds the probabilities of this particular outcome under all settings. The operation `*=` multiplies each entry by the matching factor. The word `joint` refers to the probability of both drawing a particular detector and seeing the record. Summing those entries gives $51/640=0.0796875$.

| Setting | Likelihood | Posterior probability |
|---:|---:|---:|
| 0.25 | 0.046875 | 0.352941 |
| 0.50 | 0.125000 | 0.470588 |
| 0.75 | 0.140625 | 0.176471 |

`argmax` returns the index of the largest entry. Indexing `settings` gives an MLE of 0.75 and a MAP of 0.50. The prediction averages all three settings and gives 0.455882. The last line checks the three masses against our exact fractions, allowing for numerical rounding.

<!-- page -->

### 7.2 Handle ordinary and exceptional beta updates

A single function adds the counts to the prior shapes. The second function classifies the peak for the positive shapes returned by the first. Messages mark cases where a unique finite answer is unavailable.

```python
def update(a, b, k, n):
    if not (np.isfinite([a, b]).all() and a > 0 and b > 0):
        raise ValueError("Need positive finite shapes")
    if not (0 <= k <= n and int(k) == k and int(n) == n):
        raise ValueError("Check counts")
    return a + k, b + (n - k)

def beta_peak(A, B):
    if A < 1 or B < 1:
        return "unbounded"
    if A == B == 1:
        return "all points"
    if A == 1:
        return 0.0
    if B == 1:
        return 1.0
    return (A - 1) / (A + B - 2)

for args in [(2, 6, 2, 5), (2, 6, 0, 40), (1, 1, 0, 3),
             (1, 1, 3, 3), (1, 1, 0, 0), (0.5, 1, 0, 3)]:
    A, B = update(*args)
    print(A, B, beta_peak(A, B), A / (A + B))

first = update(2, 6, 1, 2)
assert update(*first, 1, 3) == update(2, 6, 2, 5)
```

The test with `isfinite` rules out infinities and missing numerical values. In `update(*args)` the star passes the four entries as separate arguments. A zero-length record leaves the prior unchanged.

| Updated shapes | Peak | Predictive chance |
|:---|:---|---:|
| $(4,9)$ | 0.27273 | 0.30769 |
| $(2,46)$ | 0.02174 | 0.04167 |
| $(1,4)$ | 0 | 0.20 |
| $(4,1)$ | 1 | 0.80 |
| $(1,1)$ | All points | 0.50 |
| $(0.5,4)$ | Unbounded | 0.11111 |

The last assertion checks an update with one click in two trials, then one click in three. The final shapes equal the shapes obtained from two clicks in five trials. Notice that every row has a predictive chance, even when there is no single best density peak.

<!-- page -->

### 7.3 Approximate the posterior without using the beta answer

Split $[0,1]$ into $M$ equal bins. The midpoint of bin $j$, starting at $j=0$, is $(j+1/2)/M$. Its approximate probability mass is its height times the bin width $1/M$. Dividing these products by their sum cancels the common width. For unequal bins we would need to keep the widths.

```python
def midpoint_grid(size):
    return (np.arange(size) + 0.5) / size

def normalize_logs(log_height):
    shifted = log_height - log_height.max()
    scaled = np.exp(shifted)
    return scaled / scaled.sum()

def grid_update(a, b, k, n, size):
    update(a, b, k, n)
    p = midpoint_grid(size)
    lp = (a-1) * np.log(p) + (b-1) * np.log1p(-p)
    ll = k * np.log(p) + (n-k) * np.log1p(-p)
    prior_mass = normalize_logs(lp)
    mass = normalize_logs(lp + ll)
    return p, mass, (prior_mass * np.exp(ll)).sum()

for size in (10, 100, 10_000):
    grid, mass, marginal = grid_update(2, 6, 2, 5, size)
    mode_grid = grid[mass.argmax()]
    mean_grid = (grid * mass).sum()
    area = mass[grid > 0.5].sum()
    print(size, mode_grid, mean_grid, area, marginal)
```

`update` checks the inputs. The grid calculation itself uses the prior and likelihood separately. The array `lp` holds log prior heights up to a constant, and `ll` holds the log-likelihood of the ordered record. The expression `np.log1p(-p)` evaluates $\ln(1-p)$ accurately near $p=0$. Using midpoints keeps every log argument positive.

### Why subtract the largest log height?

Let $h_j$ be a log height and $c$ the largest. Since $e^{h_j-c}=e^{h_j}e^{-c}$, subtracting $c$ multiplies every height by the same factor, which cancels after normalization. The largest exponential is now 1. This avoids numbers too large for the computer and guarantees at least one nonzero weight for finite inputs.

The separate evidence calculation averages $e^{\ell(p)}$ using the **prior** masses. With five observations those exponentials are easy to represent. For very long records the likelihood itself can round to zero. Section 7.8 computes the log evidence directly.

<!-- page -->

### 7.4 Check what changes as the bins shrink

The last loop reported the rate at the tallest bin, the weighted mean, the total mass above one half and the evidence of the observed sequence.

| Bins | Peak location | Mean | Area above 0.5 | Evidence |
|---:|---:|---:|---:|---:|
| 10 | 0.250000 | 0.308017 | 0.069029 | 0.020828 |
| 100 | 0.275000 | 0.307692 | 0.072958 | 0.021208 |
| 10,000 | 0.272750 | 0.307692 | 0.072998 | 0.021212 |
| Exact | 0.272727 | 0.307692 | 0.072998 | 0.021212 |

With ten bins the allowed midpoints are 0.05, 0.15, 0.25 and so on. No bin is centered at $3/11$. An average of many bin locations can still lie close to the exact mean, even when the best single bin is a coarse approximation.

**A trap.** When a true density increases toward the endpoint 1, a midpoint search can only reach $1-1/(2M)$. It also produces some finite winner for a density that grows without bound. Inspect the shape conditions independently of the grid. A finite search can hide a missing maximum.

### A second route using simulated articles

A calculation based on prior and likelihood curves can accidentally repeat an algebra mistake. Instead we will generate the hidden rate of each article, simulate its clicks and keep articles that match the observed count. This directly implements the bag-of-machines analogy.

We need draws from $\operatorname{Beta}(2,6)$ without asking a library for beta draws. A trick uses **order statistics**, the values in a sample sorted from smallest to largest. Take seven independent uniform numbers from 0 to 1. Keep the second smallest. We will show its density equals $42p(1-p)^5$.

> **Predict before running.** Of 300,000 articles, how many should match the exact ordered list $(1,0,0,1,0)$? How many should match the count alone? The two evidences from Section 5.5 predict about $300{,}000(7/330)=6{,}364$ and $300{,}000(7/33)=63{,}636$ respectively.

<!-- page -->

### 7.5 Generate prior draws from seven uniform numbers

Let $T$ be the second smallest of seven independent uniform draws. For $0\le t\le1$, the chance a draw is at most $t$ is $t$. The event $T>t$ means **at most one** draw is at or below $t$. Add the two possible cases.

- No draws at or below $t$ gives probability $(1-t)^7$.
- Exactly one gives probability $7t(1-t)^6$, because any of seven positions could be the one.

Subtract from 1 to obtain the cumulative distribution and differentiate. The product rule applies to $t(1-t)^6$.

$$
\begin{aligned}
F_T(t)&=1-(1-t)^7-7t(1-t)^6,\\
F_T'(t)&=7(1-t)^6-7[(1-t)^6-6t(1-t)^5]\\
&=7(1-t)^6-7(1-t)^6+42t(1-t)^5\\
&=42t(1-t)^5 .
\end{aligned}
$$

Section 5.5 gave $\mathrm B(2,6)=1/42$, so the derivative is exactly the required prior density.

```python
def draw_prior(rng, size):
    rows = rng.random((size, 7))
    rows.sort(axis=1)
    return rows[:, 1].copy()

rng = np.random.default_rng(1601)
trials = 300_000
latent = draw_prior(rng, trials)
print("Prior sample", latent.mean(), latent.var())
assert abs(latent.mean() - 1/4) < 0.002
assert abs(latent.var() - 1/48) < 0.0005
```

The seed 1601 lets us reproduce the run. Each row represents one article. Calling `sort(axis=1)` orders the seven values within each row. Python starts at column zero, so `rows[:, 1]` takes the second smallest. The copy keeps the chosen values without needing the full table afterward. A **latent** quantity is one we model but do not directly observe. In the simulation we can save it for checking our answer.

The generated mean was 0.25009 against $2/8=0.25$. The generated variance was 0.02089 against $12/(8^2\cdot9)=1/48\approx0.02083$. The numerical tolerances in the two assertions are checks on this reproducible run.

<!-- page -->

### 7.6 Filter articles and predict two new outcomes

Draw five independent uniform numbers per article. A draw below that article's rate counts as a click. The comparison uses one shared rate per row through `latent[:, None]`, which gives the rate array a column dimension.

```python
observed = np.array([1, 0, 0, 1, 0])
x = rng.random((trials, 5)) < latent[:, None]
ordered = (x == observed).all(axis=1)
keep = x.sum(axis=1) == 2
print("Record", ordered.mean(), keep.mean())

rates = latent[keep]
y = rng.random((rates.size, 2)) < rates[:, None]
print("Posterior", rates.size, rates.mean(), rates.var())
print("Above half", (rates > 0.5).mean())
print("Next", y[:, 0].mean(), y.all(axis=1).mean())

def check_fraction(flags, target):
    se = np.sqrt(target * (1-target) / flags.size)
    assert abs(flags.mean() - target) < 5 * se

check_fraction(ordered, 7/330)
check_fraction(keep, 7/33)
check_fraction(rates > 0.5, 299/4096)
check_fraction(y[:, 0], 4/13)
check_fraction(y.all(axis=1), 10/91)
```

The first mask, an array of true or false values named `ordered`, requires all five positions to match. The second mask `keep` only counts clicks. We retained **63,912** rows by count. The posterior is the same either way, and using the count keeps more examples.

| Check | Simulation | Exact model value |
|:---|---:|---:|
| Original order | 0.02122 | $7/330\approx0.02121$ |
| Any order with two clicks | 0.21304 | $7/33\approx0.21212$ |
| Mean retained rate | 0.30830 | $4/13\approx0.30769$ |
| Variance of retained rates | 0.01533 | $18/1183\approx0.01522$ |
| Rate above one half | 0.07476 | $299/4096\approx0.07300$ |
| First new visitor clicks | 0.30626 | $4/13\approx0.30769$ |
| Both new visitors click | 0.11101 | $10/91\approx0.10989$ |

Each row gives one independent indicator for a particular test. Given a retained sample size $N$ and target probability $t$, its simulated fraction has standard error $\sqrt{t(1-t)/N}$ by Chapter 15. Each assertion allows five such standard errors. We use the same rate for both new visitors within a row, preserving the shared uncertainty from Section 5.12.

<!-- page -->

### 7.7 Check two changes in the objective

First compare density heights on the probability and log odds scales. The grid is evenly spaced in $p$. It becomes unevenly spaced after transformation. A bin of probability mass `mass[j]` has width $1/M$ on the original grid. Its approximate density there is its mass divided by $1/M$, or $M$ times its mass.

```python
grid, mass, _ = grid_update(2, 6, 2, 5, 100_000)
f_p = mass * grid.size
z = np.log(grid) - np.log1p(-grid)
f_z = f_p * grid * (1-grid)
peak_p = f_p.argmax()
peak_z = f_z.argmax()
print("Original", grid[peak_p])
print("Log odds", z[peak_z], grid[peak_z])

mu_grid = np.linspace(-3, 4, 70_001)
errors = np.array([-1., 1., 3.])
residuals = errors[:, None] - mu_grid[None, :]
sq = (residuals**2).sum(axis=0)
objective = sq + 4 * mu_grid**2
camera = mu_grid[objective.argmin()]
print("Camera", camera)
assert abs(camera - 3/7) < 0.0001
```

The density on the $z$ scale uses $dp/dz=p(1-p)$. Both sets of heights use the same data. The horizontal distance between corresponding bin edges changes when we switch axes.

| Maximum sought | Numerical result | Hand calculation |
|:---|---:|---:|
| Density per unit of $p$ | 0.272725 | $3/11$ |
| Density per unit of $z$ | $-0.810918$ | $\ln(4/9)$ |
| Second location converted to $p$ | 0.307695 | $4/13$ |

### Check the camera penalty

`linspace` creates a grid of 70,001 candidate offsets from $-3$ to 4 pixels. For each candidate, the three rows of `residuals` subtract that offset from the three measurements. Summing squares down the rows leaves one sum per candidate. We add four times the squared offset, as derived in Example 5.

`argmin` locates the smallest cost. The result of 0.4286 pixels is within one grid spacing of $3/7\approx0.428571$. This check uses the penalized cost directly. The next library comparison will construct the cost by multiplying Gaussian densities in log form.

<!-- page -->

### 7.8 Use SciPy for the posterior and prediction checks

The SciPy object `beta(4, 9)` represents the posterior distribution with its known shapes. The function `minimize_scalar` searches values of one number. Minimizing the negative log density locates the peak for this interior case. The expression `lambda p: ...` is a one-input Python function.

```python
from scipy.stats import beta, betabinom
from scipy.special import betaln
from scipy.optimize import minimize_scalar

dist = beta(4, 9)
fit = minimize_scalar(lambda p: -dist.logpdf(p),
                      bounds=(0, 1), method="bounded")
assert fit.success
print("Peak", fit.x)
print("Mean, variance, tail", dist.mean(),
      dist.var(), dist.sf(0.5))

log_ev = betaln(4, 9) - betaln(2, 6)
event = betabinom.pmf(2, 5, 2, 6)
two = betabinom.pmf(np.arange(3), 2, 4, 9)
print("Evidence", np.exp(log_ev), event)
print("Future", two)

np.testing.assert_allclose(
    [fit.x, dist.mean(), dist.var(), dist.sf(0.5)],
    [3/11, 4/13, 18/1183, 299/4096], atol=1e-5
)
np.testing.assert_allclose(two, np.array([90, 72, 20])/182)
```

`logpdf` returns the log of the density. The method `sf` is the **survival function**, the probability of a value above its input. It computes the upper tail directly. The library reports mode 0.2727273, mean 0.3076923, variance 0.0152156 and upper-tail probability 0.0729980 above one half.

`betaln(A, B)` gives $\ln\mathrm B(A,B)$. Subtracting the two log areas implements

$$
\ln m(x)=\ln\mathrm B(4,9)-\ln\mathrm B(2,6).
$$

For long records we can keep this difference on the log scale. For our short record, exponentiating gives 0.0212121. The beta-binomial mass for two clicks in five under the prior is 0.2121212, ten times as large. The function `pmf` takes the count, the number of trials and the two shapes in that order.

For two new impressions under the posterior, the probabilities of zero, one and two clicks were 0.494505, 0.395604 and 0.109890. The last assertion checks the entire table from Section 5.13.

<!-- page -->

### 7.9 Revisit visitor 41 and the camera with library functions

For an article with 40 misses under the starting $\operatorname{Beta}(2,6)$ prior, draw directly from the updated $\operatorname{Beta}(2,46)$ distribution. Give each draw one independent future impression. Across simulated articles with that history, the click frequency should approach $1/24$.

```python
library = np.random.default_rng(1602)
p40 = beta.rvs(2, 46, size=trials, random_state=library)
visitor41 = library.random(trials) < p40
print("After 40 misses", p40.mean(), visitor41.mean())
check_fraction(visitor41, 1/24)

from scipy.stats import norm
def camera_cost(mu):
    data = norm.logpdf(errors, loc=mu, scale=2).sum()
    prior = norm.logpdf(mu, loc=0, scale=1)
    return -data - prior

camera_fit = minimize_scalar(camera_cost)
assert camera_fit.success
print("Gaussian MAP", camera_fit.x)
assert abs(camera_fit.x - 3/7) < 1e-6
```

The call `beta.rvs` generates random values from a beta distribution. We drew 300,000 rates and obtained an average of 0.04172. The simulated click fraction was 0.04193. Both are close to the predictive chance $1/24\approx0.04167$. The density mode $1/46\approx0.02174$ is too low for this prediction.

### Which standard deviation does the software want?

In `norm.logpdf`, `loc` is the mean and `scale` is the **standard deviation**. The camera's measurement variance is 4, giving standard deviation 2. Its prior variance is 1, giving standard deviation 1.

The function `camera_cost` adds three measurement log densities and one prior log density, then changes the sign. The library minimum occurs at about 0.4285715 pixels. The hand calculation using precisions, the NumPy search using a squared penalty and SciPy using log densities all agree.

**Check a possible bug.** Giving `scale=4` for the measurements would specify variance 16. With prior precision 1 and sample mean 1, the posterior mean would then be $(3/16)/(1+3/16)=3/19\approx0.158$. An optimizer can return a precise answer to a model we did not intend.

<!-- page -->

### 7.10 Use numerical integration for the imperfect recorder

We could compute Example 6 by expanding a polynomial. A second route is **numerical integration**, approximating areas by evaluating the function at selected points. SciPy's `quad` adjusts the evaluation points to estimate each integral and returns both the integral estimate and an estimate of the numerical error.

```python
from scipy.integrate import quad

def recorder_joint(p):
    return beta.pdf(p, 2, 2) * (p/2) * (1-p/2)**2

den, den_err = quad(recorder_joint, 0, 1)
num, num_err = quad(lambda p: p * recorder_joint(p), 0, 1)
best = minimize_scalar(lambda p: -recorder_joint(p),
                       bounds=(0, 1), method="bounded")
assert best.success
actual = num / den
print("Recorder", den, best.x, actual, actual/2)
np.testing.assert_allclose(
    [den, best.x, actual, actual/2],
    [1/8, 1-1/np.sqrt(5), 19/35, 19/70], atol=1e-5
)
```

The integrand `recorder_joint` multiplies the prior density by the probability of the reported record. The unnormalized curve is enough to locate the mode, because dividing by a positive constant preserves its maximum.

For the mean, the denominator is the evidence $m(x)$. The numerator adds a factor $p$. The ratio comes directly from the posterior definition.

$$
E[P\mid x]=\int_0^1p\frac{\pi(p)L(p)}{m(x)}\,dp
=\frac{\int_0^1 p\pi(p)L(p)\,dp}{\int_0^1\pi(p)L(p)\,dp}.
$$

| Quantity | SciPy | By hand |
|:---|---:|---:|
| Evidence | 0.125000 | $1/8$ |
| MAP | 0.552787 | $1-1/\sqrt5$ |
| Future actual click | 0.542857 | $19/35$ |
| Future recorded click | 0.271429 | $19/70$ |

The variables `den_err` and `num_err` describe the accuracy of numerical integration. They do not describe uncertainty about the click rate. For that, we need the posterior distribution itself.

<!-- page -->

### 7.11 Test the recorder by simulating both layers

A final check generates what visitors do and, separately, which events the system saves. This tests the likelihood we wrote down. The simulation lets us see the true outcomes as well as the recorded ones.

```python
hidden = library.beta(2, 2, size=trials)
hits = library.random((trials, 4)) < hidden[:, None]
saved = library.random((trials, 4)) < 0.5
visible = hits & saved
matches = (visible[:, :3] == [1, 0, 0]).all(axis=1)
new_hit = hits[matches, 3]
new_record = visible[matches, 3]
print("Survivors", matches.sum())
print("Observed rates", new_hit.mean(), new_record.mean())
check_fraction(matches, 1/8)
check_fraction(new_hit, 19/35)
check_fraction(new_record, 19/70)
```

Each article gets one rate from the $\operatorname{Beta}(2,2)$ prior. Each row has four impressions. The Boolean array `hits` tells us whether a click occurred. The independent array `saved` tells us whether the system would save a click. The symbol `&` requires both conditions, so the recorder cannot create a false click.

The slice `:3` selects columns 0, 1 and 2, the initial record. The last column, index 3, stays out of the selection rule. Of the 300,000 rows, 37,492 matched the observed record. We expected $300{,}000/8=37{,}500$.

| Outcome on impression four | Simulated fraction | Posterior prediction |
|:---|---:|---:|
| Visitor clicked | 0.53942 | 0.54286 |
| Recorder showed a click | 0.27003 | 0.27143 |

### Why simulate a second time?

A numerical integral and a hand calculation can agree because both began with the same incorrect likelihood. For instance, if we had replaced each recorded miss by a true miss, both methods could have faithfully computed $3/7$ for the next actual click.

This experiment started from the physical assumptions. It generated the hidden clicks, allowed the recorder to lose some and filtered only on what the observer saw. Its agreement with the two predictions checks how we translated those assumptions into probabilities.

> **Limit of the check.** The simulation assumes that each click has an independent 50% chance of being saved. To establish that number for a real recorder, the team would need a separate way to measure lost clicks.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Know what information entered the update

**“A uniform prior expresses complete ignorance.”** Uniform on which scale? If $P$ has density 1 on the probability scale, the log odds $Z$ have density $p(z)(1-p(z))$ by Section 5.16. This height is largest at $p=1/2$ and falls toward both tails. Uniformity is a modeling choice tied to the quantity we measure.

**“A prior mean of 0.25 tells us how strong the prior is.”** Both $\operatorname{Beta}(2,6)$ and $\operatorname{Beta}(20,60)$ have this mean. Their respective mean-update weights are 8 and 80. Ask how much spread is plausible, or ask what one new click should do to the forecast. Try the implied predictions on outcomes the team understands.

**“The variance across recorded click fractions is the prior variance.”** Short records introduce sampling variation even when the underlying rates are identical. Suppose every article has $p=0.25$ and receives four impressions. The prior spread across true rates would be zero, but the variance of the fractions is $0.25(0.75)/4=0.046875$. Check whether the historical study separated these sources of variation before using its reported spread in Example 4.

**“The data are stronger if I add them to last week's posterior twice.”** Starting with $\operatorname{Beta}(2,6)$, two clicks and three misses give $\operatorname{Beta}(4,9)$. Adding the same rows again gives $\operatorname{Beta}(6,12)$. The second calculation assumes ten observations. Keep a record of which batches each update used and avoid overlapping records.

**“Enough observations can recover a possibility I ruled out.”** Suppose a discrete prior gives zero weight to a particular detector setting. Multiplying zero by any finite likelihood leaves zero. For a continuous prior, the analogous issue is an entire region with zero mass. If every allowed setting makes the observed discrete record impossible, the evidence is zero and the usual update is undefined.

> **Quick audit.** Write down the source of the prior, what its two parameters mean, the event recorded on each row and the observations already used. A second person should be able to reconstruct those four facts before running the code.

<!-- page -->

### 8.2 Check the answer against the decision

**“The MAP tells me the probability of the most likely rate.”** With a continuous density, the MAP gives a location. Its height has units of density. A probability statement needs an interval or another event. In Example 3 the peak was at $3/11$, and the chance of a rate above one half was $299/4096$. One number cannot replace the other.

**“The mode formula works whenever I can divide.”** A $\operatorname{Beta}(1/2,1/2)$ density gives a perfectly ordinary number, 0.5, when substituted into the interior formula. Yet this is the bottom of the curve. Check both shapes before solving, and examine the boundaries even if a numerical search prints a precise answer.

**“A flat prior makes every Bayesian prediction equal to the MLE.”** With a uniform prior and two clicks in five impressions, the posterior is $\operatorname{Beta}(3,4)$. Its mode is $2/5$, matching the MLE. Its mean is $3/7$. That mean predicts the next click under the shared-rate model. A flat prior can leave a peak in place while still changing the forecast.

**“I can drop the evidence from every calculation.”** It cancels when comparing two rates under one prior. If the question is which of two sources produced the record, each source can have its own prior and therefore its own evidence. Those evidences become likelihoods for comparing the sources. Exercise 9 carries out the calculation.

**“Two future visitors are independent because the model says iid.”** The model assumes independence **given** the click rate. For a shared uncertain rate, the probability of two clicks together exceeds the product of the two separate predictive chances by the posterior variance. Clarify whether the visitors see the same article or independent articles.

**“Once the algorithm converges, the prior must be right.”** A calculation can be accurate for a badly chosen population. A prior built from subscribers who already know a site may overstate the interest of first-time visitors. Compare predictions with outcomes from the population you plan to serve.

> **Before reporting.** Label each number as a peak, an average, an interval probability or a forecast for a specific outcome. Include the scale and the assumptions that determine it.

<!-- page -->

## 9. Exercises and full solutions

For a binary outcome, write $P$ for the uncertain chance of success and $p$ for a possible value. Unless stated otherwise, the trials in an exercise are independent given a single shared $p$. Start by identifying exactly what was observed. Keep fractions until the final step.

### Easy

**1. Identify a sensor.** A warehouse uses two sensor models. Model L triggers an alert on $1/4$ of inspections and model H on $1/2$. A randomly selected sensor has prior probabilities $5/6$ for L and $1/6$ for H. The same sensor triggers alerts on its first two inspections.

Find the probability of seeing those two alerts before learning the model, the posterior odds of H to L and the MAP model. What probability would you give a third alert using both possible models?

**2. Forecast a correct answer.** A tutor starts with a $\operatorname{Beta}(3,4)$ prior for the probability that a learner answers a question correctly. The learner answers three of four questions correctly. Find the posterior distribution, its mode, mean and variance. Which number gives the probability of a correct answer to the next similar question?

**3. Look at the boundary.** A button receives zero clicks in three displays. Consider two priors, $\operatorname{Beta}(1,1)$ and $\operatorname{Beta}(1/2,1)$. For each, describe the posterior density near zero. Is there an attained finite maximum? What is the probability of a click on the next display?

Use the finite one-sided limit as the density at a boundary when that limit exists.

### Medium

**4. Combine two batches.** The probability that a parser reads a line correctly has prior $\operatorname{Beta}(2,3)$. It reads three of four lines correctly in the morning and one of six in the afternoon. Assume the rate stays constant.

Update once per batch, then check by updating once with the whole day. A colleague multiplies the two separate posterior densities, each obtained from the original prior and one batch, and rescales to area one. What happens to the MAP estimate? Explain the source of the change.

**5. Set the strength of a prior.** A team wants a beta prior with mode $1/4$. Let $w=a+b-2$ denote its weight in the MAP formula. Construct one such prior with $w=4$ and another with $w=20$. After six successes in eight trials, compute the MAP under each prior. For which positive weights would the MAP exceed $1/2$?

<!-- page -->

### Medium, continued

**6. Predict two answers.** Given all the evidence so far, a voice assistant's probability of recognizing a name has distribution $\operatorname{Beta}(3,2)$. Two more recordings share that rate. Find the chance that both are recognized. Compare this with multiplying their individual predictive probabilities.

Now suppose each recording uses a different assistant with an independently drawn rate from $\operatorname{Beta}(3,2)$. How would the answer change?

**7. Calibrate a robot.** A robot's unknown mean positioning error $\mu$, in millimeters, has a Gaussian prior with mean 2 and variance 1. Given $\mu$, four independent errors are Gaussian with mean $\mu$ and known variance 4. The errors are $-1,1,2,2$ millimeters.

Find the posterior mean, variance and MAP. Express the search for the MAP as minimizing a sum of squared residuals plus a penalty. What coefficient should multiply the penalty if the program uses the **average** squared residual instead?

### Hard

**8. Change coordinates.** Suppose $P$ has posterior $\operatorname{Beta}(2,3)$ with density $12p(1-p)^2$ on $0<p<1$. Find the density peak on the $p$ scale. Now use log odds $Z$ with possible value $z=\ln[p/(1-p)]$. Find the peak of the density per unit of $z$ and convert its location back to a probability.

Do the two answers disagree about the event $P\le1/2$? Identify the equivalent event on the $z$ scale and calculate its probability.

**9. Compare two sources.** A component comes from one of two factories with equal prior probabilities. The chance $p$ that it passes an individual test has prior $\operatorname{Beta}(1,1)$ at factory U and $\operatorname{Beta}(3,1)$ at factory V. Three tests of this component yield pass, pass, fail in that order.

Find the probability of this record under each factory. Update the factory probabilities and predict a pass on a fourth test, keeping both possibilities. What changes if only the count “two passes in three tests” was saved?

**10. Interpret a compressed record.** A camera system records only whether **at least one** of two checks found a defect. The prior for the probability of a detection on each check is $\operatorname{Beta}(1,2)$. The system reports yes.

Use the chance of two misses to build the likelihood. Find the normalized posterior density, its mode and the probability of a detection on the next check. What forecast would result if someone treated “yes” as exactly one detection?

<!-- page -->

### Solution 1 · Compare two explanations of the same record

**1. Identify a sensor.** Write $D$ for two alerts in two inspections and use L and H for the two possible models. Given a model, the two alerts are independent. The model stays fixed across the inspections.

**Step 1. Multiply within each model.** The likelihood is $(1/4)^2=1/16$ for L and $(1/2)^2=1/4$ for H. Multiply each likelihood by its model's prior probability.

| Model | Prior | Likelihood | Joint probability of model and $D$ |
|:---|---:|---:|---:|
| L | $5/6$ | $1/16$ | $(5/6)(1/16)=5/96$ |
| H | $1/6$ | $1/4$ | $(1/6)(1/4)=4/96$ |

The two rows cover all ways of seeing $D$. Add the last column to obtain the **evidence**, the probability assigned to the record before observing it.

$$
\Pr(D)=\frac{5}{96}+\frac4{96}=\frac9{96}=\frac3{32}.
$$

**Step 2. Divide by the evidence.** The two posterior probabilities are

$$
\Pr(\mathrm{L}\mid D)=\frac{5/96}{9/96}=\frac59,\qquad
\Pr(\mathrm{H}\mid D)=\frac{4/96}{9/96}=\frac49.
$$

The posterior odds of H to L are $(4/9)/(5/9)=4/5$. As a check, the prior odds were $(1/6)/(5/6)=1/5$. The likelihood ratio favoring H is $(1/4)/(1/16)=4$. Multiplying the prior odds by 4 gives $4/5$ again. The two alerts favor H, yet **L remains the MAP choice** because it started with five times the prior probability.

**Step 3. Average the next-alert probabilities.** Given the model, the next inspection still has its original alert probability. Average those two chances using the updated weights.

$$
\Pr(\text{third alert}\mid D)
=\frac59\frac14+\frac49\frac12
=\frac5{36}+\frac8{36}=\frac{13}{36}\approx0.3611.
$$

Choosing L alone would give $1/4$. The forecast rises because H retains substantial posterior probability.

<!-- page -->

### Solution 2 · Distinguish a peak from a prediction

**2. Forecast a correct answer.** Let a correct answer count as a success. There are $k=3$ successes and $n-k=4-3=1$ failure. The prior density has a factor $p^{3-1}(1-p)^{4-1}=p^2(1-p)^3$.

**Step 1. Update the powers.** The likelihood of the count is $\binom43p^3(1-p)=4p^3(1-p)$. Its factor of 4 is constant in $p$. Up to a positive constant, the posterior density is

$$
p^2(1-p)^3\,p^3(1-p)=p^5(1-p)^4.
$$

A beta density with shapes $A,B$ uses powers $A-1,B-1$. Therefore $A=5+1=6$ and $B=4+1=5$. The posterior distribution is **$\operatorname{Beta}(6,5)$**.

**Step 2. Find the peak.** Inside the interval, the derivative of the log of this density is

$$
\frac5p-\frac4{1-p}
=\frac{5(1-p)-4p}{p(1-p)}
=\frac{5-9p}{p(1-p)}.
$$

The denominator is positive. The slope is positive below $5/9$ and negative above $5/9$. The density is zero at both ends, so the **MAP is $5/9\approx0.5556$**.

**Step 3. Calculate the mean and variance.** Write $D$ for the four-question result. The beta formulas give

$$
\begin{aligned}
E[P\mid D]&=\frac{6}{6+5}=\frac6{11}\approx0.5455,\\
\operatorname{Var}(P\mid D)
&=\frac{6\cdot5}{(6+5)^2(6+5+1)}
=\frac{30}{121\cdot12}=\frac5{242}\approx0.02066.
\end{aligned}
$$

Given $p$, the next answer is correct with probability $p$. Averaging over the posterior gives **$6/11$** as the probability of a correct answer. The MAP describes the location of the highest density. The variance measures spread in our uncertainty about $p$.

<!-- page -->

### Solution 3 · Handle a density that grows without bound

**3. Look at the boundary.** With three misses and no clicks, $L(p)=(1-p)^3$. For a $\operatorname{Beta}(a,b)$ prior the first shape stays at $a$ and the second increases by 3.

**First prior.** Starting from $\operatorname{Beta}(1,1)$ gives $\operatorname{Beta}(1,4)$. The density is proportional to $(1-p)^3$. Its area before normalization is

$$
\int_0^1(1-p)^3\,dp
=\left[-\frac{(1-p)^4}{4}\right]_0^1=0-(-1/4)=1/4 .
$$

Multiplying by 4 gives density $4(1-p)^3$. This decreases from the finite limiting height 4 at $p=0$ to zero at $p=1$. By the endpoint convention the MAP is **zero**. The next-click probability is the posterior mean $1/(1+4)=1/5$.

**Second prior.** Starting from $\operatorname{Beta}(1/2,1)$ gives $\operatorname{Beta}(1/2,4)$. Its density is proportional to

$$
p^{1/2-1}(1-p)^{4-1}=\frac{(1-p)^3}{\sqrt p}.
$$

As $p$ decreases toward zero the numerator approaches 1 and the denominator approaches zero. This density grows beyond every finite height. It has **no attained finite maximum**. Its integral is still finite. On $0<p<1$ the expression is positive and bounded above by $1/\sqrt p$, with area

$$
\int_0^1 \frac{1}{\sqrt p}\,dp
=\lim_{c\downarrow0}\left[2\sqrt p\right]_c^1
=\lim_{c\downarrow0}(2-2\sqrt c)=2.
$$

Here $c\downarrow0$ means we move the lower limit toward zero through positive values. The next-click probability is

$$
\frac{1/2}{1/2+4}=\frac{1/2}{9/2}=\frac19.
$$

Both posterior distributions give zero probability to the single point $p=0$. Probability is measured by area, even at an endpoint with a very tall density.

<!-- page -->

### Solution 4 · Check whether a prior was counted twice

**4. Combine two batches.** Write $D_1$ for the morning results and $D_2$ for the afternoon results. Both batches concern the same rate $p$. Conditional independence lets us use the first posterior as the prior for the second batch.

**Step 1. Update in sequence.** Each correct line adds one to the first shape. Each incorrect line adds one to the second shape.

| Stage | New correct | New incorrect | Distribution after this stage |
|:---|---:|---:|:---|
| Start | 0 | 0 | $\operatorname{Beta}(2,3)$ |
| Morning | 3 | 1 | $\operatorname{Beta}(2+3,3+1)=\operatorname{Beta}(5,4)$ |
| Afternoon | 1 | 5 | $\operatorname{Beta}(5+1,4+5)=\operatorname{Beta}(6,9)$ |

**Step 2. Check the full day.** In total there are $3+1=4$ correct and $1+5=6$ incorrect lines. Starting from the original prior gives $\operatorname{Beta}(2+4,3+6)=\operatorname{Beta}(6,9)$. Both shapes exceed one. The MAP is

$$
\frac{6-1}{6+9-2}=\frac5{13}\approx0.3846.
$$

**Step 3. Reproduce the colleague's calculation.** The morning posterior alone is $\operatorname{Beta}(5,4)$. Updating the original prior with the afternoon alone gives $\operatorname{Beta}(2+1,3+5)=\operatorname{Beta}(3,8)$. Multiply the powers in these two densities.

$$
p^4(1-p)^3\,p^2(1-p)^7=p^6(1-p)^{10}.
$$

After rescaling this is $\operatorname{Beta}(7,11)$. Its mode is $(7-1)/(7+11-2)=6/16=3/8=0.375$.

To see the mistake, write $h(p)$ for the prior density and $L_1,L_2$ for the two likelihoods. Each separate posterior already contains a copy of $h$. Their product is proportional to $h(p)^2L_1(p)L_2(p)$. The correct update uses $h(p)L_1(p)L_2(p)$. The extra copy pulls the answer closer to the original prior mode $(2-1)/(2+3-2)=1/3$. Rescaling to area one cannot remove a factor that varies with $p$.

<!-- page -->

### Solution 5 · Hold the peak fixed while changing its weight

**5. Set the strength of a prior.** For an interior beta mode $m$ we require $a>1$ and $b>1$. We know the values of $m$ and $w$. Solve for the two shapes.

$$
\begin{aligned}
m=\frac{a-1}{a+b-2}=\frac{a-1}{w}
&\ \Longrightarrow\ a-1=mw,\\
(a-1)+(b-1)=w
&\ \Longrightarrow\ b-1=w-mw=(1-m)w.
\end{aligned}
$$

Adding 1 to each side gives $a=1+mw$ and $b=1+(1-m)w$. Set $m=1/4$.

| $w$ | $a=1+w/4$ | $b=1+3w/4$ | Prior |
|---:|---:|---:|:---|
| 4 | $1+1=2$ | $1+3=4$ | $\operatorname{Beta}(2,4)$ |
| 20 | $1+5=6$ | $1+15=16$ | $\operatorname{Beta}(6,16)$ |

**Update.** Six successes and two failures increase $a$ by 6 and $b$ by 2. The first posterior is $\operatorname{Beta}(8,6)$ and the second is $\operatorname{Beta}(12,18)$. Thus the two modes are

$$
\frac{8-1}{8+6-2}=\frac7{12}\approx0.5833,\qquad
\frac{12-1}{12+18-2}=\frac{11}{28}\approx0.3929.
$$

The observed fraction is $6/8=0.75$. The heavier prior keeps the fitted value closer to $1/4$.

**Find the threshold.** With arbitrary $w>0$ the posterior mode is $(w/4+6)/(w+8)$. Since the denominator is positive, multiplying by it preserves the inequality.

$$
\begin{aligned}
\frac{w/4+6}{w+8}>\frac12
&\iff w/4+6>w/2+4\\
&\iff 6-4>w/2-w/4\\
&\iff 2>w/4\iff w<8 .
\end{aligned}
$$

The requested range is **$0<w<8$**. At $w=8$, the mode is exactly $(2+6)/(8+8)=1/2$. This threshold concerns a decision based on the mode. A forecast based on the posterior mean uses the shapes themselves as weights.

<!-- page -->

### Solution 6 · One uncertain rate shared by two predictions

**6. Predict two answers.** Let $D$ denote the previous evidence. Let $R_1,R_2$ be the events that the first and second recordings are recognized. The posterior mean of $p$ is $3/(3+2)=3/5$. Each recording has that predictive probability before either result is observed.

**Step 1. Find the probability of two successes.** Start by imagining that the first recording is recognized. This raises the success shape from 3 to 4. The updated distribution is $\operatorname{Beta}(4,2)$, so the chance of recognizing the second recording becomes $4/(4+2)=2/3$.

$$
\begin{aligned}
\Pr(R_1,R_2\mid D)
&=\Pr(R_1\mid D)\Pr(R_2\mid R_1,D)\\
&=\frac35\frac23=\frac25=0.40.
\end{aligned}
$$

**Step 2. Check the product of the separate forecasts.** It is $(3/5)(3/5)=9/25=0.36$. The difference is $2/5-9/25=10/25-9/25=1/25$.

We can explain the difference using the variance. With $p$ given, the chance that both succeed is $p^2$. Averaging over the posterior gives $E[P^2\mid D]$. The product of the separate predictions is $(E[P\mid D])^2$. Subtract.

$$
\begin{aligned}
E[P^2\mid D]-(E[P\mid D])^2
&=\operatorname{Var}(P\mid D)\\
&=\frac{3\cdot2}{(3+2)^2(3+2+1)}
=\frac{6}{25\cdot6}=\frac1{25}.
\end{aligned}
$$

Recognizing one name gives us information about the rate used for the next name. Independence given $p$ allows that link to appear when we average over the uncertainty in $p$.

**Step 3. Change the design.** With independent rates drawn separately for each assistant and independent trials given those rates, observing a success on the first assistant leaves the second rate unchanged. Its predictive probability remains $3/5$. Now the chance of both successes is $(3/5)(3/5)=9/25$.

<!-- page -->

### Solution 7 · Match a penalty to a Gaussian prior

**7. Calibrate a robot.** Write $x_i$ for the $i$th error. The sample mean is $(-1+1+2+2)/4=4/4=1$. The prior favors means near 2. To see how they combine, use the Gaussian density for the four measurements and for the prior.

**Step 1. Collect the squared terms.** The data contribute a term $(x_i-\mu)^2/(2\cdot4)$ for each reading to the negative log-likelihood. The prior contributes $(\mu-2)^2/(2\cdot1)$ to the negative log posterior. All other terms are constant in $\mu$. Write the part to minimize as

$$
C(\mu)=\frac18\sum_{i=1}^4(x_i-\mu)^2+\frac12(\mu-2)^2.
$$

The sum of the observations is 4 and the sum of their squares is $1+1+4+4=10$. Expanding each term as $x_i^2-2\mu x_i+\mu^2$ gives

$$
\sum_i(x_i-\mu)^2=10-2\mu(4)+4\mu^2=10-8\mu+4\mu^2.
$$

**Step 2. Complete the square.**

$$
\begin{aligned}
C(\mu)
&=\tfrac18(10-8\mu+4\mu^2)+\tfrac12(\mu^2-4\mu+4)\\
&=\tfrac54-\mu+\tfrac12\mu^2+\tfrac12\mu^2-2\mu+2\\
&=\mu^2-3\mu+\tfrac{13}{4}
=(\mu-\tfrac32)^2-\tfrac94+\tfrac{13}{4}\\
&=(\mu-\tfrac32)^2+1.
\end{aligned}
$$

The posterior density is proportional to $\exp[-(\mu-3/2)^2]$. Compare this exponent with $-(\mu-m)^2/(2v)$ for Gaussian mean $m$ and variance $v$. The center is $3/2$ and $2v=1$, giving variance $1/2$ in millimeters squared. The density peaks where the square is zero. The posterior mean and MAP both equal **1.5 millimeters**.

**Step 3. Set the penalty.** Multiplication by 8 leaves the minimizing $\mu$ unchanged. The resulting objective is $\sum_i(x_i-\mu)^2+4(\mu-2)^2$. Divide the whole objective by 4 to use a mean squared residual. This gives $\tfrac14\sum_i(x_i-\mu)^2+(\mu-2)^2$. The coefficient on $(\mu-2)^2$ falls from 4 to **1**.

<!-- page -->

### Solution 8 · Locate a density peak after changing units

**8. Change coordinates.** On the probability scale, the $\operatorname{Beta}(2,3)$ density has mode $(2-1)/(2+3-2)=1/3$.

**Step 1. Compute the change in width.** For $z=\ln p-\ln(1-p)$,

$$
\frac{dz}{dp}=\frac1p+\frac1{1-p}
=\frac{1-p+p}{p(1-p)}=\frac1{p(1-p)}.
$$

The slope is positive. The reciprocal slope gives $dp/dz=p(1-p)$. A tiny interval of width $dz$ therefore corresponds to a probability interval of approximate width $p(1-p)\,dz$. Matching the probability in those intervals gives the density on the new scale,

$$
f_Z(z)=12p(1-p)^2\frac{dp}{dz}=12p^2(1-p)^3.
$$

Here $p$ is the probability corresponding to the chosen $z$.

**Step 2. Locate the new peak.** Because $z$ increases with $p$, we can search over $0<p<1$. The powers 2 and 3 are those of a $\operatorname{Beta}(3,4)$ density as a function of $p$, up to a positive constant. The peak occurs at $p=2/(2+3)=2/5$. Its log odds are $z=\ln[(2/5)/(3/5)]=\ln(2/3)$. This differs from the original probability-scale peak of $1/3$.

**Step 3. Compare the same event.** Since $p=1/2$ corresponds to $z=\ln1=0$, the events $P\le1/2$ and $Z\le0$ coincide. Use the probability scale to compute their common area.

$$
\begin{aligned}
\Pr(P\le1/2)&=\int_0^{1/2}12p(1-p)^2\,dp\\
&=\int_0^{1/2}(12p-24p^2+12p^3)\,dp\\
&=\left[6p^2-8p^3+3p^4\right]_0^{1/2}\\
&=\frac64-\frac88+\frac3{16}=\frac{11}{16}.
\end{aligned}
$$

The width factor changes where density is tallest. Both coordinates still give probability $11/16$ to this event.

<!-- page -->

### Solution 9 · Average over two possible sources

**9. Compare two sources.** Let $D$ denote the ordered outcomes pass, pass, fail. Its likelihood given $p$ is $p^2(1-p)$. The density under U is 1. Under V it is $3p^2$, since the area under $p^2$ from zero to one is $1/3$.

**Step 1. Find the evidence for each factory.** Average the likelihood over each factory's distribution of rates.

$$
\begin{aligned}
\Pr(D\mid \mathrm U)
&=\int_0^1 p^2(1-p)\,dp
=\left[\frac{p^3}3-\frac{p^4}4\right]_0^1
=\frac13-\frac14=\frac1{12},\\
\Pr(D\mid \mathrm V)
&=\int_0^1 p^2(1-p)3p^2\,dp
=3\left[\frac{p^5}5-\frac{p^6}6\right]_0^1\\
&=3\left(\frac15-\frac16\right)=\frac3{30}=\frac1{10}.
\end{aligned}
$$

**Step 2. Update the factory probabilities.** Multiplying by the equal prior probabilities $1/2$ gives $1/24=5/120$ and $1/20=6/120$. Their sum is $\Pr(D)=11/120$. Dividing each by this sum gives

$$
\Pr(\mathrm U\mid D)=\frac{5/120}{11/120}=\frac5{11},
\qquad
\Pr(\mathrm V\mid D)=\frac{6/120}{11/120}=\frac6{11}.
$$

**Step 3. Forecast the next test.** For each factory add two successes and one failure to its prior shapes. Under U the new distribution is $\operatorname{Beta}(3,2)$ and the predictive probability is $3/5$. Under V it is $\operatorname{Beta}(5,2)$ with predictive probability $5/7$. Average using the factory probabilities from Step 2.

$$
\Pr(\text{pass next}\mid D)
=\frac5{11}\frac35+\frac6{11}\frac57
=\frac3{11}+\frac{30}{77}=\frac{51}{77}\approx0.6623.
$$

**Step 4. Save only the count.** There are three possible positions for the failure, all equally likely given $p$. The likelihood gains a factor of 3. The evidences become $3/12=1/4$ and $3/10$, and the overall probability becomes $3(11/120)=11/40$. This factor cancels in all posterior calculations. The factory probabilities and the next forecast stay the same.

<!-- page -->

### Solution 10 · Use the event that the system recorded

**10. Interpret a compressed record.** Let $Y$ be the event that the report says yes. This covers one or two detections. At a fixed rate $p$, two misses have probability $(1-p)^2$. Their complement has probability

$$
\Pr(Y\mid p)=1-(1-p)^2=1-(1-2p+p^2)=2p-p^2 .
$$

**Step 1. Normalize the posterior.** The prior density is $2(1-p)$. Multiply by the likelihood and integrate. For the second equality below we use $(1-p)(2p-p^2)=2p-3p^2+p^3$.

$$
\begin{aligned}
\Pr(Y)&=\int_0^1 2(1-p)(2p-p^2)\,dp\\
&=2\left[p^2-p^3+p^4/4\right]_0^1
=2(1-1+1/4)=1/2 .
\end{aligned}
$$

Divide the product by $1/2$ to get $f(p\mid Y)=4(1-p)(2p-p^2)$ on $[0,1]$.

**Step 2. Locate the peak.** Put $u=1-p$, the miss probability. At $p=1-u$ the density has height $4u(1-u^2)=4u-4u^3$. The derivative of this height with respect to $u$ is $4-12u^2$. It vanishes when $3u^2=1$. Only the positive root $u=1/\sqrt3$ is in $[0,1]$. The height rises before that point and falls after it. Converting back, the MAP is **$1-1/\sqrt3\approx0.4226$**.

**Step 3. Forecast another check.** Average the conditional detection probability $p$ against the posterior.

$$
\begin{aligned}
E[P\mid Y]
&=4\int_0^1(2p^2-3p^3+p^4)\,dp\\
&=4\left[\frac{2p^3}3-\frac{3p^4}4+\frac{p^5}5\right]_0^1\\
&=4\left(\frac{40-45+12}{60}\right)=\frac7{15}\approx0.4667 .
\end{aligned}
$$

**Step 4. Check the tempting shortcut.** Exactly one detection would mean one success and one failure, leading to $\operatorname{Beta}(1+1,2+1)=\operatorname{Beta}(2,3)$. This forecasts $2/5=6/15$, too low by $1/15$. The shortcut discards the possibility of two detections, which was compatible with the report.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Which answer belongs in the report?

**Update.** Let $\pi(\theta)$ be a prior density, $x$ the observed record and $L(\theta)=f(x\mid\theta)$ its likelihood. The evidence $m(x)$ averages the likelihood over the prior. For a discrete parameter replace densities by masses and the integral by a sum.

$$
m(x)=\int L(t)\pi(t)\,dt,\qquad
f(\theta\mid x)=\frac{L(\theta)\pi(\theta)}{m(x)} .
$$

**Locate a peak.** MAP maximizes posterior mass or density on the stated scale. For positive factors maximize $\ln L(\theta)+\ln\pi(\theta)$. Inspect endpoints, ties and unbounded densities. A change of coordinate can move the density peak while preserving the probability of each corresponding event.

**Count clicks.** Given $P=p$, assume independent Bernoulli outcomes at a common rate. With prior $\operatorname{Beta}(a,b)$, $k$ clicks and $n-k$ misses, the posterior is $\operatorname{Beta}(A,B)$, where $A=a+k$, $B=b+n-k$ and $S=A+B$.

| Question | Answer |
|:---|:---|
| Which rate fits the record alone? | MLE $k/n$ for $n>0$ |
| Where is the posterior density highest? | MAP $(A-1)/(S-2)$ if $A,B>1$ |
| Which estimate minimizes expected squared error? | Mean $A/S$ |
| How uncertain is the rate? | Variance $AB/[S^2(S+1)]$ |
| Chance of a click on the next impression? | $A/S$ |
| Chance of clicks on both of the next two? | $A(A+1)/[S(S+1)]$ |

If one shape equals 1 and the other exceeds 1, the peak is at 0 for $A=1$ and at 1 for $B=1$. If both equal 1, all rates tie. Any shape below 1 gives an unbounded density. In sequential updates add only new counts.

**Gaussian offset.** With prior mean $m_0$, prior variance $\tau^2$ and known measurement variance $\sigma^2$, put $u=n/\sigma^2$, $v=1/\tau^2$. The posterior mean and MAP are $(u\bar x+vm_0)/(u+v)$, with posterior variance $1/(u+v)$.

**Check the prior.** Compare its predictions with relevant history. Try plausible alternatives and measure performance on fresh observations.

<!-- page -->

### Mini project · Predict clicks on a new article

A news recommender has shown a new article to four readers. None clicked. Should it forecast a zero chance of a click on the next display? A prior based on comparable launches could help. What happens when the recommender moves to a different audience?

We will predict clicks for two audiences, a general home page and a subscriber digest. A **digest** is a collection of articles sent to readers who signed up for it. We will first use the same three forecasting rules for both audiences. As a separate check, we will also calculate a forecast using the digest's own distribution of rates. We specify these comparisons before seeing any future outcomes.

### Step 1. Simulate the starts of many articles

An **impression** is one display of an article. Give each of 100,000 simulated articles four initial impressions. A 1 means a click and a 0 means a miss. We keep exposure equal so we can evaluate even unpopular articles.

For the home page, draw an independent click probability $p$ for each article from $\operatorname{Beta}(2,6)$. Its mean is $2/(2+6)=1/4$. Keep each article's $p$ fixed. Conditional on that $p$, its displays are independent Bernoulli trials. The initial click count $K$ is then binomial with four trials and probability $p$.

```python
import numpy as np

news_rng = np.random.default_rng(1616)
articles = 100_000
n = 4
future = 20

def launch(a, b):
    p = news_rng.beta(a, b, size=articles)
    k = news_rng.binomial(n, p)
    return p, k

p_home, k_home = launch(2, 6)
print("Launch counts", np.bincount(k_home))
```

The seed 1616 lets us repeat the experiment. The array `p_home` holds one hidden probability per article. Passing this array to `binomial` draws a count for each probability. The function `bincount` counts how many articles had each possible number of clicks.

| Clicks in four displays | 0 | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|---:|
| Articles | 38,629 | 33,687 | 18,904 | 7,282 | 1,498 |

For four misses, Section 5.21 predicts $42/110\approx0.3818$ of launches. We observed $38{,}629/100{,}000=0.38629$. The prediction rule for this large group will affect many readers.

<!-- page -->

### Step 2. Freeze three predictions per article

Use only the initial count $k$ and the number of impressions $n$. The **forecast** $q$ is the probability we announce for each future click. For the first rule, use the maximum likelihood estimate. For the other two, use a $\operatorname{Beta}(2,6)$ prior. The posterior shapes are $A=2+k$ and $B=6+n-k$.

For $n=4$, compute the three predictions.

$$
\begin{aligned}
q_{\text{MLE}}&=k/4,\\
q_{\text{MAP}}&=\frac{A-1}{A+B-2}
=\frac{2+k-1}{2+6+4-2}=\frac{k+1}{10},\\
q_{\text{mean}}&=\frac{A}{A+B}
=\frac{2+k}{2+6+4}=\frac{k+2}{12}.
\end{aligned}
$$

Both updated shapes exceed 1, so the interior mode formula is valid even after four misses. MAP uses the peak of the posterior density for $p$. The mean averages click probabilities across the posterior.

```python
def forecast(k, n, a=2, b=6):
    return {
        "MLE": k / n,
        "MAP": (k + a - 1) / (n + a + b - 2),
        "Mean": (k + a) / (n + a + b)
    }

home = forecast(k_home, n)
for name, q in forecast(np.arange(n + 1), n).items():
    print(name, q)
```

Here `forecast` assumes both updated shapes exceed 1. It accepts a single count or an array of counts. We use it first for the observed articles. Then `arange(n + 1)` makes one example of each count from 0 through 4.

| Initial clicks $k$ | MLE | MAP | Posterior mean |
|---:|---:|---:|---:|
| 0 | 0 | 0.10 | 0.1667 |
| 1 | 0.25 | 0.20 | 0.2500 |
| 2 | 0.50 | 0.30 | 0.3333 |
| 3 | 0.75 | 0.40 | 0.4167 |
| 4 | 1 | 0.50 | 0.5000 |

For four misses, the three forecasts are 0, $1/10$ and $2/12=1/6$. Freeze each forecast for the next 20 impressions. This lets us measure how well four early observations alone support a prediction.

<!-- page -->

### Step 3. Score predictions on future impressions

For a binary outcome $y$, the **Brier score** used here is the average of $(y-q)^2$ over impressions. Lower is better. A click costs $(1-q)^2$ and a miss costs $(0-q)^2=q^2$. With $h$ clicks among $m$ future impressions of an article, its score is

$$
\frac{h(1-q)^2+(m-h)q^2}{m}.
$$

For instance, suppose the article receives three clicks in its next 20 impressions. A forecast of 0 scores $3/20=0.15$. A forecast of $1/6$ scores

$$
\frac{3(5/6)^2+17(1/6)^2}{20}
=\frac{75+17}{36\cdot20}=\frac{92}{720}\approx0.12778.
$$

Generate fresh outcomes using the same hidden probabilities as at launch. Use the same outcomes to evaluate all three rules. Since every article receives 20 future displays, averaging the article scores gives every display equal weight.

```python
def brier(h, m, q):
    loss = h * (1-q)**2 + (m-h) * q**2
    return (loss / m).mean()

h_home = news_rng.binomial(future, p_home)
for name, q in home.items():
    print(name, brier(h_home, future, q))

empty = (k_home == 0)
print("Zero at launch", empty.sum(), h_home[empty].sum())
print(h_home[empty].sum() / (future * empty.sum()))
```

| Home page | MLE | MAP | Posterior mean |
|:---|---:|---:|---:|
| Future Brier score | 0.20806 | 0.18298 | 0.18020 |

### Check the four-miss group

The Boolean array `empty` marks articles with no initial clicks. The expression `h_home[empty]` selects their future click counts. Together these articles received 128,191 clicks from $38{,}629\times20=772{,}580$ future displays.

$$
128{,}191/772{,}580\approx0.16593.
$$

That is close to $1/6\approx0.16667$. This is an average across many articles that started alike. Individual articles within the group can still have very different true rates.

<!-- page -->

### Step 4. Reuse the prior for a different audience

Suppose articles in the subscriber digest draw their click probabilities from $\operatorname{Beta}(6,2)$, with mean $6/8=0.75$. This large shift is deliberate. We want to see whether applying the home page prior can hurt. Launch a fresh set of articles, again with four displays each.

Use `digest` for the original three rules. Save a fourth forecast, `updated`, using the posterior mean with the known digest prior. This is a simulation benchmark. A team would need independent information about digest articles to justify those new shapes.

```python
p_digest, k_digest = launch(6, 2)
digest = forecast(k_digest, n)
updated = forecast(k_digest, n, a=6, b=2)["Mean"]
h_digest = news_rng.binomial(future, p_digest)

for name, q in digest.items():
    print(name, brier(h_digest, future, q))

for p, rules in [(p_home, home), (p_digest, digest)]:
    print("Baseline", (p * (1-p)).mean())
    for name, q in rules.items():
        print(name, ((q - p)**2).mean())
```

| Digest, original rules | MLE | MAP | Posterior mean |
|:---|---:|---:|---:|
| Future Brier score | 0.20780 | 0.30319 | 0.29155 |

The MLE now wins among the original three forecasts. To see why, separate the cost of unpredictable outcomes from the cost of a poor probability estimate. For a fixed true probability $p$ and frozen prediction $q$, a future outcome $Y$ gives

$$
\begin{aligned}
E[(Y-q)^2\mid p,q]
&=p(1-q)^2+(1-p)q^2\\
&=p-2pq+pq^2+q^2-pq^2\\
&=p-p^2+p^2-2pq+q^2\\
&=p(1-p)+(p-q)^2 .
\end{aligned}
$$

The first term remains even if we announce $p$ itself. Its simulated average is about 0.1664 in the digest. The posterior mean using the home page prior adds about 0.1252 in squared probability error, for a total expected score near 0.2916. The code can calculate both terms directly because the simulator knows each true $p$.

<!-- page -->

### Step 5. Locate the errors by initial click count

Group the articles by how many clicks they received in their first four impressions. For each group, average its future click counts and divide by 20. Each average estimates the chance of a click given the initial count and the audience.

```python
def by_count(k, h):
    rates = []
    for j in range(n + 1):
        group = (k == j)
        count = group.sum()
        rate = h[group].mean() / future if count else np.nan
        rates.append(rate)
    return np.array(rates)

home_next = by_count(k_home, h_home)
digest_next = by_count(k_digest, h_digest)
print(home_next, digest_next)
```

`group` marks the articles with $j$ initial clicks. The function returns `np.nan`, a marker for a missing value, if a group is empty. Here every group contains articles.

![The lines show forecasts from the original rules at each count. Dots show the future click fractions for articles that began with that count. The home page prior pulls digest forecasts too low.](figures/ch16-project.png)

On the home page the dots follow the posterior mean. In the digest they sit above both predictions using the old prior. For $k=0$, the future click fraction is about 0.501 in the digest. The old mean predicts only $2/12\approx0.167$.

Under the two actual population models, the posterior means at count $k$ are $(k+2)/12$ and $(k+6)/12$. Subtracting them gives a gap of $4/12=1/3$ at **every** count. Even a perfectly recorded click log can be paired with a prior from the wrong audience.

<!-- page -->

### Step 6. Derive the average error for a fixed rate

Will another simulated launch tell the same story? First fix an article's true rate $p$ and imagine repeating its first $n$ impressions. All three forecasts can be written as $q=(K+r)/(n+w)$, where $r$ adjusts the numerator and $w$ adjusts the denominator.

| Rule | $r$ | $w$ | Formula |
|:---|---:|---:|:---|
| MLE | 0 | 0 | $K/n$ |
| MAP | 1 | 6 | $(K+1)/(n+6)$ |
| Posterior mean | 2 | 8 | $(K+2)/(n+8)$ |

Subtract $p$ from the forecast. Separate the random difference between the count and its mean from the adjustment to the forecast.

$$
q-p=\frac{K+r-p(n+w)}{n+w}
=\frac{(K-np)+(r-wp)}{n+w}.
$$

Given $p$, the binomial count has mean $np$ and variance $np(1-p)$. Write $D=K-np$. Then $E[D\mid p]=0$ and $E[D^2\mid p]=np(1-p)$. The expected squared error, also called the **risk** at $p$, is

$$
\begin{aligned}
E[(q-p)^2\mid p]
&=\frac{E[D^2\mid p]+2(r-wp)E[D\mid p]+(r-wp)^2}{(n+w)^2}\\
&=\frac{np(1-p)+(r-wp)^2}{(n+w)^2}.
\end{aligned}
$$

```python
adjustments = {"MLE": (0, 0), "MAP": (1, 6), "Mean": (2, 8)}

def risk_at(p, n, r, w):
    return (n*p*(1-p) + (r-w*p)**2) / (n+w)**2

for p in (0.25, 0.75):
    for name, (r, w) in adjustments.items():
        print(p, name, risk_at(p, n, r, w))
```

For $p=0.75$ and $n=4$, MAP gives

$$
\frac{4(0.75)(0.25)+(1-6\cdot0.75)^2}{(4+6)^2}
=\frac{0.75+12.25}{100}=0.13.
$$

For $p=0.25$, the squared adjustment falls to $(1-1.5)^2=0.25$. The risk becomes $(0.75+0.25)/100=0.01$. The same adjustment is costly for one rate and helpful for the other.

<!-- page -->

### Step 7. Average over articles and check the simulation

Now let $P$ be a randomly selected article's hidden probability. Write $\mu=E[P]$ for the audience mean. Our two beta distributions have $\mu=1/4$ and $\mu=3/4$. Swapping their shapes leaves their variance unchanged.

$$
\operatorname{Var}(P)=\frac{2\cdot6}{8^2(8+1)}=\frac1{48}.
$$

Use $E[P^2]=\operatorname{Var}(P)+\mu^2$ and $\mu(1-\mu)=3/16$ in both audiences. Then

$$
E[P(1-P)]=\mu-\mu^2-\frac1{48}
=\frac3{16}-\frac1{48}=\frac16.
$$

Next write $r-wP=(r-w\mu)-w(P-\mu)$. Square this expression and average. The middle term vanishes because $E[P-\mu]=0$, leaving

$$
E[(r-wP)^2]=(r-w\mu)^2+w^2 E[(P-\mu)^2]
=(r-w\mu)^2+\frac{w^2}{48}.
$$

Use both averages in Step 6. This function gives the average squared probability error over new articles and initial click counts in our two populations.

```python
def risk(mu, n, r, w):
    return (n/6 + w**2/48 + (r-w*mu)**2) / (n+w)**2

for mu, p, rules in [(0.25, p_home, home),
                     (0.75, p_digest, digest)]:
    for name, (r, w) in adjustments.items():
        exact = risk(mu, n, r, w)
        errors = (rules[name] - p)**2
        se = errors.std(ddof=1) / np.sqrt(articles)
        print(mu, name, exact, errors.mean(), se)
        assert abs(errors.mean() - exact) < 5 * se
```

| Audience | Error | MLE | MAP | Posterior mean |
|:---|:---|---:|---:|---:|
| Home | Exact | 0.04167 | 0.01667 | 0.01389 |
| Home | Simulated | 0.04163 | 0.01661 | 0.01382 |
| Digest | Exact | 0.04167 | 0.13667 | 0.12500 |
| Digest | Simulated | 0.04148 | 0.13680 | 0.12516 |

The code estimates the standard error of each simulation average using the sample standard deviation of the squared errors, `std(ddof=1)`, divided by the square root of the number of independent articles. Every difference falls within five such standard errors in this run.

<!-- page -->

### Step 8. Decide whether to change the prior

Add the baseline $1/6$ from Step 7 to the squared probability error to obtain the expected Brier score. Compare the original rules with four and 40 initial impressions per digest article. Also score the forecast we saved using the known digest prior.

```python
for size in (4, 40):
    for name, (r, w) in adjustments.items():
        print(size, name, 1/6 + risk(0.75, size, r, w))

print("Updated mean", brier(h_digest, future, updated))
```

| Digest, original rules | MLE | MAP | Posterior mean |
|:---|---:|---:|---:|
| Expected score after 4 impressions | 0.20833 | 0.30333 | 0.29167 |
| Expected score after 40 impressions | 0.17083 | 0.17596 | 0.17708 |

With ten times as many initial impressions, the old prior has less influence. For example, its weight in the posterior mean falls from $8/(4+8)=2/3$ to $8/(40+8)=1/6$. At 40 impressions, the MLE still leads these three forecasts in the digest.

**What if the prior fits the new audience?** For the updated digest forecast, $r=6$ and $w=8$. With $\mu=3/4$, we have $r-w\mu=6-8(3/4)=0$. At four impressions the expected score is

$$
\frac16+\frac{4/6+8^2/48+0^2}{(4+8)^2}
=\frac16+\frac{2}{144}=\frac{13}{72}\approx0.18056.
$$

On the two million future digest impressions the score was 0.18017. This comparison uses the same outcomes as the original rules.

> **Example recommendation.** For the home page, use the posterior mean to forecast clicks under squared loss. For the digest, the old prior pulls estimates too low. Check a new prior using comparable historical launches, then test the frozen rule on another set of articles before using it.

### Your turn

Change `n = 4` to `n = 40` and run the project again. Compare the simulated digest scores with the second row of the table. Report the change in the gap between the MLE and the old posterior mean. Explain why the expected score for the MLE approaches $1/6$ as $n$ grows.

> **Next chapter.** How much could an estimate move if we collected another sample? Chapter 17 introduces confidence intervals and bootstrapping, a method that draws new samples from observed data.
