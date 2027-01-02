# Chapter 20 · Entropy, cross-entropy, Kullback–Leibler divergence and mutual information

## 1. Why it matters in AI

Two delivery apps warn the same customers. One says a long route has a 75% chance of arriving late. The other says 99%. Both get the same number of warnings right. Which forecast would you trust when deciding whether to leave work early?

Take the 2 km and 6 km trips from Chapter 19. A delivery is late if it takes more than 30 minutes. Both apps warn when their predicted probability exceeds 50%.

| Route | On time | Late | App A predicts late | App B predicts late |
|:---|---:|---:|---:|---:|
| Short, 2 km | 3 | 1 | 25% | 1% |
| Long, 6 km | 1 | 3 | 75% | 99% |

**Accuracy** is the fraction of correct decisions. Each app gets three short and three long trips right, so both score $6/8=75\%$. On two trips, one short trip that was late and one long trip that was on time, B assigned the observed label only a 1% chance.

We will measure four things. **Entropy** measures uncertainty in the outcomes. **Cross-entropy** measures the average cost of using a forecast. **Kullback–Leibler divergence**, or **KL divergence**, measures the extra cost of using the wrong probabilities. **Mutual information** (MI) measures how much knowing the route can reduce our uncertainty about lateness.

### A real example from image recognition

A **classifier** assigns observations to categories. In [*ImageNet Classification with Deep Convolutional Neural Networks*](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (2012), Alex Krizhevsky, Ilya Sutskever and Geoffrey Hinton trained an image classifier to give high probability to the correct category. Their objective averaged the log probability of the correct answer over training images. Changing the sign gives the cross-entropy loss we will derive for any number of categories.

> **Your goal.** Measure what a feature tells you, what a forecast costs you and how much of the available information your model actually uses.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Separate the process from the forecast

A **random variable** is a numerical or categorical outcome before we learn its value. Let $Y$ be the delivery label. Write $Y=1$ for late and $Y=0$ for on time. A **feature** is information available when we predict. Here the feature $X$ is the route group, short or long.

A **probability distribution** assigns a nonnegative probability to each possible outcome, with total one. We write $P$ for the distribution that generates outcomes and $Q$ for a forecast. These are two different roles. A forecast can agree with the generating distribution or disagree with it.

| Symbol | Meaning | Long-route example |
|:---|:---|:---|
| $p_y$ | True probability of outcome $y$ | $p_1=0.75$ |
| $q_y$ | Forecast probability of outcome $y$ | $q_1=0.99$ |
| $n_y$ | Number of observed outcomes equal to $y$ | $n_1=3$ |
| $\hat p_y$ | Observed fraction, $n_y/n$ for $n$ cases | $\hat p_1=3/4$ |

The list of observed fractions is the **empirical distribution** $\widehat P$. It describes the sample exactly. The population probabilities for future deliveries are usually unknown.

### Our convention for the teaching example

For the calculations about the eight trips, imagine a simulator that chooses one of those eight records uniformly on every draw, allowing repeats. Under that artificial population the table gives the **exact** probabilities, so we can separate mathematical facts from uncertainty about estimation. The long-route probabilities in label order $(0,1)$ are

$$
P=(0.25,0.75),\qquad Q_A=(0.25,0.75),\qquad Q_B=(0.01,0.99).
$$

For actual future deliveries the table is evidence about the probabilities. Four observed long trips could not establish an exact population rate. Later we will fit forecasts from a sample and evaluate them on fresh observations.

<!-- page -->

### 2.2 Expectation means weighting by the right distribution

Let $\mathcal Y$ be a finite list of possible outcomes for $Y$. A function $g$ assigns a number to each outcome. Its **expectation** under $P$ is the average we would approach over many independent repetitions from $P$ when the values are finite.

$$
E_P[g(Y)]=\sum_{y\in\mathcal Y}p_y\,g(y).
$$

The symbol $\sum$ means add one term for each outcome. The subscript $P$ tells us which distribution supplies the weights. A table of costs may be chosen by someone else.

Imagine charging one unit when a long trip is late and five units when it is on time. These are invented costs, $g(1)=1$ and $g(0)=5$. In our long-route population,

$$
E_P[g(Y)]=0.25(5)+0.75(1)=1.25+0.75=2.
$$

If we instead used App B's own probabilities as weights, we would obtain

$$
E_{Q_B}[g(Y)]=0.01(5)+0.99(1)=0.05+0.99=1.04.
$$

The cost table stayed fixed. Changing who supplies the weights changed the question. Cross-entropy will get its weights from the population and its costs from the forecast.

### Convert a sample average into a weighted average

For observed values $y_1,\ldots,y_n$, all rows with label $y$ have the same cost $g(y)$. Collect those $n_y$ rows together.

$$
\frac1n\sum_{i=1}^n g(y_i)
=\frac1n\sum_{y\in\mathcal Y}n_y g(y)
=\sum_{y\in\mathcal Y}\hat p_y g(y).
$$

When each row has a different forecast, we must also keep track of the input or forecast for each row. A count of late deliveries alone cannot tell us which late deliveries surprised the model.

<!-- page -->

### 2.3 Read a joint probability table

A **joint distribution** gives probabilities for pairs. Write $p_{xy}=\Pr(X=x,Y=y)$, where $\Pr$ means probability. Divide the eight counts by eight to get the population table.

| $X$ | On time, $Y=0$ | Late, $Y=1$ | Route total |
|:---|---:|---:|---:|
| Short | $3/8$ | $1/8$ | $4/8$ |
| Long | $1/8$ | $3/8$ | $4/8$ |
| Label total | $4/8$ | $4/8$ | 1 |

The **marginal distributions** are the row and column totals. Write $p_x=\sum_y p_{xy}$ for the probability of route $x$ and $p_y=\sum_x p_{xy}$ for the probability of label $y$. The subscript shows which variable's values we are using.

A **conditional distribution** describes the outcome after learning the input. For a row with $p_x>0$, divide each cell by its row total.

$$
p_{y\mid x}=\Pr(Y=y\mid X=x)=\frac{p_{xy}}{p_x},
\qquad p_{xy}=p_x p_{y\mid x}.
$$

For a long route the probability of a late trip is $(3/8)/(4/8)=3/4$. For a short route it is $(1/8)/(4/8)=1/4$. When $p_x=0$, the row cannot occur and the ratio would divide by zero. We omit that row when averaging conditional quantities.

### A reference for no relationship

Variables are **independent** if $p_{xy}=p_xp_y$ for every pair. The product then gives each cell's probability without any adjustment for the other variable. With our marginal probabilities, independence would give $(1/2)(1/2)=1/4$ in every cell.

The actual long-and-late cell has mass $3/8$, above $1/4$. The short-and-late cell has mass $1/8$, below $1/4$. Mutual information will compare the entire observed pattern to this independent reference.

<!-- page -->

### 2.4 Logarithms turn multiplication into addition

For $u>0$, the **base-two logarithm** $\log_2 u$ is the exponent that makes $2^{\log_2 u}=u$. Thus $\log_2 8=3$ and $\log_2(1/8)=-3$. A **bit** is the unit of information we use with base-two logs. One bit of information resolves one choice between two equally likely outcomes.

For positive $u,v$ let $a=\log_2 u$ and $b=\log_2 v$. Then $u=2^a$ and $v=2^b$. Apply the ordinary exponent rules and take logs.

$$
\begin{aligned}
uv&=2^a2^b=2^{a+b}
&&\Longrightarrow\quad \log_2(uv)=a+b,\\
u/v&=2^a/2^b=2^{a-b}
&&\Longrightarrow\quad \log_2(u/v)=a-b.
\end{aligned}
$$

For a positive probability $p$, the **surprise** of seeing its outcome is $-\log_2 p$. Since $p\le1$, the log is at most zero. The minus sign makes the surprise nonnegative.

| Probability $p$ | 1 | $1/2$ | $1/4$ | $1/8$ | $1/16$ |
|:---|---:|---:|---:|---:|---:|
| Surprise in bits | 0 | 1 | 2 | 3 | 4 |

### Convert bits to the units in Chapter 19

The natural log $\ln$ uses base $e\approx2.71828$. With natural logs we call the information unit a **nat**. Starting from $2^a=u$, take natural logs to get $a\ln2=\ln u$. Divide by the positive number $\ln2$.

$$
\log_2 u=\frac{\ln u}{\ln2},\qquad
\text{bits}=\frac{\text{nats}}{\ln2}.
$$

One bit equals $\ln2\approx0.693147$ nats. One nat equals $1/\ln2\approx1.442695$ bits. Unless we explicitly say otherwise, every information quantity in this chapter uses bits.

<!-- page -->

### 2.5 Two slope facts for the proofs

A **derivative** measures how quickly a function changes as we vary its input. For a function $f$ its derivative $f'(u)$ is the value approached by $[f(u+h)-f(u)]/h$ as the nonzero step $h$ shrinks toward zero. A positive derivative throughout an interval means the function increases there. A negative one means it decreases.

Chapter 19 showed that $d(\ln u)/du=1/u$ for $u>0$. For a quick check, put $v=\ln u$, so $e^v=u$. Differentiating both sides uses the **chain rule**, which multiplies the outside slope by the inside slope. This gives $e^v(dv/du)=1$, hence $dv/du=1/e^v=1/u$.

Since $\log_2 u=(\ln u)/\ln2$, we also have

$$
\frac{d}{du}\log_2 u=\frac{1}{u\ln2}.
$$

### A product of two changing quantities

The **product rule** says that the derivative of $f(u)g(u)$ is $f'(u)g(u)+f(u)g'(u)$. To see why, add and subtract $f(u+h)g(u)$ in the change of the product and divide by the step.

$$
\begin{aligned}
&\frac{f(u+h)g(u+h)-f(u)g(u)}h\\
&=f(u+h)\frac{g(u+h)-g(u)}h
+g(u)\frac{f(u+h)-f(u)}h.
\end{aligned}
$$

As $h$ shrinks, differentiable functions approach their values at $u$. The two terms approach $f(u)g'(u)$ and $g(u)f'(u)$. For example, with $f(u)=u$ and $g(u)=\ln u$,

$$
\frac{d}{du}(u\ln u)=1\cdot\ln u+u\frac1u=\ln u+1.
$$

These rules will let us locate the maximum uncertainty of a binary label and prove that an incorrect probability forecast cannot improve the population's average log loss.

<!-- page -->

## 3. Intuition in plain English

### 3.1 Send a message using yes-or-no questions

Imagine a small dispatch screen that sends one of four messages, A, B, C or D. It can send only a 0 or a 1 at each step. Two digits per message would work, using 00, 01, 10 and 11. But A arrives half the time. Can we spend less on A and more on the rare messages?

Ask first whether the message is A. If it is, send 0 and stop. Otherwise send 1 and narrow down the remaining choices. A **codeword** is the string of digits representing a message. A **prefix code** lets us recognize the end of a word because no complete word starts another one.

![Follow the branches from the start to a letter. A needs one bit, B needs two and the two rare messages need three each.](figures/ch20-code.svg)

For probabilities $1/2,1/4,1/8,1/8$, the average number of digits sent is

$$
\tfrac12(1)+\tfrac14(2)+\tfrac18(3)+\tfrac18(3)=1.75.
$$

The code saves a quarter of a bit per message on average. There is no fractional digit in any one message. The fraction describes a long-run average. Try reading `010111` by stopping whenever you reach a letter. You get `0`, `10` and `111`, which means A, B, D.

<!-- page -->

### 3.2 How much do we still need to learn?

Now imagine a screen showing only “on time” or “late.” If the delivery is always on time, someone who knows the rule already knows the next label. If both outcomes are equally likely, one yes-or-no answer resolves a completely open choice.

Between these extremes an outcome can be rare enough to be very surprising, yet happen so seldom that it contributes little to the average. **Entropy** is the average surprise calculated using the actual probabilities. Write $h_2(p)$ for the entropy of a binary outcome whose chance of 1 is $p$.

![Binary entropy is zero at either certain outcome and reaches one bit at equal chances. Exchanging the names of the labels leaves the uncertainty unchanged.](figures/ch20-entropy.svg)

Consider $p=1/4$. A late trip costs two bits of surprise. An on-time trip costs $-\log_2(3/4)\approx0.415$ bits. Their average is

$$
(1/4)(2)+(3/4)(0.415)\approx0.811\text{ bits}.
$$

At $p=3/4$ the same calculation swaps the two labels, so the answer stays 0.811 bits. These two populations are equally uncertain even though their best guesses are different.

For a single binary message with both outcomes possible, any prefix code still needs at least one digit per outcome. In Section 5 we will see how groups of messages can bring the average closer to entropy.

<!-- page -->

### 3.3 Compare the forecast with what happened

Imagine a scorekeeper who charges a model $-\log_2 q$ bits whenever the model gave the observed outcome probability $q$. The model chooses probabilities before seeing the result. The world chooses which bill it pays.

At a true 75% chance of lateness, a model that reports 99% will have many tiny bills. It will also have a very large bill about one time in four. The average bill is the **cross-entropy**. Subtract the smallest achievable average bill, the entropy, to find the **KL divergence** from truth to forecast.

![Each point uses the same population with a 75% late rate. The vertical gap between the average loss at a prediction and the minimum is the extra cost of that forecast.](figures/ch20-forecast.svg)

At 75% the average charge is about 0.811 bits. A model forecasting 90% pays about 0.944 bits, still better than always predicting 50%, which costs one bit. At 99% it pays about 1.672 bits. Its certainty on the wrong cases has become expensive.

Changing a forecast from 75% to 99% leaves a warning at the 50% cutoff unchanged. The full probability matters when people use forecasts for decisions at other cutoffs or when we score the probabilities themselves.

<!-- page -->

### 3.4 Put a price on a clue

Before seeing distance, imagine trying to predict the label of a uniformly chosen trip from the opening table. Four trips are late and four are on time. The uncertainty is one bit.

Now someone gives you the route group. On a short route the late chance falls to $1/4$. On a long route it rises to $3/4$. Each group has about 0.811 bits of uncertainty left. The average amount saved by knowing the group is **mutual information**.

![The same eight trips before and after the route is revealed. The one bit of initial uncertainty splits into about 0.189 bits learned and 0.811 bits still unresolved.](figures/ch20-information.svg)

The saving is $1-0.811\approx0.189$ bits per trip. This is an average over the paired route and label values. A clue can even make a particular observed outcome more surprising. If the trip is short but arrives late, the probability assigned to the label fell from $1/2$ to $1/4$ when we learned the route.

**A clue and a model are separate things.** A correct use of the clue saves 0.189 bits on average. App B sees exactly the same clue and pays more than one bit. The next sections explain how we can measure both the opportunity and the cost of using it poorly.

<!-- page -->

## 4. Formal definitions

### 4.1 Surprise and Shannon entropy

We use a finite outcome set $\mathcal Y$ with $m\ge1$ categories. The **support** of a distribution $P$ is the set $S_P=\{y\in\mathcal Y:p_y>0\}$. On this set define the **self-information** or surprise of $y$ by

$$
s_P(y)=-\log_2 p_y=\log_2(1/p_y).
$$

The **Shannon entropy** is the expected self-information.

$$
H(P)=H(Y)=E_P[s_P(Y)]
=-\sum_{y\in S_P}p_y\log_2 p_y.
$$

Writing $H(Y)$ emphasizes the variable. Writing $H(P)$ emphasizes the list of probabilities. The name honors Claude Shannon, whose 1948 paper *A Mathematical Theory of Communication* developed this quantity for communication systems.

### The zero convention

A category of probability zero is never drawn from $P$. Its contribution to the average is zero. We use $0\log_2 0=0$ **inside such sums** as shorthand for skipping the entry. The ordinary logarithm of zero has no finite value. Section 5 also checks that the weighted contribution approaches zero as a probability decreases to zero.

For a Bernoulli variable, one with $\Pr(Y=1)=p$ and $\Pr(Y=0)=1-p$, the two entries give

$$
h_2(p)=-p\log_2p-(1-p)\log_2(1-p).
$$

Using the convention, $h_2(0)=h_2(1)=0$. At $p=1/2$ each of the two terms contributes half a bit.

**Scope.** Each distribution here is a list of probabilities. A density for a continuous measurement can exceed one, and a single exact measurement can have probability zero. Inserting density heights as if they were category probabilities changes the problem. We discuss this boundary in Section 8.

<!-- page -->

### 4.2 Cross-entropy and KL divergence

Let $P$ and $Q$ be distributions on the same named categories in the same order. Define the **cross-entropy** from $P$ to $Q$ as the expected surprise assigned by $Q$ to observations drawn from $P$.

$$
H(P,Q)=E_P[s_Q(Y)]=-\sum_{y\in S_P} p_y\log_2 q_y.
$$

Define the **Kullback–Leibler divergence**, also called **relative entropy**, as the expected log ratio of the two probabilities under $P$.

$$
D_{\mathrm{KL}}(P\Vert Q)=
\sum_{y\in S_P}p_y\log_2\frac{p_y}{q_y}.
$$

Read $P\Vert Q$ as “$P$ relative to $Q$.” The double bar separates the arguments. Both formulas use weights $p_y$. Section 5 proves that the second quantity is exactly the extra cost in the first.

### What happens at zero?

| True entry $p_y$ | Forecast $q_y$ | Contribution to cross-entropy and KL |
|:---|:---|:---|
| Zero | Any value | Zero for both. Skip the entry. |
| Positive | Positive | Use the displayed formulas. |
| Positive | Zero | Both totals are positive infinity. |

The last case says the forecast rules out something that can happen. The surprise of that outcome grows without bound as the forecast tends to zero. Even a small positive weight makes the expected cost unbounded.

For our finite lists, both quantities are finite exactly when $S_P\subseteq S_Q$, meaning every outcome possible under $P$ also has positive probability under $Q$. A forecast can put mass outside $S_P$. It then has less mass available for the outcomes that do happen.

<!-- page -->

### 4.3 Joint and conditional entropy

Let $X$ and $Y$ range over finite sets $\mathcal X$ and $\mathcal Y$. The **joint entropy** is the entropy of a pair, treating each possible pair as one outcome.

$$
H(X,Y)=-\sum_{x,y:\ p_{xy}>0}p_{xy}\log_2 p_{xy}.
$$

For one possible feature value $x$, the **entropy given that value** is the entropy of the row after dividing by its total.

$$
H(Y\mid X=x)
=-\sum_{y:\ p_{y\mid x}>0}p_{y\mid x}\log_2 p_{y\mid x}.
$$

The **conditional entropy** $H(Y\mid X)$ averages these row entropies over the feature distribution. In this chapter, sums over conditioning values include only positive-probability values.

$$
H(Y\mid X)=\sum_{x:\ p_x>0}p_x H(Y\mid X=x).
$$

Vertical bars in these expressions mean “given.” A specific observed value such as $X=\text{short}$ chooses one row. The variable $X$ alone after the bar calls for an average over rows.

### A notation trap

Our $H(P,Q)$ denotes cross-entropy between two distributions on one list of outcomes. Our $H(X,Y)$ denotes the entropy of the joint distribution of two random variables. Other books may use different notation. Ask whether the inputs are two probability lists to compare or two variables observed together.

If 90% of routes are short and 10% long, use weights 0.9 and 0.1 in the conditional average. Using equal weights changes the population mix to 50–50. If the two row entropies agree, the numerical average stays the same despite that change.

<!-- page -->

### 4.4 Mutual information

Define the distribution $P_XP_Y$ on pairs by giving each pair $(x,y)$ the product $p_xp_y$. It has the same separate marginal distributions as the original pair, with independence imposed. Its probabilities sum to $\sum_x p_x\sum_y p_y=1$.

The **mutual information** between $X$ and $Y$ is the KL divergence between the actual joint distribution $P_{XY}$ and this independent reference.

$$
\begin{aligned}
I(X;Y)&=D_{\rm KL}(P_{XY}\Vert P_XP_Y)\\
&=\sum_{x,y:\ p_{xy}>0}p_{xy}
\log_2\frac{p_{xy}}{p_xp_y}.
\end{aligned}
$$

The quantity inside the average, $\log_2[p_{xy}/(p_xp_y)]$, is called **pointwise mutual information**. It concerns just one observed pair. If $p_{xy}>0$, both marginals are positive because each includes that cell. This makes the log ratio well defined on every contributing cell.

| Joint probability compared with $p_xp_y$ | Ratio | Pointwise information |
|:---|:---|:---|
| Higher | Above 1 | Positive |
| Equal | 1 | Zero |
| Lower but positive | Below 1 | Negative |

The sum can never be negative, even when some individual terms are negative. We will prove this and show why the sum equals $H(Y)-H(Y\mid X)$.

### Information after another clue

For a third finite variable $Z$, **conditional mutual information** is mutual information calculated inside each $Z=z$ group and then averaged.

$$
I(X;Y\mid Z)=
\sum_{z:\ p_z>0} p_z
D_{\rm KL}(P_{XY\mid z}\Vert P_{X\mid z}P_{Y\mid z}).
$$

Here $P_{XY\mid z}$ is the probability table for the pair within that group, and the product uses its own row and column totals. This asks what $X$ still tells us about $Y$ after we learn $Z$.

<!-- page -->

### 4.5 Define the loss for a model with inputs

For every input $x$ let $Q(\cdot\mid x)$ be a forecast distribution over labels. The dot stands for the full list of possible labels. Write $q_{y\mid x}$ for the probability it assigns to $y$. The **population log loss** is the expected cost of predicting a fresh label with this fixed rule.

$$
L(Q)=E_{P_{XY}}[-\log_2 q_{Y\mid X}]
=-\sum_{x,y:\ p_{xy}>0}p_{xy}\log_2 q_{y\mid x}.
$$

Some authors call this a conditional cross-entropy. Our notation $L(Q)$ leaves the generating process implicit. The **sample log loss** for $n$ observed pairs $(x_i,y_i)$ is

$$
\widehat L_n(Q)=-\frac1n\sum_{i=1}^n\log_2 q_{y_i\mid x_i}.
$$

A **training set** is used to choose the model. A **test set** is kept separate for evaluating the fixed choices. If test observations are independent draws from the target population, independent of the fitting and selection process, their sample average estimates the population loss of the fitted rule. For finite expected loss its expectation equals that loss.

### Which uncertainty are we reporting?

| Calculation | Question |
|:---|:---|
| $H(Q(\cdot\mid x))$ | How spread out is the model's own forecast? |
| $H(P(\cdot\mid x))$ | How variable is the label at this input? |
| $H(P(\cdot\mid x),Q(\cdot\mid x))$ | What does this model pay here on average? |
| $H(Y\mid X)$ | How much label uncertainty remains across inputs? |

A forecast of 99% has low entropy of its own distribution. Evaluating it against a population where the event happens 75% of the time gives a different number. Always name the distribution that generates observations and the one that scores them.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Why measure surprise with a logarithm?

Suppose a number $s(p)$ measures the surprise of an outcome with probability $p>0$. Require that less probable outcomes be at least as surprising, that one fair binary choice give one bit and that surprises of independent outcomes add. Independence makes the joint probability a product. Thus

$$
s(1/2)=1,\qquad s(pq)=s(p)+s(q).
$$

Since $s(1)=s(1\cdot1)=2s(1)$, certainty costs zero. Repeated multiplication gives $s(p^n)=ns(p)$ for positive integers $n$. In particular $s(2^{-m})=m$ for every nonnegative integer $m$.

### Extend from powers of two to every probability

Put $r=-\log_2 p$, so $r\ge0$ and $p=2^{-r}$. For any positive integer $n$ let $m=\lfloor nr\rfloor$, the largest integer no greater than $nr$. Therefore $m\le nr<m+1$. Since $2^{-u}$ decreases as $u$ increases,

$$
2^{-(m+1)}<2^{-nr}=p^n\le 2^{-m}.
$$

Rarer events have at least as much surprise. Reading the inequalities from the most probable end gives

$$
m=s(2^{-m})\le s(p^n)\le s(2^{-(m+1)})=m+1.
$$

Replace $s(p^n)$ by $ns(p)$ and divide by $n$. Both $s(p)$ and $r$ lie between $m/n$ and $(m+1)/n$. These endpoints differ by $1/n$. If two fixed numbers differed by any positive amount, we could choose $n$ so large that $1/n$ was smaller than that amount. They must be equal.

$$
s(p)=r=-\log_2 p.
$$

The logarithm turns a sequence of independent outcomes into a sum of individual surprises. That makes it possible to keep a running total for a whole dataset.

<!-- page -->

### 5.2 Average the surprise, including rare outcomes

For $Y$ drawn from $P$, outcome $y$ occurs with probability $p_y$ and costs $-\log_2 p_y$ bits. The expectation rule gives

$$
E_P[s_P(Y)]=\sum_{y\in S_P}p_y(-\log_2 p_y)=H(P).
$$

Each term is nonnegative. A term with $0<p_y<1$ is strictly positive because its logarithm is negative. Therefore $H(P)=0$ precisely when one outcome has probability one.

### A very rare event can contribute very little

Consider a positive probability $p$ getting closer to zero. Set $r=-\log_2 p$, so $p=2^{-r}$. The contribution to entropy is $r/2^r$. The numerator grows without bound, but so does the denominator. Which wins?

Let $m=\lfloor r\rfloor$. Then $m\le r<m+1$ and $2^r\ge2^m$. For $m\ge2$, there are $2^m$ binary strings of length $m$. Among them, exactly $\binom m2=m(m-1)/2$ have two ones. Counting this subset gives $2^m\ge m(m-1)/2$. Consequently

$$
0\le\frac{r}{2^r}
\le\frac{m+1}{2^m}
\le\frac{2(m+1)}{m(m-1)}
=\frac{2(1+1/m)}{m-1}.
$$

As $p$ decreases to zero, $m$ grows without bound and the last fraction approaches zero. The quantity it bounds must approach zero too. This justifies the zero contribution convention.

Compare a surprise of 10 bits at probability $1/1024$ with 20 bits at probability $1/1{,}048{,}576$. The first contributes about $0.00977$ bits on average and the second only $0.0000191$.

This argument concerns a probability weighting **its own** log. If the true probability stays positive while a model's forecast tends to zero, the weight does not shrink. The model's average cost then grows without bound.

<!-- page -->

### 5.3 Find the most uncertain binary distribution

For $0<p<1$, convert the two logarithms to natural logs so that we can use the derivatives from Section 2.5.

$$
h_2(p)=-\frac{p\ln p+(1-p)\ln(1-p)}{\ln2}.
$$

The derivative of the first product is $\ln p+1$. The second product contains $1-p$, whose slope is $-1$. Apply the product and chain rules.

$$
\begin{aligned}
\frac{d}{dp}\big[(1-p)\ln(1-p)\big]
&=(-1)\ln(1-p)+(1-p)\frac{-1}{1-p}\\
&=-\ln(1-p)-1.
\end{aligned}
$$

Combine the two derivatives and cancel the constants.

$$
\begin{aligned}
h_2'(p)
&=-\frac{\ln p+1-\ln(1-p)-1}{\ln2}\\
&=\frac{\ln(1-p)-\ln p}{\ln2}\\
&=\log_2\frac{1-p}{p}.
\end{aligned}
$$

The slope is zero exactly when the ratio is 1. Solve $1-p=p$, giving $p=1/2$. Check both sides.

| Range | Ratio $(1-p)/p$ | Slope | Entropy |
|:---|:---|:---|:---|
| $0<p<1/2$ | Greater than 1 | Positive | Increasing |
| $p=1/2$ | 1 | Zero | At the peak |
| $1/2<p<1$ | Less than 1 | Negative | Decreasing |

The two endpoints have zero entropy. At the peak,

$$
h_2(1/2)=-\tfrac12(-1)-\tfrac12(-1)=1\text{ bit}.
$$

The formula is unchanged by replacing $p$ with $1-p$ because that swaps the two terms. This proves the symmetry and maximum shown in Figure 2.

<!-- page -->

### 5.4 Separate unavoidable uncertainty from forecast error

Assume $q_y>0$ whenever $p_y>0$. For each possible observed outcome compare the model's surprise with the surprise a correct forecast would assign.

$$
\begin{aligned}
s_Q(y)-s_P(y)
&=-\log_2 q_y-(-\log_2 p_y)\\
&=\log_2 p_y-\log_2 q_y\\
&=\log_2(p_y/q_y).
\end{aligned}
$$

If $q_y>p_y$, this difference is negative. A forecast can beat the true probabilities **on a particular outcome**. For instance, a model forecasting 99% late pays almost nothing whenever a trip is late.

Average over all outcomes under the same distribution $P$. Use the definition of KL and expand the log ratio.

$$
\begin{aligned}
D_{\rm KL}(P\Vert Q)
&=\sum_{y\in S_P}p_y\log_2\frac{p_y}{q_y}\\
&=\sum_{y\in S_P}p_y\log_2 p_y
 -\sum_{y\in S_P}p_y\log_2 q_y\\
&=-H(P)+H(P,Q).
\end{aligned}
$$

Add $H(P)$ to both sides.

$$
\boxed{H(P,Q)=H(P)+D_{\rm KL}(P\Vert Q)}
$$

If the forecast gives zero probability to a possible outcome, both cross-entropy and KL are infinite. The identity still holds because entropy is finite for a finite list.

### What changes when we compare models?

For fixed $P$, both forecasts face the same $H(P)$. Subtract their finite cross-entropies and that term cancels.

$$
H(P,Q_1)-H(P,Q_2)
=D_{\rm KL}(P\Vert Q_1)-D_{\rm KL}(P\Vert Q_2).
$$

We can therefore rank models on the same population without knowing its entropy separately. To establish that a correct forecast is best on average, we still have to prove that the KL sum cannot be negative.

<!-- page -->

### 5.5 Prove that KL divergence is nonnegative

Start with the one-variable inequality $\ln u\le u-1$ for $u>0$. To verify it, define $f(u)=u-1-\ln u$. Its derivative is

$$
f'(u)=1-\frac1u=\frac{u-1}{u}.
$$

The derivative is negative below 1 and positive above 1. The smallest value is $f(1)=1-1-\ln1=0$. Thus $\ln u\le u-1$, with equality only at $u=1$.

Suppose first that $q_y>0$ on $S_P$. Substitute $u=q_y/p_y$, multiply the inequality by $-p_y$ and reverse the sign because $-p_y<0$.

$$
\begin{aligned}
\ln(q_y/p_y)&\le q_y/p_y-1,\\
-p_y\ln(q_y/p_y)&\ge-p_y(q_y/p_y-1),\\
p_y\ln(p_y/q_y)&\ge p_y-q_y.
\end{aligned}
$$

Sum over the support of $P$. The factor $\ln2$ converts the KL in bits to natural-log units.

$$
\begin{aligned}
(\ln2)D_{\rm KL}(P\Vert Q)
&\ge\sum_{y\in S_P}(p_y-q_y)\\
&=1-\sum_{y\in S_P}q_y\ge0.
\end{aligned}
$$

The last sum of forecast probabilities is at most one. Divide by $\ln2>0$. If any required $q_y$ was zero instead, KL would be positive infinity. Both cases give $D_{\rm KL}(P\Vert Q)\ge0$.

### When is there no extra cost?

Equality requires $q_y/p_y=1$ on every positive entry of $P$. Those entries already sum to one, leaving no mass elsewhere. Conversely, $Q=P$ makes each log ratio zero. Thus equality holds exactly for matching distributions.

This result is **Gibbs' inequality**. Together with Section 5.4 it proves that reporting the true probabilities minimizes expected log loss.

<!-- page -->

### 5.6 Bound entropy for any number of labels

For $m$ possible labels let $U$ be the **uniform distribution**, which gives each label probability $1/m$. Apply the KL inequality to $P$ relative to $U$.

$$
\begin{aligned}
0\le D_{\rm KL}(P\Vert U)
&=\sum_{y\in S_P}p_y\log_2\frac{p_y}{1/m}\\
&=\sum_{y\in S_P}p_y[\log_2p_y+\log_2m]\\
&=-H(P)+(\log_2 m)\sum_{y\in S_P}p_y\\
&=\log_2m-H(P).
\end{aligned}
$$

Move $H(P)$ to the other side. Section 5.2 supplied the lower bound. Hence

$$
0\le H(P)\le\log_2m.
$$

The upper bound is attained exactly when $P=U$. For eight possible labels, this is three bits. For 1,000 possible labels it is about $9.966$ bits. If only $k$ of the $m$ entries are positive, apply the same reasoning to the support alone to get the sharper bound $H(P)\le\log_2 k$.

### What does a uniform forecast cost?

For every possible observed label, a uniform forecaster pays $-\log_2(1/m)=\log_2 m$. Thus

$$
H(P,U)=\sum_{y\in S_P}p_y\log_2m=\log_2m.
$$

This gives us a useful benchmark. With two labels, any model with average test loss above one bit lost to the 50–50 rule on that test set. It may still have made many correct yes-or-no decisions.

The upper bound on entropy does **not** bound cross-entropy. A model can make its forecast probability for a possible event arbitrarily small. The true entropy is determined by the population, while the forecast cost also depends on the model.

<!-- page -->

### 5.7 Why entropy is a lower bound for prefix codes

Consider a binary prefix code for $m$ messages. Let $\ell_y$ be the number of binary digits used for message $y$. Let $M$ be the longest length. There are $2^M$ possible length-$M$ strings. A codeword of length $\ell_y$ begins exactly $2^{M-\ell_y}$ of them, because its remaining positions can be filled freely.

These sets of strings are disjoint. If a string began with two different codewords, the shorter would be a prefix of the longer. Thus

$$
\sum_y2^{M-\ell_y}\le2^M.
$$

Divide by $2^M$ to obtain the **Kraft inequality**, $K=\sum_y2^{-\ell_y}\le1$. Since $K>0$, we can form probabilities $q_y=2^{-\ell_y}/K$ by dividing these positive weights by their sum.

$$
\begin{aligned}
\log_2 q_y&=-\ell_y-\log_2 K,\\
\ell_y&=-\log_2 q_y-\log_2 K.
\end{aligned}
$$

The expected code length $\bar\ell$ under $P$ is then

$$
\begin{aligned}
\bar\ell&=\sum_y p_y\ell_y\\
&=H(P,Q)-\log_2 K\\
&=H(P)+D_{\rm KL}(P\Vert Q)-\log_2 K\\
&\ge H(P).
\end{aligned}
$$

Both extra terms are nonnegative since $K\le1$ and KL is nonnegative. Equality requires $K=1$ and $Q=P$, so each message probability must equal $2^{-\ell_y}$.

For Figure 1 the lengths are $1,2,3,3$, giving $K=1/2+1/4+1/8+1/8=1$. These weights are exactly the message probabilities. The 1.75-bit average reaches the lower bound. When the ideal lengths are fractional, a one-message code usually has to pay more.

<!-- page -->

### 5.8 Get close to entropy by encoding blocks

For each outcome of positive probability choose the whole-number length $\ell_y=\lceil-\log_2 p_y\rceil$, the smallest integer at least as large as its surprise. The defining inequalities give

$$
-\log_2p_y\le\ell_y<-\log_2p_y+1.
$$

Since $2^{-u}$ decreases, $2^{-\ell_y}\le p_y$, so the proposed weights sum to at most one.

### Why these lengths fit in a tree

Arrange lengths from shortest to longest. When adding a word of length $l$, there are $2^l$ possible strings. Each earlier word of length $\ell_j$ rules out $2^{l-\ell_j}$ strings. The earlier choices are prefix-free, so their excluded sets are disjoint. Including the new weight still gives $\sum_{\rm earlier}2^{-\ell_j}+2^{-l}\le1$. Multiplying by $2^l$ gives

$$
\sum_{\rm earlier}2^{l-\ell_j}+1\le2^l.
$$

At least one string is free. Choose it and repeat. If there is just one possible message and the number of messages is agreed in advance, it can use the empty string.

Weight the length inequalities by $p_y$ and sum to get $H(P)\le\bar\ell<H(P)+1$. Now treat a block of $b$ independent messages, each drawn from $P$, as a single outcome. The probability of a block is the product of its probabilities, so its surprise is the sum of its $b$ surprises. Taking expectations gives $bH(P)$.

For the expected block length $\bar\ell_b$, the same rounding argument gives

$$
bH(P)\le\bar\ell_b<bH(P)+1
\quad\Longrightarrow\quad
H(P)\le\frac{\bar\ell_b}{b}<H(P)+\frac1b.
$$

At 100 messages per block the excess is below 0.01 bits per message in this construction. The codebook can grow very large. The bound concerns expected length with an agreed codebook and specified source, excluding storage and transmission of that codebook.

<!-- page -->

### 5.9 Derive the chain rule for entropy

To describe a pair $(X,Y)$, first announce $X$, then announce $Y$ using what we know about $X$. For a pair of positive probability, $p_{xy}=p_xp_{y\mid x}$. Take its surprise.

$$
-\log_2p_{xy}=-\log_2p_x-\log_2p_{y\mid x}.
$$

Average over pairs. Here and in the next derivations, sums involving logs omit terms with zero weight.

$$
\begin{aligned}
H(X,Y)
&=-\sum_x\sum_y p_{xy}\log_2 p_x
  -\sum_x\sum_y p_{xy}\log_2 p_{y\mid x}.
\end{aligned}
$$

In the first sum the logarithm stays constant across a row. Sum the weights in the row.

$$
-\sum_x\left(\sum_y p_{xy}\right)\log_2p_x
=-\sum_xp_x\log_2p_x=H(X).
$$

In the second sum, write each weight as $p_xp_{y\mid x}$. Take $p_x$ outside the inner sum.

$$
-\sum_x p_x\sum_y p_{y\mid x}\log_2 p_{y\mid x}
=\sum_xp_x H(Y\mid X=x)=H(Y\mid X).
$$

Reassemble the two parts and repeat with the variables exchanged. The **chain rule for entropy** is

$$
H(X,Y)=H(X)+H(Y\mid X)=H(Y)+H(X\mid Y).
$$

There is no independence assumption. If the variables are independent, every conditional row equals the marginal distribution of $Y$. Then $H(Y\mid X)=H(Y)$, so joint entropy is the sum of the two marginal entropies.

In the route example, identifying the route group takes one bit on average, and the label given the route contributes another 0.811 bits. Together the pair has about 1.811 bits of entropy.

For a third variable $Z$, apply the chain rule within each group $Z=z$. Multiply both sides by $p_z$ and sum over groups. The result is the **conditional chain rule**.

$$
H(X,Y\mid Z)=H(X\mid Z)+H(Y\mid X,Z).
$$

Here the last term averages over all possible pairs of values of $X$ and $Z$, weighted by their joint probabilities.

<!-- page -->

### 5.10 Derive mutual information as uncertainty removed

Start with the log ratio between the actual joint probability and the independent reference. For any positive cell the marginal $p_x$ cancels.

$$
\frac{p_{xy}}{p_xp_y}=\frac{p_xp_{y\mid x}}{p_xp_y}
=\frac{p_{y\mid x}}{p_y}.
$$

Take the logarithm and average. Separate the conditional part from the part involving only the label.

$$
\begin{aligned}
I(X;Y)
&=\sum_{x,y}p_{xy}\log_2\frac{p_{y\mid x}}{p_y}\\
&=\sum_{x,y}p_{xy}\log_2 p_{y\mid x}
 -\sum_y\left(\sum_x p_{xy}\right)\log_2p_y\\
&=-H(Y\mid X)-\sum_y p_y\log_2p_y\\
&=H(Y)-H(Y\mid X).
\end{aligned}
$$

The original formula for $I(X;Y)$ is unchanged by exchanging $X$ and $Y$. Thus $I(X;Y)=H(X)-H(X\mid Y)$ too. Use the chain rule to replace $H(Y\mid X)$ by $H(X,Y)-H(X)$.

$$
\boxed{I(X;Y)=H(X)+H(Y)-H(X,Y)}
$$

### Prove the bounds

Mutual information is a KL divergence, so it is nonnegative. Both conditional entropies are averages of nonnegative quantities. Subtracting them gives

$$
0\le I(X;Y)\le\min\{H(X),H(Y)\}.
$$

The lower bound is attained exactly at independence because KL is zero only when its two distributions agree. The identity $I(X;Y)=H(Y)$ holds exactly when $H(Y\mid X)=0$. Every positive-probability row must then put all its weight on a single label. Knowing $X$ determines $Y$ even if $Y$ does not determine $X$.

<!-- page -->

### 5.11 See mutual information as an average change in beliefs

Return to $I(X;Y)=\sum_{x,y}p_{xy}\log_2(p_{y\mid x}/p_y)$. Replace the weight by a product and factor the marginal out of the inner sum.

$$
\begin{aligned}
I(X;Y)
&=\sum_x\sum_y p_xp_{y\mid x}\log_2\frac{p_{y\mid x}}{p_y}\\
&=\sum_xp_x\left[\sum_y p_{y\mid x}\log_2\frac{p_{y\mid x}}{p_y}\right]\\
&=\sum_x p_xD_{\rm KL}(P_{Y\mid x}\Vert P_Y).
\end{aligned}
$$

The distribution $P_Y$ describes the labels before we learn the route. Each $P_{Y\mid x}$ describes them after we learn a particular route. The KL divergence compares the updated probabilities to the original ones, weighting outcomes by the updated probabilities.

### Three statements that sound similar

**One outcome.** A long route and a late trip give pointwise information $\log_2(0.75/0.5)=\log_2(1.5)\approx0.585$ bits. A long route and an on-time trip give $\log_2(0.25/0.5)=-1$ bit. The clue made the on-time outcome more surprising.

**One route.** Average those changes over the outcomes for a long route. The result is $0.75(0.585)+0.25(-1)\approx0.189$ bits. This is the row's KL divergence to the marginal.

**All routes.** Take the average of the row divergences with the actual route frequencies. This gives mutual information. Here each row gives the same divergence, so the overall value is again about 0.189 bits.

A row's KL divergence is always nonnegative. Its entropy can nevertheless exceed the original marginal entropy. The next page constructs such a case. The reduction $H(Y)-H(Y\mid X)$ is an average over the possible clues.

<!-- page -->

### 5.12 A particular clue can increase uncertainty

Suppose an image scanner sends 20% of cases to review. Among the reviewed cases half are defective. The remaining 80% are always free of defects in this example. Let $X=1$ mean reviewed and $Y=1$ mean defective.

| $X$ | Clear | Defective | Row total |
|:---|---:|---:|---:|
| No review | 0.8 | 0 | 0.8 |
| Review | 0.1 | 0.1 | 0.2 |

Before learning $X$, the defect probability is $0+0.1=0.1$, giving $H(Y)=h_2(0.1)\approx0.469$ bits. Learning that an image is in review changes the chance to $0.1/0.2=0.5$, giving $H(Y\mid X=1)=1$ bit. That particular clue **raised** the entropy.

Now average over both possible scanner decisions.

$$
\begin{aligned}
H(Y\mid X)&=0.8h_2(0)+0.2h_2(0.5)\\
&=0.8(0)+0.2(1)=0.2,\\
I(X;Y)&=h_2(0.1)-0.2\approx0.269\text{ bits}.
\end{aligned}
$$

The average uncertainty went down. To see why the review row can still have positive KL, compare its label distribution $(0.5,0.5)$ with the marginal $(0.9,0.1)$.

$$
\begin{aligned}
D_{\rm KL}(P_{Y\mid1}\Vert P_Y)
&=\tfrac12\log_2(0.5/0.9)+\tfrac12\log_2(0.5/0.1)\\
&=\tfrac12\log_2(25/9)\approx0.737.
\end{aligned}
$$

Within this group a forecast of 10% is a poor fit. Replacing it by 50% improves the average score there by about 0.737 bits, even as the updated distribution becomes more uncertain.

<!-- page -->

### 5.13 Add a second feature without counting the first twice

Let $Z$ be a feature already available. To decide whether $X$ adds information about $Y$, apply Section 5.10 **within each** $Z=z$ group. For a group of positive probability,

$$
I(X;Y\mid Z=z)=H(Y\mid Z=z)-H(Y\mid X,Z=z).
$$

The second entropy averages over $X$ within the selected group. Weight the group identities by $p_z$ and add.

$$
\begin{aligned}
I(X;Y\mid Z)
&=\sum_z p_z H(Y\mid Z=z)\\
&\quad-\sum_z p_z\sum_x p_{x\mid z}
                 H(Y\mid X=x,Z=z)\\
&=H(Y\mid Z)-\sum_{x,z}p_{xz}H(Y\mid X=x,Z=z)\\
&=H(Y\mid Z)-H(Y\mid X,Z).
\end{aligned}
$$

We used $p_zp_{x\mid z}=p_{xz}$. Since every group contributes a nonnegative KL, this difference is nonnegative. It vanishes exactly when $X$ and $Y$ are independent inside every positive-probability $Z$ group.

### The chain rule for information

Treat $(Z,X)$ as one combined feature. Add and subtract $H(Y\mid Z)$.

$$
\begin{aligned}
I((Z,X);Y)
&=H(Y)-H(Y\mid Z,X)\\
&=[H(Y)-H(Y\mid Z)]\\
&\quad+[H(Y\mid Z)-H(Y\mid Z,X)]\\
&=I(Z;Y)+I(X;Y\mid Z).
\end{aligned}
$$

If $X$ simply copies $Z$, knowing both leaves exactly the uncertainty we had after $Z$ alone. The extra information is zero. Section 6 also shows the opposite possibility, two features with no information by themselves but a full bit together.

<!-- page -->

### 5.14 What can be lost by simplifying a feature?

Suppose a model replaces a detailed input $X$ by a **deterministic summary** $Z=f(X)$. This means every value of $X$ always gives the same $Z$. For instance, distance can be converted to “near” or “far.” We want to know if such a transformation can make more information about $Y$ available.

Once $X$ is known the summary adds nothing. On every possible pair of values $(x,f(x))$, conditioning on both gives the same label probabilities as conditioning on $x$ alone. Thus

$$
H(Y\mid X,Z)=H(Y\mid X),\qquad I(Z;Y\mid X)=0.
$$

Apply the information chain rule in both orders. Announcing $X$ first gives

$$
I((X,Z);Y)=I(X;Y)+I(Z;Y\mid X)=I(X;Y).
$$

Announcing $Z$ first gives

$$
I((X,Z);Y)=I(Z;Y)+I(X;Y\mid Z).
$$

Set the right sides equal and rearrange.

$$
I(X;Y)-I(Z;Y)=I(X;Y\mid Z)\ge0.
$$

This is the deterministic case of the **data processing inequality**. Equality occurs when the detailed inputs within each summary group have the same conditional label distribution, ignoring inputs of zero probability.

### Why a simpler input can still help a learner

A limited dataset might contain one example for each exact distance and hundreds for each distance range. A simple model can estimate reliable probabilities for the ranges while failing to estimate them for individual distances. The inequality compares the information available to a predictor that knows the true distribution. A learner has to estimate that distribution, often from very few examples.

In the mini project we will see what happens to a fitted predictor when a feature has a different value on every training row.

<!-- page -->

### 5.15 Separate two kinds of error in a joint forecast

Suppose we model both a feature and its label. The true joint probability is $p_{xy}=p_xp_{y\mid x}$ and the forecast is $q_{xy}=q_xq_{y\mid x}$. Assume the forecast is positive on the true joint support. On a positive cell we can split the ratio into two factors.

$$
\begin{aligned}
\log_2\frac{p_{xy}}{q_{xy}}
&=\log_2\left(\frac{p_x}{q_x}
               \frac{p_{y\mid x}}{q_{y\mid x}}\right)\\
&=\log_2\frac{p_x}{q_x}+\log_2\frac{p_{y\mid x}}{q_{y\mid x}}.
\end{aligned}
$$

Average the first term over the true pairs. Its ratio is fixed within each row.

$$
\sum_x\left(\sum_y p_{xy}\right)\log_2\frac{p_x}{q_x}
=\sum_xp_x\log_2\frac{p_x}{q_x}
=D_{\rm KL}(P_X\Vert Q_X).
$$

For the second term factor the weights as $p_xp_{y\mid x}$.

$$
\begin{aligned}
\sum_{x,y}p_{xy}\log_2\frac{p_{y\mid x}}{q_{y\mid x}}
&=\sum_xp_x\sum_y p_{y\mid x}\log_2\frac{p_{y\mid x}}{q_{y\mid x}}\\
&=\sum_xp_xD_{\rm KL}(P_{Y\mid x}\Vert Q_{Y\mid x}).
\end{aligned}
$$

Adding the terms gives the **chain rule for KL divergence**.

$$
\begin{aligned}
D_{\rm KL}(P_{XY}\Vert Q_{XY})
&=D_{\rm KL}(P_X\Vert Q_X)\\
&\quad+\sum_xp_xD_{\rm KL}(P_{Y\mid x}\Vert Q_{Y\mid x}).
\end{aligned}
$$

A simulator could get the frequency of long trips wrong, their chance of being late wrong, or both. This formula attributes the extra cost to those two sources. A model that receives the route as input needs only the conditional part for label prediction.

<!-- page -->

### 5.16 How much of the information does a model use?

Consider the forecast rule $Q(\cdot\mid x)$ for labels only. Write $L(Q)$ for its expected log loss and assume it gives positive probability to possible labels. First group terms by feature value.

$$
\begin{aligned}
L(Q)
&=-\sum_{x,y}p_{xy}\log_2 q_{y\mid x}\\
&=\sum_xp_x\left[-\sum_y p_{y\mid x}\log_2 q_{y\mid x}\right]\\
&=\sum_xp_x H(P_{Y\mid x},Q_{Y\mid x}).
\end{aligned}
$$

Use Section 5.4 on each row. Define the **average conditional KL** $D_Q$ to be the extra bits paid by this forecast beyond the correct row probabilities.

$$
\begin{aligned}
D_Q&=\sum_xp_xD_{\rm KL}(P_{Y\mid x}\Vert Q_{Y\mid x}),\\
L(Q)&=\sum_xp_x H(Y\mid X=x)+D_Q\\
&=H(Y\mid X)+D_Q.
\end{aligned}
$$

The best forecast that ignores $X$ uses the marginal $P_Y$, with cost $H(Y)$. Subtract the model's cost from that benchmark.

$$
\boxed{H(Y)-L(Q)=I(X;Y)-D_Q}
$$

The model can earn the full information saving only if it predicts every relevant row correctly. A large enough $D_Q$ makes the saving negative.

### When the baseline is also fitted

Let $B$ be a constant forecast learned from training data. Its population loss is $H(Y)+D_{\rm KL}(P_Y\Vert B)$. Subtract $L(Q)$ to get

$$
L(B)-L(Q)=I(X;Y)+D_{\rm KL}(P_Y\Vert B)-D_Q.
$$

Beating a weak baseline by more than the mutual information is possible. The extra saving comes from correcting some of the baseline's own errors. A finite test sample adds another source of variation.

<!-- page -->

### 5.17 Recover the classifier loss from a single observed label

Suppose a classifier predicts one of $m$ categories, numbered $1,\ldots,m$. On training row $i$ let $q_{ij}$ be the probability assigned to category $j$. A **one-hot label** is a list $t_i$ whose entry $t_{ij}$ is 1 when the observed label $y_i$ equals $j$ and 0 otherwise. It is a probability distribution placing all mass on the observed answer.

For a prediction row $q_i$, apply cross-entropy with that one-hot distribution.

$$
\begin{aligned}
H(t_i,q_i)
&=-\sum_{j:\ t_{ij}>0}t_{ij}\log_2 q_{ij}\\
&=-1\cdot\log_2 q_{i,y_i}=-\log_2 q_{i,y_i}.
\end{aligned}
$$

Every category except the observed one drops out. With labels cat, dog and bird, if dog is observed and $q_i=(0.1,0.7,0.2)$, then $t_i=(0,1,0)$ and the charge is $-\log_2(0.7)\approx0.515$ bits.

### Reduce to Chapter 19's binary loss

For a binary label $y_i$ in $\{0,1\}$, write $q_i$ for the predicted probability of label 1. In order $(0,1)$ the target vector is $(1-y_i,y_i)$ and the forecast vector is $(1-q_i,q_i)$. For $0<q_i<1$,

$$
\begin{aligned}
H(t_i,Q_i)
&=-(1-y_i)\log_2(1-q_i)-y_i\log_2 q_i\\
&=\frac{-(1-y_i)\ln(1-q_i)-y_i\ln q_i}{\ln2}.
\end{aligned}
$$

This is the binary logistic loss from Chapter 19 divided by $\ln2$. The change of units multiplies every loss by the same positive constant, so it leaves the minimizing probabilities unchanged.

The entropy of an individual one-hot row is zero. That says we know the recorded answer after observing it. The true distribution of future answers at that input can still have positive entropy.

<!-- page -->

### 5.18 Why training by maximum likelihood uses cross-entropy

Let $\theta$ denote adjustable model parameters and $q_\theta(y\mid x)$ the resulting probability of label $y$ at input $x$. For now assume all observed labels have positive predicted probability. Given the inputs, assume labels are independent under the model. The conditional **likelihood** is the probability of the observed label sequence viewed as a function of $\theta$.

$$
\mathcal L(\theta)=\prod_{i=1}^n q_\theta(y_i\mid x_i).
$$

The product sign means multiply the $n$ factors. Take the negative natural log and divide by the number of rows.

$$
\begin{aligned}
-\frac1n\ln\mathcal L(\theta)
&=-\frac1n\sum_{i=1}^n\ln q_\theta(y_i\mid x_i)\\
&=(\ln2)\left[-\frac1n\sum_{i=1}^n
                         \log_2 q_\theta(y_i\mid x_i)\right]\\
&=(\ln2)\widehat L_n(Q_\theta).
\end{aligned}
$$

The log preserves the likelihood ordering. Negating reverses the order, and division by a positive constant preserves the reversed order. Maximizing likelihood and minimizing sample cross-entropy therefore choose the same optimum when it exists.

### Group identical inputs without changing the score

Let $n_{xy}$ count the training pairs of type $(x,y)$, and let $n_x=\sum_y n_{xy}$. All rows in one cell have the same forecast cost. For every $n_x>0$, write $\hat p_{y\mid x}=n_{xy}/n_x$. Then

$$
\begin{aligned}
\widehat L_n(Q)
&=-\sum_{x,y}\frac{n_{xy}}n\log_2 q_{y\mid x}\\
&=-\sum_x\frac{n_x}n\sum_y\frac{n_{xy}}{n_x}\log_2 q_{y\mid x}\\
&=\sum_x\frac{n_x}n H(\widehat P_{Y\mid x},Q_{Y\mid x}).
\end{aligned}
$$

Each row distribution is weighted by how often its input appeared. If we forget this last weight, an input seen once can matter as much as one seen thousands of times.

<!-- page -->

### 5.19 Derive the empirical information gain

Allow a separate forecast for each observed input. By Gibbs' inequality the minimum training loss within a row is its empirical entropy, attained at the observed row fractions. Let $\widehat H$ and $\widehat I$ denote quantities computed by replacing population probabilities with observed frequencies. This is the **plug-in estimate**.

The best unconstrained table on the training data has loss

$$
\sum_{x:\ n_x>0}\frac{n_x}{n}H(\widehat P_{Y\mid x})
=\widehat H(Y\mid X).
$$

The best constant on the same data is the overall empirical label distribution, with loss $\widehat H(Y)$. Subtract and apply the mutual information identity to the empirical table.

$$
\text{training saving}=\widehat H(Y)-\widehat H(Y\mid X)
=\widehat I(X;Y).
$$

For code we can compute this directly from counts. Define the column total $n_y=\sum_x n_{xy}$. In positive cells,

$$
\begin{aligned}
\frac{\hat p_{xy}}{\hat p_x\hat p_y}
&=\frac{n_{xy}/n}{(n_x/n)(n_y/n)}
=\frac{n\,n_{xy}}{n_xn_y},\\
\widehat I(X;Y)
&=\sum_{x,y:\ n_{xy}>0}
\frac{n_{xy}}{n}\log_2\frac{n\,n_{xy}}{n_xn_y}.
\end{aligned}
$$

### A warning about training savings

If each input value occurs only once, every observed row puts all its mass on one label. Its entropy is zero. The training saving then equals the entire empirical label entropy. That happens even if the inputs are random identifiers assigned independently of the outcome.

The identity measures improvement on exactly the records used to fit the table. It makes no claim about an unseen input. In Section 10 we will compare it with the difference in losses on independent test messages.

<!-- page -->

### 5.20 Why estimating information from a small sample can mislead

Consider two independent fair binary variables. Their population mutual information is zero. Draw only two independent pairs, $(X_1,Y_1)$ and $(X_2,Y_2)$.

The observed $X$ values differ with probability $1/2$. The $Y$ values also differ with probability $1/2$. Independence of the two lists allows us to multiply. With probability $(1/2)(1/2)=1/4$, **both** lists change.

In that case each observed $X$ has a unique observed $Y$. The two labels occur once each, so $\widehat H(Y)=1$ and $\widehat H(Y\mid X)=0$. In the other cases at least one list is constant, and the empirical mutual information is zero.

$$
E[\widehat I(X;Y)]=\tfrac14(1)+\tfrac34(0)=0.25\text{ bits}.
$$

The **bias** of an estimator is its expected value minus its target. Here the bias is $0.25-0=0.25$ bits. Finite samples can look informative by chance. This example does not give a universal correction.

### What happens to empirical entropy?

For independent draws from a fixed finite $P$, $E[\hat p_y]=p_y$ because $\hat p_y$ is the average of indicators of outcome $y$. Use the true $P$ as the forecast for the empirical distribution.

$$
\begin{aligned}
E[H(\widehat P,P)]
&=-\sum_{y\in S_P}E[\hat p_y]\log_2 p_y=H(P),\\
H(\widehat P,P)
&=H(\widehat P)+D_{\rm KL}(\widehat P\Vert P).
\end{aligned}
$$

Take expectations in the second line and substitute the first. We get

$$
H(P)-E[H(\widehat P)]
=E[D_{\rm KL}(\widehat P\Vert P)]\ge0.
$$

The empirical entropy is low on average or exactly right. Any individual sample can still look more balanced than its population.

<!-- page -->

### 5.21 Avoid impossible predictions from missing counts

Suppose five training cases at one input all have label 0. A table of training fractions gives probabilities $(1,0)$. A single label 1 in a future case would produce infinite log loss.

One option is **add-one smoothing**, which adds one artificial count for every possible label before calculating the proportions. For $m$ known categories and a training row with $n_x$ observations, define

$$
\tilde q_{y\mid x}=\frac{n_{xy}+1}{n_x+m}.
$$

The numerator is positive and the total is correct because

$$
\sum_y\tilde q_{y\mid x}
=\frac{\sum_y n_{xy}+\sum_y1}{n_x+m}
=\frac{n_x+m}{n_x+m}=1.
$$

For $n_x>0$ we can split the fraction as

$$
\begin{aligned}
\tilde q_{y\mid x}
&=\frac{n_{xy}}{n_x+m}+\frac1{n_x+m}\\
&=\frac{n_x}{n_x+m}\hat p_{y\mid x}
 +\frac{m}{n_x+m}\frac1m.
\end{aligned}
$$

This is a weighted average of the empirical row and a uniform distribution. With no training observations we use the original formula and obtain $1/m$. With many observations, the empirical row gets most of the weight.

For the five zeros and two labels the new probabilities are $(6/7,1/7)$. A future label 1 costs $-\log_2(1/7)=\log_2 7\approx2.807$ bits. A label 0 costs $\log_2(7/6)\approx0.222$ bits instead of zero.

This rule makes a specific trade. It protects against a zero probability for an unseen category while increasing the cost of some familiar outcomes. The number of categories, their frequencies and the available evidence all matter. If an event is impossible by design, decide the correct outcome set before adding counts.

<!-- page -->

### 5.22 From a single label to a whole sequence

A **token** is one unit of text predicted by a language model. A token can be a word, part of a word or punctuation. Let $Y_1,Y_2,Y_3$ be three successive tokens. Write $q(y_1,y_2,y_3)$ for the probability the model gives their ordered sequence. For a prefix of positive probability, the rule for conditional probability gives

$$
\begin{aligned}
q(y_1,y_2)&=q(y_1)q(y_2\mid y_1),\\
q(y_1,y_2,y_3)
&=q(y_1,y_2)q(y_3\mid y_1,y_2)\\
&=q(y_1)q(y_2\mid y_1)q(y_3\mid y_1,y_2).
\end{aligned}
$$

The second forecast can respond to the first token. The third can respond to both earlier tokens. Independence is unnecessary. If the sequence has positive model probability, taking the negative logarithm gives

$$
\begin{aligned}
-\log_2q(y_1,y_2,y_3)
&=-\log_2q(y_1)-\log_2q(y_2\mid y_1)\\
&\quad-\log_2q(y_3\mid y_1,y_2).
\end{aligned}
$$

For a sequence of length $T$, let $y_{<i}$ mean the observed tokens before position $i$, with empty history at position 1. Repeating the factorization gives a mean cost in bits per token of

$$
-\frac1T\sum_{i=1}^T\log_2 q(y_i\mid y_{<i}).
$$

A fixed sequence of observed tokens gives a sample score. Taking the expectation of the total score over true sequences of a fixed length gives the cross-entropy between the two sequence distributions. Dividing by length expresses it per token.

Always compare models on the same token units and histories when interpreting this score. Splitting one word into three pieces changes the denominator. Chapters 26 and 28 will revisit sequence prediction and the interpretation of a per-token loss.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Give the shortest code to the right message

A dispatch system receives four message types with probabilities $P=(1/2,1/4,1/8,1/8)$. Compare the code in Figure 1 with a second code that exchanges the words for A and D. Each code remains a valid prefix code because the list of bit strings stays the same.

| Message | Probability | Surprise in bits | First code | Second code |
|:---|---:|---:|:---|:---|
| A | $1/2$ | 1 | `0` | `111` |
| B | $1/4$ | 2 | `10` | `10` |
| C | $1/8$ | 3 | `110` | `110` |
| D | $1/8$ | 3 | `111` | `0` |

**Step 1. Calculate the entropy.** The probabilities are powers of two, so the surprises equal the first code's lengths. Multiply each length by its probability.

$$
H(P)=\tfrac12(1)+\tfrac14(2)+\tfrac18(3)+\tfrac18(3)
=\tfrac{4+4+3+3}{8}=1.75.
$$

**Step 2. Use the second code.** Its lengths are $3,2,3,1$. The corresponding probabilities $Q=(1/8,1/4,1/8,1/2)$ sum to one. Its expected length under the original source equals the cross-entropy

$$
H(P,Q)=\tfrac12(3)+\tfrac14(2)+\tfrac18(3)+\tfrac18(1)
=\tfrac{12+4+3+1}{8}=2.50.
$$

**Step 3. Locate the extra cost.** On A we spend two extra bits. On D we save two. The other messages are unchanged. The net cost is $2(1/2)-2(1/8)=0.75$ bits, exactly $D_{\rm KL}(P\Vert Q)=2.50-1.75$.

Over 10,000 messages drawn from this source, the expected excess is $10{,}000(0.75)=7{,}500$ bits. Both codes are perfectly decodable. The difference is how often each length gets used.

<!-- page -->

### Example 2 · Easy · Score the two delivery apps

Both apps correctly classify six of the eight trips. App A assigned the observed outcome probability 0.75 in those six cases and 0.25 in the other two. App B assigned 0.99 and 0.01 respectively.

**Step 1. Price the two kinds of trip.** Use a calculator with $\log_2 u=\ln u/\ln2$ if needed.

| Observed result | Count | A's surprise | B's surprise |
|:---|---:|---:|---:|
| More probable label | 6 | $-\log_2(0.75)=0.41504$ | $-\log_2(0.99)=0.01450$ |
| Less probable label | 2 | $-\log_2(0.25)=2$ | $-\log_2(0.01)=6.64386$ |

**Step 2. Average over the eight trips.** Multiply by the counts and divide by eight. Calculations use unrounded logs.

$$
\begin{aligned}
L(A)&=\frac{6(0.41504)+2(2)}8\approx0.81128,\\
L(B)&=\frac{6(0.01450)+2(6.64386)}8\approx1.67184.
\end{aligned}
$$

**Step 3. Compare with ignoring the route.** Across all eight trips the probability of being late is $4/8=0.5$. The best constant forecast pays $-\log_2(0.5)=1$ bit on every trip. App A saves $1-0.81128=0.18872$ bits per trip. App B loses $1.67184-1=0.67184$ bits relative to that constant.

**Step 4. Name the gap.** Under our eight-record population A reports the true row probabilities. The average conditional KL of B is therefore

$$
L(B)-L(A)=1.67184-0.81128=0.86056\text{ bits}.
$$

If we were buying probability forecasts for this population, A would be the better choice under log loss. A contract rewarding only the number of correct warnings at the fixed cutoff would score these apps equally.

<!-- page -->

### Example 3 · Medium · Compute the route information two ways

Write S for short and L for long. Each route and each label has marginal probability $1/2$. Independence would assign every cell $1/4$. Use this as the denominator of the pointwise ratio.

| Pair | $p_{xy}$ | $p_{xy}/(p_xp_y)$ | Log ratio | Weighted log ratio |
|:---|---:|---:|---:|---:|
| S, on time | $3/8$ | $3/2$ | 0.584963 | 0.219361 |
| S, late | $1/8$ | $1/2$ | $-1$ | $-0.125000$ |
| L, on time | $1/8$ | $1/2$ | $-1$ | $-0.125000$ |
| L, late | $3/8$ | $3/2$ | 0.584963 | 0.219361 |

**Method 1. Add the weighted log ratios.** The two common cells contribute positively. The two less common cells contribute negatively.

$$
\begin{aligned}
I(X;Y)
&=2\left(\tfrac38\log_2\tfrac32\right)
 +2\left(\tfrac18\log_2\tfrac12\right)\\
&=\tfrac34(0.584963)-\tfrac14
\approx0.188722\text{ bits}.
\end{aligned}
$$

**Method 2. Subtract conditional entropy.** The marginal label entropy is $h_2(1/2)=1$. For the short route,

$$
h_2(1/4)=-\tfrac14(-2)-\tfrac34\log_2(3/4)\approx0.811278.
$$

The long route has the same entropy by symmetry. Average with weights $1/2,1/2$.

$$
\begin{aligned}
H(Y\mid X)&=\tfrac12(0.811278)+\tfrac12(0.811278)=0.811278,\\
I(X;Y)&=1-0.811278=0.188722.
\end{aligned}
$$

Both methods recover the saving achieved by A. This is the largest possible expected saving over the true constant forecast for a model given only this route group.

<!-- page -->

### Example 4 · Medium · Reverse the KL direction

A classifier predicts whether a package is fragile. In a particular warehouse the label probabilities in order (ordinary, fragile) are $P=(0.9,0.1)$. A visiting model uses $Q=(0.5,0.5)$.

**Step 1. Use the warehouse as the generator.** The visiting model always pays one bit. The true entropy is

$$
\begin{aligned}
H(P)&=-0.9\log_2(0.9)-0.1\log_2(0.1)\\
&\approx0.9(0.152003)+0.1(3.321928)=0.468996.
\end{aligned}
$$

Thus $D_{\rm KL}(P\Vert Q)=1-0.468996=0.531004$ bits.

**Step 2. Exchange the roles.** Now consider a population where the two labels are equally frequent and use the warehouse probabilities as forecasts. The population entropy is 1. The cross-entropy becomes

$$
\begin{aligned}
H(Q,P)&=-0.5\log_2(0.9)-0.5\log_2(0.1)\\
&\approx0.5(0.152003+3.321928)=1.736966.
\end{aligned}
$$

So $D_{\rm KL}(Q\Vert P)\approx0.736966$ bits. The two comparisons put different weights on the expensive fragile label.

**Step 3. Take a forecast to the boundary.** Suppose a third rule $R=(1,0)$ never allows a fragile parcel. Under $P$, fragile parcels still occur 10% of the time, so $H(P,R)$ and $D_{\rm KL}(P\Vert R)$ are infinite. In the reverse direction only the ordinary label can occur under $R$, giving

$$
D_{\rm KL}(R\Vert P)=1\log_2(1/0.9)\approx0.152003.
$$

**Conclusion.** KL is directional. A mathematical distance must stay the same when we exchange the two objects. KL fails that requirement even when both directions are finite. Write the distribution that generates observations first when measuring excess forecast cost.

<!-- page -->

### Example 5 · Medium · Score a model one token at a time

A toy text predictor uses the three tokens `red`, `blue` and `stop`. Read the observed sequence `red blue stop`. At each position use the forecast conditional on the tokens that actually preceded it.

| History | $q(\text{red})$ | $q(\text{blue})$ | $q(\text{stop})$ | Observed next |
|:---|---:|---:|---:|:---|
| Empty | $1/2$ | $1/4$ | $1/4$ | red |
| red | $1/4$ | $1/4$ | $1/2$ | blue |
| red blue | $1/8$ | $1/8$ | $3/4$ | stop |

**Step 1. Check and select.** Each row sums to one. The observed entries are $1/2,1/4,3/4$. The second label, blue, has one-hot vector $(0,1,0)$. Its entire charge is $-1\log_2(1/4)=2$ bits.

**Step 2. Score the full sequence.** The conditional multiplication rule gives

$$
q(\text{red, blue, stop})=\tfrac12\cdot\tfrac14\cdot\tfrac34=\tfrac3{32}.
$$

Therefore the total surprise is

$$
-\log_2(3/32)=\log_2 32-\log_2 3=5-1.584963=3.415037.
$$

**Step 3. Check by addition.** The three token charges are $1$, $2$ and $-\log_2(3/4)\approx0.415037$. They sum to $3.415037$ bits. The mean score is $3.415037/3\approx1.138346$ bits per token. Multiply by $\ln2$ to obtain about $0.789041$ nats per token.

**Step 4. Interpret the result.** Always predicting $1/3$ for each of these three tokens costs $\log_2 3\approx1.584963$ bits per token. The context-dependent predictor did better on this sequence. Three observed tokens are too little evidence to infer how well it will perform on new text.

<!-- page -->

### Example 6 · Hard · Two useless clues become decisive

Two independent sensors produce fair binary readings $X$ and $Z$. An alarm label $Y$ is 1 when the sensors disagree and 0 when they agree. This rule is **exclusive OR**, abbreviated XOR.

| $X$ | $Z$ | $Y$ | Probability |
|---:|---:|---:|---:|
| 0 | 0 | 0 | $1/4$ |
| 0 | 1 | 1 | $1/4$ |
| 1 | 0 | 1 | $1/4$ |
| 1 | 1 | 0 | $1/4$ |

**Step 1. Compute the starting uncertainty.** The two alarm rows have total probability $1/4+1/4=1/2$. Thus $H(Y)=1$ bit.

**Step 2. Read just one sensor.** When $X=0$, one of the two equally likely rows has $Y=1$. When $X=1$, again one of two does. Both conditional probabilities equal $1/2$.

$$
H(Y\mid X)=\tfrac12(1)+\tfrac12(1)=1,\qquad I(X;Y)=1-1=0.
$$

Exchanging the sensor names leaves the table unchanged, so $I(Z;Y)=0$ as well.

**Step 3. Read both sensors.** Every input pair has a fixed answer. Every row entropy given the pair is zero. Hence

$$
\begin{aligned}
H(Y\mid X,Z)&=0,\\
I((X,Z);Y)&=H(Y)-H(Y\mid X,Z)=1-0=1,\\
I(Z;Y\mid X)&=H(Y\mid X)-H(Y\mid X,Z)=1-0=1.
\end{aligned}
$$

**Step 4. Check the chain rule.** The first sensor contributes zero bits on its own. The second contributes one full bit once we know the first. Together they give $0+1=1$ bit. A feature-selection rule that discarded every input with zero individual mutual information would discard both sensors and lose a perfect predictor.

<!-- page -->

### Example 7 · Hard · Audit a simulator that makes two errors

A simulated delivery generator first chooses a route, then generates a label. The true table is still the eight-trip population. The generator assigns 80% to short routes and 20% to long ones. It uses the correct short-route late probability of 25% but raises the long-route late probability to 90%.

**Step 1. Build the joint forecast.** Multiply each forecast row total by its own conditional probabilities.

| Pair | True $p_{xy}$ | Forecast $q_{xy}$ |
|:---|---:|---:|
| Short, on time | $3/8$ | $0.8(0.75)=0.60$ |
| Short, late | $1/8$ | $0.8(0.25)=0.20$ |
| Long, on time | $1/8$ | $0.2(0.10)=0.02$ |
| Long, late | $3/8$ | $0.2(0.90)=0.18$ |

**Step 2. Measure the route error.** The true route weights are $1/2,1/2$. Thus

$$
\begin{aligned}
D_{\rm KL}(P_X\Vert Q_X)
&=\tfrac12\log_2(0.5/0.8)+\tfrac12\log_2(0.5/0.2)\\
&=\tfrac12\log_2(1.5625)\approx0.321928.
\end{aligned}
$$

**Step 3. Measure the conditional error.** The short-route KL is zero. On long routes the cross-entropy is $-0.25\log_2(0.1)-0.75\log_2(0.9)\approx0.944484$. Subtract the true entropy to get $0.944484-0.811278=0.133206$. Use the **true** long-route weight, giving $0.5(0.133206)=0.066603$.

**Step 4. Reassemble and check.** The joint KL is $0.321928+0.066603=0.388531$. The true joint entropy is $1+0.811278=1.811278$. Their sum predicts a joint cross-entropy of $2.199809$ bits. Directly scoring the four cells gives the same answer.

$$
-\frac{3\log_2(0.60)+\log_2(0.20)+\log_2(0.02)+3\log_2(0.18)}{8}
\approx2.199809.
$$

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Write entropy from scratch

Run the code blocks in order or use the companion Python file. Install the libraries with `python -m pip install numpy scipy scikit-learn`. The examples were tested with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. We use NumPy to implement the definitions and simulate data, then check against statistical libraries in Sections 7.10–7.12.

```python
import numpy as np

def distribution(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("Supply a nonempty list")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected finite probabilities")
    if not np.isclose(p.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Probabilities must sum to one")
    return p

def entropy_bits(values):
    p = distribution(values)
    use = p > 0
    return -np.sum(p[use] * np.log2(p[use]))

print("Certain", entropy_bits([0, 1]))
print("Fair", entropy_bits([0.5, 0.5]))
print("Long", entropy_bits([0.25, 0.75]))
```

The helper `distribution` converts the input to a one-dimensional array. It rejects an empty list, a nonfinite value such as infinity, a probability outside $[0,1]$ or a total that differs from one by more than $10^{-12}$. The tolerance allows for rounding when representing fractions in a computer.

The comparison `p > 0` creates a **mask**, an array of true and false entries. Indexing with `p[use]` selects positive entries **before** applying the logarithm. This implements the zero convention without forming an undefined logarithm.

| Input | Expected bits | Program |
|:---|---:|---:|
| $[0,1]$ | 0 | $-0.0$ |
| $[0.5,0.5]$ | 1 | 1.0 |
| $[0.25,0.75]$ | $h_2(0.75)$ | 0.811278 |

The computer can display a minus sign on zero because the formula negates a sum of zero. It compares equal to zero.

<!-- page -->

### 7.2 Handle the direction of KL and impossible forecasts

Keep only positions with positive true probability in both arrays. A zero forecast at any remaining position must produce infinite expected loss. We use `np.inf` to represent positive infinity.

```python
def active_pair(truth, forecast):
    p, q = distribution(truth), distribution(forecast)
    if p.shape != q.shape:
        raise ValueError("Use the same list of labels")
    keep = p > 0
    return p[keep], q[keep]

def cross_bits(truth, forecast):
    p, q = active_pair(truth, forecast)
    if (q == 0).any():
        return np.inf
    return -np.sum(p * np.log2(q))

def kl_bits(truth, forecast):
    p, q = active_pair(truth, forecast)
    if (q == 0).any():
        return np.inf
    return np.sum(p * (np.log2(p) - np.log2(q)))

warehouse = [0.9, 0.1]
flat = [0.5, 0.5]
certain = [1., 0.]
for pair in [(warehouse, flat), (flat, warehouse),
             (warehouse, certain), (certain, warehouse)]:
    print("Direction", cross_bits(*pair), kl_bits(*pair))
```

The operation `*pair` passes the two lists as separate arguments. The logarithm of a ratio is computed as the difference of logs. This avoids forming a very large or small ratio before taking its logarithm.

| Generator | Forecast | Cross-entropy | KL |
|:---|:---|---:|---:|
| Warehouse | Flat | 1.000000 | 0.531004 |
| Flat | Warehouse | 1.736966 | 0.736966 |
| Warehouse | Certain | $\infty$ | $\infty$ |
| Certain | Warehouse | 0.152003 | 0.152003 |

Both lists must use the same category order. The shape check can detect a missing entry, but it cannot tell whether a programmer exchanged “ordinary” and “fragile.” Keep the label order alongside each list.

<!-- page -->

### 7.3 Simulate the message code

Return to Example 1. In NumPy the operator `@` between one-dimensional arrays multiplies matching entries and adds the products. Using a probability array on the left and lengths on the right computes an exact expected length up to rounding.

```python
def summarize(values):
    a = np.asarray(values)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))

source = np.array([0.5, 0.25, 0.125, 0.125])
words = ["0", "10", "110", "111"]
lengths = np.array([len(word) for word in words])
swapped = lengths[[3, 1, 2, 0]]
other = 2.0**(-swapped)
print("Exact lengths", source @ lengths, source @ swapped)
print("KL", kl_bits(source, other))

code_rng = np.random.default_rng(2003)
R = 200_000
symbols = code_rng.choice(4, size=R, p=source)
print("Mean and SE", summarize(lengths[symbols]))
print("Extra", summarize(swapped[symbols] - lengths[symbols]))
```

The **seed** 2003 fixes a reproducible sequence of random draws. The array `symbols` contains $R=200{,}000$ indices from 0 to 3. The command `choice` uses `source` as the probabilities of these four indices. Indexing `lengths` with the result gives the digits sent for every simulated message.

The helper `summarize` reports a sample average and its estimated **simulation standard error** (SE). As in Chapter 17, for independent draws we take the sample standard deviation using divisor $R-1$, selected by `ddof=1`, and divide by $\sqrt R$.

| Quantity | Exact | Simulated | SE |
|:---|---:|---:|---:|
| First code's mean length | 1.75 | 1.751275 | 0.001853 |
| Second minus first | 0.75 | 0.748420 | 0.003109 |

The same messages go through both codes. Subtracting their lengths per message accounts for the pairing. The simulated mean extra cost differs from the KL calculation by $0.74842-0.75=-0.00158$ bits, about half a simulation SE.

<!-- page -->

### 7.4 Compute mutual information directly from a table

The input can be counts or probabilities. Rows represent feature values, columns represent labels, and all entries must be nonnegative with positive total. Divide by the total once to get a joint distribution.

```python
def joint_info(weights):
    a = np.asarray(weights, dtype=float)
    if a.ndim != 2 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected a nonnegative table")
    if a.sum() <= 0:
        raise ValueError("Need positive total weight")
    joint = a / a.sum()
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    independent = px[:, None] * py[None, :]
    mi = kl_bits(joint.ravel(), independent.ravel())
    within = 0.
    for mass, row in zip(px, joint):
        if mass > 0:
            within += mass * entropy_bits(row / mass)
    return entropy_bits(py), within, mi

routes = np.array([[3, 1], [1, 3]])
hy, cond, mi = joint_info(routes)
print("Route bits", hy, cond, mi)
print("Scanner", joint_info([[8, 0], [1, 1]]))
assert np.isclose(hy - cond, mi)
```

Summing across columns with `axis=1` leaves one total per row. Summing down rows with `axis=0` gives the column totals. The expression `px[:, None]` creates a column of probabilities and `py[None, :]` creates a row. Multiplication makes an array whose cell $(i,j)$ is `px[i]*py[j]`. This is the independent reference distribution.

The method `ravel` reads each table in row order, yielding two aligned probability lists for the KL function. Separately the loop divides each positive row by its mass, computes its entropy and applies the original mass as a weight.

| Table | $H(Y)$ | $H(Y\mid X)$ | $I(X;Y)$ |
|:---|---:|---:|---:|
| Routes | 1.000000 | 0.811278 | 0.188722 |
| Scanner in Section 5.12 | 0.468996 | 0.200000 | 0.268996 |

The assertion checks the KL representation against the difference of entropies. Since the two paths have different intermediate calculations, this helps catch a wrong axis or a missing row weight.

<!-- page -->

### 7.5 Compare accuracy with probability loss

Use the opening eight rows. Code the short route as 0 and the long route as 1. The labels are 1 for late and 0 for on time. Each entry of `prob1` is a forecast of the chance of label 1. Convert both inputs to arrays so that comparisons work element by element even when a reader supplies lists. The call to `np.isin` checks whether each label belongs to the set of allowed values. Use `np.where` to select the probability assigned to the outcome that happened.

```python
def observed_bits(labels, prob1):
    y = np.asarray(labels)
    q = np.asarray(prob1, dtype=float)
    if y.ndim != 1 or y.size == 0 or y.shape != q.shape:
        raise ValueError("Pair each label with one forecast")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")
    if not ((q >= 0) & (q <= 1)).all():
        raise ValueError("Forecasts must be in [0, 1]")
    p = np.where(y == 1, q, 1-q)
    if (p == 0).any():
        return np.inf
    return -np.log2(p).mean()

route_x = np.repeat([0, 1], 4)
late_y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
for confidence in [0.5, 0.75, 0.9, 0.99]:
    late_p = np.where(route_x == 1, confidence, 1-confidence)
    accuracy = ((late_p > 0.5) == late_y).mean()
    cost = observed_bits(late_y, late_p)
    print("App", confidence, accuracy, cost, cost-cond, hy-cost)
```

Here `confidence` is the late forecast on long trips and the on-time forecast on short ones. The warning rule uses a strict cutoff of 0.5. At an exact tie it gives no warning. The last two outputs are the extra cost above the true conditional entropy and the saving relative to the one-bit constant.

| Confidence | Accuracy | Mean loss | Extra cost | Saving |
|---:|---:|---:|---:|---:|
| 0.50 | 0.50 | 1.000000 | 0.188722 | 0.000000 |
| 0.75 | 0.75 | 0.811278 | 0.000000 | 0.188722 |
| 0.90 | 0.75 | 0.944484 | 0.133206 | 0.055516 |
| 0.99 | 0.75 | 1.671839 | 0.860561 | $-0.671839$ |

The extra cost for 0.75 may appear as about $10^{-16}$ from finite precision. The exact value is zero. Three forecasts give identical warnings, but the last has negative savings. A model can make good use of a clue for a binary decision while producing unreliable probability estimates.

<!-- page -->

### 7.6 Repeat the route comparison on fresh draws

In the artificial population each trip independently receives a long route with probability $1/2$. We then draw a label using the true probability for its route. This is equivalent to drawing records uniformly from the original eight, because the resulting four joint probabilities match the table.

```python
trial_rng = np.random.default_rng(2004)
long_route = trial_rng.random(R) < 0.5
real_p = np.where(long_route, 0.75, 0.25)
late = trial_rng.random(R) < real_p
bits_a = -np.log2(np.where(late, real_p, 1-real_p))
app_b = np.where(long_route, 0.99, 0.01)
bits_b = -np.log2(np.where(late, app_b, 1-app_b))
print("B minus A", summarize(bits_b - bits_a))
print("Saving of A", summarize(1-bits_a))
print("Saving of B", summarize(1-bits_b))
```

Each comparison of a uniform draw between 0 and 1 with a probability $p$ gives a true value with probability $p$. Thus `late` is an array of simulated conditions that can be used directly by `np.where`. The expressions `bits_a` and `bits_b` charge both forecasts on every one of the same trips.

| Comparison, in bits per trip | Theory | Simulation | Simulation SE |
|:---|---:|---:|---:|
| B's cost minus A's | 0.860561 | 0.860687 | 0.004884 |
| A's saving against the constant | 0.188722 | 0.188682 | 0.001535 |
| B's saving against the constant | $-0.671839$ | $-0.672004$ | 0.006419 |

Compare the first row's discrepancy, about $0.000126$, with its SE of about $0.004884$. The observed difference is small relative to the variability we expect from repeating the simulation.

### What did this check establish?

The arithmetic predicted average charges for a distribution we specified. Fresh simulated draws reproduce those charges. In a real deployment the route frequencies, travel conditions or labels could differ. To judge how the forecasts perform there, score them on representative new deliveries.

<!-- page -->

### 7.7 Select the observed tokens and check the joint model

In Example 5 use columns 0, 1 and 2 for red, blue and stop. Each row contains a forecast for one position in the sequence. For Example 7 the rows of the joint table represent route group, with the label in the columns.

```python
token_q = np.array([[0.50, 0.25, 0.25],
                    [0.25, 0.25, 0.50],
                    [0.125, 0.125, 0.75]])
answer = np.array([0, 1, 2])
chosen = token_q[np.arange(len(answer)), answer]
token_cost = -np.log2(chosen)
print("Sequence", chosen.prod(), token_cost.sum())
print("Per token", token_cost.mean(), -np.log(chosen).mean())
assert np.isclose(token_cost.sum(), -np.log2(chosen.prod()))

true_pair = routes / routes.sum()
model_pair = np.array([[0.60, 0.20], [0.02, 0.18]])
pair_loss = cross_bits(true_pair.ravel(), model_pair.ravel())
pair_kl = kl_bits(true_pair.ravel(), model_pair.ravel())
print("Joint", pair_loss, pair_kl)
```

The command `np.arange(len(answer))` makes row indices $[0,1,2]$. NumPy pairs those indices with the correct class indices in `answer`, selecting one entry per row. The result is $[0.5,0.25,0.75]$. Had the observed sequence used a different class order, the column indices would change along with the relevant forecasts.

The product is 0.09375. The summed log cost is 3.4150375 bits, equal to the negative log of the product. Dividing by three gives 1.1383458 bits per token, or 0.7890412 nats. For long sequences keep the sum of logs. Repeated multiplication can round a tiny positive probability to zero, a numerical problem called **underflow**.

The two joint tables represent distributions over four possible pairs. Their flattened forms give cross-entropy **2.199809** bits and KL **0.388531** bits. Subtracting gives $1.811278$ bits of joint entropy, in agreement with Example 7.

**Do not flatten the token table as a joint distribution.** Its three rows are three separate conditional probability lists. Each sums to one, so all their entries together sum to three. The route table instead gives one distribution whose entire mass sums to one.

<!-- page -->

### 7.8 Simulate a feature interaction

Recreate the XOR example with two independent fair sensors. A helper converts integer feature codes and binary labels to a count table. Its inputs must be arrays of matching length with codes from zero through `groups-1` and labels in $\{0,1\}$.

```python
def table_counts(feature, labels, groups):
    counts = np.zeros((groups, 2), dtype=int)
    np.add.at(counts, (feature, labels), 1)
    return counts

sensor_rng = np.random.default_rng(2005)
sx, sz = sensor_rng.integers(0, 2, size=(2, R))
alarm = (sx != sz).astype(int)
alone_x = joint_info(table_counts(sx, alarm, 2))[2]
alone_z = joint_info(table_counts(sz, alarm, 2))[2]
both = joint_info(table_counts(2*sx + sz, alarm, 4))[2]
print("Alone", alone_x, alone_z)
print("Together and extra", both, both-alone_x)
```

The function `np.add.at` adds one at the indexed row and column for each example. Repeated indices accumulate. For the joint feature, use $2X+Z$ to assign the distinct pairs $(0,0),(0,1),(1,0),(1,1)$ the codes 0, 1, 2 and 3. Using just $X+Z$ would merge the middle two pairs. That happens to preserve this alarm rule, but would discard which sensor fired.

| Quantity | Population bits | Estimated bits |
|:---|---:|---:|
| $I(X;Y)$ | 0 | 0.00000146 |
| $I(Z;Y)$ | 0 | 0.00000069 |
| $I((X,Z);Y)$ | 1 | 0.99999979 |
| $I(Z;Y\mid X)$ | 1 | 0.99999833 |

We used the chain rule to compute the last estimate by subtraction. The conditional entropy given the pair is exactly zero, since the label is determined in every occupied row. The empirical joint-feature information falls just below one bit because the overall alarm frequency is slightly different from one half.

**Try copying.** If `sz` were a copy of `sx` and the alarm were still defined as disagreement, the alarm would always be zero. Its entropy and all four information values would be zero.

<!-- page -->

### 7.9 Measure the small-sample effect

Section 5.20 predicted an average empirical mutual information of 0.25 bits from two independent pairs of fair binary readings. Generate $R$ such studies. For the two-row case the empirical estimate is 1 precisely when both readings change, so we can evaluate all $R$ studies with one logical “and,” written `&`.

```python
bias_rng = np.random.default_rng(2006)
small_x, small_y = bias_rng.integers(0, 2, size=(2, R, 2))
diff_x = small_x[:, 0] != small_x[:, 1]
diff_y = small_y[:, 0] != small_y[:, 1]
print("Two rows", summarize(diff_x & diff_y))

def empirical_null(size, repeats):
    estimates = []
    for _ in range(repeats):
        counts = bias_rng.multinomial(size, [0.25]*4)
        estimates.append(joint_info(counts.reshape(2, 2))[2])
    return summarize(estimates)

for n_cases in [2, 8, 32, 128, 512]:
    print("Null", n_cases, empirical_null(n_cases, 2000))
```

The first check gives 0.251215 bits with simulation SE 0.000970, close to 0.25. For larger samples the four cells of the independent table each have probability $1/4$. A **multinomial draw** counts how many of a fixed number of independent observations fall in each category. Here we reshape the four counts into two rows and two columns.

| Pairs per study | Mean empirical MI, bits | Simulation SE |
|---:|---:|---:|
| 2 | 0.246000 | 0.009633 |
| 8 | 0.121986 | 0.003451 |
| 32 | 0.023251 | 0.000741 |
| 128 | 0.005546 | 0.000174 |
| 512 | 0.001445 | 0.000045 |

The table uses 2,000 studies at each size. Its first estimate is noisier than the earlier result based on 200,000 studies. Every population here has **zero** information. With the table size fixed, more observations per study reduce the typical apparent dependence in this experiment.

<!-- page -->

### 7.10 Verify the definitions with SciPy

SciPy's `stats.entropy` computes entropy for one array and KL divergence for two. Supply `base=2` for bits. The function `rel_entr` computes each individual contribution $p_y\ln(p_y/q_y)$ in natural-log units. Divide by $\ln2$ and add the contributions to recover KL in bits.

```python
from scipy import stats
from scipy.special import rel_entr

print("Entropy", stats.entropy(source, base=2))
print("KL", stats.entropy(source, other, base=2))
parts = rel_entr(source, other) / np.log(2)
print("Contributions", parts, parts.sum())
print("Boundary", stats.entropy(warehouse, certain, base=2))
assert np.isclose(stats.entropy(source, base=2),
                  entropy_bits(source))
assert np.isclose(parts.sum(), kl_bits(source, other))
assert np.isinf(kl_bits(warehouse, certain))
```

For the four messages the library returns entropy 1.75 and KL 0.75. Inspect the individual terms from `rel_entr`.

| Message | Calculation in bits | Contribution |
|:---|:---|---:|
| A | $(1/2)\log_2[(1/2)/(1/8)]$ | 1 |
| B | $(1/4)\log_2 1$ | 0 |
| C | $(1/8)\log_2 1$ | 0 |
| D | $(1/8)\log_2[(1/8)/(1/2)]$ | $-0.25$ |

The negative last contribution is legitimate. Nonnegativity applies to the total. For the warehouse forecast that rules out a possible label, both implementations return infinity.

### Check the library's input convention

The SciPy routine can normalize nonnegative weights by dividing by their sum. Our helper `distribution` deliberately checks that probability lists already sum to one. Normalizing counts is appropriate when they describe one distribution. Automatically normalizing a malformed forecast could conceal an omitted category. Check which kind of data you are passing.

<!-- page -->

### 7.11 Verify classifier scores with scikit-learn

The function `mutual_info_score` receives aligned lists of discrete observations. It estimates the mutual information of the two lists from their counts. The function `log_loss` receives observed labels and predicted probabilities. Both routines here return numbers in **nats**.

```python
from sklearn.metrics import log_loss, mutual_info_score

mi_ref = mutual_info_score(route_x, late_y) / np.log(2)
loss_ref = log_loss(answer, token_q, labels=[0, 1, 2])
print("Route MI", mi_ref)
print("Token score", loss_ref, loss_ref / np.log(2))
print("Sensor MI",
      mutual_info_score(2*sx + sz, alarm) / np.log(2))
assert np.isclose(mi_ref, mi)
assert np.isclose(loss_ref / np.log(2), token_cost.mean())
```

The route calculation returns about $0.188722$ bits after conversion. The token loss is about $0.789041$ nats, or $1.138346$ bits per token. The sensor pair yields about $0.99999979$ bits.

Specifying `labels=[0, 1, 2]` identifies the class set for this score. The columns in `token_q` follow the sorted class order. If the test cases happen to omit one class, we still need the probability column for that class.

### What if the model predicts zero?

A scoring library may **clip** probabilities by replacing values extremely close to zero or one by nearby values inside the interval. Scikit-learn's `log_loss` does this to avoid numerical problems. It can report a large finite cost when the mathematical definition gives infinity. Our hand comparison with the library uses probabilities safely inside the interval.

Distinguish a true zero assigned by the model from a probability rounded to zero by the computer. For the first, reconsider the model and the set of outcomes it permits. For the second, compute the loss directly from the unrounded model scores when possible, as we did in Chapter 19.

<!-- page -->

### 7.12 Test the identities on new tables

Check 100 tables, each with three possible feature values and four possible labels. The random integers are arbitrary weights for checking arithmetic. They need not resemble any application. The three representations we compare are the direct KL calculation, the joint entropy identity and the difference of label entropies.

```python
check_rng = np.random.default_rng(2007)
largest = 0.
for _ in range(100):
    counts = check_rng.integers(0, 10, size=(3, 4))
    tab = counts / counts.sum()
    px = tab.sum(axis=1)
    py = tab.sum(axis=0)
    h_label, h_cond, info = joint_info(counts)
    direct = (entropy_bits(px) + entropy_bits(py)
              - entropy_bits(tab.ravel()))
    reference = stats.entropy(tab.ravel(),
                              np.outer(px, py).ravel(), base=2)
    errors = [abs(info - direct), abs(info - reference),
              abs(info - (h_label - h_cond))]
    largest = max(largest, *errors)
    assert info >= -1e-12
print("Largest difference", largest)
assert largest < 1e-12
print("Empty row", joint_info([[2, 1], [0, 0], [1, 2]]))
```

The method `np.outer(px, py)` makes the matrix with entries $p_xp_y$. This gives a separate way to build the independent reference for SciPy. The variable `largest` records the largest discrepancy seen so far. Each call to `max` compares the previous value with all three new discrepancies.

The largest difference was about $1.2\times10^{-15}$ bits in our run. The assertions use $10^{-12}$ as a rounding tolerance. A substantially negative value would signal an error worth investigating.

The final table has an empty middle row. The marginal probabilities of the two labels are equal, and both nonempty rows have entropy $h_2(1/3)\approx0.918296$. The program returns $H(Y)=1$, $H(Y\mid X)=0.918296$ and $I(X;Y)=0.081704$ bits. The empty row contributes no mass and requires no division by zero.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Whose probabilities are in the average?

**“The app has low entropy, so it must predict well.”** On long trips App B forecasts $(0.01,0.99)$ in the order (on time, late). Its own entropy is

$$
H(Q)=-0.01\log_2 0.01-0.99\log_2 0.99\approx0.08079.
$$

This is what B expects to pay if its own forecast is correct. In our example the outcome probabilities are $(0.25,0.75)$. Keep B's logarithms and change the weights to the true frequencies.

$$
H(P,Q)=-0.25\log_2 0.01-0.75\log_2 0.99\approx1.67184.
$$

B sounds confident. Even a forecast of 50% for every trip costs less, at one bit per trip. To check a reported loss, ask who generated the observations and who assigned their probabilities.

**“I can swap the arguments because I only want the size of the error.”** Imagine that late deliveries are possible but a forecast rules them out. The cost from reality to forecast is infinite. In the reverse direction we draw only on-time outcomes, and the answer is finite if on-time trips are possible. Write down which distribution supplies the weights before entering a library call.

**“The dashboard says 0%, so the loss is infinite.”** A screen rounded to whole percentages can display 0% for a forecast of 0.1%. An event at probability $0.001$ costs $-\log_2(0.001)\approx9.97$ bits. A genuine zero would give infinite loss for that event. Keep the original probabilities. Replacing all small forecasts by a positive minimum changes the score. If a library does this, record the rule.

> **A quick unit test.** Score one observed event with forecast probability $1/2$. Expect one bit or $\ln 2\approx0.6931$ nats. A different result is a reason to check the logarithm, the selected label and whether the software summed several rows.

<!-- page -->

### 8.2 What can a feature tell us?

**“Every clue must make the answer clearer.”** Suppose a scanner reads eight red parcels correctly and shows a blank for one red and one blue parcel. The overall chance of blue is $1/10$. After seeing a blank it becomes $1/2$. Our uncertainty rises from $h_2(0.1)\approx0.469$ bits to one bit on this particular branch. But blanks occur only a fifth of the time. Averaging over both branches gives $(8/10)0+(2/10)1=0.2$ bits. The inequality $H(Y\mid X)\le H(Y)$ concerns that average.

**“A feature with zero information can always be dropped.”** For a population, exact zero mutual information means independence of those two variables. A second input can change the question. In the alarm from Example 6, each sensor alone tells us nothing. Once we know the first reading, the second tells us the whole answer. A duplicate of the first sensor adds nothing. Check what the new input reveals **given the inputs already available**.

**“If the sample gives zero, we proved independence.”** Four independent draws from any table with all four binary pairs possible can happen to give one of each pair. This makes the observed table perfectly independent even when the population is strongly associated. The opposite mistake also occurs. A unique message number can identify every training label by lookup. Compare forecasts on fresh examples, keeping those examples out of feature selection too.

**“An informative feature must cause the label.”** Umbrellas on a station platform might predict train delays. Heavy rain can increase both umbrella use and delays. The joint table alone cannot tell us whether handing out umbrellas would change train times.

**“One model saved twice as many bits, so it wins.”** Compare both models on the same cases against the same baseline. Check that one observation means the same thing in both reports. Bits per message and bits per word use different denominators.

<!-- page -->

### 8.3 A density is measured per unit

A timer reports a waiting time $T$ anywhere between zero and one second. Assume every interval of the same length inside this range is equally likely. To store the time as a category, divide the second into $m$ equal intervals, called **bins**, and store the bin number $B$. Assign a boundary to the bin on its right and include the final endpoint in the last bin. Exact endpoints have probability zero here.

Each bin has width $1/m$ second and probability $1/m$. The entropy of the stored number is

$$
\begin{aligned}
H(B)&=-\sum_{j=1}^m \frac{1}{m}\log_2\frac{1}{m}\\
&=-m\left(\frac{1}{m}\right)(-\log_2 m)=\log_2 m.
\end{aligned}
$$

| Bin width | Number of bins | Entropy |
|:---|---:|---:|
| Half a second | 2 | 1 bit |
| Quarter of a second | 4 | 2 bits |
| One eighth of a second | 8 | 3 bits |

Halving the width adds one bit because $\log_2(2m)=1+\log_2 m$. The timer has the same underlying behavior in all three rows. What changed is the precision of the record. There is no finite limit to this discrete entropy as we keep refining the bins.

Now shorten the whole waiting range to half a second. The uniform density must have height 2 per second, since the rectangle of width $1/2$ and height 2 has area one. A quarter-second interval inside the range has probability $2(1/4)=1/2$. The **area** belongs in the discrete formula.

**Differential entropy** is the continuous analogue obtained by averaging the negative log of the density value in a chosen unit. For this last timer the density is always 2 where observations occur. In seconds that average is $-\log_2 2=-1$. A negative value is possible here. Specify the unit for a density and the bin width for a discrete record.

<!-- page -->

## 9. Exercises and full solutions

Use base-two logarithms and report information in bits unless asked for nats. Write $h(p)=-p\log_2 p-(1-p)\log_2(1-p)$ for the entropy of a binary outcome with probability $p$ of 1. Use the convention $0\log_2 0=0$. Keep extra digits until the last step.

### Easy

**1. Read a robot's messages.** A warehouse robot sends one of three status messages. A prefix code assigns a string of binary digits to each message so the receiver can read a sequence without separators.

| Status | Ready | Busy | Fault |
|:---|---:|---:|---:|
| Probability | 0.6 | 0.3 | 0.1 |
| Code | `0` | `10` | `11` |

Decode `010110`. Find the surprise of each status, the entropy and the average code length. How many extra bits per message does this code use on average compared with the entropy?

**2. Average a translation score.** A token is one unit of text predicted by a model. For each token below the number shown is the probability assigned to the token that actually came next, given its context.

| Translation | Probabilities in order |
|:---|:---|
| A | $1/2,\ 1/2$ |
| B | $1/8,\ 1/4,\ 1/4$ |

Compute the mean log loss per token for each translation and over all five tokens. Express the overall result in nats too. Why does averaging the two translation means give a different answer?

**3. Reverse a comparison.** A speech recognizer has three possible outputs on a test population. Their true probabilities are $P=(0.6,0.4,0)$ and a model predicts $Q=(0.48,0.32,0.20)$. Find $D_{\rm KL}(P\|Q)$, $H(P,Q)$ and $D_{\rm KL}(Q\|P)$. Explain the difference between the directions.

### Medium

**4. Rescue an unseen character.** A reader of handwritten forms predicts one of three symbols. The training counts in symbol order are $(6,2,0)$. The test counts are $(2,1,1)$. Compute test mean log loss using the training fractions, then using add-one smoothing. Compare the second result with a uniform forecast. How far above the test set's empirical entropy is the smoothed score?

<!-- page -->

### Medium, continued

**5. Value a sensor without changing a single decision.** A machine is either running cool or running warm, recorded as feature $X$. Given cool, which occurs with probability $2/3$, the chance of failure is 0.1. Given warm, it is 0.4. Write $Y=1$ for failure and $Y=0$ otherwise. Calculate $I(X;Y)$. Compare the accuracy and expected log loss of two systems using true probabilities, one with the sensor and one without it. Both predict failure at probability 0.5 or above.

**6. Buy a second camera?** A parcel label $Y$ is equally likely to be red or blue. Camera $X$ returns the colour perfectly with probability 0.6 and a blank otherwise, independently of the colour. Camera $Z$ works the same way. Assume the two blank indicators and the parcel colour are mutually independent. Find $I(X;Y)$, $I(Z;Y\mid X)$ and $I((X,Z);Y)$. How would the last two answers change if $Z$ simply copied $X$?

**7. Bound the uncertainty of a router.** A router sends 70% of requests to one specialist and the rest to three others. Individual shares among those three are unknown and may be zero. Find the smallest and largest possible entropy of the specialist selected. Give a distribution attaining each bound.

### Hard

**8. Merge two intent labels.** For three spoken commands, play, pause and stop, the true distribution is $P=(0.4,0.2,0.4)$ and a model forecasts $Q=(0.2,0.4,0.4)$. Merge play and pause into one category. Calculate KL divergence from truth to forecast before and after merging. For arbitrary strictly positive three-label distributions, derive the amount lost by this merge and state exactly when it is zero.

**9. Explain a surprising association.** Two independent detectors produce binary flags $X$ and $Y$. Each flags half the items. A reviewer sees an item only when at least one flag is 1. Let $R=1$ mean reviewed and $R=0$ mean skipped. Compute the original $I(X;Y)$, the information within reviewed items $I(X;Y\mid R=1)$ and the average conditional information $I(X;Y\mid R)$. Why do they differ?

**10. Audit an accuracy claim.** A label $Y$ is uniform over four classes. A finite-valued feature $X$ provides exactly $I(X;Y)=1.2$ bits. A team claims 90% population accuracy from a fixed rule using only $X$. Test this claim. Let $E$ be 1 for an error and 0 otherwise. Expand $H(Y,E\mid X)$ in two orders and use the number of labels still possible after learning whether the rule erred.

<!-- page -->

### Solution 1 · Separate surprise from code length

**1. Read a robot's messages.** The receiver starts at the left and stops as soon as it finds a complete code. None of `0`, `10` or `11` begins with another complete code in the list. This makes the stopping point unambiguous.

**Step 1. Decode the stream.** The first digit `0` means ready. A leading `1` needs one more digit to distinguish busy from fault. The next two digits give `10`, followed by `11` and a final `0`. The messages are **ready, busy, fault, ready**. They used six bits in total.

**Step 2. Compute the average surprise.** For a status with probability $p$, the surprise is $-\log_2 p=\log_2(1/p)$. Multiply each surprise by its probability to find its contribution to entropy.

| Status | $p$ | Surprise in bits | Weighted contribution |
|:---|---:|---:|---:|
| Ready | 0.6 | $\log_2(5/3)\approx0.73697$ | 0.44218 |
| Busy | 0.3 | $\log_2(10/3)\approx1.73697$ | 0.52109 |
| Fault | 0.1 | $\log_2(10)\approx3.32193$ | 0.33219 |

Halving a probability adds one bit of surprise. Busy is half as likely as ready, so the difference between the first two surprises is exactly one bit. Summing the last column gives

$$
H(P)\approx0.44218+0.52109+0.33219=1.29546\text{ bits}.
$$

**Step 3. Average the actual lengths.** Ready uses one bit. Busy and fault each use two. Let $L$ be the length of the code for a random message.

$$
\begin{aligned}
E[L]&=0.6(1)+0.3(2)+0.1(2)=1.4,\\
E[L]-H(P)&\approx1.4-1.29546=0.10454.
\end{aligned}
$$

The code uses about **0.105 extra bits per message** on average. A fault happens to use fewer bits than its surprise. The comparison with entropy concerns the weighted average across all messages. The particular four-message stream used $6/4=1.5$ bits per message, which need not match the long-run average.

<!-- page -->

### Solution 2 · Count the units that receive the loss

**2. Average a translation score.** Each observed token contributes a loss of $-\log_2 q$ bits, where $q$ is the probability the model gave that token. The values $1/2,1/4,1/8$ are $2^{-1},2^{-2},2^{-3}$. Their losses are 1, 2 and 3 bits respectively.

**Step 1. Add the token losses within each translation.**

| Translation | Losses in bits | Total bits | Mean bits per token |
|:---|:---|---:|---:|
| A | $1,1$ | $1+1=2$ | $2/2=1$ |
| B | $3,2,2$ | $3+2+2=7$ | $7/3\approx2.3333$ |

As a check, the probability product for the three tokens in B is $(1/8)(1/4)(1/4)=1/128=2^{-7}$. Taking its negative base-two log returns the seven-bit total.

**Step 2. Give every token the same weight.** There are $2+3=5$ contributions. Divide the combined total by five.

$$
\begin{aligned}
L_{\rm token}
&=\frac{2+7}{2+3}=\frac95=1.8\text{ bits per token}\\
&=\frac25(1)+\frac35\left(\frac73\right)\text{ bits per token}.
\end{aligned}
$$

Translation B gets weight $3/5$ because it contains three of the five tokens.

**Step 3. Convert to nats.** Natural logarithms measure the loss in nats. Since $\log_2 q=\ln q/\ln2$, multiplying each loss in bits by $\ln2$ gives its value in nats. The same factor works for the average.

$$
L_{\rm token}\text{ in nats}=\frac95\ln2\approx1.24766.
$$

**Step 4. Give every translation equal weight instead.** Averaging the two means gives $(1+7/3)/2=(10/3)/2=5/3\approx1.66667$ bits per token. This answers a different sampling question. First choose one translation uniformly, then choose one of its tokens uniformly. Each token in A now has weight $(1/2)(1/2)=1/4$, while each in B has weight $(1/2)(1/3)=1/6$. This gives the shorter, easier translation more influence.

<!-- page -->

### Solution 3 · Check which distribution supplies the weights

**3. Reverse a comparison.** The **support** of a discrete distribution is the set of outcomes with positive probability. Index the outputs by $1,2,3$. The support of $P$ is $\{1,2\}$, while $Q$ has positive mass on all three.

**Step 1. Start with draws from the truth.** Only two outputs can occur under $P$. On both, $Q$ assigns exactly 80% of the true probability.

| Output $i$ | $P_i$ | $Q_i$ | Ratio $P_i/Q_i$ |
|:---|---:|---:|---:|
| 1 | 0.6 | 0.48 | $0.6/0.48=1.25$ |
| 2 | 0.4 | 0.32 | $0.4/0.32=1.25$ |
| 3 | 0 | 0.20 | 0 |

The third output carries zero weight in this direction. Omit its term before taking any logarithms. The remaining terms give

$$
\begin{aligned}
D_{\rm KL}(P\|Q)
&=0.6\log_2(1.25)+0.4\log_2(1.25)\\
&=(0.6+0.4)\log_2(1.25)
=\log_2(1.25)\approx0.32193.
\end{aligned}
$$

**Step 2. Recover cross-entropy.** The true entropy is

$$
H(P)=-0.6\log_2(0.6)-0.4\log_2(0.4)
\approx0.44218+0.52877=0.97095.
$$

Adding the cost of using $Q$ gives

$$
H(P,Q)=H(P)+D_{\rm KL}(P\|Q)
\approx0.97095+0.32193=1.29288\text{ bits}.
$$

**Step 3. Take draws from $Q$ instead.** With probability 0.20 the outcome is 3, where $P$ assigns probability zero. Assigning a tiny probability $\epsilon>0$ there would give a term $0.20\log_2(0.20/\epsilon)$, which grows without bound as $\epsilon$ approaches zero. The other two terms are finite. By the zero-probability convention, **$D_{\rm KL}(Q\|P)=+\infty$**.

In the forward direction the price came from the 20% of probability mass diverted away from possible outcomes. In reverse, the distribution used to score the outcomes rules out an event that actually occurs in that comparison.

<!-- page -->

### Solution 4 · Keep training counts and test weights separate

**4. Rescue an unseen character.** Let $Q$ be the fitted symbol forecast. Four test symbols occur in the order of counts $(2,1,1)$. The test fractions are $P_{\rm test}=(1/2,1/4,1/4)$. These are the weights used to evaluate every forecast.

**Step 1. Use the raw training fractions.** The training total is $6+2+0=8$, giving $Q=(6/8,2/8,0)$. The third symbol occurs once on the test set. Its loss is $-\log_2 0=+\infty$ by convention. The mean loss is therefore infinite too.

**Step 2. Add one count to each symbol before normalizing.** The adjusted counts are $7,3,1$. The total becomes $8+3=11$. The new forecast $Q_+$ gives positive probability to every symbol.

| Symbol | $Q_+$ | Loss for one occurrence | Test count |
|:---|---:|---:|---:|
| First | $7/11$ | $\log_2(11/7)\approx0.65208$ | 2 |
| Second | $3/11$ | $\log_2(11/3)\approx1.87447$ | 1 |
| Third | $1/11$ | $\log_2(11)\approx3.45943$ | 1 |

Multiply the losses by test counts and divide by the number of test symbols.

$$
\begin{aligned}
H(P_{\rm test},Q_+)
&=\frac{2\log_2(11/7)+\log_2(11/3)+\log_2 11}{4}\\
&\approx\frac{2(0.65208)+1.87447+3.45943}{4}
\approx1.65951.
\end{aligned}
$$

**Step 3. Compare two reference values.** A uniform forecast gives $1/3$ to each symbol, so each costs $\log_2 3\approx1.58496$ bits. It beats the smoothed forecast by about $1.65951-1.58496=0.07455$ bits per test symbol.

The test set's empirical entropy is the entropy of its observed fractions.

$$
H(P_{\rm test})=\tfrac12(1)+\tfrac14(2)+\tfrac14(2)=1.5.
$$

The smoothed forecast costs **0.15951 extra bits** per symbol relative to this fitted-on-test reference. Smoothing removed the infinite loss. Four test symbols provide little evidence about which finite forecast will work best on future forms.

<!-- page -->

### Solution 5 · Measure a sensor's value in bits

**5. Value a sensor without changing a single decision.** Write $X=C$ for cool and $X=W$ for warm. Since $\Pr(X=C)=2/3$, the warm probability is $1-2/3=1/3$. Let $Y=1$ denote failure.

**Step 1. Find the probability without the sensor.** Weight each conditional probability by the frequency of its temperature.

$$
\begin{aligned}
\Pr(Y=1)&=\Pr(X=C)\Pr(Y=1\mid X=C)\\
&\quad+\Pr(X=W)\Pr(Y=1\mid X=W)\\
&=\tfrac23(0.1)+\tfrac13(0.4)=\frac{0.2+0.4}3=0.2.
\end{aligned}
$$

At this true probability, the best constant forecast has expected log loss

$$
H(Y)=h(0.2)=-0.2\log_2(0.2)-0.8\log_2(0.8)
\approx0.72193.
$$

**Step 2. Use the sensor.** A system that knows the temperature can use the true failure probability for each group. Its expected log loss in each group is the entropy of that group's labels.

| Group | Failure chance | Entropy in bits | Group weight |
|:---|---:|---:|---:|
| Cool | 0.1 | $h(0.1)\approx0.46900$ | $2/3$ |
| Warm | 0.4 | $h(0.4)\approx0.97095$ | $1/3$ |

Average these losses and subtract from the constant forecast's loss.

$$
\begin{aligned}
H(Y\mid X)&=\tfrac23 h(0.1)+\tfrac13 h(0.4)\approx0.63631,\\
I(X;Y)&=H(Y)-H(Y\mid X)\approx0.08561\text{ bits}.
\end{aligned}
$$

**Step 3. Compare decisions.** All three probabilities, 0.1, 0.2 and 0.4, fall below 0.5. Both systems predict normal operation on every item. They are correct with probability $\Pr(Y=0)=1-0.2=0.8$.

The sensor saves about **0.086 bits per prediction** under log loss while both systems have **80% accuracy**. Learning that the machine is warm actually raises uncertainty relative to the overall label entropy. The more frequent cool reading reduces it enough to bring the average down.

<!-- page -->

### Solution 6 · Ask what the second measurement adds

**6. Buy a second camera?** A red label and a blue label each have probability $1/2$. The initial uncertainty is $H(Y)=h(1/2)=1$ bit. Write $\varnothing$ for a blank camera reading.

**Step 1. Read the first camera.** A colour reading tells us $Y$ exactly. Its remaining entropy is zero. A blank is equally likely for either colour, so the label remains equally likely red or blue. Its remaining entropy is one bit.

$$
\begin{aligned}
H(Y\mid X)&=0.6(0)+0.4(1)=0.4,\\
I(X;Y)&=H(Y)-H(Y\mid X)=1-0.4=0.6.
\end{aligned}
$$

**Step 2. Pair the cameras.** By independence the two blank events occur together with probability $0.4(0.4)=0.16$. All other pairs show at least one correct colour. Weight the two remaining entropies.

$$
\begin{aligned}
H(Y\mid X,Z)&=0.16(1)+(1-0.16)(0)=0.16,\\
I(Z;Y\mid X)&=H(Y\mid X)-H(Y\mid X,Z)\\
&=0.4-0.16=0.24,\\
I((X,Z);Y)&=H(Y)-H(Y\mid X,Z)=1-0.16=0.84.
\end{aligned}
$$

The second camera helps only when the first is blank and the second shows a colour. The probability of such a rescue is $0.4(0.6)=0.24$. A rescue resolves exactly one bit. Adding the two gains gives $0.6+0.24=0.84$ bits.

**Step 3. Replace the second camera with a copy.** If $Z=X$, a blank in the first image guarantees a blank in the second. Both are blank with probability 0.4. Hence $H(Y\mid X,Z)=0.4$, and

$$
I(Z;Y\mid X)=0.4-0.4=0,\qquad I((X,Z);Y)=1-0.4=0.6.
$$

Either candidate second camera, examined on its own, reveals 0.6 bits about the label. The extra value comes from **which cases it resolves after the first reading**. A buyer comparing cameras by their individual information alone would miss this distinction.

<!-- page -->

### Solution 7 · Separate the main route from the remaining choices

**7. Bound the uncertainty of a router.** Call the selected specialist $S$, with possible values 1 through 4. Specialist 1 receives probability 0.7. Let $B=1$ when any of the other three is chosen and $B=0$ otherwise. Then $\Pr(B=1)=0.3$.

**Step 1. Describe the choice in two stages.** Given $S$ we know $B$ for certain, so $H(B\mid S)=0$. The joint entropy can be written in either order.

$$
\begin{aligned}
H(S,B)&=H(S)+H(B\mid S)=H(S),\\
H(S,B)&=H(B)+H(S\mid B).
\end{aligned}
$$

Given $B=0$ the answer is always specialist 1. Given $B=1$, write $V$ for the distribution of choices among specialists 2, 3 and 4. If their original shares are $p_2,p_3,p_4$, then $V=(p_2/0.3,p_3/0.3,p_4/0.3)$. Its probabilities sum to one.

$$
\begin{aligned}
H(S\mid B)&=0.7(0)+0.3H(V),\\
H(S)&=h(0.3)+0.3H(V).
\end{aligned}
$$

**Step 2. Minimize the remaining uncertainty.** Entropy is nonnegative because $-\log_2 p$ is nonnegative for every positive probability. We can attain $H(V)=0$ by always selecting specialist 2 among the remaining requests. The distribution $(0.7,0.3,0,0)$ then gives

$$
H_{\min}=-0.7\log_2(0.7)-0.3\log_2(0.3)\approx0.88129\text{ bits}.
$$

**Step 3. Maximize the remaining uncertainty.** Write $U$ for the uniform distribution on the three remaining choices. Then $H(V,U)=\log_2 3$ because every outcome is assigned probability $1/3$. Nonnegativity of KL gives

$$
0\le D_{\rm KL}(V\|U)=\log_2 3-H(V).
$$

Thus $H(V)\le\log_2 3$, with equality at $V=U$. Each other specialist receives $0.3/3=0.1$. The distribution $(0.7,0.1,0.1,0.1)$ gives

$$
H_{\max}=h(0.3)+0.3\log_2 3\approx0.88129+0.47549=1.35678\text{ bits}.
$$

<!-- page -->

### Solution 8 · Locate the mismatch hidden by merging labels

**8. Merge two intent labels.** Number play, pause and stop as 1, 2 and 3. A forecast pays for assigning too little mass to play and gets a negative contribution from pause. The sum is

$$
\begin{aligned}
D_{\rm KL}(P\|Q)
&=0.4\log_2(0.4/0.2)+0.2\log_2(0.2/0.4)+0.4\log_2(0.4/0.4)\\
&=0.4(1)+0.2(-1)+0.4(0)=0.2\text{ bits}.
\end{aligned}
$$

**Step 1. Score the merged outputs.** Play or pause has probability $0.4+0.2=0.6$ in truth and $0.2+0.4=0.6$ in the forecast. Stop has probability 0.4 in both. The merged distributions coincide, so the new divergence is zero. The entire **0.2 bits** of mismatch disappears.

**Step 2. Express the split within the merged group.** For general positive probabilities $p_i,q_i$, put $s=p_1+p_2$ and $t=q_1+q_2$. For $i=1,2$ write $u_i=p_i/s$ and $v_i=q_i/t$. These are the conditional distributions within the group. As $p_i=su_i$ and $q_i=tv_i$,

$$
\log_2\frac{p_i}{q_i}
=\log_2\frac{s}{t}+\log_2\frac{u_i}{v_i}.
$$

**Step 3. Subtract the merged divergence.** Label 3 contributes the same term before and after merging, so it cancels. The first two labels originally contributed the sum below. After merging they contribute $s\log_2(s/t)$. The difference is

$$
\begin{aligned}
\sum_{i=1}^2p_i\log_2\frac{p_i}{q_i}-s\log_2\frac{s}{t}
&=\left(\sum_{i=1}^2p_i-s\right)\log_2\frac{s}{t}
+s\sum_{i=1}^2u_i\log_2\frac{u_i}{v_i}\\
&=0+sD_{\rm KL}(u\|v).
\end{aligned}
$$

The loss of divergence is nonnegative. Since $s>0$, it vanishes exactly when $u=v$, meaning $p_1/s=q_1/t$ and $p_2/s=q_2/t$. A model can reproduce the total number of play-or-pause requests while systematically confusing which action to take. An evaluation that combines those actions cannot detect such a mistake.

<!-- page -->

### Solution 9 · Condition on a review decision

**9. Explain a surprising association.** Independence and the two fair binary marginals give probability $(1/2)(1/2)=1/4$ to each flag pair. Each joint probability equals the product of the corresponding marginals, so $I(X;Y)=0$.

**Step 1. Restrict attention to reviewed items.** Define $R=1$ if at least one detector flags the item. Three pairs qualify, so $\Pr(R=1)=3/4$. Divide each qualifying probability by $3/4$ to get $(1/4)/(3/4)=1/3$.

| $X$ | $Y$ | $R$ | Original probability | Probability given $R=1$ |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | $1/4$ | 0 |
| 0 | 1 | 1 | $1/4$ | $1/3$ |
| 1 | 0 | 1 | $1/4$ | $1/3$ |
| 1 | 1 | 1 | $1/4$ | $1/3$ |

**Step 2. Compute the information inside the review queue.** Within this queue, $Y$ is 1 in two of the three equally likely pairs, so $H(Y\mid R=1)=h(2/3)\approx0.91830$. Learning $X$ leaves two possibilities for the amount of uncertainty.

- With probability $1/3$, $X=0$. Then $Y$ must be 1 to trigger review. Its entropy is zero.
- With probability $2/3$, $X=1$. The remaining rows have $Y=0$ or $Y=1$ with equal probabilities. Its entropy is one bit.

Therefore

$$
\begin{aligned}
H(Y\mid X,R=1)&=\tfrac13(0)+\tfrac23(1)=\tfrac23,\\
I(X;Y\mid R=1)&=h(2/3)-\tfrac23\approx0.25163\text{ bits}.
\end{aligned}
$$

**Step 3. Average over both review decisions.** When $R=0$ the pair is always $(0,0)$. Both flags are already known, so the information one adds about the other is zero. Thus

$$
I(X;Y\mid R)=\tfrac34[h(2/3)-\tfrac23]+\tfrac14(0)
\approx0.18872\text{ bits}.
$$

The review rule removes exactly the pair $(0,0)$ from the queue. Learning that the first detector stayed quiet then tells us the second detector must have fired. This dependence arises from selection even though the detectors operate independently.

<!-- page -->

### Solution 10 · Limit accuracy using the remaining uncertainty

**10. Audit an accuracy claim.** A uniform label on four classes has $H(Y)=\log_2 4=2$ bits. Since $I(X;Y)=H(Y)-H(Y\mid X)$, the uncertainty left after observing $X$ is

$$
H(Y\mid X)=2-1.2=0.8\text{ bits}.
$$

**Step 1. Relate that uncertainty to mistakes.** Write $\hat Y=f(X)$ for the team's fixed rule and $e=\Pr(E=1)$ for the chance it errs. Knowing $X$ and $Y$ tells us whether $f(X)=Y$. Thus $H(E\mid X,Y)=0$. Expand the joint conditional entropy in two orders.

$$
\begin{aligned}
H(Y,E\mid X)&=H(Y\mid X)+H(E\mid X,Y)=H(Y\mid X),\\
H(Y,E\mid X)&=H(E\mid X)+H(Y\mid X,E).
\end{aligned}
$$

The first term in the second line satisfies $H(E\mid X)\le H(E)=h(e)$, because $H(E)-H(E\mid X)=I(E;X)\ge0$.

**Step 2. Count the possibilities after learning $E$.** If the prediction is correct, knowing $X$ already gives the label $f(X)$. If it is wrong, at most three labels remain. Their entropy is at most $\log_2 3$ bits, attained for three equally likely choices. Weight these two bounds by the probabilities of correctness and error.

$$
\begin{aligned}
H(Y\mid X,E)&\le(1-e)(0)+e\log_2 3,\\
H(Y\mid X)&\le h(e)+e\log_2 3.
\end{aligned}
$$

This is the four-class form of **Fano's inequality** for the given prediction rule.

**Step 3. Test the claimed accuracy.** An accuracy of 90% means $e=1-0.90=0.10$. Substitution gives

$$
\begin{aligned}
h(0.1)+0.1\log_2 3
&=-0.1\log_2(0.1)-0.9\log_2(0.9)+0.1\log_2 3\\
&\approx0.468996+0.158496\approx0.62749\text{ bits}.
\end{aligned}
$$

The required $0.8$ bits exceed this upper bound. **The population claim is impossible under the stated assumptions.** A 90% rule would require at least $2-0.62749\approx1.37251$ bits of information. An observed 90% on a small test sample could still occur by chance.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Four questions in bits

Let $Y$ be a finite label, $X$ a feature, $P$ the true distribution and $Q$ a forecast. For label $y$ write $p_y=P(Y=y)$ and $q_y=Q(Y=y)$. Use base two for bits or natural logs for nats. One bit equals $\ln 2$ nats.

| Question | Quantity | Formula in bits |
|:---|:---|:---|
| How uncertain is $Y$? | Entropy | $H(P)=-\sum_y p_y\log_2 p_y$ |
| What will $Q$ cost? | Cross-entropy | $H(P,Q)=-\sum_y p_y\log_2 q_y$ |
| How much extra? | KL divergence | $D_{\rm KL}(P\Vert Q)=H(P,Q)-H(P)$ |
| What can $X$ reveal? | Mutual information | $I(X;Y)=H(Y)-H(Y\mid X)$ |

**Read the weights.** Skip terms with $p_y=0$. If any $p_y>0$ has $q_y=0$, both cross-entropy and KL are infinite. KL is nonnegative and vanishes exactly when $P=Q$. Its direction matters. With $K$ labels, $0\le H(Y)\le\log_2 K$. A uniform distribution attains the upper bound.

**Read a joint table.** Normalize each nonempty row to obtain its conditional distribution. Average the row entropies using their row probabilities. Then

$$
\begin{aligned}
H(X,Y)&=H(X)+H(Y\mid X),\\
I(X;Y)&=D_{\rm KL}(P_{XY}\Vert P_XP_Y)=I(Y;X).
\end{aligned}
$$

Population information is zero exactly under independence. The extra information from $X$ given $Z$ is $H(Y\mid Z)-H(Y\mid X,Z)$.

**Score a model.** For each observation take $-\log_2$ of the probability assigned to its actual label. Average these losses. In the population, let $D_Q$ be the average KL from the true row distributions to their forecasts. Then

$$
L(Q)=H(Y\mid X)+D_Q,\qquad H(Y)-L(Q)=I(X;Y)-D_Q.
$$

For the routes, $X$ offers 0.189 bits per trip. App B pays 0.861 extra bits, losing about 0.672 bits against the best constant. A feature can be informative even when a model wastes it.

**Check the evidence.** A table learned from a small sample can overstate information. Freeze the model and compare it with a constant forecast on fresh observations.

<!-- page -->

### Mini project · The spam filter that memorized the inbox

A team wants to predict whether a new email is **spam**, an unwanted message. A colleague reports that one feature reveals the label of **every training email**. That feature is a unique message number. Should it beat a simple check for a link?

### Step 1. Create a new inbox

We have room for one input. Compare the link flag $X$ with the message identifier $J$, also called the ID. Set $X=1$ if a message contains a link and $X=0$ otherwise. Set $Y=1$ for spam and $Y=0$ for ordinary mail. Both inputs are available before the label is known.

Use independent messages in a synthetic population. Each has a 20% chance of containing a link. Without a link, its chance of being spam is 5%. With a link, the chance is 80%. For the whole inbox, shuffle distinct integers independently of the contents and assign one to each message. No identifier repeats.

```python
import numpy as np

def mail_draw(rng, n):
    link = (rng.random(n) < 0.20).astype(int)
    chance = np.where(link == 1, 0.80, 0.05)
    spam = (rng.random(n) < chance).astype(int)
    return link, spam, rng.permutation(n)

mail_n, mail_m = 256, 1000
mail_rng = np.random.default_rng(2001)
mail_x, mail_y, mail_id = mail_draw(mail_rng, mail_n + mail_m)
mail_train = mail_y[:mail_n]
mail_test = mail_y[mail_n:]
print("Training messages", mail_n, "Spam", mail_train.sum())
```

The comparison with a uniform draw produces a binary event with the chosen probability. The permutation assigns each number from 0 through 1,255 once. Training IDs and test IDs are disjoint by construction. Their values carry no information about the contents.

**Plan the comparison.** Use the first 256 messages to fit the models. They contain 39 spam messages. Reserve 1,000 fresh messages to measure mean log loss in bits. Lower loss wins. Include a constant forecast that ignores both features. Use training labels alone for every estimate.

<!-- page -->

### Step 2. Calculate how much each feature really reveals

We know the simulator, so we can work out the true joint probabilities before estimating anything. Multiply the chance of each link status by the conditional chance of each label.

| Input | Ordinary mail | Spam | Total |
|:---|---:|---:|---:|
| Without link | $0.8(0.95)=0.76$ | $0.8(0.05)=0.04$ | 0.80 |
| With link | $0.2(0.20)=0.04$ | $0.2(0.80)=0.16$ | 0.20 |
| Total | 0.80 | 0.20 | 1 |

Write $h(p)$ for the entropy of a binary outcome with probability $p$ of 1, in bits. At either endpoint the outcome is certain, so return zero without taking the logarithm of zero.

```python
def mail_h(p):
    if p == 0 or p == 1:
        return 0.
    return -p*np.log2(p) - (1-p)*np.log2(1-p)

mail_hy = mail_h(0.20)
mail_cond = 0.8*mail_h(0.05) + 0.2*mail_h(0.80)
mail_gain = mail_hy - mail_cond
print("Population bits", mail_hy, mail_cond, mail_gain)
```

The two spam cells give $\Pr(Y=1)=0.04+0.16=0.20$. To measure the uncertainty remaining after seeing the link flag, average the entropies of the two groups using their population weights.

$$
\begin{aligned}
H(Y)&=h(0.20)\approx0.721928,\\
H(Y\mid X)&=0.8h(0.05)+0.2h(0.80)\\
&\approx0.8(0.286397)+0.2(0.721928)=0.373503,\\
I(X;Y)&=H(Y)-H(Y\mid X)\approx0.348425.
\end{aligned}
$$

For a fresh random inbox, knowing a particular message number leaves the spam probability at 0.20. Thus $H(Y\mid J)=H(Y)$ and $I(J;Y)=0$. The numbers are assigned without replacement, so they depend on one another. Their assignment is independent of all the labels. That is the independence we need.

<!-- page -->

### Step 3. See which feature wins on the training table

Estimate mutual information (MI) by replacing population probabilities with training fractions. For a feature value $j$, write $n_j$ for the number of training rows in the group and $k_j$ for the spam count there. Let $n$ be the total training size. Use the empirical conditional entropy

$$
\widehat H(Y\mid\text{feature})
=\sum_{j:n_j>0}\frac{n_j}{n}\,h(k_j/n_j).
$$

```python
def mail_counts(codes, y, size):
    n = np.bincount(codes, minlength=size)
    k = np.bincount(codes, weights=y, minlength=size)
    return n, k

def mail_info(n, k):
    total = n.sum()
    within = sum(a*mail_h(b/a) for a, b in zip(n, k) if a > 0)
    return mail_h(k.sum()/total) - within/total

mail_links = mail_counts(mail_x[:mail_n], mail_train, 2)
mail_ids = mail_counts(mail_id[:mail_n], mail_train,
                       mail_n + mail_m)
print("Link counts", mail_links)
print("Training bits", mail_info(*mail_links),
      mail_info(*mail_ids))
```

The command `bincount` counts rows per integer code. With `weights=y` it sums the labels instead. We reserve one position for each possible ID, including empty groups. The star in `mail_info(*mail_links)` passes the two count arrays as separate arguments.

| Training group | Messages | Spam | Entropy in bits |
|:---|---:|---:|---:|
| Without link | 214 | 4 | $h(4/214)\approx0.13403$ |
| With link | 42 | 35 | $h(35/42)\approx0.65002$ |

The whole training label entropy is $h(39/256)\approx0.61567$. The weighted within-group entropy is $(214\cdot0.13403+42\cdot0.65002)/256\approx0.21868$. The estimated link MI is $0.61567-0.21868=0.39699$ bits.

Each observed ID has just one label. Every such group has entropy zero, giving the ID a training MI of **0.61567 bits**, the full training label entropy. A lookup can recover every archived answer. The next email gets a new number.

<!-- page -->

### Step 4. Make forecasts for previously unseen messages

If we assigned a group its raw fraction $k_j/n_j$, an empty group would require division by zero. A single observation would give a probability of zero or one. One future outcome in the opposite class would then yield infinite log loss.

Use **add-one smoothing**. Count one extra spam and one extra ordinary message in each group when estimating a probability. This adds one to the spam count and two to the total. These extra counts are part of the rule, never extra evaluation rows.

$$
q_j=\frac{k_j+1}{n_j+2}.
$$

```python
def mail_fit(n, k):
    return (k + 1) / (n + 2)

mail_base = mail_fit(mail_n, mail_train.sum())
mail_q = mail_fit(*mail_links)
mail_qid = mail_fit(*mail_ids)
mail_new = mail_id[mail_n:]
print("Constant and link", mail_base, mail_q)
print("New IDs", np.unique(mail_qid[mail_new]))
assert np.all(mail_ids[0][mail_new] == 0)
```

The returned array for an input stores a probability for each possible integer value. In `mail_ids[0]` we select the counts, then use `[mail_new]` to look up how often each future ID appeared in training. The assertion verifies that all those counts are zero.

| Forecast | Probability of spam |
|:---|---:|
| Constant across all messages | $(39+1)/(256+2)=40/258\approx0.15504$ |
| Without link | $(4+1)/(214+2)=5/216\approx0.02315$ |
| With link | $(35+1)/(42+2)=36/44\approx0.81818$ |
| New ID | $(0+1)/(0+2)=1/2$ |

The constant uses all training messages as one group. The ID rule starts every unseen group at 0.5. This is a consequence of our smoothing choice. A different rule could give unseen IDs the training constant, recovering the constant model's predictions exactly on these new messages. The numbers themselves still provide no predictive information.

Use the original counts in Step 3 to describe the training table. The extra counts here serve a different purpose, making forecasts.

<!-- page -->

### Step 5. Test the forecasts on messages the filter never saw

For each email, select the probability assigned to the label that occurred. If the message is spam, that probability is $q$. Otherwise it is $1-q$. Take the negative base-two logarithm and average the results in each part of the inbox.

```python
def mail_loss(y, p):
    return -np.log2(np.where(y == 1, p, 1-p))

mail_pred = {
    "Constant": mail_base,
    "Link": mail_q[mail_x],
    "ID": mail_qid[mail_id]
}
for mail_name, mail_p in mail_pred.items():
    mail_bits = mail_loss(mail_y, mail_p)
    print(mail_name, mail_bits[:mail_n].mean(),
          mail_bits[mail_n:].mean())
```

The expression `mail_q[mail_x]` looks up a fitted probability for each link status. For the constant, NumPy uses the same number for every row. We calculate losses after fixing the forecasts. Only the training labels entered the fit.

| Model | Training MI | Training log loss | Test log loss |
|:---|---:|---:|---:|
| Constant | 0 | 0.61571 | 0.74208 |
| Link flag | 0.39699 | 0.21944 | **0.36388** |
| Message ID | **0.61567** | 0.58496 | 1.00000 |

All entries are in bits per message. The constant input has MI zero because it never distinguishes two rows. The training MI column describes unsmoothed counts. The other columns evaluate the smoothed probability forecasts.

### Why does the ID have training loss above zero?

A training ID with one spam message gets probability $(1+1)/(1+2)=2/3$ of spam. With one ordinary message, its spam probability is $1/3$, so the observed ordinary label also gets $2/3$. Every training row therefore costs $-\log_2(2/3)\approx0.58496$ bits. Every fresh ID costs $-\log_2(1/2)=1$ bit.

The link model's test loss is even below the true conditional entropy of 0.37350 bits. How could this happen if the true probabilities minimize expected loss?

<!-- page -->

### Step 6. Separate model error from a fortunate test sample

Hold the fitted probabilities fixed. Let $p$ be the true spam probability in one group and $q$ its forecast. The expected log loss on a fresh message from this group is its binary cross-entropy

$$
C(p,q)=-p\log_2 q-(1-p)\log_2(1-q).
$$

Average these costs over the two groups. The argument `fraction` is the proportion of messages with a link.

```python
def mail_cross(p, q):
    return -p*np.log2(q) - (1-p)*np.log2(1-q)

def mail_risk(q, fraction):
    without = mail_cross(0.05, q[0])
    linked = mail_cross(0.80, q[1])
    return (1-fraction)*without + fraction*linked

mail_r0 = mail_cross(0.20, mail_base)
mail_r1 = mail_risk(mail_q, 0.20)
print("Risks", mail_r0, mail_r1)
print("Penalties", mail_r0 - mail_hy, mail_r1 - mail_cond)
print("Expected saving", mail_r0 - mail_r1)
```

For the fitted link model, a message without a link has expected cost $C(0.05,5/216)\approx0.30375$. A message with a link has expected cost $C(0.80,36/44)\approx0.72349$. Combining them gives $0.8(0.30375)+0.2(0.72349)\approx0.38770$ bits per message.

| Forecast | Minimum expected loss with this input | Expected loss of fitted model | Excess |
|:---|---:|---:|---:|
| Constant | 0.72193 | 0.73229 | 0.01037 |
| Link flag | 0.37350 | 0.38770 | 0.01419 |

The excess is the KL divergence from truth to forecast, averaged over groups for the link model. The saving from these fits is

$$
\begin{aligned}
0.73229-0.38770
&\approx I(X;Y)+0.01037-0.01419\\
&\approx0.34460\text{ bits per message}.
\end{aligned}
$$

This uses unrounded numbers in the code. The fitted link model's expected loss exceeds the true conditional entropy. Its loss on one particular test sample can fall below that entropy. We can measure how much results vary by repeating the whole experiment.

<!-- page -->

### Step 7. Vary the number of training messages

Run 1,000 independent trials at each of eight training sizes. In each trial, draw a new inbox, fit fresh forecasts and evaluate on 1,000 new messages. Within a trial the constant and link models see the same cases. This lets us measure their difference on a common sample.

```python
def mail_repeat(rng, n, m, repeats):
    rows = []
    for _ in range(repeats):
        x, y, ids = mail_draw(rng, n+m)
        group = mail_counts(x[:n], y[:n], 2)
        q = mail_fit(*group)
        base = mail_fit(n, y[:n].sum())
        new = y[n:]
        rows.append([mail_h(y[:n].mean()), mail_info(*group),
                     mail_loss(new, base).mean(),
                     mail_loss(new, q[x[n:]]).mean()])
    return np.array(rows)

mail_sizes = [4, 8, 16, 32, 64, 128, 256, 512]
mail_runs = {}
mail_more = np.random.default_rng(2002)
for mail_size in mail_sizes:
    mail_runs[mail_size] = mail_repeat(mail_more, mail_size,
                                      mail_m, 1000)
```

The variables `n` and `m` are the numbers of training and test messages. The first `n` entries go into all counts. The remaining entries supply the labels and features for evaluating the two fitted forecasts.

### Why can we skip fitting a separate ID table?

Each observed training ID still appears once. By Step 3, its empirical MI is always the training label entropy. Every future ID still costs exactly one bit by Steps 4 and 5. We already know both results, regardless of the permutation.

Each row returned by `mail_repeat` contains these four numbers, in order.

| Column | Quantity |
|:---|:---|
| 0 | Training MI of the ID, equal to the training label entropy |
| 1 | Training MI of the link flag |
| 2 | Test log loss of the fitted constant |
| 3 | Test log loss of the fitted link model |

With just four training messages, one of the link groups may be absent. Empty groups contribute zero weight to empirical conditional entropy. For a new email in such a group the fitted probability is $1/2$ by smoothing. The code handles both cases explicitly through the count functions.

<!-- page -->

### Step 8. Compare apparent information with performance

Average each column over the 1,000 independent trials at each training size. Include the known constant MI of zero and new-ID loss of one in the chart. Every step to the right doubles the training size.

```python
mail_means = np.array([mail_runs[n].mean(axis=0)
                       for n in mail_sizes])
for mail_size, mail_row in zip(mail_sizes, mail_means):
    print(mail_size, mail_row.round(5))
```

![Left, average mutual information in training. Right, average log loss on new messages. Both panels use bits per message. The endpoint labels show averages for 512 training messages.](figures/ch20-project.png)

At 512 messages the mean training MI for ID is about 0.722 bits. It is close to the true label entropy even though the population MI for ID is **zero**. Every new row creates a new one-row group. More messages keep the table perfect at recalling archived outcomes.

The link groups instead accumulate repeated examples. Their average training MI at this size is about 0.351 bits, near the population value of 0.348. The fitted link model's average test loss is about 0.377 bits, near the minimum of 0.374. The fitted constant costs about 0.723 bits per message.

The two panels ask different questions. High empirical information can follow from how finely we divided the training cases. Useful predictions require a pattern that carries over to fresh messages.

<!-- page -->

### Step 9. Quantify how much the decision varies

Focus on the 256-message training design. In trial $i$, let $D_i$ be the constant forecast's mean test loss minus the link forecast's mean test loss. A positive value favors the link model. Compute this difference **within each trial** before averaging.

```python
mail_trials = mail_runs[256]
mail_delta = mail_trials[:, 2] - mail_trials[:, 3]
mail_sd = mail_delta.std(ddof=1)
mail_se = mail_sd / np.sqrt(len(mail_delta))
print("Saving, SD, SE", mail_delta.mean(), mail_sd, mail_se)
print("Central 90%", np.quantile(mail_delta, [0.05, 0.95]))
print("Interval for mean",
      mail_delta.mean() + np.array([-1, 1])*1.96*mail_se)
```

The expression `[:, 2]` selects all rows in the third column. Subtracting column 3 gives one saving per trial. The sample standard deviation uses `ddof=1`, dividing the sum of squared deviations by $R-1$ with $R=1000$ trials.

### One future experiment or the mean of many?

The mean saving was 0.34686 bits per message. The sample standard deviation of individual trial savings was 0.02935 bits. The middle 90% of observed savings ran from about 0.29972 to 0.39397 bits. This variation includes both new training records and new test records.

For the uncertainty in the **simulation average**, use the independence of trials. The variance of an average is the variance of one draw divided by $R$. The estimated standard error is therefore

$$
\widehat{\operatorname{SE}}(\bar D)
=\frac{s_D}{\sqrt R}
=\frac{0.02935}{\sqrt{1000}}\approx0.000928.
$$

The central limit theorem gives an approximate 95% confidence interval for the mean saving under this simulation design.

$$
0.34686\pm1.96(0.000928)\approx[0.34504,0.34868].
$$

A narrow interval here means we have estimated the average precisely. The next trial's saving can still vary appreciably. All these results depend on the synthetic population, the fitting rule and the chosen sample sizes.

<!-- page -->

### Step 10. Try an inbox with fewer links

Imagine a different service where 5% of messages contain a link. Keep the spam probabilities within the two groups unchanged. Keep the models from Step 4 fixed too. Let $f$ be the new link fraction. The new overall spam probability is $(1-f)(0.05)+f(0.80)$.

```python
def mail_change(fraction):
    p = (1-fraction)*0.05 + fraction*0.80
    lower = (1-fraction)*mail_h(0.05) + fraction*mail_h(0.80)
    return (p, lower, mail_h(p)-lower,
            mail_cross(p, mail_base), mail_risk(mail_q, fraction))

print("Fewer links", mail_change(0.05))
```

The five outputs are the new spam probability, conditional entropy, true link MI, expected loss of the old constant and expected loss of the old link model. At $f=0.05$ we obtain

$$
\begin{aligned}
\Pr(Y=1)&=0.95(0.05)+0.05(0.80)=0.0875,\\
H(Y\mid X)&=0.95h(0.05)+0.05h(0.80)\approx0.30817,\\
I(X;Y)&=h(0.0875)-0.30817\\
&\approx0.42807-0.30817=0.11990\text{ bits}.
\end{aligned}
$$

The same forecasts now cost about 0.45709 bits for the constant and 0.32473 for the link rule. The link model's score improved without any training. The mixture changed toward the less uncertain group. Its advantage over the constant fell to about $0.45709-0.32473=0.13236$ bits.

### Your turn

Predict what will happen to the old constant if half the emails contain a link. Run `mail_change(0.5)` and compare the old constant, link flag and unseen ID. Explain why the ID can beat the old constant here.

**Check your answer.** The spam rate rises to 0.425. The link model costs 0.51362 bits per message. The old constant still predicts about 0.155, costing 1.28270 bits. New IDs still predict 0.5, costing one bit. Giving every message 0.5 without reading its ID would achieve exactly the same result.

> **Recommendation.** Use the link flag in this experiment. Keep the message number for record keeping. Before deploying a filter, verify performance on later messages, including unseen senders, and check whether spam patterns have changed.

**Next chapter.** Chapter 21 studies why fitting more detail can hurt predictions on new cases and how regularization can help.
