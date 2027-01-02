# Chapter 19 · Linear and logistic regression

## 1. Why it matters in AI

A driver leaves the depot with a parcel. The customer asks, “How long will it take?” The dispatcher asks, “Should I warn the customer it might take more than 30 minutes?” You have time to look up four past trips of the same distance.

| Trip | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|
| Distance in kilometres | 4 | 4 | 4 | 4 |
| Minutes from departure to delivery | 22 | 25 | 31 | 34 |
| Over 30 minutes? | No | No | Yes | Yes |

The average is $(22+25+31+34)/4=112/4=28$ minutes. Two of four trips arrived late. The average is under the deadline, yet **half the deliveries missed it**. A second route taking 27, 28, 28 and 29 minutes has the same average and no late arrivals.

A **prediction** uses information available now to estimate an unknown outcome. **Regression** describes how an outcome depends on known inputs. We will fit two regression models, meaning we will use examples with known answers to choose numbers in two prediction formulas.

- **Linear regression** will predict the mean travel time for a given route.
- **Logistic regression** will predict the probability that a delivery takes more than 30 minutes.

Our twelve teaching trips are invented so that we can calculate both fits by hand. The mini project will check the models on thousands of new simulated deliveries, including trips in the rain.

### A real example from navigation

In [*ETA Prediction with Graph Neural Networks in Google Maps*](https://arxiv.org/abs/2108.11482) (2021), Austin Derrow-Pinion and colleagues describe a system that predicts travel times using information about connected road segments. ETA means estimated time of arrival. Its model can learn how traffic on nearby roads matters. A distance-only model gives us a simple starting point for asking what the extra information buys.

> **Your goal.** Derive and fit both regressions, explain their coefficients in everyday units and decide when a predicted probability warrants an alert.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Build a table that reflects the prediction task

In **supervised learning** we use examples containing both inputs and the desired answers. An input used for prediction is a **feature**. The quantity we want to predict is the **target**. A row is one example. At dispatch, the moment a courier leaves, the planned route distance is known. The final travel time is still hidden.

Here are all twelve trips. Each row of the display groups four separate deliveries to save space. Every delivery gets the same weight. Write $d$ for planned distance in kilometres and $t$ for elapsed minutes. Set the binary **label** $y$ to 1 if $t>30$ and to 0 otherwise. A trip lasting exactly 30 minutes is on time.

| $d$ | Times $t$ in order | Labels $y$ in the same order | Mean time | Late fraction |
|---:|:---|:---|---:|---:|
| 2 | 16, 19, 21, 32 | 0, 0, 0, 1 | 22 | $1/4$ |
| 4 | 22, 25, 31, 34 | 0, 0, 1, 1 | 28 | $2/4$ |
| 6 | 29, 33, 35, 39 | 0, 1, 1, 1 | 34 | $3/4$ |

Check the first row. The total time is $16+19+21+32=88$ minutes. Dividing by four gives 22. Only 32 exceeds 30, so the average of the four labels is $1/4$.

### Learn from one set of answers and check on another

The **training set** contains the records used to fit the model. A **validation set** can help choose among competing models or settings. A **test set** is a separate collection reserved for the final check once those choices are fixed. Results on the training set tell us how well we described the records already seen.

A **baseline** is a simple prediction used for comparison. One baseline predicts the training average time for every delivery. Another predicts the training fraction late for every delivery. To show that distance helps on future trips, we need to beat those rules on new data.

<!-- page -->

### 2.2 A line, its units and a change of coordinates

A straight line has the form $f(d)=a+bd$. The **intercept** $a=f(0)$ is the height at distance zero. The **slope** $b$ gives the change in height per kilometre. To see this, increase the distance by $h$ kilometres and subtract the original height.

$$
\begin{aligned}
f(d+h)-f(d)&=a+b(d+h)-(a+bd)\\
&=a+bd+bh-a-bd=bh.
\end{aligned}
$$

If the output is minutes, $a$ is measured in minutes and $b$ in minutes per kilometre. For example, the change from a mean of 22 at 2 km to 34 at 6 km gives slope $(34-22)/(6-2)=3$. To pass through the first point, solve $22=a+3(2)$, so $a=16$.

### Make the middle distance the origin

For hand calculations define a new feature $x=(d-4)/2$. Subtracting four **centers** the distance at 4 km. Dividing by two **rescales** the unit to 2 km. Thus $d=2,4,6$ become $x=-1,0,1$. Solve for the original input by multiplying by two and adding four.

$$
2x=d-4,\qquad d=4+2x.
$$

Substitute into our line.

$$
16+3d=16+3(4+2x)=16+12+6x=28+6x.
$$

The two formulas make identical predictions. Only the reference point and units change. The new intercept is 28 minutes at 4 km. The new slope is six minutes per two kilometres.

**Keep a record of the conversion.** A program trained with $x$ expects $x$ when making a prediction. Giving it $d=6$ directly would produce $28+6(6)=64$ minutes. Converting first gives $x=1$ and a prediction of 34 minutes.

<!-- page -->

### 2.3 Averages at a specified input

A **random variable** represents a numerical outcome before we see it. Use uppercase $T$ for a new trip's time, $Y$ for its late label and $X$ for its input. Lowercase $t,y,x$ denote particular values. An **expectation** $E$ is an average weighted by probabilities. Write $\Pr$ for probability.

**Conditioning** on $X=x$ means looking at the outcome distribution for that input. For a finite list of possible times, the **conditional mean** is

$$
\mu(x)=E[T\mid X=x]=\sum_t t\,\Pr(T=t\mid X=x).
$$

The sum runs over possible times. For times measured continuously, a probability-weighted average uses areas under a density, as in Chapter 7. The population we are predicting for determines these weights.

Define $p(x)=\Pr(Y=1\mid X=x)$. A binary variable with probability $p(x)$ of 1 and $1-p(x)$ of 0 follows a **Bernoulli distribution** at that input.

$$
\begin{aligned}
E[Y\mid X=x]
&=0\Pr(Y=0\mid X=x)+1\Pr(Y=1\mid X=x)\\
&=0[1-p(x)]+1p(x)=p(x).
\end{aligned}
$$

Both models therefore predict conditional means. For the binary target, the conditional mean **is** the event probability.

### What the table tells us

If we pick one of the four observed 4 km trips with equal probability, its mean time is exactly 28 and its late probability exactly $1/2$. For a future trip, the conditional mean and chance of lateness are unknown. The four trips give estimates.

The conditional **variance** $\operatorname{Var}(T\mid X=x)=E[(T-\mu(x))^2\mid X=x]$ measures spread about the conditional mean. Even when the mean is known, the spread and shape of the distribution can change the chance of crossing a deadline.

<!-- page -->

### 2.4 Sums, squares and likelihood

Let $n$ count the observations. The index $i$ runs from 1 through $n$. For times $t_1,\ldots,t_n$ use $\sum_{i=1}^n t_i$ to mean $t_1+\cdots+t_n$. Write $\sum_i$ when the range is clear. A bar denotes an average, $\bar t=\sum_i t_i/n$. Values centered at their sample mean sum to zero.

$$
\sum_i(t_i-\bar t)=\sum_i t_i-\sum_i\bar t
=n\bar t-n\bar t=0.
$$

For a prediction $\hat t_i$ the **residual** is the signed difference $r_i=t_i-\hat t_i$. The hat means the number comes from a fitted model. A positive residual means a delivery took longer than predicted.

**Squaring keeps errors from canceling.** Two residuals of $-3$ and $+3$ minutes sum to zero. Their squares add to $9+9=18$ square minutes. We will use the identity $(u-v)^2=u^2-2uv+v^2$, obtained by multiplying $(u-v)(u-v)$.

### From probabilities to a fitting rule

Chapter 15 called the probability or joint density of observed outcomes, viewed as a function of unknown model parameters, the **likelihood**. A **parameter** is a number in the model that we choose using the training data. Here we condition on the input values.

Suppose two deliveries have independent outcomes given their inputs, meaning their joint probability is the product of their individual probabilities. A model assigns probabilities 0.2 and 0.7 of being late. If the first is on time and the second late, their likelihood is

$$
(1-0.2)(0.7)=0.8(0.7)=0.56.
$$

If we observed the reverse, the likelihood would be $0.2(1-0.7)=0.06$. **Maximum likelihood estimation** chooses parameters making the observed set of outcomes as likely as possible within the specified model.

<!-- page -->

### 2.5 Exponentials, natural logs and odds

The **exponential** $\exp(z)=e^z$ uses the base $e\approx2.71828$. Its value is positive for every finite real $z$. The **natural logarithm** $\ln u$ is the number to which we raise $e$ to get $u>0$. These operations undo each other.

$$
e^{\ln u}=u,\qquad \ln(e^z)=z,\qquad e^{-z}=1/e^z.
$$

Because $e^{a+b}=e^a e^b$, writing $u=e^a$ and $v=e^b$ gives

$$
\ln(uv)=\ln u+\ln v,\qquad \ln(u/v)=\ln u-\ln v.
$$

The log is increasing. Maximizing a positive product is equivalent to maximizing its log, which is a sum. Negating that sum turns maximization into minimization. We use natural logs throughout, including in Python's `np.log`.

### Compare the two possible outcomes

For probability $0<p<1$, the **odds** in favor of late are $p/(1-p)$. They compare the chance of a late trip to the chance of an on-time trip. The **log odds**, also called the **logit**, are $\ln[p/(1-p)]$.

| Chance late $p$ | Chance on time | Odds | Log odds |
|---:|---:|---:|---:|
| $1/4$ | $3/4$ | $1/3$ | $-\ln 3\approx-1.099$ |
| $1/2$ | $1/2$ | 1 | 0 |
| $3/4$ | $1/4$ | 3 | $\ln 3\approx1.099$ |

At $p=3/4$ the odds are $(3/4)/(1/4)=3$. Think of three late trips for each on-time trip over many similar deliveries. An odds value of 3 corresponds to probability 0.75. The endpoints $p=0,1$ have no finite log odds.

<!-- page -->

### 2.6 Calculus for fitting a line

The **derivative** of a function is its local rate of change. For a nonzero step $h$, the average slope from $u$ to $u+h$ is the change in output divided by $h$. If that slope approaches a fixed value as $h$ approaches zero, the value is the derivative. We write $f'(u)$ or $df/du$.

For $f(u)=u^2$, expand first and cancel before the step goes to zero.

$$
\begin{aligned}
\frac{f(u+h)-f(u)}{h}
&=\frac{u^2+2uh+h^2-u^2}{h}\\
&=\frac{2uh+h^2}{h}=2u+h
\quad\longrightarrow\quad 2u.
\end{aligned}
$$

A constant has zero slope. A line $a+bu$ has slope $b$. The derivative of a sum is the sum of the derivatives because the changes add. A constant multiplier comes through unchanged.

### Differentiate a function inside another function

Let an outer function $f$ act on an inner value $v=g(u)$. For a small change $\Delta u$, the inner value changes by $\Delta v$. When $\Delta v\ne0$ we can factor the rate of change.

$$
\frac{\Delta f}{\Delta u}
=\frac{\Delta f}{\Delta v}\frac{\Delta v}{\Delta u}.
$$

As the step shrinks, the two factors approach the outer and inner derivatives. The resulting **chain rule** for differentiable functions is $d f(g(u))/du=f'(g(u))g'(u)$. It also holds where the inner derivative vanishes.

For a fixed time $t$ and input $x$ let $v=t-bx$. Its derivative with respect to $b$ is $-x$. The derivative of $v^2$ is $2v$ with respect to $v$. Multiplying gives

$$
\frac{d}{db}(t-bx)^2=2(t-bx)(-x)=-2x(t-bx).
$$

<!-- page -->

### 2.7 Calculus for probabilities and several parameters

The base $e$ makes the slope of $e^u$ at zero equal to one. At any other $u$, factor the change using the exponential rule.

$$
\frac{e^{u+h}-e^u}{h}=e^u\frac{e^h-1}{h}\longrightarrow e^u.
$$

For $v=\ln u$, with $u>0$, differentiate $e^v=u$ using the chain rule. Then $e^v\,dv/du=1$, so $dv/du=1/e^v=1/u$. Thus, for a positive differentiable function $g$,

$$
\frac{d}{du}\ln g(u)=\frac{g'(u)}{g(u)}.
$$

### Turn one dial at a time

A **partial derivative** measures how a function changes when we vary one parameter and hold the others fixed. For $F(a,b)=(t-a-bx)^2$ the inner expression has partial derivatives $-1$ with respect to $a$ and $-x$ with respect to $b$.

$$
\frac{\partial F}{\partial a}=-2(t-a-bx),\qquad
\frac{\partial F}{\partial b}=-2x(t-a-bx).
$$

The symbol $\partial$ reminds us that the other parameter stays fixed. The **gradient** $\nabla F$ lists the partial derivatives in parameter order. At a differentiable minimum inside the allowed region every partial derivative must be zero. Otherwise a small move along one parameter could decrease the function.

A **second derivative** is the derivative of the slope. If it is nonnegative everywhere along a line, the slope never decreases. The function then bends upward or stays straight, a property called **convexity**. A zero slope on such a line gives a global minimum. If the second derivative is positive throughout, the slope strictly increases and there can be at most one minimum. A finite minimum may not exist. Later we apply this argument along every line in parameter space.

<!-- page -->

### 2.8 Linear algebra for many rows

A **vector** is an ordered list of numbers. We draw it as a column unless we say otherwise. A **matrix** is a rectangular array of numbers. Its **shape** gives the number of rows followed by the number of columns. A **transpose**, marked by a raised $\mathsf T$, swaps rows and columns.

The **dot product** of two equally long vectors multiplies matching entries and adds the products. For a vector of inputs $u=(1,4)^{\mathsf T}$ and a vector of coefficients $w=(16,3)^{\mathsf T}$,

$$
u^{\mathsf T}w=1\cdot16+4\cdot3=28.
$$

A **matrix-vector product** takes one dot product per row. The **design matrix** contains the features of the training examples. Here its first column of ones makes the same intercept available to every trip. Call the matrix $A$ to distinguish it from the random input $X$.

$$
A=\begin{pmatrix}1&2\\1&4\\1&6\end{pmatrix},
\quad
w=\begin{pmatrix}16\\3\end{pmatrix},
\quad
Aw=\begin{pmatrix}16+3(2)\\16+3(4)\\16+3(6)\end{pmatrix}
=\begin{pmatrix}22\\28\\34\end{pmatrix}.
$$

A matrix product $AB$ repeats this operation on every column of $B$. The column count of $A$ must equal the row count of $B$. Entry $(j,k)$ in $A^{\mathsf T}A$ therefore takes the dot product of columns $j$ and $k$ of $A$.

$$
A^{\mathsf T}A
=\begin{pmatrix}
1+1+1&2+4+6\\
2+4+6&2^2+4^2+6^2
\end{pmatrix}
=\begin{pmatrix}3&12\\12&56\end{pmatrix}.
$$

The **squared length** of a vector $r$ is $\|r\|^2=r^{\mathsf T}r=\sum_i r_i^2$. It cannot be negative and is zero only if every entry is zero.

<!-- page -->

## 3. Intuition in plain English

### 3.1 Hang a straight ruler from springs

Place the distance of each trip on the horizontal axis and its time on the vertical axis. Imagine a straight ruler connected to each dot by a vertical spring. Slide and tilt the ruler. Each spring stretches or compresses according to the gap between its dot and the ruler.

A simple spring stores energy proportional to the square of its stretch. A gap of ten minutes costs four times as much as a gap of five. The position with the smallest total energy is the **least squares line**, the line minimizing the sum of squared vertical gaps.

![At 2 km the fitted time is 22 minutes. The highlighted trip took 32 minutes, giving a residual of plus ten minutes.](figures/ch19-line.svg)

Why vertical springs? At prediction time we know the planned distance. We are judging errors in the time direction. A distance error would mean a different problem with its own units.

There are twelve dots, yet only three different distances. The line passes through the three group averages because we chose an example in which those averages line up exactly. In an ordinary dataset they need not line up. Section 5 will show how the ruler finds a compromise.

<!-- page -->

### 3.2 Use a dial for the odds

Now replace each time by a light. The light is on for a late trip and off otherwise. At each distance we see a fraction of lights on. We want a forecast between zero and one, including at distances we did not sample.

Imagine a dial where each click **multiplies the odds by three**. Start with odds of $1/3$ at 2 km. Click once to reach odds of 1 at 4 km and once more to reach odds of 3 at 6 km. Section 2.5 translates these into chances of $1/4$, $1/2$ and $3/4$.

![Dots show observed late fractions, each from four deliveries. The smooth fitted probability passes through all three fractions in this example.](figures/ch19-sigmoid.svg)

The straight line through the same three dots would gain 0.25 in probability every 2 km. It would predict 1 at 8 km and 1.25 at 10 km. That last number cannot be a probability.

Turning our odds dial two more clicks gives odds of 9 and then 27. Odds of 27 mean 27 late trips for each on-time trip in the long run, a probability of $27/(27+1)\approx0.9643$. The S-shaped curve is called a **sigmoid**. Its values stay inside the probability range. Its accuracy outside our observed distances still needs checking.

<!-- page -->

### 3.3 Charge the model for the answer that happened

A **loss** is a numerical cost assigned to a prediction after the outcome is known. Imagine a forecasting contest. Each participant submits probabilities. When the delivery arrives, the judge looks up the probability the participant gave to the event that actually happened.

If a participant gave late a probability of 0.8, they gave on time a probability of $1-0.8=0.2$. The judge takes the negative natural log of the probability assigned to the observed outcome. This is **log loss**. A lower score is better.

![At a predicted late probability of 0.8, loss is about 0.223 if the trip is late and 1.609 if it arrives on time.](figures/ch19-loss.svg)

Why care how confident the forecast was? Suppose two forecasts are 0.51 and 0.99. Both would call a delivery late under a 50% cutoff. If it is on time, their losses are $-\ln(0.49)\approx0.713$ and $-\ln(0.01)\approx4.605$. The second forecast left almost no room for what happened.

The curves rise without bound as the probability given to the observed outcome approaches zero. The fitting procedure will have to balance confident predictions against mistakes. A later section explains why this scoring rule rewards reporting the true probability on average.

<!-- page -->

## 4. Formal definitions

### 4.1 A shared notation for the two models

Let there be $n$ training examples and $k$ features. Entry $x_{ij}$ is feature $j$ of example $i$, where $i=1,\ldots,n$ and $j=1,\ldots,k$. Include an extra entry $x_{i0}=1$. Then row $i$ of the design matrix is $(1,x_{i1},\ldots,x_{ik})$ and its column count is $k+1$. We number the columns from 0 through $k$.

For a vector of coefficients $w=(w_0,\ldots,w_k)^{\mathsf T}$, define the **linear score**

$$
z_i=\sum_{j=0}^k x_{ij}w_j
=w_0+w_1x_{i1}+\cdots+w_kx_{ik}.
$$

A **coefficient** is the multiplier attached to an input, including the constant 1. Together the scores form $z=Aw$. A single feature gives $z_i=a+bx_i$ with $a=w_0$ and $b=w_1$.

| Symbol | Meaning here |
|:---|:---|
| $t_i$ | Observed time in minutes |
| $y_i$ | Indicator of $t_i>30$, equal to 1 when true and 0 otherwise |
| $\hat t_i$ | Fitted mean time |
| $\hat p_i$ | Fitted probability of $y_i=1$ |
| $\beta$ | Coefficients of the mean time model |
| $\theta$ | Coefficients of the probability model |

### What “linear” means

The coefficients enter through a weighted sum. A column can be distance squared or an **indicator** such as rain, coded 1 for rain and 0 for dry weather. Even $\beta_0+\beta_1d+\beta_2d^2$ is linear in its coefficients. It describes a curve in distance.

An **interaction** uses a product of features. In $a+bd+cr+gdr$, with rain indicator $r$, setting $r=0$ gives $a+bd$. Setting $r=1$ gives $(a+c)+(b+g)d$. The coefficient $g$ allows the distance slope to change in rain.

<!-- page -->

### 4.2 Define the time model and its errors

**Linear regression** uses a weighted sum of inputs to model a conditional mean. For a single feature, the population model is

$$
T_i=\beta_0+\beta_1x_i+\varepsilon_i,\qquad
E[\varepsilon_i\mid X_i=x_i]=0.
$$

Here $T_i$ is the random response and $\varepsilon_i$ is the part left over after subtracting the conditional mean at that input. The zero conditional mean says the line describes the average at each input. The unobserved error $\varepsilon_i$ differs from the residual $r_i=t_i-\hat t_i$ computed with fitted coefficients.

**Ordinary least squares** (OLS) chooses the coefficients minimizing the **sum of squared errors** (SSE). For a candidate vector $w$, write $f_i=(Aw)_i$ for its time prediction.

$$
\begin{aligned}
\operatorname{SSE}(w)&=\sum_{i=1}^n(t_i-f_i)^2,\\
\operatorname{MSE}(w)&=\operatorname{SSE}(w)/n,\\
\operatorname{RMSE}(w)&=\sqrt{\operatorname{MSE}(w)}.
\end{aligned}
$$

MSE means mean squared error. RMSE means root mean squared error. All three rank fits identically on the same data because division by a positive constant and the square root preserve order. RMSE is in minutes, which makes it easier to interpret.

### Which assumptions buy which conclusions?

A least squares fit is a numerical description even for data that do not follow a line. To interpret it as the true conditional mean we require the mean model to be correct. For the Gaussian likelihood argument in Section 5, we additionally assume errors independent given the inputs, each normally distributed with mean zero and the same variance $\sigma_T^2>0$.

Real times are positive. An ordinary line may predict negative times far away, and a Gaussian permits negative outcomes. Check whether these approximations make sense over the range of intended use.

<!-- page -->

### 4.3 Define the probability model

In **binary logistic regression** the conditional label is Bernoulli. A linear score describes the log odds of label 1. For candidate coefficients $\theta=(\theta_0,\ldots,\theta_k)^{\mathsf T}$, write

$$
z_i=(A\theta)_i,\qquad
\ln\frac{p_i}{1-p_i}=z_i,\qquad
p_i=\sigma(z_i)=\frac{1}{1+e^{-z_i}}.
$$

The function $\sigma$ here is the sigmoid. Section 5 derives it from the log odds equation. The fitted value $\hat p_i$ uses estimated coefficients $\hat\theta$. For a single distance in kilometres, $\theta_1$ is a change in log odds per kilometre. It has different units from a time slope.

For a predicted probability $0<p<1$ and observed label $y\in\{0,1\}$, define

$$
\ell(y,p)=-y\ln p-(1-y)\ln(1-p).
$$

The symbol $\ell$ denotes loss for one row. When $y=1$ the second term vanishes. When $y=0$ the first vanishes. The fitting rule minimizes **mean binary log loss**

$$
L(\theta)=\frac1n\sum_{i=1}^n\ell(y_i,p_i).
$$

### What the probability claim assumes

For the likelihood derivation, assume labels are independent conditional on the observed inputs, with the stated Bernoulli probabilities. The conditional variance is then $p_i(1-p_i)$, which usually varies across rows. The features can have any distribution consistent with the design. They need not be normally distributed.

An exact interpretation as true probabilities requires that the true log odds have the proposed form. With a wrong form we can still compare probability forecasts on new cases. In the project we will know the true chances and see where a fitted curve misses them.

<!-- page -->

### 4.4 When does a unique fit exist?

The columns of $A$ are **linearly independent** if the only coefficients $v$ giving $Av=0$ are all zero. This property is also called **full column rank**. It requires at least as many observations as columns. Enough rows alone cannot guarantee it.

For instance, suppose the inputs are distance $d$ and the same distance in metres $m=1000d$. The score $a+bd+cm$ simplifies to $a+(b+1000c)d$. Choosing $(b,c)=(3,0)$ or $(2,0.001)$ makes exactly the same predictions for every route.

If some nonzero $v$ satisfies $Av=0$, then

$$
A(w+v)=Aw+Av=Aw.
$$

The data cannot distinguish these coefficient vectors. With full column rank the least squares coefficients are unique. For logistic regression we must also check for separation.

### A predictor that wins too easily

**Complete separation** means some linear score is strictly positive on every example labeled 1 and strictly negative on every example labeled 0. **Quasi-complete separation** allows some scores to be zero, with at least one strict success and no wrong signs, when a strict split is impossible.

For a simple example, let $x=-1$ give label 0 and $x=1$ give label 1. The score $bx$ separates the two whenever $b>0$. Increasing $b$ makes the assigned probability of each correct answer closer to one, so the loss keeps decreasing. No finite $b$ attains probability one.

For our unpenalized logistic fits, assume full column rank and no complete or quasi-complete separation. **Unpenalized** means we optimize only the loss on the data. Section 5 explains what these assumptions do. In the delivery table each of the three distances contains both labels, so no nonzero line can have the required signs.

<!-- page -->

### 4.5 Learning a score and taking an action

A **training objective** is the function we minimize. Sometimes algebra gives the exact minimizing parameters. Otherwise a program can update them repeatedly. **Gradient descent** starts at a parameter vector $w^{(0)}$ and makes the following change at iteration $s$.

$$
w^{(s+1)}=w^{(s)}-\eta\,\nabla L(w^{(s)}).
$$

The superscript in parentheses counts updates. The **learning rate** $\eta>0$ controls the step size. Here $L$ stands for the chosen objective and all entries of the gradient are computed at the same old parameter values. We will use all training rows for each update, called **full-batch** gradient descent.

A **stopping criterion** says when to end the computation. We will check that every absolute partial derivative is below a chosen tolerance, with a limit on the number of updates. Small gradients alone cannot certify a finite optimum for data with separation.

### A probability is input to a decision

A **classifier** assigns a case to a category. One can turn the probability model into a classifier with a **threshold** $\tau$ between zero and one.

| Estimated probability | Action with ties sent to alert |
|:---|:---|
| $\hat p\ge\tau$ | Send a late-delivery warning |
| $\hat p<\tau$ | Send no warning |

A **false positive** is an alert for an on-time delivery. A **false negative** is a missed late delivery. We will let their costs determine a threshold. The **accuracy** of a classifier is the fraction of correctly assigned labels. This can be a poor guide to cost when mistakes have very different consequences.

**Generalization** is performance on new examples. To estimate it, keep the test set separate and make sure it represents how the predictions will be used. In particular, the weather information available at dispatch can differ from the weather actually experienced on the route.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Why squared loss targets an average

Fix one input $x$. Let $\mu=E[T\mid X=x]$ be the unknown conditional mean time and assume the conditional variance is finite. Imagine reporting a single number $c$ for every trip with this input. We want the smallest average squared error across future trips.

Add and subtract $\mu$ inside the error, then expand the square.

$$
\begin{aligned}
T-c&=(T-\mu)+(\mu-c),\\
(T-c)^2&=(T-\mu)^2+2(T-\mu)(\mu-c)+(\mu-c)^2.
\end{aligned}
$$

At a fixed $x$, both $\mu$ and $c$ are constants. The average of the first factor in the middle term is

$$
E[T-\mu\mid X=x]=E[T\mid X=x]-\mu=\mu-\mu=0.
$$

Take conditional expectations term by term. Write $V$ for $\operatorname{Var}(T\mid X=x)$.

$$
\begin{aligned}
E[(T-c)^2\mid X=x]
&=V+2(\mu-c)\cdot0+(\mu-c)^2\\
&=V+(\mu-c)^2.
\end{aligned}
$$

Only the last square depends on the prediction. It is smallest at $c=\mu$. Even then the expected squared error is $V$. Knowing the average cannot remove trip-to-trip variation.

### Apply the result to the four middle trips

Choose one of $22,25,31,34$ uniformly. The mean is 28. The deviations are $-6,-3,3,6$, so the variance is $(36+9+9+36)/4=22.5$. Predicting 30 instead raises the average squared error to $22.5+(28-30)^2=26.5$.

We have justified targeting the conditional mean under squared loss. Whether that mean is a straight line in distance is a separate question about the data.

<!-- page -->

### 5.2 Solve for the intercept at any slope

Return to $n$ observed pairs $(x_i,t_i)$ and a candidate prediction $a+bx_i$. Let $Q(a,b)=\sum_i(t_i-a-bx_i)^2$. We can solve this two-parameter problem one parameter at a time.

Define centered values $u_i=x_i-\bar x$ and $v_i=t_i-\bar t$. Both lists sum to zero. Write the residual in terms of them.

$$
\begin{aligned}
t_i-a-bx_i
&=v_i+\bar t-a-b(u_i+\bar x)\\
&=(v_i-bu_i)+(\bar t-a-b\bar x).
\end{aligned}
$$

The second parenthesis is the same on every row. Call it $c$. Now square, sum and use $\sum_i(v_i-bu_i)=\sum_i v_i-b\sum_i u_i=0$.

$$
\begin{aligned}
Q(a,b)
&=\sum_i[(v_i-bu_i)+c]^2\\
&=\sum_i(v_i-bu_i)^2+2c\sum_i(v_i-bu_i)+\sum_i c^2\\
&=\sum_i(v_i-bu_i)^2+nc^2.
\end{aligned}
$$

For a fixed $b$ only the last term can be changed by moving $a$. Since $n>0$, the smallest possible value of $nc^2$ is zero, attained when

$$
\bar t-a-b\bar x=0
\quad\Longrightarrow\quad a=\bar t-b\bar x.
$$

This sets the predicted value at $\bar x$ equal to $\bar t$. **Every least squares line with a freely fitted intercept passes through the point of averages.**

For the twelve deliveries, $\bar d=4$ and $\bar t=28$. At slope 2 the best intercept is $28-2(4)=20$. At slope 3 it is $28-3(4)=16$. We still have to decide which slope minimizes the first term.

<!-- page -->

### 5.3 Solve for the slope by completing a square

Keep the best intercept for each $b$. Introduce three sums

$$
S_{xx}=\sum_i u_i^2,\qquad
S_{xt}=\sum_i u_iv_i,\qquad
S_{tt}=\sum_i v_i^2.
$$

Expand the remaining term of Section 5.2.

$$
\begin{aligned}
Q(\bar t-b\bar x,b)
&=\sum_i(v_i-bu_i)^2\\
&=\sum_i(v_i^2-2bu_iv_i+b^2u_i^2)\\
&=S_{tt}-2bS_{xt}+b^2S_{xx}.
\end{aligned}
$$

Suppose at least two inputs differ. Then $S_{xx}>0$. Factor it out of the terms involving $b$. Add and subtract the quantity needed to make a perfect square.

$$
\begin{aligned}
Q&=S_{tt}+S_{xx}\left(b^2-2b\frac{S_{xt}}{S_{xx}}\right)\\
&=S_{tt}+S_{xx}\left[
\left(b-\frac{S_{xt}}{S_{xx}}\right)^2
-\left(\frac{S_{xt}}{S_{xx}}\right)^2\right]\\
&=S_{tt}-\frac{S_{xt}^2}{S_{xx}}
+S_{xx}\left(b-\frac{S_{xt}}{S_{xx}}\right)^2.
\end{aligned}
$$

The last square reaches its unique minimum at zero. Hence

$$
\hat b=\frac{S_{xt}}{S_{xx}},\qquad
\hat a=\bar t-\hat b\bar x.
$$

If $S_{xx}=0$, all inputs equal $\bar x$. Every pair with $a+b\bar x=\bar t$ fits equally well. We can estimate the mean at that input, but the data cannot tell us how it changes as we move away.

<!-- page -->

### 5.4 Check the residuals with calculus

Differentiate $Q$ using Section 2.6. The inner residual $t_i-a-bx_i$ has partial derivatives $-1$ and $-x_i$. At the fitted coefficients let $r_i=t_i-\hat a-\hat b x_i$.

$$
\begin{aligned}
\left.\frac{\partial Q}{\partial a}\right|_{\hat a,\hat b}
&=\sum_i 2r_i(-1)=-2\sum_i r_i,\\
\left.\frac{\partial Q}{\partial b}\right|_{\hat a,\hat b}
&=\sum_i 2r_i(-x_i)=-2\sum_i x_i r_i.
\end{aligned}
$$

Set both derivatives to zero. We obtain two checks on a least squares fit with intercept.

$$
\sum_i r_i=0,\qquad \sum_i x_i r_i=0.
$$

The first says the fitted average equals the observed average. The second says the residual vector has zero dot product with the input column. Two vectors with zero dot product are called **orthogonal**.

### Recover the slope another way

The first equation gives $\hat a=\bar t-\hat b\bar x$, so $r_i=v_i-\hat b u_i$. Subtract $\bar x$ times the first equation from the second.

$$
\begin{aligned}
0&=\sum_i x_i r_i-\bar x\sum_i r_i\\
&=\sum_i(x_i-\bar x)r_i\\
&=\sum_i u_i(v_i-\hat b u_i)\\
&=S_{xt}-\hat b S_{xx}.
\end{aligned}
$$

For $S_{xx}>0$, division recovers $\hat b=S_{xt}/S_{xx}$. A correct program should make both sums very close to zero on the training sample.

These are mathematical consequences of fitting. A curved pattern can have both sums zero. Plot the residuals against distance to check whether the sign or size of the errors still changes systematically.

<!-- page -->

### 5.5 Measure improvement over the training average

Write $\hat t_i$ for each fitted value and $r_i=t_i-\hat t_i$. The total variation about the training mean is $S_{tt}=\sum_i(t_i-\bar t)^2$. Break each departure into two parts.

$$
\begin{aligned}
t_i-\bar t&=(\hat t_i-\bar t)+r_i,\\
S_{tt}&=\sum_i(\hat t_i-\bar t)^2
+2\sum_i(\hat t_i-\bar t)r_i+\sum_i r_i^2.
\end{aligned}
$$

Because $\hat t_i-\bar t=(\hat a-\bar t)+\hat b x_i$, the cross term vanishes by Section 5.4.

$$
\sum_i(\hat t_i-\bar t)r_i
=(\hat a-\bar t)\sum_i r_i+\hat b\sum_i x_i r_i=0.
$$

Thus $S_{tt}$ equals the fitted variation plus the residual sum of squares. For $S_{tt}>0$ define the **coefficient of determination**, read “R squared,” by

$$
R^2=1-\frac{\sum_i r_i^2}{S_{tt}}
=\frac{\sum_i(\hat t_i-\bar t)^2}{S_{tt}}.
$$

It measures the fraction of the training mean predictor's squared error removed by fitting the model. For OLS with intercept, both parts are nonnegative. Thus training $R^2$ lies between 0 and 1.

### Link to correlation

For one nonconstant input, Section 5.3 gives the minimum SSE as $S_{tt}-S_{xt}^2/S_{xx}$. Substitute into the first formula.

$$
R^2=1-\frac{S_{tt}-S_{xt}^2/S_{xx}}{S_{tt}}
=\frac{S_{xt}^2}{S_{xx}S_{tt}}
=\left(\frac{S_{xt}}{\sqrt{S_{xx}S_{tt}}}\right)^2.
$$

The last fraction inside parentheses is the sample correlation from Chapter 11. Squaring loses the direction of the slope. On new data the residual identities need not hold. An out-of-sample score $1-\text{SSE}/\text{baseline SSE}$ can be negative.

<!-- page -->

### 5.6 Extend least squares to many features

Let $A$ have $n$ rows and $k+1$ columns with entries $x_{ij}$, including $x_{i0}=1$. Let $t$ denote the column of observed times. We want to minimize

$$
Q(w)=\|t-Aw\|^2
=\sum_{i=1}^n\left(t_i-\sum_{h=0}^k x_{ih}w_h\right)^2.
$$

Select a coefficient $w_j$. Every term of the inner sum except $x_{ij}w_j$ is constant with respect to $w_j$. If $r_i=t_i-\sum_h x_{ih}w_h$, its partial derivative is $-x_{ij}$.

$$
\frac{\partial Q}{\partial w_j}
=\sum_i 2r_i(-x_{ij})=-2\sum_i x_{ij}r_i.
$$

For a minimum we require the dot product with **every** column to vanish. Row $j$ of $A^{\mathsf T}$ is column $j$ of $A$ written sideways, so we can stack those equations.

$$
\begin{aligned}
A^{\mathsf T}(t-A\hat w)&=0,\\
A^{\mathsf T}t-A^{\mathsf T}A\hat w&=0,\\
A^{\mathsf T}A\hat w&=A^{\mathsf T}t.
\end{aligned}
$$

These are the **normal equations**. Here “normal” refers to perpendicularity, the zero dot products we just derived. We have made no distributional assumption.

### Read the dimensions

The product $A^{\mathsf T}A$ is a square matrix of size $k+1$. The right side $A^{\mathsf T}t$ has $k+1$ entries. Thus $n$ observations produce $k+1$ equations for the $k+1$ unknown coefficients. Section 6 will solve a three-equation example by hand.

<!-- page -->

### 5.7 Verify the minimum and see why rank matters

Suppose $\hat w$ solves the normal equations. Let $r=t-A\hat w$. Change the coefficients by any vector $v$ of the same length. The new residual vector is $r-Av$. Expanding its squared length gives

$$
\begin{aligned}
Q(\hat w+v)&=\|r-Av\|^2\\
&=\sum_i[r_i^2-2r_i(Av)_i+(Av)_i^2]\\
&=Q(\hat w)-2\sum_i r_i\sum_j x_{ij}v_j+\|Av\|^2.
\end{aligned}
$$

Reverse the order of the two finite sums in the middle term. For every column the inner sum is zero.

$$
\sum_i r_i\sum_j x_{ij}v_j
=\sum_j v_j\left(\sum_i x_{ij}r_i\right)=0.
$$

Hence $Q(\hat w+v)=Q(\hat w)+\|Av\|^2\ge Q(\hat w)$. No other coefficients do better. Under full column rank every nonzero $v$ gives $Av\ne0$, so every genuine change raises the error.

### What the inverse formula says

A square matrix $M$ has an **inverse** $M^{-1}$ if multiplying by it undoes the action of $M$. The product $M^{-1}M$ is the **identity**, which leaves every vector unchanged. Recall from Chapter 12 that a square matrix is invertible exactly when $Mv=0$ forces $v=0$.

Take $M=A^{\mathsf T}A$. If $Mv=0$, multiplying by $v^{\mathsf T}$ gives $0=v^{\mathsf T}A^{\mathsf T}Av=\|Av\|^2$. Full column rank then forces $v=0$. In this case multiplying both sides of the normal equations by $M^{-1}$ yields

$$
\hat w=(A^{\mathsf T}A)^{-1}A^{\mathsf T}t.
$$

In code use a least squares solver on $A$ directly. Forming $A^{\mathsf T}A$ and explicitly inverting it can magnify numerical errors when columns are almost redundant.

<!-- page -->

### 5.8 Connect Gaussian likelihood to squared loss

Assume independent normal times given the inputs, each with mean $f_i=(Aw)_i$ and common positive variance $v$. The normal density for observation $i$ is

$$
g_i(t_i)=\frac{1}{\sqrt{2\pi v}}\,
\exp\!\left[-\frac{(t_i-f_i)^2}{2v}\right].
$$

Here $\pi$ is the circle constant. The likelihood $\mathcal L$ is the product of these densities. Multiply the $n$ factors, combining the exponents. Write $Q(w)=\sum_i(t_i-f_i)^2$.

$$
\begin{aligned}
\mathcal L(w,v)
&=\prod_{i=1}^n g_i(t_i)\\
&=(2\pi v)^{-n/2}\exp\!\left[-\frac{Q(w)}{2v}\right],\\
-\ln\mathcal L(w,v)
&=\frac n2\ln(2\pi v)+\frac{Q(w)}{2v}.
\end{aligned}
$$

At every fixed $v>0$, the first term is constant in $w$ and the multiplier $1/(2v)$ is positive. Thus maximum likelihood chooses the same $w$ as least squares.

### Estimate the common variance

Let $Q_*=Q(\hat w)$. Differentiate the negative log likelihood with respect to $v$. The derivative of $1/v$ is $-1/v^2$, obtained by dividing $1/(v+h)-1/v$ by $h$ to get $-1/[v(v+h)]$, then letting $h$ approach zero.

$$
\frac{d}{dv}\left[\frac n2\ln(2\pi v)+\frac{Q_*}{2v}\right]
=\frac{n}{2v}-\frac{Q_*}{2v^2}
=\frac{nv-Q_*}{2v^2}.
$$

For $Q_*>0$ the derivative changes from negative to positive at $\hat v=Q_*/n$. This is the maximum likelihood variance estimate. It uses the training MSE. If $Q_*=0$, reducing $v$ toward zero increases the likelihood without bound, so there is no positive maximizing variance.

<!-- page -->

### 5.9 How uncertain is the slope?

Go back to the simple model $T_i=a+bx_i+\varepsilon_i$ at fixed input values. Assume errors have mean zero, are independent and have common variance $v$. Use $u_i=x_i-\bar x$, with $\sum_i u_i=0$ and $S_{xx}=\sum_i u_i^2>0$. Before observing the times, the fitted slope is random. Denote it by $\widehat B$.

$$
\begin{aligned}
\widehat B
&=\frac{\sum_i u_i(T_i-\bar T)}{S_{xx}}
=\frac{\sum_i u_i T_i-\bar T\sum_i u_i}{S_{xx}}\\
&=\frac{\sum_i u_i[a+b(\bar x+u_i)+\varepsilon_i]}{S_{xx}}\\
&=\frac{(a+b\bar x)\sum_i u_i+b\sum_i u_i^2+\sum_i u_i\varepsilon_i}{S_{xx}}\\
&=b+\frac{\sum_i u_i\varepsilon_i}{S_{xx}}.
\end{aligned}
$$

The expected value of the last term is zero. Thus $E[\widehat B]=b$. For the variance, the constant $b$ drops out. Independent errors have zero covariance and each scalar multiplier is squared.

$$
\begin{aligned}
\operatorname{Var}(\widehat B)
&=\frac{\sum_i u_i^2\operatorname{Var}(\varepsilon_i)}{S_{xx}^2}\\
&=\frac{v\sum_i u_i^2}{S_{xx}^2}=\frac v{S_{xx}}.
\end{aligned}
$$

The **standard error** (SE) is the standard deviation of the estimate over repeated datasets. Here it is $\sqrt{v/S_{xx}}$.

This explains a design choice. If all routes are close to 4 km, the small spread in distance makes it hard to learn how time changes with distance. A wider range supplies more information about the slope, provided a straight line still describes that range.

<!-- page -->

### 5.10 Why two fitted coefficients consume two degrees of freedom

We can work out how much training error the fitted line absorbs. Let $\bar\varepsilon$ be the average error and $H=\widehat B-b$ the slope estimation error. The fitted value at $x_i$ is $\bar T+\widehat B u_i$. Substitute $\bar T=a+b\bar x+\bar\varepsilon$ and $x_i=\bar x+u_i$.

$$
\begin{aligned}
r_i&=T_i-(\bar T+\widehat B u_i)\\
&=a+b\bar x+bu_i+\varepsilon_i
 -(a+b\bar x+\bar\varepsilon+\widehat B u_i)\\
&=\varepsilon_i-\bar\varepsilon-Hu_i.
\end{aligned}
$$

From Section 5.9, $\sum_i u_i\varepsilon_i=H S_{xx}$. Since $\sum_i u_i=0$, centering the errors leaves this sum unchanged. Expand the residual squares.

$$
\begin{aligned}
\sum_i r_i^2
&=\sum_i(\varepsilon_i-\bar\varepsilon)^2
-2H\sum_i u_i(\varepsilon_i-\bar\varepsilon)+H^2 S_{xx}\\
&=\sum_i\varepsilon_i^2-n\bar\varepsilon^2-2H^2 S_{xx}+H^2 S_{xx}\\
&=\sum_i\varepsilon_i^2-n\bar\varepsilon^2-H^2 S_{xx}.
\end{aligned}
$$

The second line used $\sum_i\varepsilon_i=n\bar\varepsilon$. The errors, their average and $H$ all have mean zero, so their expected squares are their variances. These are $v$, $v/n$ and $v/S_{xx}$ respectively. Therefore

$$
E\!\left[\sum_i r_i^2\right]
=nv-n(v/n)-S_{xx}(v/S_{xx})=(n-2)v.
$$

Estimating the average uses one unit of expected error variance and estimating the slope uses another. For $n>2$, dividing the residual sum of squares by $n-2$ gives an unbiased estimate of $v$ under these assumptions. The Gaussian maximum likelihood rule divides by $n$. The two rules answer different estimation questions.

<!-- page -->

### 5.11 A mean time and the next individual delivery

Keep the assumptions from Section 5.9. Fix a new distance $x_*$ and write $u_*=x_*-\bar x$. From the preceding page, the estimated mean $\widehat M_*=\bar T+\widehat B u_*$ differs from the population mean $a+bx_*$ by $\bar\varepsilon+Hu_*$.

First check the covariance of the two random terms. Since both have mean zero, expand the expectation of their product. Only terms with the same index survive independence and zero means.

$$
\begin{aligned}
E[\bar\varepsilon H]
&=\frac{1}{n S_{xx}}\sum_i\sum_j u_j E[\varepsilon_i\varepsilon_j]\\
&=\frac{1}{n S_{xx}}\sum_j u_j v=0.
\end{aligned}
$$

Thus the variance of the error in the fitted mean is

$$
V_{\rm mean}=\frac vn+u_*^2\frac{v}{S_{xx}}
=v\left(\frac1n+\frac{(x_*-\bar x)^2}{S_{xx}}\right).
$$

For a new independent delivery $T_*=a+bx_*+\varepsilon_*$ the prediction error is $\varepsilon_*-\bar\varepsilon-Hu_*$. The new error adds another variance $v$.

$$
V_{\rm new}=v+V_{\rm mean}.
$$

For a **known** $v$ and independent Gaussian errors, these errors are normal because each is a weighted sum of independent normals. Chapter 17's central 95% rule gives an interval with center $\hat m_*$ and half-width $1.96\sqrt{V_{\rm mean}}$ for the mean, or $1.96\sqrt{V_{\rm new}}$ for a new time.

The second interval is a **prediction interval**. It covers the outcome of one future trip in repeated studies. It stays wider even with plentiful training data. We will simulate these formulas with known variance. Estimating $v$ changes the reference distribution, so the known-variance argument alone cannot justify an exact 95% claim after substitution.

<!-- page -->

### 5.12 Derive the logistic curve from the odds

A probability must be between 0 and 1. A linear score can take any real value. We use the score to model log odds because log odds can also take any real value. For one row start with $z=\ln[p/(1-p)]$. Exponentiate, multiply by $1-p$ and isolate $p$.

$$
\begin{aligned}
e^z&=\frac p{1-p},\\
e^z(1-p)&=p,\\
e^z-pe^z&=p,\\
e^z&=p(1+e^z),\\
p&=\frac{e^z}{1+e^z}
=\frac{1}{1+e^{-z}}=\sigma(z).
\end{aligned}
$$

The last equality between fractions divides top and bottom by $e^z$. Because $e^z$ is positive and the denominator $1+e^z$ is larger, the result lies strictly between zero and one.

### The other label comes for free

$$
\begin{aligned}
1-\sigma(z)
&=1-\frac{e^z}{1+e^z}
=\frac{1+e^z-e^z}{1+e^z}\\
&=\frac1{1+e^z}=\sigma(-z).
\end{aligned}
$$

At score zero, both labels have probability $1/(1+1)=1/2$. At $z=\ln3$ the probability of label 1 becomes $3/(1+3)=3/4$. At $z=-\ln3$ it becomes $1/4$.

The sigmoid is a modeling choice. We could build other maps from real numbers to probabilities. This choice gives a particularly useful interpretation of coefficients and a simple derivative of the loss.

<!-- page -->

### 5.13 Translate a coefficient into a probability change

For a single input let $z(x)=a+bx$ and $p(x)=\sigma(z(x))$. Since the odds are $\exp(z)$, the **odds ratio** comparing input $x+h$ with input $x$ is

$$
\frac{p(x+h)/(1-p(x+h))}{p(x)/(1-p(x))}
=\frac{e^{a+bx+bh}}{e^{a+bx}}=e^{bh}.
$$

With several features the same formula applies to a change of $h$ in one column while the others stay fixed. If the design includes distance and distance squared, changing distance changes both columns. Recompute the entire score in that case.

### Differentiate the probability

Write $\sigma(z)=(1+e^{-z})^{-1}$. Use the derivative of a reciprocal from Section 5.8 and the chain rule.

$$
\begin{aligned}
\frac{d}{dz}(1+e^{-z})&=-e^{-z},\\
\sigma'(z)&=-\frac{1}{(1+e^{-z})^2}(-e^{-z})\\
&=\frac1{1+e^{-z}}\frac{e^{-z}}{1+e^{-z}}\\
&=\sigma(z)[1-\sigma(z)].
\end{aligned}
$$

For a continuous input, another application of the chain rule gives

$$
\frac{dp(x)}{dx}=\sigma'(z)\frac{dz}{dx}=b\,p(x)[1-p(x)].
$$

The factor $p(1-p)$ equals $1/4-(p-1/2)^2$ by expansion. It is largest at $p=1/2$ and becomes small near zero or one. This explains the gentle ends of the curve.

**A finite change.** Tripling odds at probability $1/2$ gives $3/4$, a gain of 25 percentage points. Tripling odds at $3/4$ gives $9/10$, a gain of only 15 points. For a full step, subtract the probabilities at the endpoints. A derivative describes a local rate.

<!-- page -->

### 5.14 Derive log loss from the Bernoulli likelihood

Given the inputs, let $p_i=\sigma((A\theta)_i)$ and $y_i$ be the observed label. The factor $p_i^{y_i}(1-p_i)^{1-y_i}$ picks the probability of that label, as the table shows.

| Label $y_i$ | Factor | Value |
|:---|:---|:---|
| 0 | $p_i^0(1-p_i)^1$ | $1-p_i$ |
| 1 | $p_i^1(1-p_i)^0$ | $p_i$ |

Assume conditional independence across rows. Multiply the factors. Taking logs turns products into sums and brings each exponent down as a multiplier.

$$
\begin{aligned}
\mathcal L(\theta)&=\prod_{i=1}^n p_i^{y_i}(1-p_i)^{1-y_i},\\
\ln\mathcal L(\theta)
&=\sum_i \ln\left[p_i^{y_i}(1-p_i)^{1-y_i}\right]\\
&=\sum_i\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right],\\
-\frac1n\ln\mathcal L(\theta)
&=\frac1n\sum_i\ell(y_i,p_i)=L(\theta).
\end{aligned}
$$

The logarithm preserves order. The minus sign reverses it, and division by the positive constant $n$ preserves the new order. Minimizing mean log loss is exactly maximum likelihood for this model when a finite maximum exists.

### Check with the two observations from Section 2.4

For probabilities 0.2 and 0.7 with labels 0 and 1, the likelihood was 0.56. The mean loss is

$$
-\frac{\ln(0.8)+\ln(0.7)}{2}
=-\frac{\ln(0.56)}{2}\approx0.28991.
$$

Reversing the labels gives $-\ln(0.06)/2\approx1.40671$. The less likely event sequence costs more under the same forecasts.

<!-- page -->

### 5.15 Why an honest probability minimizes expected loss

At a fixed input let $q$ denote the real chance of lateness. Suppose we report $p$ with $0<p<1$. The average loss over repeated deliveries is the probability-weighted average of the two possible charges.

$$
R(p)=-q\ln p-(1-q)\ln(1-p).
$$

Here $q$ is fixed while $p$ varies. Differentiate term by term and use the common denominator $p(1-p)$.

$$
\begin{aligned}
R'(p)
&=-\frac{q}{p}-(1-q)\frac{-1}{1-p}\\
&=-\frac{q}{p}+\frac{1-q}{1-p}\\
&=\frac{-q(1-p)+p(1-q)}{p(1-p)}\\
&=\frac{-q+qp+p-pq}{p(1-p)}\\
&=\frac{p-q}{p(1-p)}.
\end{aligned}
$$

For $0<q<1$ the denominator is positive throughout the allowed region. When $p<q$ the slope is negative and increasing $p$ helps. When $p>q$ the slope is positive and decreasing $p$ helps. The unique minimum occurs at $p=q$.

For $q=0$ the expected loss is $-\ln(1-p)$, which tends to zero as $p$ decreases toward zero. For $q=1$ it is $-\ln p$, which tends to zero as $p$ increases toward one. A finite logistic score approaches those endpoint probabilities only as a limit.

### The distinction between the goal and the model

Log loss rewards accurate probabilities point by point. A logistic model uses one shared coefficient vector for many inputs. If no such vector represents all the true probabilities, fitting must trade errors at one input against errors at another. A small average loss can coexist with a poor forecast on a particular route.

<!-- page -->

### 5.16 Compute log loss from the score

In exact arithmetic, either formula for the sigmoid in Section 5.12 will do. A computer has limits on how large or small a number it can store. At $z=1000$ evaluating $e^z$ can exceed that limit, a failure called **overflow**. Rounding a probability to exactly 1 also creates a problem if we then try to evaluate $\ln(1-p)$.

Work with the score $z$ itself. From $p=e^z/(1+e^z)$ and $1-p=1/(1+e^z)$,

$$
\ln p=z-\ln(1+e^z),\qquad
\ln(1-p)=-\ln(1+e^z).
$$

Substitute both expressions into the loss for label $y$.

$$
\begin{aligned}
\ell(y,\sigma(z))
&=-y[z-\ln(1+e^z)]+(1-y)\ln(1+e^z)\\
&=-yz+[y+(1-y)]\ln(1+e^z)\\
&=\ln(1+e^z)-yz.
\end{aligned}
$$

For $y=0$ this equals $\ln(1+e^z)$. For $y=1$ we have

$$
\ln(1+e^z)-z
=\ln\frac{1+e^z}{e^z}
=\ln(1+e^{-z}).
$$

Thus with $s=(1-2y)z$, the answer for either label is $\ln(1+e^s)$. To compute it safely, factor out $e^s$ when $s>0$.

$$
\ln(1+e^s)=
\begin{cases}
s+\ln(1+e^{-s}) & s>0,\\
\ln(1+e^s) & s\le0.
\end{cases}
$$

The exponential on the right never has a positive argument. For a late delivery with score $-1000$ the loss is essentially 1000. For an on-time delivery with that score it is essentially zero. Section 7 uses this identity to keep the calculation finite.

<!-- page -->

### 5.17 Differentiate the logistic loss

Take one row with fixed label $y$. Differentiate the expression from Section 5.16 with respect to its score $z$. The derivative of $1+e^z$ is $e^z$. The derivative of $yz$ is $y$.

$$
\begin{aligned}
\frac{d}{dz}\ell(y,\sigma(z))
&=\frac{d}{dz}\left[\ln(1+e^z)-yz\right]\\
&=\frac{e^z}{1+e^z}-y=p-y.
\end{aligned}
$$

The score derivative is **prediction minus observation**. If a late delivery was given probability 0.2, it contributes $0.2-1=-0.8$. Increasing its score lowers the loss. If it was on time, the derivative is $0.2-0=0.2$. Decreasing its score helps.

For row $i$, $z_i=\sum_{h=0}^k x_{ih}\theta_h$. Changing coefficient $\theta_j$ changes this score at rate $x_{ij}$. Use the chain rule on each row and average.

$$
\begin{aligned}
\frac{\partial L}{\partial\theta_j}
&=\frac1n\sum_i
\frac{d\ell(y_i,\sigma(z_i))}{dz_i}
\frac{\partial z_i}{\partial\theta_j}\\
&=\frac1n\sum_i (p_i-y_i)x_{ij}.
\end{aligned}
$$

Write $p$ and $y$ for the columns containing all probabilities and observed labels. The $j$th entry of $A^{\mathsf T}(p-y)$ is exactly the sum above. Thus

$$
\nabla L(\theta)=\frac{A^{\mathsf T}(p-y)}{n},
\qquad p_i=\sigma((A\theta)_i).
$$

At a finite unpenalized optimum with an intercept the first gradient entry is zero, so $\sum_i\hat p_i=\sum_i y_i$. This checks the total predicted number of late trips on training data. It cannot ensure that every route has the right forecast.

<!-- page -->

### 5.18 Why the negative gradient is useful

With a nonlinear sigmoid inside the equations $A^{\mathsf T}(p-y)=0$, we generally cannot isolate all coefficients by solving a linear system. Instead, start with a trial vector $\theta$ and choose a direction $v$ of the same length. A step of size $h$ takes us to $\theta+hv$.

Define the one-variable function $F(h)=L(\theta+hv)$. For each row the new score is $z_i+h(Av)_i$, so its derivative with respect to $h$ is $(Av)_i$. The calculation in Section 5.17 now gives

$$
\begin{aligned}
F'(0)
&=\frac1n\sum_i(p_i-y_i)(Av)_i\\
&=\frac1n\sum_i(p_i-y_i)\sum_j x_{ij}v_j\\
&=\sum_j v_j\left[\frac1n\sum_i x_{ij}(p_i-y_i)\right]\\
&=\sum_j v_j\,g_j,\qquad g=\nabla L(\theta).
\end{aligned}
$$

Choose $v=-g$. Then $F'(0)=-\sum_j g_j^2<0$ whenever the gradient is nonzero. By the definition of a derivative, for a sufficiently small positive $h$ the quotient $[F(h)-F(0)]/h$ is negative too. Therefore $F(h)<F(0)$.

This proves that a small enough step down the gradient lowers the loss. Substituting the learning rate $\eta$ for $h$ gives the full update

$$
\theta_{\rm new}=\theta_{\rm old}
-\eta\,A^{\mathsf T}(p_{\rm old}-y)/n.
$$

**How small is small enough?** A step can cross a minimum and climb the other side. Check the loss after a proposed step. If it rises, try halving the step and recompute from the old coefficients. Very small steps can make progress slow. A learning rate suited to kilometres can be excessive after changing the input to metres.

<!-- page -->

### 5.19 Check the shape of the loss

Keep $F(h)=L(\theta+hv)$. Write $c_i=(Av)_i$ and $p_i(h)=\sigma(z_i+hc_i)$. The derivative from the previous page holds at every step, with the probabilities evaluated at that step. Differentiate again.

$$
\begin{aligned}
F'(h)&=\frac1n\sum_i [p_i(h)-y_i]c_i,\\
p_i'(h)&=p_i(h)[1-p_i(h)]c_i,\\
F''(h)&=\frac1n\sum_i p_i(h)[1-p_i(h)]c_i^2.
\end{aligned}
$$

Every term is nonnegative. With finite scores and a full column rank design, every nonzero direction has at least one $c_i\ne0$. The sum is then strictly positive. The loss bends upward along every such line.

If a finite coefficient vector has zero gradient, $F'(0)=0$ in every direction from there. The increasing slope means moving away raises the loss. This proves it is the unique minimum under full column rank.

### Why a minimum can still escape

For the two examples in Section 4.4 with $(x,y)=(-1,0),(1,1)$ and score $bx$, Section 5.16 gives $\ln(1+e^{-b})$ for **both** losses. As $b$ increases, $e^{-b}$ approaches zero. The mean loss approaches $\ln1=0$ but stays positive at every finite $b$.

More generally, suppose a direction raises scores for some observed ones, lowers scores for some observed zeros and leaves all remaining scores unchanged. At least one strict improvement is enough. Taking a positive step along this direction improves the loss at any finite starting point. This is why complete or quasi-complete separation prevents a finite unpenalized fit.

Check for extremely large coefficients, probabilities very close to zero or one and coefficients that keep growing as the iteration limit increases. Chapter 21 will introduce a penalty for large coefficients.

<!-- page -->

### 5.20 Watch a slope learn from the twelve deliveries

Use $x=(d-4)/2$ and the score $a+bx$. Set $a=0$. The three probabilities at $x=-1,0,1$ are $1-p,1/2,p$ with $p=\sigma(b)$. Each group has four rows, so the predicted total is $4(1-p+1/2+p)=6$. The observed total is $1+2+3=6$. The intercept gradient is zero at every such step.

For the slope, sum the contributions from the three groups in order. Multiply each group's predicted count minus observed count by its input.

$$
\begin{aligned}
g_b
&=\frac{(-1)[4(1-p)-1]+0[2-2]+1[4p-3]}{12}\\
&=\frac{-3+4p+4p-3}{12}
=\frac23(p-0.75).
\end{aligned}
$$

![With the centered input, a learning rate of three moves the slope from zero toward the minimum at the natural log of three. Each point uses all twelve deliveries.](figures/ch19-descent.svg)

Setting $g_b=0$ gives $p=0.75$, hence $b=\ln(0.75/0.25)=\ln3$. This special table has an algebraic solution. We can use it to test a numerical method that will also work on less symmetrical data.

<!-- page -->

### 5.21 Convert a probability into a warning

Let $p$ be the chance of lateness for a given delivery. Assume a warning does not affect its travel time. Let $C_F>0$ be the cost of a false warning and $C_M>0$ the cost of missing a late trip. For simplicity give correct decisions zero cost.

| Action | On time, chance $1-p$ | Late, chance $p$ |
|:---|---:|---:|
| Warn | $C_F$ | 0 |
| Stay quiet | 0 | $C_M$ |

An expected cost is the sum of each cost times the probability of its outcome. For a warning this gives $C_F(1-p)+0p$. For silence it gives $0(1-p)+C_Mp$. Choose a warning when its expected cost is strictly smaller.

$$
\begin{aligned}
C_F(1-p)&<C_M p,\\
C_F-C_Fp&<C_Mp,\\
C_F&<(C_F+C_M)p,\\
p&>\frac{C_F}{C_F+C_M}.
\end{aligned}
$$

At equality both actions have the same expected cost. In our delivery project we stay quiet on a tie. For a cost of one unit for a false alarm and four for a miss, the cutoff is $1/(1+4)=0.20$.

### Decide directly from the score

For the logistic model, $p/(1-p)=e^z$. Divide the first inequality by $C_M(1-p)>0$ and use the increasing log.

$$
\frac{C_F}{C_M}<\frac{p}{1-p}=e^z
\quad\Longleftrightarrow\quad z>\ln(C_F/C_M).
$$

This makes changing the cost rule easy. Keep the probability model and change the cutoff. The decision is only as trustworthy as the cost assumptions and probability estimates. A warning that changes how a driver behaves would require a study of its effect, as in Chapter 18.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · What if we know nothing about the route?

We have twelve trips but the distance field is missing on a new dispatch screen. Fit a constant for each of the two targets using the training table in Section 2.1.

**Step 1. Add the times.** The group totals are $88$, $22+25+31+34=112$ and $29+33+35+39=136$. Thus

$$
\bar t=\frac{88+112+136}{12}=\frac{336}{12}=28.
$$

From Section 5.2 with slope fixed at zero, the best constant under squared loss is 28 minutes. Check its error by grouping the squared deviations.

| Distance | Deviations from 28 | Sum of squares |
|---:|:---|---:|
| 2 km | $-12,-9,-7,4$ | $144+81+49+16=290$ |
| 4 km | $-6,-3,3,6$ | $36+9+9+36=90$ |
| 6 km | $1,5,7,11$ | $1+25+49+121=196$ |

The baseline SSE is $290+90+196=576$. MSE is $576/12=48$ square minutes and RMSE is $\sqrt{48}\approx6.93$ minutes.

**Step 2. Count the late arrivals.** The total is $1+2+3=6$. The other six are on time. A constant forecast $p$ has mean loss

$$
-\frac{6\ln p+6\ln(1-p)}{12}
=-\tfrac12\ln p-\tfrac12\ln(1-p).
$$

This is exactly the function from Section 5.15 with $q=1/2$. It reaches its minimum at $p=1/2$. The corresponding logistic intercept is $\ln[(1/2)/(1/2)]=0$. The loss is $-\ln(1/2)=\ln2\approx0.69315$.

**Step 3. Keep both benchmarks.** We now have a time prediction and a probability prediction that require no route information. To compare with any new model, keep each baseline's prediction fixed and use the same test cases for both competitors.

<!-- page -->

### Example 2 · Easy · Fit the delivery line

Use distance in kilometres, so our input is $d$ itself. Both $\bar d=(2+4+6)/3=4$ and $\bar t=28$ are averages over all twelve trips because each group has four observations.

**Step 1. Center each group.** Denote the centered distance by $u=d-4$ and the time deviation by $v=t-28$. For a fixed distance, $\sum uv=u\sum v$ because $u$ is constant in that group.

| $d$ | $u$ | $\sum v$ in group | $\sum u^2$ | $\sum uv$ |
|---:|---:|---:|---:|---:|
| 2 | $-2$ | $88-4(28)=-24$ | $4(4)=16$ | 48 |
| 4 | 0 | $112-4(28)=0$ | 0 | 0 |
| 6 | 2 | $136-4(28)=24$ | $4(4)=16$ | 48 |
| Total | | 0 | 32 | 96 |

**Step 2. Use the slope and intercept formulas.**

$$
\hat b=\frac{96}{32}=3,\qquad
\hat a=28-3(4)=16,\qquad
\hat t(d)=16+3d.
$$

At 5 km the prediction is $16+3(5)=31$ minutes. This is an **interpolation**, a prediction between sampled distances. The intercept at zero lies outside the observed range. Interpreting 16 as a directly measured loading time would require more information.

**Step 3. Check the fitted error.** The shortest-route residuals are $-6,-3,-1,10$, contributing $36+9+1+100=146$. At 4 km the contribution is 90. At 6 km the residuals $-5,-1,1,5$ contribute 52.

$$
\begin{aligned}
\text{SSE}&=146+90+52=288,\\
\text{RMSE}&=\sqrt{288/12}=\sqrt{24}\approx4.90\text{ minutes},\\
R^2&=1-288/576=0.50.
\end{aligned}
$$

We removed half the training squared error. Taking square roots means RMSE fell by less than half.

<!-- page -->

### Example 3 · Medium · Fit a logistic curve by matching groups

Let $x=(d-4)/2$. The model score is $z=a+bx$. We want to minimize log loss. Each distance has four observations, so its average loss has the form of Section 5.15 with $q$ equal to that group's observed fraction.

**Step 1. Give each group its best probability.** At $x=-1,0,1$ the fractions are $1/4$, $1/2$ and $3/4$. Their log odds are $-\ln3$, $0$ and $\ln3$. Check whether a single line in the log odds can satisfy all three.

$$
\begin{aligned}
a-b&=-\ln3,\\
a&=0,\\
a+b&=\ln3.
\end{aligned}
$$

The middle equation gives $a=0$. The third then gives $b=\ln3$, and the first checks out. These coefficients minimize each group's loss simultaneously, so no other pair can give a smaller total loss.

**Step 2. Restore kilometres.** Replace $x$ by $(d-4)/2$.

$$
z(d)=\ln3\,\frac{d-4}{2}
=-2\ln3+\frac{\ln3}{2}d
\approx-2.197225+0.549306d.
$$

An additional kilometre multiplies the odds by $e^{\ln3/2}=\sqrt3\approx1.732$. At 5 km, $z=\ln3/2$, so the late probability is $\sqrt3/(1+\sqrt3)\approx0.634$.

**Step 3. Price the fitted probabilities.** The first and last groups together have six outcomes assigned probability $3/4$ and two assigned $1/4$. The middle four each get probability $1/2$.

$$
\begin{aligned}
L&=\frac{-6\ln(3/4)-2\ln(1/4)-4\ln(1/2)}{12}\\
&=\frac{6(0.287682)+2(1.386294)+4(0.693147)}{12}\\
&\approx0.60594.
\end{aligned}
$$

This improves on the constant's 0.69315. Most tables do not permit exact agreement with every group, so we next practice iterative fitting.

<!-- page -->

### Example 4 · Medium · Take two gradient steps

Use the centered input from Example 3, start at $a=b=0$ and set $\eta=3$. The intercept stays zero by the symmetry in Section 5.20. Write $p=\sigma(b)$ for the predicted probability at 6 km. The slope derivative is $g_b=(2/3)(p-0.75)$.

**Step 1. Start at equal chances.** The initial probability is $p=1/(1+e^0)=0.5$. Therefore

$$
g_b^{(0)}=\frac23(0.5-0.75)=-\frac16,\qquad
b^{(1)}=0-3(-1/6)=0.5.
$$

**Step 2. Recompute the probabilities.** At the new slope,

$$
p=\frac{1}{1+e^{-0.5}}
\approx\frac{1}{1+0.606531}=0.622459.
$$

The probabilities at 2, 4 and 6 km are now $1-p=0.377541$, $0.5$ and $p=0.622459$. Use these new forecasts to compute the next update.

$$
\begin{aligned}
g_b^{(1)}&=\frac23(0.622459-0.75)\approx-0.085027,\\
b^{(2)}&=0.5-3(-0.085027)\approx0.755081.
\end{aligned}
$$

**Step 3. Check whether the objective fell.** At either slope the correct outcomes in the outer groups get probabilities $p$ on six rows and $1-p$ on two rows. The middle group always gets $1/2$. Substitute into

$$
L=\frac{-6\ln p-2\ln(1-p)+4\ln2}{12}.
$$

| Updates finished | Slope | $p$ at 6 km | Mean log loss |
|---:|---:|---:|---:|
| 0 | 0 | 0.500000 | 0.693147 |
| 1 | 0.500000 | 0.622459 | 0.630434 |
| 2 | 0.755081 | 0.680285 | 0.613725 |

The loss is getting close to 0.60594. The slope still has some distance to travel before reaching $\ln3\approx1.098612$.

<!-- page -->

### Example 5 · Medium · Decide whether to warn at 2 km

At 2 km the fitted time is $16+3(2)=22$ minutes. The logistic score is $-\ln3$, so the fitted late probability is $1/4$. Assume these probability forecasts are accurate for today's routes and warnings leave travel times unchanged.

**Step 1. Assign costs.** A false warning costs one unit. Failing to warn a customer whose parcel is late costs four units. Both correct decisions cost zero. Compute each expected cost directly.

$$
\begin{aligned}
E[\text{cost if warned}]&=1(3/4)+0(1/4)=0.75,\\
E[\text{cost if quiet}]&=0(3/4)+4(1/4)=1.
\end{aligned}
$$

The cheaper action is to send the warning. The gain is $1-0.75=0.25$ cost units per similar delivery on average, even though most of those customers will receive their parcels on time.

**Step 2. Check the cutoff another way.** From Section 5.21, warn when $p>1/(1+4)=0.2$. Since $0.25>0.2$, this agrees. We can even solve for the distance where the decision changes.

$$
\begin{aligned}
\ln3\,(d-4)/2&>\ln(1/4)=-\ln4,\\
d-4&>-2\ln4/\ln3,\\
d&>4-2\ln4/\ln3\approx1.4763.
\end{aligned}
$$

The second line divides by the positive number $\ln3/2$. The boundary is outside our training distances. We can say all three observed distances trigger warnings under the model. Trusting the boundary on very short trips would require data there.

**Step 3. Change the decision, keeping the forecast.** If a missed warning costs just one unit, the cutoff is $1/(1+1)=0.5$. Silence now costs $0.25$ on average and warning costs $0.75$. Stay quiet. We changed a cost assumption without fitting a new probability model.

<!-- page -->

### Example 6 · Hard · Compare uncertainty at 5 km

Take a separate idealized study with the same twelve distances. Suppose the observed fitted line is again $16+3d$ and an external measurement study establishes that the errors are independent Gaussian with known standard deviation 4 minutes. The variance is $v=16$ square minutes. This assumption is for the interval exercise only.

**Step 1. Compute the slope SE.** We have $S_{dd}=32$ from Example 2. The slope variance is $16/32=0.5$. Its SE is $\sqrt{0.5}\approx0.7071$ minutes per kilometre. As a weighted sum of Gaussian measurements the slope is Gaussian. Its central 95% interval is

$$
3\pm1.96(0.7071)\quad\Longrightarrow\quad[1.61,4.39].
$$

**Step 2. Estimate the mean time.** At 5 km we are $5-4=1$ kilometre above the average distance. The fitted mean is 31 minutes. Apply Section 5.11.

$$
\begin{aligned}
V_{\rm mean}&=16\left(\frac1{12}+\frac{1^2}{32}\right)\\
&=16\left(\frac8{96}+\frac3{96}\right)=\frac{11}{6},\\
1.96\sqrt{V_{\rm mean}}&\approx2.654.
\end{aligned}
$$

The approximate 95% interval for the mean is $[31-2.654,31+2.654]$, or **28.35 to 33.65 minutes**.

**Step 3. Predict one trip.** Add the variance of a new error.

$$
V_{\rm new}=16+\frac{11}{6}=\frac{107}{6},\qquad
1.96\sqrt{107/6}\approx8.277.
$$

The prediction interval is **22.72 to 39.28 minutes**. Quoting the mean interval to an individual customer would hide most of the variation they face.

If we had estimated the variance from Example 2 instead, maximum likelihood would give $288/12=24$ and the unbiased rule would give $288/10=28.8$. Neither number is the externally supplied variance used in this exercise.

<!-- page -->

### Example 7 · Hard · Fit distance and rain together

A separate depot records four trips. Let $r=1$ mean rain at dispatch and $r=0$ dry weather. Fit the time model $a+bd+cr$. Here $r$ is a weather indicator.

| Trip | $d$ in km | $r$ | $t$ in minutes |
|:---|---:|---:|---:|
| 1 | 2 | 0 | 21 |
| 2 | 4 | 0 | 29 |
| 3 | 2 | 1 | 27 |
| 4 | 4 | 1 | 31 |

**Step 1. Build the products.** The sums of $1,d,r$ are $4,12,2$. Also $\sum d^2=4+16+4+16=40$, $\sum dr=2+4=6$ and $\sum r^2=2$. The time sum is 108. The two weighted sums are $2(21+27)+4(29+31)=336$ and $27+31=58$. Thus

$$
A^{\mathsf T}A=
\begin{pmatrix}4&12&2\\12&40&6\\2&6&2\end{pmatrix},
\qquad
A^{\mathsf T}t=\begin{pmatrix}108\\336\\58\end{pmatrix}.
$$

**Step 2. Eliminate the intercept.** The rows of the normal equations are

$$
\begin{aligned}
4a+12b+2c&=108,\\
12a+40b+6c&=336,\\
2a+6b+2c&=58.
\end{aligned}
$$

Subtract three times row one from row two. This gives $(40-36)b=336-324=12$, so $b=3$. Subtract half of row one from row three to get $(2-1)c=58-54=4$. Then $4a=108-12(3)-2(4)=64$, so $a=16$.

**Step 3. Check every residual.** Predictions are $22,28,26,32$. Residuals are $-1,1,1,-1$. They sum to zero. Their distance-weighted sum is $-2+4+2-4=0$ and their rain-weighted sum is $1-1=0$.

At fixed distance, the fitted rainy trip takes four minutes longer on average. There was no randomized weather assignment, so this coefficient describes an association.

<!-- page -->

## 7. Python · Fit, simulate and check the results

### 7.1 Make two targets from one table

Run the code blocks in order or run the companion Python file. Install the dependencies with `python -m pip install numpy scipy scikit-learn`. We tested with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. We first write the fitting rules in NumPy. The library comparisons begin in Section 7.10.

```python
import numpy as np

times = np.array([[16, 19, 21, 32],
                  [22, 25, 31, 34],
                  [29, 33, 35, 39]], dtype=float)
d = np.repeat([2., 4., 6.], 4)
t = times.ravel()
y = (t > 30).astype(int)
x = (d - 4) / 2
A = np.column_stack([np.ones(len(t)), x])
print("Dimensions", A.shape, t.shape, y.shape)
print("Group times", times.mean(axis=1))
print("Late rates", y.reshape(3, 4).mean(axis=1))
print("Baselines", t.mean(), y.mean())
```

Each row in `times` represents one distance. The command `ravel` reads entries across each row in turn, making a length-12 array. The command `repeat` makes four copies of each distance in the same order. Comparing times with 30 creates true or false values. Converting to integers gives the labels 1 or 0.

Check the first few rows before fitting.

| Position | $d$ | $x$ | Row of $A$ | $t$ | $y$ |
|---:|---:|---:|:---|---:|---:|
| 0 | 2 | $-1$ | $[1,-1]$ | 16 | 0 |
| 1 | 2 | $-1$ | $[1,-1]$ | 19 | 0 |
| 2 | 2 | $-1$ | $[1,-1]$ | 21 | 0 |
| 3 | 2 | $-1$ | $[1,-1]$ | 32 | 1 |
| 4 | 4 | 0 | $[1,0]$ | 22 | 0 |

The shapes are `(12, 2)` for the design and `(12,)` for each target. The command `reshape(3, 4)` restores the original groups. Averaging across columns with `axis=1` gives times $22,28,34$ and late rates $0.25,0.50,0.75$. The constant predictions are 28 and 0.5.

<!-- page -->

### 7.2 Fit least squares from centered sums

Use one-dimensional arrays of equal length for the feature and target. The operator `@` computes a dot product for two such arrays. It performs matrix multiplication when the shapes specify matrices.

```python
def fit_line(values, target):
    dx = values - values.mean()
    dt = target - target.mean()
    sxx = dx @ dx
    if sxx == 0:
        raise ValueError("A slope needs distinct inputs")
    b = (dx @ dt) / sxx
    a = target.mean() - b * values.mean()
    return np.array([a, b])

line_km = fit_line(d, t)
line_x = fit_line(x, t)
fitted = A @ line_x
resid = t - fitted
sse = resid @ resid
total = np.sum((t - t.mean())**2)
print("Lines", line_km, line_x)
print("Residual checks", A.T @ resid)
print("SSE, RMSE, R2", sse, np.sqrt(sse/len(t)), 1-sse/total)
assert np.allclose(fitted, line_km[0] + line_km[1]*d)
```

The calculation `dx @ dt` sums the products of centered features and centered times. The denominator `dx @ dx` is the centered sum of squares. The error message handles a constant feature. If the feature varies only slightly, a slope may still be very sensitive to small data changes.

The two coefficient arrays are $[16,3]$ in kilometres and $[28,6]$ in centered units. Applying both to the same deliveries gives identical predictions. The function `np.allclose` compares arrays with a small allowance for rounding. An `assert` statement stops the program if its condition is false.

### Check the equations behind the answer

The transpose `A.T` has two rows, one for each design column. Multiplication by the residual vector gives $[0,0]$. Thus both the plain sum of residuals and their weighted sum by centered distance vanish. We also obtain SSE 288, RMSE 4.89898 minutes and $R^2=0.5$, matching Example 2.

An intercept entered twice would give redundant columns. Here the first entry of `line_x` is already the intercept, and the column of ones puts it into every prediction exactly once.

<!-- page -->

### 7.3 Make probability and loss calculations safe

For $z\ge0$, write the sigmoid as $1/(1+e^{-z})$. For $z<0$, use $e^z/(1+e^z)$. Both need only the small quantity $e^{-|z|}$, which never exceeds one. The command `np.where` chooses the appropriate answer for each entry.

```python
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1/(1+small), small/(1+small))

def mean_loss(z, labels):
    sign = 1 - 2*np.asarray(labels, dtype=float)
    return np.logaddexp(0, sign*z).mean()

extreme = np.array([-1000., 0., 1000.])
print("Probabilities", sigmoid(extreme))
print("Loss", mean_loss(extreme, [1, 0, 0]))
print("Constant loss", mean_loss(np.zeros(len(y)), y))
```

The function `np.logaddexp(a, b)` computes $\ln(e^a+e^b)$ without first forming enormous exponentials. Using zero for the first argument makes its contribution $e^0=1$. The second argument is $(1-2y)z$ from Section 5.16. This computes the loss directly from scores.

### A deliberate stress test

The three probabilities print as $[0,0.5,1]$ because the mathematically tiny differences from 0 or 1 are beyond the available numerical precision. The labels are $[1,0,0]$, so the first and last forecasts are confidently wrong. The losses are approximately $1000,\ln2,1000$. Their average is

$$
\frac{1000+0.693147+1000}{3}\approx666.897716.
$$

That is the program's answer. Computing `-np.log` of the rounded probability of the first observed outcome would instead try to take the log of zero.

A score of zero for every observation gives mean loss $\ln2\approx0.693147$. This recovers the constant fit for our six late and six on-time deliveries.

<!-- page -->

### 7.4 Check the gradient before trusting the optimizer

An **optimizer** is an algorithm that searches for parameters that minimize or maximize an objective. We will give it the gradient from Section 5.17. Check the formula at a trial point away from the solution, where an incorrect sign would show up.

A **central difference** estimates a derivative by comparing a small step in each direction. If the two input positions are $u+h$ and $u-h$, the horizontal distance is $(u+h)-(u-h)=2h$. Divide the change in loss by that distance.

```python
def gradient(design, labels, theta):
    pred = sigmoid(design @ theta)
    return design.T @ (pred - labels) / len(labels)

probe = np.array([0.2, -0.4])
h = 1e-5
num = []
for step in h * np.eye(len(probe)):
    up = mean_loss(A @ (probe + step), y)
    down = mean_loss(A @ (probe - step), y)
    num.append((up - down) / (2*h))

analytic = gradient(A, y, probe)
print("Gradients", analytic, np.array(num))
print("Max difference", np.max(np.abs(analytic - num)))
assert np.allclose(analytic, num, atol=1e-8, rtol=0)
```

The function `np.eye(2)` gives rows $[1,0]$ and $[0,1]$. Multiplying them by $h=10^{-5}$ changes the intercept alone, then the slope alone. The entries of `num` are numerical slopes. The entries of `analytic` come from the gradient formula.

| Coefficient | Gradient formula | Central difference |
|:---|---:|---:|
| Intercept | 0.0485521 | 0.0485521 |
| Slope | $-0.2318301$ | $-0.2318301$ |

The largest absolute discrepancy was about $8\times10^{-12}$ in this run. We allow a tolerance of $10^{-8}$. Smaller $h$ can make a local approximation better up to a point, but subtracting nearly equal numbers eventually discards useful digits. A check at one point can catch many errors without proving correctness everywhere.

<!-- page -->

### 7.5 Train logistic regression from scratch

The function below uses a design matrix with an intercept column and a one-dimensional array of binary labels. Use it on the centered, nonseparated examples in this lab. It records a row of history before each update.

```python
def train_logistic(design, labels, rate=3., tol=1e-10,
                   max_steps=2000):
    theta = np.zeros(design.shape[1])
    history = []
    for step in range(max_steps + 1):
        loss = mean_loss(design @ theta, labels)
        history.append((step, *theta, loss))
        grad = gradient(design, labels, theta)
        if np.max(np.abs(grad)) < tol:
            return theta, np.array(history)
        if step == max_steps:
            break
        candidate = theta - rate*grad
        if mean_loss(design @ candidate, labels) > loss + 1e-12:
            raise ValueError("Loss rose. Try a smaller rate.")
        theta = candidate
    raise RuntimeError("Check step size and separation")

theta, path = train_logistic(A, y)
print("Early steps", path[:4])
print("Final", path[-1])
assert np.allclose(theta, [0, np.log(3)], atol=1e-8, rtol=0)
```

The two entries in the gradient come from the same old predictions. We stop when the largest absolute entry is below the tolerance. We also stop with an error if the loss rises beyond a small rounding allowance or the loop runs out of steps. The chosen learning rate is specific to these examples.

| Update | Intercept, rounded | Slope | Mean loss |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.693147 |
| 1 | 0 | 0.500000 | 0.630434 |
| 2 | 0 | 0.755081 | 0.613725 |
| 3 | 0 | 0.894512 | 0.608630 |
| 45 | 0 | 1.098612 | 0.605939 |

The first two steps match Example 4. The final coefficient vector is within $10^{-8}$ of $[0,\ln3]$. Values around $10^{-17}$ for the intercept are numerical rounding.

<!-- page -->

### 7.6 Predict for new routes

A caller knows a route length in kilometres. Make one function responsible for applying the same transformation the two models saw during training. Use the threshold from Example 5, with ties going to silence.

```python
def score_routes(km):
    inputs = (np.asarray(km) - 4) / 2
    minutes = line_x[0] + line_x[1]*inputs
    risk = sigmoid(theta[0] + theta[1]*inputs)
    return minutes, risk

minutes19, probs19 = score_routes([2, 4, 5, 6])
print("Minutes", minutes19)
print("Risk", probs19)
print("Warn", probs19 > 0.20)
print("Odds", probs19 / (1 - probs19))
print("Raw coefficients",
      theta[0] - 2*theta[1], theta[1]/2)
```

The two fits happen to use the same input representation. Their output units differ. A positive time coefficient adds minutes. A positive logistic coefficient multiplies the odds by a factor above one for an increase of one input unit.

| Route | Mean minutes | Probability late | Odds of late | Warn? |
|---:|---:|---:|---:|:---|
| 2 km | 22 | 0.2500 | 0.3333 | Yes |
| 4 km | 28 | 0.5000 | 1 | Yes |
| 5 km | 31 | 0.6340 | 1.7321 | Yes |
| 6 km | 34 | 0.7500 | 3 | Yes |

The last line of code converts the score $a+b(d-4)/2$ to $(a-2b)+(b/2)d$. The resulting kilometre coefficients are about $-2.197225$ and $0.549306$.

### Why predict at 5 km?

This distance is absent from the training table. The model fills the gap by interpolating on the **log odds** scale. Averaging the observed probabilities at 4 and 6 km would give $(0.5+0.75)/2=0.625$. Our answer is about 0.634. They differ because a straight line in log odds becomes a curve in probability. Neither calculation can establish the true 5 km risk from this table alone.

<!-- page -->

### 7.7 Simulate the interval calculation

Recreate Example 6 under its own assumptions. The distances stay fixed. Each of $R=100{,}000$ rows is a new training set with true mean $16+3d$ and independent normal errors of standard deviation 4. For each training set draw one new independent trip at 5 km.

```python
rng = np.random.default_rng(1910)
R = 100_000
sim_t = 16 + 3*d + rng.normal(0, 4, (R, len(d)))
center = d - d.mean()
sim_b = (sim_t @ center) / (center @ center)
sim_at5 = sim_t.mean(axis=1) + sim_b*(5 - d.mean())
future = 31 + rng.normal(0, 4, R)
var_mean = 16*(1/12 + 1/32)
print("Slope", sim_b.mean(), sim_b.std(ddof=1))
print("Mean variance", sim_at5.var(ddof=1))
print("New error variance", (future-sim_at5).var(ddof=1))
for truth, var in [(31, var_mean), (future, 16+var_mean),
                   (future, var_mean)]:
    hit = np.abs(sim_at5-truth) <= 1.96*np.sqrt(var)
    print("Coverage", hit.mean())
```

A **random seed** sets the starting point for reproducible simulated draws. The expression `sim_t @ center` takes a dot product for each training set. Section 5.9 showed why the centered input alone suffices in the numerator. Averaging across each row gives the fitted value at 4 km. Moving to 5 km adds one estimated slope.

| Quantity | Theory | Simulation |
|:---|---:|---:|
| Average slope | 3 | 2.99594 |
| Standard deviation of fitted slopes | 0.70711 | 0.70435 |
| Variance of predicted mean at 5 km | 1.83333 | 1.82386 |
| Variance of individual prediction error | 17.83333 | 17.77302 |

The first two intervals contained their intended targets in 95.055% and 95.061% of the simulated studies. The last comparison deliberately applies the narrower **mean** interval to a new trip. It covered only **46.948%** of individual deliveries. This is the practical consequence of leaving out the new error variance.

<!-- page -->

### 7.8 Use the small table as a population we can audit

Now discard the Gaussian assumption. Define an artificial population by choosing one of the three distances uniformly, then choosing one of the four recorded times at that distance uniformly. Each original trip has probability $(1/3)(1/4)=1/12$. Take independent draws with repeats.

```python
rng2 = np.random.default_rng(1911)
u = rng2.integers(0, 3, size=R)
j = rng2.integers(0, 4, size=R)
fresh_t = times[u, j]
fresh_y = (fresh_t > 30).astype(int)
fresh_x = u - 1
fresh_z = theta[0] + theta[1]*fresh_x
fresh_fit = line_x[0] + line_x[1]*fresh_x

for guess, z in [(t.mean(), np.zeros(R)),
                 (fresh_fit, fresh_z)]:
    mse = np.mean((fresh_t - guess)**2)
    print("Fresh MSE, log loss", mse, mean_loss(z, fresh_y))
for warn in [fresh_fit > 30, sigmoid(fresh_z) > 0.20]:
    cost = np.where(warn, 1-fresh_y, 4*fresh_y)
    print("Fresh cost", cost.mean(), cost.std(ddof=1)/np.sqrt(R))
```

The two index arrays select one row and column per draw. Row index 0 means 2 km, index 1 means 4 km and index 2 means 6 km. Subtracting one converts them to the centered feature values. We obtain

| Rule | Average squared time error | Mean log loss |
|:---|---:|---:|
| Constant prediction | 47.70085 | 0.693147 |
| Fitted from distance | 23.89177 | 0.606822 |

Because every training trip has the same population weight by construction, the exact population values equal the training averages. These simulated values are close to 48 and 24 for time and to 0.693147 and 0.605939 for probability.

**Check cost by counting.** A warning when the fitted time exceeds 30 applies only at 6 km. It misses three late trips at the shorter distances and gives one false warning at 6 km. The expected cost is $[3(4)+1]/12=13/12\approx1.0833$. The probability rule warns on every trip, for six false warnings costing $6/12=0.5$. The simulated costs were 1.08018 and 0.50310.

This exercise validates our arithmetic. It cannot tell us how well we predict trips missing from the table. The mini project reserves separate deliveries to answer a generalization question.

<!-- page -->

### 7.9 Recover coefficients the program has never seen

For a separate simulation, choose continuous inputs uniformly from $-1.5$ to $1.5$. Generate a binary label with probability $\sigma(-0.4+1.2x)$. The training function receives only inputs and sampled labels. It has to discover both the intercept and slope.

```python
synth_rng = np.random.default_rng(1912)
large_x = synth_rng.uniform(-1.5, 1.5, 20_000)
large_A = np.column_stack([np.ones(len(large_x)), large_x])
true_theta = np.array([-0.4, 1.2])
true_risk = sigmoid(large_A @ true_theta)
large_y = (synth_rng.random(len(large_x)) < true_risk).astype(int)
recovered, recovery_path = train_logistic(large_A, large_y)
print("Recovered", recovered, "Steps", len(recovery_path)-1)
print("Mean risk and rate",
      sigmoid(large_A @ recovered).mean(), large_y.mean())
print("Largest gradient",
      np.max(np.abs(gradient(large_A, large_y, recovered))))
```

For each probability $p_i$, a uniform draw between zero and one falls below it with probability $p_i$. This creates a Bernoulli observation. Conditional on the inputs the draws are independent. This is a fresh population for testing the logistic algorithm. It does not assert any particular relation between time and risk.

| Parameter | Generating value | Fitted value |
|:---|---:|---:|
| Intercept | $-0.4$ | $-0.401423$ |
| Slope | 1.2 | 1.232816 |

The fit took 51 updates. The largest absolute gradient entry was around $6.77\times10^{-11}$. The mean fitted probability and observed fraction both round to 0.4218. This is the intercept equation from Section 5.17.

### Two kinds of discrepancy

The fitted slope differs from the generating slope by about $0.0328$. The sample includes random choices, so even an exact fit to the sample objective can differ from the population coefficients. Running more updates on those same rows cannot generate additional information about the population.

To check numerical optimization, compare two solvers on the same data. To check sampling variation, generate new datasets and refit each one. The first check follows below. The second uses the idea behind Section 7.7.

<!-- page -->

### 7.10 Fit both time models with library routines

The scikit-learn method `fit` expects a feature table with one row per observation and one column per supplied feature. The expression `d[:, None]` turns a one-dimensional array into a table with one column. The model adds its own intercept by default.

```python
from sklearn.linear_model import LinearRegression

linear_ref = LinearRegression().fit(d[:, None], t)
print("Library line", linear_ref.intercept_, linear_ref.coef_)
print("Library R2", linear_ref.score(d[:, None], t))
assert np.allclose(linear_ref.predict(d[:, None]), fitted)

weather = np.array([[2, 0], [4, 0], [2, 1], [4, 1]])
elapsed = np.array([21, 29, 27, 31])
weather_A = np.column_stack([np.ones(4), weather])
beta, _, rank, _ = np.linalg.lstsq(weather_A, elapsed, rcond=None)
weather_ref = LinearRegression().fit(weather, elapsed)
print("Two features", beta, "Rank", rank)
assert np.allclose(weather_A @ beta, weather_ref.predict(weather))
```

For a single input we obtain intercept 16, slope 3 and training $R^2=0.5$. Calling `predict` returns a vector of times. The assertion compares those times with the values from our centered-sum fit.

### Fit two features without computing an inverse

The rows in `weather` contain distance and a rain indicator. NumPy's `lstsq` minimizes a squared residual length for a supplied matrix. It expects the column of ones if an intercept is required. We pass the expanded matrix `weather_A` to NumPy and the original two columns to scikit-learn.

The four return values from `lstsq` include the coefficients and the **rank**, the number of independent columns. We use `_` for results we do not need. The argument `rcond=None` uses the library's default numerical threshold for deciding whether a direction is too close to redundant to estimate reliably.

The fitted coefficients are $[16,3,4]$ and the rank is 3. Both programs predict $[22,28,26,32]$. These are exactly the four predictions from Example 7.

<!-- page -->

### 7.11 Compare with logistic regression in scikit-learn

The default logistic model in scikit-learn adds a penalty that discourages large coefficients. We need the same unpenalized objective we derived. In scikit-learn 1.8.0, `C=np.inf` requests that fit. Here `np.inf` denotes positive infinity. The tolerance and iteration limit control the numerical search.

```python
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

def logistic_reference(feature, labels):
    model = LogisticRegression(C=np.inf, tol=1e-10, max_iter=500)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Setting penalty=None will ignore the C",
            category=UserWarning
        )
        return model.fit(feature[:, None], labels)

risk_ref = logistic_reference(x, y)
library_p = risk_ref.predict_proba(x[:, None])[:, 1]
print("Classes", risk_ref.classes_)
print("Library fit", risk_ref.intercept_, risk_ref.coef_)
print("Library loss", log_loss(y, library_p))
assert np.allclose(library_p, sigmoid(A @ theta), atol=1e-8,
                   rtol=0)
```

Version 1.8.0 emits a redundant warning that the unpenalized fit ignores the penalty settings. The local filter hides only that specific message during fitting. Warnings that the algorithm did not finish converging remain visible.

The attribute `classes_` lists the labels in the order used by `predict_proba`. We read $[0,1]$, so column 1 is the late probability. The method `predict` would give class labels, which discard the differences between probabilities on the same side of a threshold.

The library intercept rounds to zero, the slope is 1.09861229 and the mean log loss is **0.60593916**. The row-by-row probabilities agree with our optimizer to within $10^{-8}$. This checks that the two procedures interpreted the intercept, input scale and class labels the same way.

<!-- page -->

### 7.12 Verify the less symmetrical fit

Repeat the comparison on the 20,000-row simulation. Use SciPy's `expit`, its name for the sigmoid, to check how our implementation handles the extreme scores from Section 7.3.

```python
from scipy.special import expit

large_ref = logistic_reference(large_x, large_y)
ref_theta = np.r_[large_ref.intercept_, large_ref.coef_[0]]
print("Library simulation fit", ref_theta)
print("Fit difference", np.max(np.abs(ref_theta - recovered)))
ref_p = large_ref.predict_proba(large_x[:, None])[:, 1]
ref_loss = log_loss(large_y, ref_p)
own_loss = mean_loss(large_A @ recovered, large_y)
print("Loss comparison", ref_loss, own_loss)
assert np.allclose(ref_theta, recovered, atol=1e-6, rtol=0)
assert np.isclose(ref_loss, own_loss, atol=1e-10, rtol=0)
assert np.allclose(expit(extreme), sigmoid(extreme))
```

The expression `np.r_` joins the library intercept and the slope into one vector. The largest absolute difference between corresponding coefficients was about $6.2\times10^{-10}$ in our run. Both loss calculations gave **0.56995093**.

| Check | Question it answers |
|:---|:---|
| Known solution on twelve trips | Does the program recover the algebraic fit? |
| Central difference | Does a small parameter change agree with the gradient? |
| Independent library fit | Does another implementation solve the same fitting problem? |
| Simulated training samples | Do the estimates vary as theory predicts? |
| Held-out deliveries | How well does the model work on new cases? |

The numerical checks in the script use tolerances because software versions, rounding and stopping rules can affect the final digits. The assertions on coefficients are deliberately separate from the comparison with the generating values.

**Try one change.** Replace the seed in Section 7.9 and rerun the simulation and library fit together. Expect the two solvers to remain close to each other. Expect the fitted parameters to move slightly relative to the fixed population values.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Translating a model into a claim

**“The next trip will take 28 minutes.”** A regression mean estimates an average for deliveries with those inputs. Individual times still vary. In Section 7.7 an interval built for the mean contained fewer than half the individual delivery times. State whether the customer needs an average, a range for one trip or a probability of missing a deadline.

**“The logistic coefficient is 0.549, so one more kilometre adds 54.9 percentage points.”** The coefficient is in log odds. One more kilometre multiplies the odds by $e^{0.549}\approx1.73$. Starting at 4 km, the fitted chance rises from 0.5 to about 0.634, a change of 13.4 points. Starting at 5 km, the next kilometre adds about $0.75-0.634=0.116$, or 11.6 points.

**“The rain coefficient proves how much rain slows every courier.”** The four-trip example compared rainy and dry trips at the same distance. Other factors, such as rush hour or the mix of drivers, could differ too. A regression coefficient describes a conditional association. A causal interpretation needs an argument about how comparisons were made and which other influences were controlled.

### Which input actually changes?

Suppose a time model includes an interaction and the fitted equation is

$$
\hat t=14+3d+2r+dr,
$$

where $r$ indicates rain. A quick reading might suggest rain always adds two minutes. Evaluate both cases.

| Weather | Equation | Time at 4 km |
|:---|:---|---:|
| Dry, $r=0$ | $14+3d$ | 26 |
| Rain, $r=1$ | $16+4d$ | 32 |

The rainy-minus-dry difference is $(16+4d)-(14+3d)=2+d$. At 4 km it is six minutes. The coefficient 2 describes the difference at zero kilometres, a reference that might lie outside the data. When in doubt, write down both complete inputs and subtract the two predictions.

<!-- page -->

### 8.2 Diagnosing a fit that looks successful

**“The residuals sum to zero, so the time model is correct.”** With an intercept, least squares enforces this. Imagine input values $-1,0,1$ with times $12,9,12$. The best slope is zero by symmetry. The intercept is 11, giving residuals $1,-2,1$. Both residual checks pass, yet the middle is systematically lower in this table. Examine residuals at different input values and check any proposed curve on new cases.

**“Adding another input improved training $R^2$, so we should use it.”** The new model could always set the extra coefficient to zero and reproduce the old fit. Its minimum training SSE can only fall or stay unchanged. Try features on validation data first. An input that happens to explain old noise can worsen predictions on new data.

**“The classifier is perfect, so fitting has finished.”** Look at the two rows in Section 5.19. Every positive slope classifies both correctly at a cutoff of 0.5. Larger slopes still decrease log loss. When the data separate, inspect how the coefficients change as the iteration limit grows. Confirm the feature is legitimate and consider a penalty before interpreting extreme probabilities.

**“The default 0.5 threshold must minimize cost.”** In Example 5 it cost more to stay quiet than to send a warning even though the risk was only 25%. The threshold depends on the consequences of each decision. Check that the probabilities make sense near the threshold by comparing forecasts with observed late fractions on separate data.

### A quick numerical audit

| Symptom | First check |
|:---|:---|
| A slope changes by a factor of 1,000 | Metres versus kilometres |
| Huge, opposing coefficients | Nearly duplicate feature columns |
| Log of zero or an infinite loss | Use the signed score formula from Section 5.16 |
| An update increases training loss | Gradient sign, scaling and learning rate |
| A plausible probability for the wrong label | The class order in `classes_` |

<!-- page -->

### 8.3 Protecting the test set and prediction time

**Data leakage** occurs when a prediction or evaluation uses information that would be unavailable in the intended application. A forecast made at dispatch needs a clear cutoff on information.

| Candidate feature | Can the dispatch model use it? |
|:---|:---|
| Planned route length | Yes, if recorded before departure |
| Rain observed at dispatch | Yes, if available to the service then |
| Actual distance driven | Only known once the trip ends |
| Number of calls about this delay | Can include calls made after departure |
| Average time on this route last week | Yes, if computed from completed trips available by dispatch |

**“A random split always gives a fair test.”** Suppose a trip creates a row every minute. Splitting those rows at random can put the same trip into training and testing. Keep all records from a trip together. If the goal is performance on new drivers, reserve entire drivers. If the goal is next month's traffic, consider a chronological split, fitting on earlier observations and testing later.

**“It is harmless to choose the threshold after checking test costs.”** That makes the test data part of the choice. Set the threshold from genuine costs or choose it on validation data. Keep a fresh evaluation for the chosen policy. Comparing many candidate rules on the same records can favor a lucky one, as Chapter 18 showed.

### Moving a model to another city

A change in the distribution of inputs or outcomes over time or across locations is called **distribution shift**. Even if the relationship between distance and time remains the same, a city with more long routes can have a different overall error. A city with different congestion can change the relationship itself.

Before deployment compare the ranges of the inputs, check time errors and late fractions within important groups, and monitor cases near the alert threshold. If a new city supplies only 10 km trips, the twelve-trip model is making an **extrapolation**, a prediction outside its observed input range. Its training score cannot settle whether that extrapolation works.

<!-- page -->

## 9. Exercises and full solutions

Use natural logarithms. In the binary problems, $p$ denotes the model's probability of label 1 for the stated inputs. Write $\sigma(z)=1/(1+e^{-z})$ for the sigmoid at score $z$. Average each loss over the observations. Use unpenalized fits and include an intercept unless the question specifies otherwise.

### Easy

**1. Change the clock.** A speech service predicts the time to transcribe a recording. Its fitted mean processing time in seconds is $8+3x$, where $x$ is the recording length in minutes. A 150-second recording takes 17 seconds to transcribe. Find the prediction and the residual. Rewrite the model with the input in seconds and interpret both coefficients.

**2. Double the odds.** A recommendation system estimates the probability of saving an article. Let $x$ count previous visits to its topic. The fitted log odds are $-\ln4+x\ln2$. Find the odds and probabilities for $x=0,1,2$. Does each extra visit change the probability by the same number of percentage points?

**3. Compare confidence.** Two classifiers give the following probabilities that a message is spam. Predict spam at $p\ge0.5$.

| Message | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|
| Observed label | 1 | 1 | 1 | 0 |
| Model A | 0.6 | 0.6 | 0.4 | 0.4 |
| Model B | 0.9 | 0.9 | 0.1 | 0.1 |

How many labels does each get right? Compute both mean log losses and explain which message decides the comparison.

### Medium

**4. Fit a line and price its errors.** A document reader processes $x$ pages in $t$ seconds. Four training pairs $(x,t)$ are $(1,5),(2,9),(3,9),(4,13)$. Fit the least squares line, find the residuals and calculate the training mean squared error. Assuming independent Gaussian errors with mean zero and equal variance, find the maximum likelihood estimate of that variance. Compare the training error with the mean squared error on two new pairs $(5,16),(6,17)$.

**5. Audit the data available at prediction time.** A team predicts at ticket creation whether a support issue will be escalated within 24 hours. Its archive has one row per message. Every row contains the ticket's opening text, final message count and final routing destination. The team randomly divides rows into training and test sets. Identify two distinct ways the evaluation can mislead. Design an evaluation for next month's incoming tickets.

<!-- page -->

### Medium, continued

**6. Set the price of an alert.** A sensor model predicts machine failure with log odds $-\ln8+x\ln2$, where $x$ is the number of recent warning signals. An unnecessary alert costs 1 unit and a missed failure costs 3 units. Correct decisions cost zero. Assume the probabilities are accurate.

Derive the decision threshold from expected cost, sending an alert at equality. Find the smallest nonnegative integer $x$ that triggers an alert. For $x=2$, compare the expected costs of this rule and the rule that alerts at $p\ge0.5$.

**7. Move two coefficients together.** A logistic model has score $a+bx$. The training pairs $(x,y)$ are $(-1,0),(0,1),(1,0),(2,1)$. Start at $a=b=0$. Take one gradient descent step on mean log loss, using all four rows and learning rate 2. Compute the probabilities and the loss before and after the step. How can the average improve while a particular case gets worse?

### Hard

**8. Separate two features.** A translation service measures processing time $t$ in seconds. A short input has $u=-1$ and a long one has $u=1$. A small model has $v=-1$ and a large one has $v=1$.

| Run | 1 | 2 | 3 | 4 |
|:---|---:|---:|---:|---:|
| $u$ | $-1$ | $-1$ | 1 | 1 |
| $v$ | $-1$ | 1 | $-1$ | 1 |
| $t$ | 8 | 8 | 10 | 14 |

Fit $a+bu+cv$ by the normal equations. What is the fitted time difference for a change from short to long at fixed model size? Add a fourth column $r=2u$ to the design matrix. Give two sets of coefficients that minimize squared error for the expanded model. Explain why this happens.

**9. Restore the original odds.** A support team keeps every escalated ticket and independently retains each other ticket with probability $1/4$. Let $x=1$ mean a premium account and $x=0$ a standard account. A logistic model gives the exact escalation probabilities in the retained population, $1/2$ at $x=0$ and $3/4$ at $x=1$. Recover the original population probabilities. How do the intercept and slope change when correcting for the sampling scheme?

**10. Chase an unreachable optimum.** Use the score $z=bx$ with the intercept fixed at zero. Three rows have $(x,y)=(-1,0)$ and three have $(x,y)=(1,1)$. Derive mean log loss as a function of $b$ and show why no finite slope minimizes it. Add one row of each opposite kind, $(-1,1)$ and $(1,0)$. Find and justify the new optimum.

<!-- page -->

### Solution 1 · Give the slope its units

**1. Change the clock.** The service uses two clocks. The length of the recording is an input. The time the service spends on the recording is the outcome. Changing the input unit must leave the predicted processing time unchanged.

**Step 1. Convert the input.** Write $s$ for the number of seconds in the recording. There are 60 seconds in one minute. At $s=150$ the input to the original equation is

$$
x=\frac{s}{60}=\frac{150}{60}=2.5\text{ minutes}.
$$

The fitted processing time $\hat t$ is therefore

$$
\hat t=8+3x=8+3(2.5)=8+7.5=15.5\text{ seconds}.
$$

**Step 2. Compute the signed residual.** Let $t$ denote the observed processing time. The residual subtracts the prediction from the observation.

$$
t-\hat t=17-15.5=+1.5\text{ seconds}.
$$

The positive sign tells us that the job took **1.5 seconds longer** than the fitted mean. The fitted line describes an average. A particular job can take more or less time.

**Step 3. Rewrite the equation for all recording lengths.** Substitute $x=s/60$ before inserting a particular value.

$$
\hat t=8+3(s/60)=8+(3/60)s=8+0.05s.
$$

| Input unit | Fitted slope | Extra time predicted for 1 minute of audio |
|:---|---:|---:|
| Minutes | 3 | $3(1)=3$ seconds |
| Seconds | 0.05 | $0.05(60)=3$ seconds |

The new slope says one extra second of audio adds **0.05 seconds** to the predicted processing time. The intercept is **8 seconds** in both equations. It is the predicted time at zero length. Without observations near zero, treating it as a measured startup cost would go beyond the evidence.

As a check, the new equation gives $8+0.05(150)=15.5$. Entering 150 directly in the old equation would describe a 150-minute recording.

<!-- page -->

### Solution 2 · Convert odds back to probabilities

**2. Double the odds.** For a probability $p$ strictly between zero and one, let $o=p/(1-p)$ denote its odds. The fitted score $-\ln4+x\ln2$ is the natural logarithm of these odds.

**Step 1. Undo the logarithm.** Raise $e$ to both sides of the equation for $\ln o$. The exponential of a sum is the product of the exponentials. In particular $e^{-\ln4}=1/4$ and $e^{x\ln2}=2^x$.

$$
o=e^{-\ln4+x\ln2}
=e^{-\ln4} e^{x\ln2}
=\frac{2^x}{4}.
$$

An extra visit changes $2^x$ to $2^{x+1}=2(2^x)$, so the fitted odds double.

**Step 2. Recover $p$.** Multiply the definition of the odds by $1-p$, collect the terms containing $p$ and divide by $1+o$.

$$
\begin{aligned}
o(1-p)&=p,\\
o-op&=p,\\
o&=p+op=p(1+o),\\
p&=\frac{o}{1+o}.
\end{aligned}
$$

| Previous visits $x$ | Fitted odds | Fitted probability |
|---:|---:|---:|
| 0 | $1/4$ | $(1/4)/(5/4)=1/5$ |
| 1 | $2/4=1/2$ | $(1/2)/(3/2)=1/3$ |
| 2 | $4/4=1$ | $1/2$ |

**Step 3. Compare the changes.** The first increase in probability is $1/3-1/5=(5-3)/15=2/15$. The second is $1/2-1/3=(3-2)/6=1/6$. Multiplying by 100 gives **13.33** and **16.67 percentage points**, respectively.

The same odds multiplier produces different changes in probability because the denominator $1+o$ changes too. These are comparisons across the model's inputs. They do not establish that inducing extra visits would make a reader more likely to save an article.

<!-- page -->

### Solution 3 · Find the prediction that changes the ranking

**3. Compare confidence.** A threshold uses only the side of 0.5 on which a probability falls. Log loss also accounts for how much probability the model placed on the observed outcome.

**Step 1. Apply the threshold.** Both models predict 1 on messages 1 and 2 and 0 on messages 3 and 4. The observed labels are $1,1,1,0$. Each model gets **three out of four** correct, or 75%. Both miss message 3.

**Step 2. Find the probability assigned to each actual label.** When the observed label is 1, use $p$. For a label of 0, use $1-p$. For example, on message 4 model A puts $1-0.4=0.6$ on the observed outcome. Let $q_i$ be the probability assigned to the actual label on message $i$.

| Model | $q_1$ | $q_2$ | $q_3$ | $q_4$ |
|:---|---:|---:|---:|---:|
| A | 0.6 | 0.6 | 0.4 | 0.6 |
| B | 0.9 | 0.9 | 0.1 | 0.9 |

**Step 3. Average the negative logarithms.** Each example contributes $-\ln q_i$. Each model assigns the same probability to all three correct outcomes, so we can collect those terms.

$$
\begin{aligned}
L_A&=\frac{-3\ln(0.6)-\ln(0.4)}4\\
&\approx\frac{3(0.510826)+0.916291}{4}\approx0.61219,\\
L_B&=\frac{-3\ln(0.9)-\ln(0.1)}4\\
&\approx\frac{3(0.105361)+2.302585}{4}\approx0.65467.
\end{aligned}
$$

**Step 4. Account for the difference.** Across the three correct predictions, B reduces total loss by about $3(0.510826-0.105361)=1.216395$. On message 3, B increases loss by about $2.302585-0.916291=1.386294$. This more than cancels B's advantage.

On these four messages **A has the lower mean log loss**. A gave the missed label a probability of 0.4, four times B's 0.1. That distinction disappears once we keep only the predicted labels.

<!-- page -->

### Solution 4 · Fit on four rows and evaluate on two more

**4. Fit a line and price its errors.** Write the fitted time as $\hat t=a+bx$. The training means are $\bar x=(1+2+3+4)/4=2.5$ and $\bar t=(5+9+9+13)/4=9$.

**Step 1. Center the training data.** For each row let $u=x-\bar x$ and $v=t-\bar t$.

| $x$ | $t$ | $u$ | $v$ | $u^2$ | $uv$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | $-1.5$ | $-4$ | 2.25 | 6 |
| 2 | 9 | $-0.5$ | 0 | 0.25 | 0 |
| 3 | 9 | 0.5 | 0 | 0.25 | 0 |
| 4 | 13 | 1.5 | 4 | 2.25 | 6 |

The centered products sum to 12 and the squared input deviations sum to 5. The fitted coefficients are

$$
b=\frac{\sum uv}{\sum u^2}=\frac{12}{5}=2.4,\qquad
a=\bar t-b\bar x=9-2.4(2.5)=3.
$$

**Step 2. Find the errors.** The fitted line $3+2.4x$ gives $5.4,7.8,10.2,12.6$. Subtract these values from the observed times in order. The residuals are $-0.4,1.2,-1.2,0.4$, which sum to zero. Their squared values sum to $0.16+1.44+1.44+0.16=3.2$.

The training mean squared error is $3.2/4=0.8$ squared seconds. The Gaussian maximum likelihood estimate of the error variance is the same **0.8 squared seconds**. The likelihood rule divides by the number of training observations, four.

**Step 3. Freeze the line and evaluate it.** At five pages the prediction is $3+2.4(5)=15$. At six it is $3+2.4(6)=17.4$. The new residuals are $16-15=1$ and $17-17.4=-0.4$. The new mean squared error is

$$
\frac{1^2+(-0.4)^2}{2}=\frac{1.16}{2}=0.58\text{ squared seconds}.
$$

This is lower than 0.8. These two documents happened to fit well even beyond the training range. Two observations give little evidence about typical future errors.

<!-- page -->

### Solution 5 · Rebuild the evaluation as it would run

**5. Audit the data available at prediction time.** The unit to predict is a new ticket. Write $s$ for its opening time. Its label is 1 if escalation occurs in the next 24 hours and 0 otherwise. The prediction is made at $s$.

**Step 1. Reconstruct the input at $s$.** Imagine replaying the database up to the moment the ticket opens. Which fields exist?

| Field | When is it known? | Use at opening? |
|:---|:---|:---|
| Original opening text | At creation | Yes |
| Final message count | After the conversation ends | No |
| Final routing destination | Once routing is complete | No |

The final fields can reflect the escalation itself. For example, escalating a ticket might trigger several new messages. Including the final count would let the model take a clue from the future. This is **data leakage**, the use of information unavailable when the prediction is required. Even an impeccable test split cannot make those future fields available to a live model.

**Step 2. Examine the split.** The opening text repeats across rows of the same ticket. Suppose a ticket has three messages and each row goes independently to training with probability 0.8. All three rows go to training with probability $0.8^3=0.512$, and all go to testing with probability $0.2^3=0.008$. The probability of appearing in both is

$$
1-0.512-0.008=0.48.
$$

This extra example shows how easily a test row can have a near duplicate in training. A model could recognize the opening text and recall the label. Tickets with many messages would also receive more weight than short conversations.

**Step 3. Recreate next month's use.** Make one row per ticket using its original opening text and any other features available at creation. Pick a date marking the start of a future test month. Train only on earlier tickets whose 24-hour outcomes were already observable by that date. Learn the text representation from the training records alone.

Freeze the model before the test month. Predict once for each new ticket as it opens. Wait until the last ticket has had 24 hours of follow-up, then compute mean log loss with one contribution per ticket. The model now faces the same information limit and timing as the proposed service.

<!-- page -->

### Solution 6 · Use expected cost to choose the action

**6. Set the price of an alert.** Let $p$ be the chance of failure given the sensor reading. Failure has probability $p$ and normal operation has probability $1-p$. We can take one of two actions, alert or stay silent.

**Step 1. Average the costs for each action.** Write $C_A$ for the expected cost of an alert and $C_S$ for that of staying silent. Multiply each cost by the probability of its outcome and add.

| Action | If the machine fails | If it keeps working | Expected cost |
|:---|---:|---:|:---|
| Alert | 0 | 1 | $C_A=0p+1(1-p)=1-p$ |
| Stay silent | 3 | 0 | $C_S=3p+0(1-p)=3p$ |

Send an alert whenever $C_A\le C_S$. Substituting gives $1-p\le3p$. Add $p$ to both sides to obtain $1\le4p$, then divide by 4. The **threshold is $p=1/4$**.

**Step 2. Convert the threshold to a count.** The fitted odds are $e^{-\ln8+x\ln2}=2^x/8$. As in Solution 2, dividing odds by one plus odds gives

$$
p=\frac{2^x/8}{1+2^x/8}=\frac{2^x}{8+2^x}.
$$

Since the denominator is positive, the threshold condition becomes

$$
\frac{2^x}{8+2^x}\ge\frac14
\quad\Longleftrightarrow\quad
4(2^x)\ge8+2^x
\quad\Longleftrightarrow\quad
2^x\ge\frac83 .
$$

At $x=0,1,2$, the powers are $1,2,4$. The smallest triggering count is **two signals**.

**Step 3. Compare decisions at two signals.** At $x=2$ we get $p=4/(8+4)=1/3$. The cost rule sends an alert. The 0.5 rule stays silent. The expected costs are

$$
C_A=1-1/3=2/3,\qquad C_S=3(1/3)=1.
$$

The cost rule saves an expected $1-2/3=1/3$ unit per such decision. If the probabilities or the consequences of each action change, the team should revisit the calculation.

<!-- page -->

### Solution 7 · Follow one logistic update

**7. Move two coefficients together.** Write $p_i=\sigma(a+bx_i)$ for the predicted probability on row $i$ and $L$ for mean log loss. Let $g_a$ and $g_b$ be the derivatives of $L$ with respect to the intercept and slope. Both use the same starting coefficients.

**Step 1. Evaluate the starting model.** At $a=b=0$, every score is zero. Every probability is $1/(1+e^0)=1/2$. Each observed outcome gets probability $1/2$, giving initial mean loss $-\ln(1/2)=\ln2\approx0.69315$.

| $x_i$ | $y_i$ | $p_i-y_i$ | $x_i(p_i-y_i)$ |
|---:|---:|---:|---:|
| $-1$ | 0 | 0.5 | $-0.5$ |
| 0 | 1 | $-0.5$ | 0 |
| 1 | 0 | 0.5 | 0.5 |
| 2 | 1 | $-0.5$ | $-1$ |

**Step 2. Average the last two columns and update.** The intercept derivative averages the probability errors. The slope derivative first multiplies each error by its feature.

$$
\begin{aligned}
g_a&=(0.5-0.5+0.5-0.5)/4=0,\\
g_b&=(-0.5+0+0.5-1)/4=-1/4,\\
a_{\rm new}&=0-2(0)=0,\qquad b_{\rm new}=0-2(-1/4)=0.5.
\end{aligned}
$$

**Step 3. Recompute the probabilities and losses.** The new score is $z=0.5x$. A zero label contributes $-\ln(1-p)$ and a one contributes $-\ln p$. For example, the third row gives $p=1/(1+e^{-0.5})\approx0.62246$, so its loss is $-\ln(1-0.62246)\approx0.97408$.

| $x$ | $y$ | $z$ | New $p$ | New loss |
|---:|---:|---:|---:|---:|
| $-1$ | 0 | $-0.5$ | 0.37754 | 0.47408 |
| 0 | 1 | 0 | 0.50000 | 0.69315 |
| 1 | 0 | 0.5 | 0.62246 | 0.97408 |
| 2 | 1 | 1 | 0.73106 | 0.31326 |

Using unrounded values, the sum is about 2.45456. Divide by four to get **0.61364**, below 0.69315. The loss rose on row 3. The reductions on rows 1 and 4 together outweighed that rise. The fitted coefficients are shared by all four rows.

<!-- page -->

### Solution 8 · Solve for independent directions in a table

**8. Separate two features.** The design matrix $A$ has columns for the intercept, $u$ and $v$. Let $\beta$ be the column of coefficients $a,b,c$ and $\mathbf t$ the observed times. The least squares normal equations are $A^{\mathsf T}A\beta=A^{\mathsf T}\mathbf t$.

**Step 1. Multiply the columns.** Each entry of $A^{\mathsf T}A$ is a sum of products of two columns. Here

$$
A=\begin{pmatrix}
1&-1&-1\\
1&-1&1\\
1&1&-1\\
1&1&1
\end{pmatrix},\qquad
\mathbf t=\begin{pmatrix}8\\8\\10\\14\end{pmatrix}.
$$

Every column has four squared entries of 1. The $u$ column sums to $-1-1+1+1=0$, and $v$ sums to $-1+1-1+1=0$. Their products sum to $1-1-1+1=0$. Two columns whose corresponding products sum to zero are called **orthogonal**. All the off-diagonal entries therefore vanish.

$$
A^{\mathsf T}A=\begin{pmatrix}4&0&0\\0&4&0\\0&0&4\end{pmatrix},
\qquad
A^{\mathsf T}\mathbf t
=\begin{pmatrix}8+8+10+14\\-8-8+10+14\\-8+8-10+14\end{pmatrix}
=\begin{pmatrix}40\\8\\4\end{pmatrix}.
$$

**Step 2. Divide each equation by four.** From $4a=40$, $4b=8$, $4c=4$ we obtain **$a=10,b=2,c=1$**. At fixed $v$ the fitted difference from short to long is

$$
(10+2+v)-(10-2+v)=4\text{ seconds}.
$$

The input $u$ changes by two units. That explains why the difference is twice the coefficient.

**Step 3. Add the redundant feature.** Let $d$ multiply $r=2u$. Then

$$
a+bu+cv+dr=a+(b+2d)u+cv.
$$

The two choices $(a,b,c,d)=(10,2,1,0)$ and $(10,0,1,1)$ both give $b+2d=2$. They give the same fitted times $7,9,11,13$. Every expanded prediction can already be written using the original three columns. Thus no smaller squared error is possible. The data can determine the combination $b+2d$ while leaving the two terms individually undetermined.

<!-- page -->

### Solution 9 · Correct the odds after selective sampling

**9. Restore the original odds.** Let $Y=1$ denote escalation and $R=1$ retention. Fix an account type $x$. Write $p=\Pr(Y=1\mid x)$ for the original probability and $q=\Pr(Y=1\mid x,R=1)$ for the probability in retained records.

**Step 1. Compute the retained share.** Every escalated ticket stays. The other tickets have retention probability $1/4$. Add the probabilities of retention by the two routes.

$$
\Pr(R=1\mid x)=1\cdot p+\tfrac14(1-p).
$$

Among retained records the probability of escalation is the probability of both escalation and retention divided by the probability of retention. Use the same denominator for the other outcome.

$$
q=\frac{p}{p+(1-p)/4},\qquad
1-q=\frac{(1-p)/4}{p+(1-p)/4}.
$$

**Step 2. Divide the two fractions.** The common denominator cancels, giving $q/(1-q)=4p/(1-p)$. The original odds are a quarter of the retained odds. To get each original probability, divide its odds by one plus those odds.

| Account | Retained $q$ | Retained odds | Original odds | Original $p$ |
|:-----|------:|-------:|-------:|-----------:|
| Standard | $1/2$ | 1 | $1/4$ | $(1/4)/(5/4)=1/5$ |
| Premium | $3/4$ | 3 | $3/4$ | $(3/4)/(7/4)=3/7$ |

**Step 3. Correct the coefficients.** At $x=0$ the retained log odds are $\ln1=0$. At $x=1$ they are $\ln3$, so the retained score is $x\ln3$. Taking logarithms of the odds relation gives

$$
\ln\frac{p}{1-p}=\ln\frac{q}{1-q}-\ln4=-\ln4+x\ln3.
$$

The intercept falls by $\ln4$ and the slope stays $\ln3$. The odds multiplier from selection was the same for both account types, which is why a single intercept correction works.

**Step 4. Check by simulation.** Use one NumPy generator with `default_rng(1909)`. For $p=1/5$ then $3/7$, generate 200,000 uniform draws for labels, marking a 1 below $p$. Generate another 200,000 draws and keep all ones plus zeros with a draw below 0.25. The observed retained fractions of ones were $39943/80031\approx0.4991$ and $85815/114348\approx0.7505$, close to the proposed $1/2$ and $3/4$.

<!-- page -->

### Solution 10 · Distinguish perfect labels from a finite fit

**10. Chase an unreachable optimum.** Let $p=\sigma(b)$ be the fitted probability of label 1 at $x=1$. At $x=-1$ the model uses $\sigma(-b)$. Since

$$
\sigma(-b)=\frac{1}{1+e^b}=1-\frac{e^b}{1+e^b}=1-\sigma(b),
$$

the probability of label 0 at $x=-1$ is also $p$.

**Step 1. Calculate the first loss.** All six rows receive probability $p$ on the correct label. Their mean loss is

$$
L(b)=-\frac{6\ln p}{6}
=-\ln\!\left(\frac1{1+e^{-b}}\right)=\ln(1+e^{-b}).
$$

For every finite $b$, $e^{-b}>0$, so $L(b)>\ln1=0$. Increasing $b$ strictly decreases $e^{-b}$ and hence the loss. As $b$ grows without bound, $e^{-b}$ approaches zero, so $L(b)$ approaches zero too. **No finite slope minimizes this loss.** Any positive slope gives perfect training labels with threshold 0.5, yet the probabilities can still move closer to those labels.

**Step 2. Include the two contradictions.** Each new row gets probability $1-p$ on its observed label. Using $1-p=1/(1+e^b)$, the new mean loss is

$$
L_8(b)=\frac{6\ln(1+e^{-b})+2\ln(1+e^b)}8.
$$

The first logarithm has derivative $-e^{-b}/(1+e^{-b})=-(1-p)$ and the second has derivative $e^b/(1+e^b)=p$. Hence

$$
L_8'(b)=\frac{-6(1-p)+2p}{8}=\frac{-6+8p}{8}=p-\frac34.
$$

**Step 3. Locate and verify the minimum.** The derivative vanishes when $p=3/4$. The corresponding odds are $(3/4)/(1/4)=3$. Since $\sigma(b)/(1-\sigma(b))=e^b$, the slope satisfies $e^b=3$, giving **$b=\ln3\approx1.09861$**.

The sigmoid increases with $b$, so the derivative of $L_8$ is negative below this slope and positive above it. This confirms a unique minimum. Each group now contains both labels. Sending the slope to infinity would drive the probability assigned to each contrary observation toward zero, making its log loss arbitrarily large.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Two questions about one delivery

**Start with the target.** Among trips with the same inputs, an elapsed time $T$ has mean $E[T\mid X=x]$. The label $Y=1$ for a trip over 30 minutes has mean $\Pr(T>30\mid X=x)$. An average time under 30 can coincide with a substantial risk of delay.

| Quantity | Linear regression | Logistic regression |
|:---|:---|:---|
| Output | Mean of a numerical target | Probability of label 1 |
| Prediction for one input | $a+bx$ | $\sigma(a+bx)$ |
| Meaning of $b$ | Mean change per input unit | Log odds change per unit |
| Fit by minimizing | Sum of squared residuals | Mean binary log loss |
| Likelihood model | Gaussian errors with equal variance | Independent Bernoulli given inputs |

**Fit a line.** Write $u_i=x_i-\bar x$ and $v_i=t_i-\bar t$. For nonconstant inputs and a free intercept,

$$
\hat b=\frac{\sum_i u_i v_i}{\sum_i u_i^2},\qquad
\hat a=\bar t-\hat b\bar x,\qquad
r_i=t_i-\hat a-\hat b x_i.
$$

With many features, put a column of ones in the design matrix $A$. The normal equations are $A^{\mathsf T}A\hat\beta=A^{\mathsf T}t$. Check $A^{\mathsf T}r=0$. Unique coefficients require independent columns.

**Fit a probability.** Write $z=A\theta$, $p_i=1/(1+e^{-z_i})$. A one-unit change in feature $j$ multiplies the odds by $e^{\theta_j}$ when all other columns stay fixed.

$$
L=-\frac1n\sum_i [y_i\ln p_i+(1-y_i)\ln(1-p_i)],
\qquad
\nabla L=\frac{A^{\mathsf T}(p-y)}{n}.
$$

Update $\theta$ to $\theta-\eta\nabla L$. Check the gradient, objective and possible separation. Use `np.logaddexp(0, (1-2*y)*z)` for per-row losses with signed integer or floating-point labels, as in the lab.

**Evaluate and act.** Compare RMSE and log loss against training-only constants on new examples. If correct actions cost zero, warn above $C_F/(C_F+C_M)$ for false warning cost $C_F$ and missed warning cost $C_M$. Examine forecasts near that cutoff.

<!-- page -->

### Mini project · Should this customer get a warning?

At **dispatch**, the moment a courier leaves with an order, the app displays an estimated number of minutes until delivery. The support team can also send a warning that the delivery might take more than 30 minutes. A customer sees “29 minutes.” Could sending a warning still make sense?

### Step 1. Simulate orders with two targets

Assume independent deliveries in a city. At dispatch we know the planned route distance $d$ in kilometres and a rain indicator $r$, equal to 1 if it is raining and 0 otherwise. Each integer distance from 1 through 7 is equally likely. Rain occurs independently with probability 0.25. Use this synthetic rule for elapsed time $T$ in minutes.

$$
m(d,r)=16+3d+4r,\qquad T=m(d,r)+U.
$$

The unpredictable part $U$ is independent of the inputs and uniform from $-10$ to $10$ minutes. It has mean zero by symmetry, so $m(d,r)$ is the conditional mean. Even the shortest possible trip takes at least $16+3(1)+4(0)-10=9$ minutes. The second target is $Y=1$ when $T>30$ and $Y=0$ otherwise. A delivery at exactly 30 minutes is on time.

```python
import warnings
import numpy as np
from sklearn.linear_model import (
    LinearRegression, LogisticRegression
)

def dispatches(seed, n):
    rng = np.random.default_rng(seed)
    km = rng.integers(1, 8, size=n)
    rain = rng.binomial(1, 0.25, size=n)
    typical = 16 + 3*km + 4*rain
    minutes = typical + rng.uniform(-10, 10, size=n)
    return np.column_stack([km, rain]), minutes

route_x, route_t = dispatches(1901, 8400)
route_y = (route_t > 30).astype(int)
```

The upper bound 8 in `integers` is excluded. The two columns of `route_x` hold distance and rain in that order. Keep the simulator's formula for an independent check later. Train the models using only the two input columns and the observed targets.

<!-- page -->

### Step 2. Decide what counts as success before fitting

Reserve the last 2,800 orders for a final comparison. The first 5,600 form the training set. Use the **same split** for both models so we can compare the decisions on each order. Both samples here follow the same distribution. For a real service, use a time boundary and make sure every training outcome was known by that boundary.

Compare two learned models with **baselines**, simple predictions made without the features. Use the training mean for minutes and the training fraction late for probability. These are the fitted constant predictions under squared loss and binary log loss respectively.

```python
route_cut = 5600
dispatch_train = route_x[:route_cut]
dispatch_test = route_x[route_cut:]
time_train, time_test = route_t[:route_cut], route_t[route_cut:]
late_train, late_test = route_y[:route_cut], route_y[route_cut:]

base_time = time_train.mean()
base_risk = late_train.mean()
print(dispatch_train.shape, dispatch_test.shape)
print("Baseline", base_time, late_train.sum(), base_risk)
```

The training and test input shapes are `(5600, 2)` and `(2800, 2)`. The constant time prediction is 29.0665 minutes. Of the training deliveries, 2,535 arrived late. Our probability baseline is therefore $2535/5600\approx0.45268$.

### Record the evaluation plan

| Question | Planned comparison |
|:---|:---|
| How close are the time estimates? | Compare root mean squared error in minutes. |
| How good are the probabilities? | Compare mean log loss on the late labels. |
| When should we warn customers? | Compare the predicted mean against 30 minutes and the predicted risk against 20%. Also try warning everyone and warning nobody. |

We assign one cost unit to an unnecessary warning and four to an unwarned late delivery. Correct decisions cost zero. Step 7 derives the 20% threshold. Assume a warning changes neither the delivery time nor its recording.

**Check for leakage.** Actual route length and rain at arrival might help explain the outcome. Neither is available when the courier leaves. Exclude them. Keep the test set out of model fitting and threshold selection.

<!-- page -->

### Step 3. Fit both models and check a single order

Use linear regression for elapsed time and logistic regression for the probability of exceeding 30 minutes. Both routines include an intercept. Here `C=np.inf` requests the logistic fit without a penalty on the coefficients. The local filter handles a redundant message about this setting in scikit-learn 1.8.0. Warnings about convergence remain visible.

```python
clock_fit = LinearRegression().fit(dispatch_train, time_train)
risk_fit = LogisticRegression(C=np.inf, tol=1e-10, max_iter=500)
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message="Setting penalty=None will ignore the C",
        category=UserWarning
    )
    risk_fit.fit(dispatch_train, late_train)
print("Time", clock_fit.intercept_, clock_fit.coef_)
print("Risk", risk_fit.intercept_, risk_fit.coef_)
print("Classes", risk_fit.classes_)

dispatch_cases = np.array([[3, 0], [3, 1], [5, 0]])
print("Minutes", clock_fit.predict(dispatch_cases))
print("Risk", risk_fit.predict_proba(dispatch_cases)[:, 1])
```

The printed class order is $[0,1]$, so column index 1 gives the probability of a late delivery. Write $\hat m$ for predicted minutes, $z$ for the fitted logistic score and $\hat p$ for the fitted probability. Rounding coefficients gives

$$
\begin{aligned}
\hat m &=15.8743+3.0376d+3.8747r,\\
z&=-3.9293+0.8268d+1.1512r,\qquad
\hat p=\frac{1}{1+e^{-z}}.
\end{aligned}
$$

For a rainy 3 km trip the predicted time is $15.8743+3(3.0376)+3.8747\approx28.86$ minutes. The score is $-3.9293+3(0.8268)+1.1512=-0.2977$. Hence $\hat p\approx1/(1+e^{0.2977})\approx0.426$.

| Planned route | Predicted minutes | Predicted risk | Warn above 20%? |
|:---|---:|---:|:---|
| 3 km, dry | 24.99 | 19.02% | No |
| 3 km, rain | 28.86 | 42.61% | Yes |
| 5 km, dry | 31.06 | 55.10% | Yes |

The rainy 3 km trip answers our opening question. A forecast just under 30 minutes can still carry a substantial chance of arriving late.

<!-- page -->

### Step 4. Score the predictions on unseen orders

For $n$ test orders, let $t_i$ and $\hat m_i$ be observed and predicted minutes for order $i$. The **root mean squared error** (RMSE) is the square root of the average squared prediction error. The square root puts the answer back in minutes.

$$
\operatorname{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^n(t_i-\hat m_i)^2}.
$$

Let $y_i$ be the actual late label. With probabilities $0<\hat p_i<1$ and natural logarithms, the mean log loss is

$$
-\frac1n\sum_{i=1}^n
\left[y_i\ln\hat p_i+(1-y_i)\ln(1-\hat p_i)\right].
$$

```python
def dispatch_scores(t, y, minutes, risk):
    rmse = np.sqrt(np.mean((t - minutes)**2))
    loss = -np.mean(y*np.log(risk) + (1-y)*np.log1p(-risk))
    return rmse, loss

time_hat = clock_fit.predict(dispatch_test)
late_hat = risk_fit.predict_proba(dispatch_test)[:, 1]
print("Baseline", dispatch_scores(
    time_test, late_test, base_time, base_risk
))
print("Fitted", dispatch_scores(
    time_test, late_test, time_hat, late_hat
))
```

The function `np.log1p(x)` computes $\ln(1+x)$ accurately even for small $x$. Here the probabilities range from about 0.043 to 0.953, safely away from 0 and 1. For extreme fitted scores use the stable score-based loss from Section 7.

| Predictions | RMSE in minutes | Mean log loss |
|:---|---:|---:|
| Constant from training | 8.6015 | 0.6868 |
| Fitted from distance and rain | 5.8323 | 0.4779 |

Both scores favor the fitted models because smaller losses are better. The RMSE drops by $8.6015-5.8323\approx2.77$ minutes. This is a reduction in a prediction error measure. The couriers have not become faster.

**Interpret the two columns separately.** Log loss evaluates a probability, RMSE a time. Their numerical sizes cannot tell us which task we solved better.

<!-- page -->

### Step 5. Use the simulator to find the true risk

Let $m$ stand for the true conditional mean at a specified $d,r$. The simulator makes $T$ uniform between $m-10$ and $m+10$. Throughout a uniform interval, probability equals the relevant length divided by the total length.

- When $m\le20$, the largest time is at most 30. The probability of being late is zero.
- When $20<m<40$, the portion above 30 has length $m+10-30=m-20$. Divide by the full width $20$ to get $(m-20)/20$.
- When $m\ge40$, the smallest time is at least 30. A single point has zero probability in this continuous model, so the late probability is one.

The command `np.clip` limits the middle formula to $[0,1]$, covering all three cases. Make a list of the $7\times2=14$ possible input pairs. Use this knowledge of the simulator only for checking.

```python
def route_truth(x):
    m = 16 + 3*x[:, 0] + 4*x[:, 1]
    return m, np.clip((m-20)/20, 0, 1)

route_grid = np.array([[d, r] for r in [0, 1]
                       for d in range(1, 8)])
grid_time, grid_late = route_truth(route_grid)
grid_risk = risk_fit.predict_proba(route_grid)[:, 1]
grid_minutes = clock_fit.predict(route_grid)
print("Largest time error", abs(grid_time-grid_minutes).max())
print("Largest risk error", abs(grid_late-grid_risk).max())
```

Across the 14 pairs the largest absolute gap between predicted and true **means** is 0.2134 minutes. Individual times still vary by up to ten minutes on either side of their true mean. This explains how the test RMSE can be much larger.

The largest probability error is **5.98 percentage points**, on a dry 3 km trip. Here $m=16+3(3)=25$, so the true late risk is $(25-20)/20=0.25$. The fitted probability is 0.19016. These values lie on opposite sides of our alert threshold.

The mean is exactly linear in the inputs. The true risk has a straight segment and flat ends. A sigmoid with finite coefficients cannot reproduce probabilities exactly equal to zero or one. More observations alone cannot remove this difference in shape.

<!-- page -->

### Step 6. Compare predictions with observations by route

On real deliveries we cannot look up the true probability. Instead, group held-out orders by their inputs and compare the fitted values with the observed average duration and late fraction in each group.

```python
def dispatch_groups():
    rows = []
    for km, rain in route_grid:
        mask = (dispatch_test == [km, rain]).all(axis=1)
        rows.append([mask.sum(), time_test[mask].mean(),
                     late_test[mask].mean()])
    return np.array(rows)

dispatch_rows = dispatch_groups()
print(dispatch_rows)
```

Comparing `dispatch_test` with `[km, rain]` checks both columns of each row. The method `all(axis=1)` keeps a row only when both entries match. All 14 groups have observations in this run.

![Lines connect model predictions at the seven distances. Circles and squares show test averages in dry and rainy weather. Dotted lines mark the cutoffs for the two warning rules.](figures/ch19-project.png)

Among 312 dry 3 km trips, 77 were late. The observed fraction is $77/312\approx0.2468$. Its estimated standard error under independent sampling is $\sqrt{0.2468(1-0.2468)/312}\approx0.0244$. Even a group average has uncertainty. The smaller rainy groups have only 86 to 120 orders each.

The simulator lets us confirm the gap at 3 km. If this discovery motivated a change to a real model, we would evaluate that change on fresh data.

<!-- page -->

### Step 7. Turn a probability into an alert

Write $p$ for the chance this order will be late. A warning costs one unit only when the order is on time, so its expected cost is $1(1-p)+0p=1-p$. Silence costs four units only when late, giving $0(1-p)+4p=4p$. Choose a warning if its expected cost is smaller.

$$
1-p<4p
\quad\Longleftrightarrow\quad
1<5p
\quad\Longleftrightarrow\quad
p>0.20.
$$

At equality the costs tie. We choose silence. The true probability is hidden in practice, so apply the rule to the fitted probability. Compare the decisions on the test rows with those from the other three rules in our plan.

```python
def dispatch_cost(alert, y):
    return np.where(alert, 1-y, 4*y)

dispatch_alerts = {
    "No alerts": False,
    "All alerts": True,
    "Mean over 30": time_hat > 30,
    "Risk over 20%": late_hat > 0.20,
}
for route_rule, route_alert in dispatch_alerts.items():
    costs = dispatch_cost(route_alert, late_test)
    print(route_rule, (costs == 1).sum(), (costs == 4).sum(),
          costs.sum(), costs.mean())
```

The function returns one realized cost per order. For an alert, $1-y$ is one exactly when the order is on time. For silence, $4y$ is four exactly when late.

| Rule | False alerts | Missed late | Total cost | Cost per order |
|:---|---:|---:|---:|---:|
| Warn nobody | 0 | 1,240 | 4,960 | 1.7714 |
| Warn everyone | 1,560 | 0 | 1,560 | 0.5571 |
| Mean above 30 min | 349 | 321 | 1,633 | 0.5832 |
| Risk above 20% | 654 | 122 | 1,142 | 0.4079 |

For the probability rule, $654+4(122)=1142$. It issues more false alerts than the mean rule. It also prevents $321-122=199$ missed warnings, worth $4(199)=796$ units under these assumptions. We will check how certain this saving is.

<!-- page -->

### Step 8. Put an interval around the savings

We evaluated both rules on the same orders. Following Chapters 17 and 18, keep the comparisons paired. Let $D_i$ be the cost of the mean rule minus the cost of the probability rule on order $i$. A positive value favors the probability rule.

```python
route_saving = (dispatch_cost(time_hat > 30, late_test)
                - dispatch_cost(late_hat > 0.20, late_test))
route_se = route_saving.std(ddof=1) / np.sqrt(len(route_saving))
route_ci = route_saving.mean() + np.array([-1, 1])*1.96*route_se
print("Savings", route_saving.mean(), route_se, route_ci)
```

Both rules agree on 2,296 test orders. The probability rule sends 504 additional alerts, of which 305 are unnecessary and 199 flag a late order. For the 305 we spend one extra unit, so $D_i=-1$. For the 199 we save four units, so $D_i=4$. The remaining $D_i$ are zero.

$$
\begin{aligned}
\sum_i D_i &= 305(-1)+199(4)=491,\\
\bar D &=491/2800\approx0.17536,\\
\sum_i D_i^2&=305(1)+199(16)=3489.
\end{aligned}
$$

The sum of squared deviations from the sample mean equals $\sum_i D_i^2-n\bar D^2$. Divide by $n-1$ for the sample variance and by $n$ again for the estimated variance of the mean. Take the square root.

$$
\widehat{\operatorname{SE}}(\bar D)
=\sqrt{\frac{3489-491^2/2800}{2799(2800)}}
\approx0.02084.
$$

With many independent orders, the central limit theorem gives an approximate 95% interval of $0.17536\pm1.96(0.02084)$, about **0.135 to 0.216 cost units saved per order**.

**What does this cover?** The target is average savings on new orders from this population with the current fitted rules held fixed. A new training sample would change the rules. If several deliveries share the same storm, the order-level independence assumption could also fail.

<!-- page -->

### Step 9. Verify the savings without sampling error

Because the simulator has only 14 input pairs, we can compute the population cost of each fixed rule. For one specific dry distance, independence gives probability $(1/7)(0.75)$. For a rainy distance it gives $(1/7)(0.25)$. These 14 weights sum to one.

At each pair, charge the rule its expected cost $1-p$ if it warns and $4p$ otherwise, using the **true** chance $p$ at that pair. Multiply each cost by its weight and sum. We compare two fitted rules with the best decision possible using only distance and rain when the true probabilities are known.

```python
def route_expected(alert, p):
    return np.where(alert, 1-p, 4*p)

grid_weights = np.where(route_grid[:, 1] == 1, 0.25, 0.75) / 7
for grid_alert in [grid_minutes > 30, grid_risk > 0.20,
                   grid_late > 0.20]:
    grid_costs = route_expected(grid_alert, grid_late)
    print("Population cost", np.sum(grid_weights * grid_costs))
```

| Rule | Expected cost per order |
|:---|---:|
| Fitted mean above 30 minutes | 0.573214 |
| Fitted risk above 20% | 0.403571 |
| True risk above 20% | 0.376786 |

The true average saving of our fitted probability rule over our fitted mean rule is $0.573214-0.403571\approx0.16964$. This lies inside the interval from Step 8.

### Trace the remaining cost to one route

Compare the two lists of conditions `grid_risk > 0.20` and `grid_late > 0.20`. They disagree only for dry 3 km trips. The model stays silent, at expected cost $4(0.25)=1$. The best rule warns, at expected cost $1-0.25=0.75$. Weight that difference by the frequency of those trips.

$$
\frac{0.75}{7}(1-0.75)\approx0.026786.
$$

This accounts for the entire remaining gap up to rounding. Even a modest probability error can matter when it changes the decision. We can now explain both the gain from using a probability and a specific way the fitted probability falls short.

<!-- page -->

### Step 10. Change the cost of a missed warning

The support team revises its estimate. A missed warning costs **two units**, and an unnecessary warning still costs one. The models predict the same quantities. Which decisions should change?

Write $c>0$ for the new cost of a miss. Compare the costs as in Step 7. Rearranging $1-p<cp$ gives $1<(1+c)p$, so warn when $p>1/(1+c)$. With $c=2$, the threshold is $1/3$. Use the known simulator probabilities to assess the revised rule.

```python
def dispatch_policy(miss_cost):
    cutoff = 1 / (1 + miss_cost)
    send = grid_risk > cutoff
    cost = np.where(send, 1-grid_late, miss_cost*grid_late)
    return cutoff, route_grid[send], np.sum(grid_weights * cost)

print(dispatch_policy(2))
```

The function returns the threshold, all input pairs that trigger a warning and the cost per order in our synthetic population. It warns for dry routes of 4 km or longer and rainy routes of 3 km or longer. Compared with the original rule, it drops the warning for the rainy 2 km route. Its expected cost under the **new** costs is about 0.31429 units per order.

### Your turn

Write a one-paragraph dispatch policy for a team that values a missed warning at **three units**. Predict which trips trigger a warning before running `dispatch_policy(3)`. Report the threshold, dry and rainy distances, and the expected cost. Name one thing you would check before using it outside the simulator.

**Check your answer.** The threshold is $1/(1+3)=0.25$. The fitted risk for rainy 2 km trips is about 0.2452, just below this cutoff. The selected routes are the same as for a miss cost of two, but the higher cost raises the expected loss to about 0.36786 units per order.

> **Recommendation for the original plan.** Display the fitted time. Use the 20% risk rule for a trial of warnings under the assumed four-to-one costs. First verify prediction quality, customer preferences and real costs on recent traffic. If sending a warning changes customer behavior, use a randomized comparison to measure the consequences.

**Next chapter.** Why does assigning a low probability to an event that happens carry such a large log loss? Chapter 20 develops entropy, cross-entropy, divergence and mutual information.
