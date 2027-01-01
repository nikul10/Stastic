# Chapter 9 · Uniform, Gaussian, exponential and Poisson distributions

## 1. Why it matters in AI

A camera is pointed at a handwritten digit in a dim room. For one tiny square of the image, called a **pixel**, the detector records an average of two light particles per second. A particle of light is called a **photon**. We open the shutter for half a second. This interval during which the camera collects light is the **exposure**.

That gives one detected photon on average. **How often will the pixel record no photons at all?** Even a perfectly working camera can come back empty. If that happens along a thin pencil stroke, a program reading the image may see a different digit.

Four questions about this one experiment lead to four probability models.

| What will we record? | What kind of answer do we expect? |
|:--|:--|
| The time of the only arrival in an exposure | A point in a fixed interval |
| The error added when the camera reads a pixel | A measurement above or below zero |
| The wait until the next detected photon | A nonnegative duration |
| The number detected while the shutter is open | A nonnegative integer |

Changing the exposure length changes how many photons we expect. Changing the electronics can change the measurement error even when the light stays the same.

### A real example from computational photography

In [Learning to See in the Dark](https://openaccess.thecvf.com/content_cvpr_2018/html/Chen_Learning_to_See_CVPR_2018_paper.html), Chen and colleagues used pairs of short-exposure and long-exposure images to train a system to produce usable photographs in very low light. One practical challenge is how much information survives the short exposure.

In our mini project we will start with real images of handwritten digits, simulate two sources of camera noise and measure how often a simple digit reader still gets the answer right. The camera and its settings are hypothetical. The experiment lets us change one setting at a time.

> **Your goal.** Choose a distribution by naming the measurement and its assumptions. Calculate probabilities, means and variances. Generate samples from evenly distributed random numbers and compare what you observe with the predictions.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Counts, measurements and units

A **random variable** is a rule that assigns a number to the outcome of an experiment. A **distribution** describes how its probability is allocated. The symbol $\sim$ means “has the distribution.” We use a capital letter like $X$ for the variable and a lowercase letter like $x$ for a possible value.

A **discrete** variable places all its probability on a finite or countably infinite list of values, one we can number in order. Its **probability mass function** (PMF) gives $P(X=k)$, the probability of exactly $k$. For a nonnegative integer $k$, write $k!=1\cdot2\cdots k$ when $k>0$ and $0!=1$. This is the factorial from Chapter 2.

A variable with a **probability density function** (PDF) has probabilities given by areas. For a density $f$ and endpoints $a<b$,

$$
P(a<X\le b)=\int_a^b f(x)\,dx.
$$

Chapter 6 built this integral by adding the areas of narrow rectangles. The $dx$ names the horizontal variable. For a density, one exact point has zero area. Its height has units such as probability per second.

The **cumulative distribution function** (CDF) is $F(x)=P(X\le x)$. The **survival function** is $S(x)=P(X>x)=1-F(x)$. These work for counts and measurements alike.

### Averages and spread

Expectation $E[X]$ is the probability-weighted mean. To average a function $g(X)$ of a continuous measurement, multiply $g(x)$ by the density and integrate over all possible values. For a count, multiply each $g(k)$ by its mass and add. We will use

$$
\operatorname{Var}(X)=E[X^2]-(E[X])^2,\qquad
\operatorname{SD}(X)=\sqrt{\operatorname{Var}(X)}.
$$

The variance measures average squared distance from the mean. The standard deviation (SD) returns to the original units. Adding a fixed amount shifts the mean. Multiplying by $c$ multiplies the variance by $c^2$.

**Keep a rate separate from a count.** A **rate** is an average number per unit of time. A rate of two photons per second over half a second gives $(2\text{ per second})(0.5\text{ seconds})=1$ expected photon. The time units cancel.

<!-- page -->

### 2.2 Calculus toolkit · Slopes and areas

We need a few tools to calculate areas under curved densities. For a function $g$, the average slope between $x$ and $x+h$ is the change in height divided by the change in horizontal position. Its **derivative** $g'(x)$ is the limiting slope as the nonzero step $h$ approaches zero.

$$
g'(x)=\lim_{h\to0}\frac{g(x+h)-g(x)}h.
$$

A **limit** describes the number we can approach as closely as we like. A function is **continuous** at a point when its nearby values approach the value there.

**Rule 1. Slopes add and scale.** A constant has zero change, so its derivative is zero. A line $g(x)=cx+d$ changes by $ch$ over a step of size $h$, giving slope $c$. Adding functions adds their changes, and multiplying by a fixed number multiplies the change by that number. The same rules hold after taking limits.

**Rule 2. Differentiate a power.** For a positive integer $r$, expand $(x+h)^r$ by multiplying the $r$ factors. The term with no $h$ is $x^r$. The terms with exactly one $h$ give $r x^{r-1}h$, because any one factor can supply the $h$. Every other term contains at least $h^2$. Thus

$$
\frac{(x+h)^r-x^r}{h}
=r x^{r-1}+\text{terms containing at least one }h.
$$

The remaining terms approach zero with $h$. The derivative of $x^r$ is therefore $r x^{r-1}$. For example, the derivative of $x^3/3$ is $3x^2/3=x^2$.

**Rule 3. Recover an area from a derivative.** For a continuous $g$, let $A(x)=\int_a^x g(u)\,du$. A change in $A$ over a small strip divided by the strip's width gives the average height. As the width shrinks, this approaches $g(x)$. Thus $A'(x)=g(x)$.

A function $G$ with $G'=g$ is an **antiderivative** of $g$. Since $G$ and $A$ have the same slope everywhere on the interval, their difference is constant. At $a$, $A(a)=0$, so that constant is $G(a)$. This gives the **fundamental theorem of calculus** in the form we need.

$$
\int_a^b g(x)\,dx=G(b)-G(a)=[G(x)]_a^b.
$$

<!-- page -->

### 2.3 Products and functions inside functions

**The product rule.** Suppose $u$ and $v$ both change with $x$. Let $\Delta u=u(x+h)-u(x)$ and $\Delta v=v(x+h)-v(x)$. For brevity write $u=u(x)$ and $v=v(x)$. The product changes by

$$
(u+\Delta u)(v+\Delta v)-uv
=u\Delta v+v\Delta u+\Delta u\Delta v.
$$

Divide by $h$. The first two terms become $u(\Delta v/h)$ and $v(\Delta u/h)$. The last becomes $(\Delta u/h)\Delta v$. If the derivatives exist, $\Delta u/h$ approaches $u'$ while $\Delta v$ approaches zero. The last product therefore vanishes. We get

$$
(uv)'=u v'+v u'.
$$

For example, $(x\cdot x^2)'=x(2x)+x^2(1)=3x^2$.

**The chain rule.** A **composition** is a function applied to the output of another function. In $g(u(x))$, the inner function is $u$ and the outer function is $g$. A small change in $x$ makes a change $\Delta u$ in the inner value and a change $\Delta g$ in the final output. For $\Delta u\ne0$,

$$
\frac{\Delta g}{h}
=\frac{\Delta g}{\Delta u}\frac{\Delta u}{h}.
$$

The first factor tends to $g'(u(x))$ and the second tends to $u'(x)$. If the inner change is zero, the outer change is zero too. We can use $g'(u(x))$ for the first factor on those steps without changing the product. Taking the limit gives

$$
\frac{d}{dx}g(u(x))=g'(u(x))u'(x).
$$

Here $d/dx$ means “take the derivative with respect to $x$.” For $g(u)=u^2$ and $u(x)=3x+1$, the answer is $2(3x+1)\cdot3$.

> **Check an area.** The function $(3x+1)^3/9$ has derivative $3(3x+1)^2(3)/9=(3x+1)^2$. Thus the area under $(3x+1)^2$ from 0 to 1 is $(4^3-1^3)/9=63/9=7$.

<!-- page -->

### 2.4 Natural logarithms and exponentials

For $x>0$ define the **natural logarithm**, written $\ln x$, as the signed area under $1/u$ between 1 and $x$.

$$
\ln x=\int_1^x \frac1u\,du.
$$

For $x<1$ the limits run backward, giving the negative of the area from $x$ to 1. The area is zero at 1. The fundamental theorem gives $(\ln x)'=1/x>0$, so the function increases.

**Why multiplication becomes addition.** For positive $a,b$, split the area from 1 to $ab$ at $a$. In the second part write $u=av$. A strip of width $dv$ becomes $du=a\,dv$. The height becomes $1/(av)$, so multiplying height by width cancels the factor $a$. The endpoints $a,ab$ become $1,b$.

$$
\begin{aligned}
\ln(ab)&=\int_1^a\frac{du}{u}+\int_a^{ab}\frac{du}{u}\\
&=\ln a+\int_1^b\frac{a\,dv}{av}=\ln a+\ln b.
\end{aligned}
$$

Repeating the rule gives $\ln(2^n)=n\ln2$ for positive integers $n$. These values grow without bound. Since $\ln x+\ln(1/x)=\ln1=0$, logarithms also extend without bound in the negative direction.

**Undo the logarithm.** Every real number $y$ has exactly one positive $x$ with $\ln x=y$. Write $x=\exp(y)=e^y$. This is the **exponential function**. The constant $e=\exp(1)$ is about 2.71828. The inverse relationships are $\ln(e^y)=y$ and $e^{\ln x}=x$.

| Exponential rule | Reason |
|:--|:--|
| $e^0=1$ | $\ln1=0$ |
| $e^{a+b}=e^ae^b$ | The log of the product is $a+b$. |
| $e^{-a}=1/e^a$ | Multiplying by $e^a$ gives $e^0=1$. |

We can now find an unknown exponent. If $e^{-2t}=0.1$, take the natural log of both sides. Then $-2t=\ln(0.1)=-\ln10$, so $t=\ln10/2\approx1.1513$.

<!-- page -->

### 2.5 The slope of an exponential

The inverse relationship also gives us the slope of the exponential without memorizing a new table of derivatives.

**Step 1. Reverse a slope.** Let $v=e^x$. Increasing the input $x$ by $h$ changes $v$ by $\Delta v=e^{x+h}-e^x$. The logarithm reverses this change, so

$$
\ln(v+\Delta v)-\ln v=(x+h)-x=h.
$$

For $h\ne0$ we have $\Delta v\ne0$. Divide and invert.

$$
\frac{\Delta v}{h}
=\frac{1}{\big(\ln(v+\Delta v)-\ln v\big)/\Delta v}.
$$

As $h$ approaches zero, $\Delta v$ approaches zero. The denominator tends to the log's derivative $1/v$. Thus the slope is $1/(1/v)=v=e^x$. The exponential is its own derivative.

**Step 2. Allow an inner function.** The chain rule now gives

$$
\frac{d}{dx} e^{u(x)}=e^{u(x)}u'(x).
$$

For example, if $u(x)=-2x$, the derivative is $-2e^{-2x}$. To integrate $e^{-2x}$, multiply by $-1/2$ to cancel that $-2$ in the derivative.

$$
\int_0^1 e^{-2x}\,dx
=\left[-\frac12e^{-2x}\right]_0^1
=-\frac12e^{-2}+\frac12=\frac{1-e^{-2}}2.
$$

**Step 3. Extend an endpoint.** An integral up to infinity means the limit of integrals up to a finite bound $b$ as $b$ increases without bound. For a constant $c>0$, $e^{-cb}=1/e^{cb}$ tends to zero. Thus

$$
\begin{aligned}
\int_0^\infty e^{-cx}\,dx
&=\lim_{b\to\infty}\left[-\frac{e^{-cx}}c\right]_0^b\\
&=\lim_{b\to\infty}\frac{1-e^{-cb}}c=\frac1c.
\end{aligned}
$$

These rules will let us turn areas into waiting probabilities and prove the mean and variance formulas.

<!-- page -->

## 3. Intuition · One clock, two questions

Imagine standing beside a turnstile with a stopwatch and a click counter. You start both at zero. Stop the watch when the first person walks through. Keep clicking until two minutes have passed. One instrument gives a duration. The other gives a whole number.

Now replace people with detected photons and minutes with seconds. A **time window** is the interval in which we count. The notation $(0,2]$ includes times after zero up to and including two. This convention gives a photon at a boundary to exactly one of two neighboring windows.

![Read across the same record with a stopwatch and a counter. The last two photons arrive after the window closes.](figures/ch09-timeline.svg)

On this run the wait is 0.3 seconds and the count is three. The second gap is $0.8-0.3=0.5$ seconds. The third gap is $1.6-0.8=0.8$ seconds. We can reconstruct the arrival times by adding the gaps.

Imagine erasing all the dots in the shaded region. The following two statements would then describe exactly the same event.

- The first wait exceeds two seconds.
- The counter still reads zero at two seconds.

This equivalence holds for **any** arrival pattern. To calculate how likely it is, we need a model. We will use an **exponential distribution** for each gap and show how it leads to a **Poisson distribution** for the count when the gaps are independent and have the same rate. Independence here means that knowing earlier gaps leaves the distribution of the next one unchanged.

> A stream of people leaving a train in groups would be a poor fit. The first person through the turnstile gives information about how soon others might follow.

<!-- page -->

### Three ways to place probability on a line

Imagine spreading a cup of fine sand along a ruler. The amount between two marks represents the probability of landing there. The height of the pile tells us how concentrated the sand is near each mark.

![Density shapes for three measurements. The bell continues past both edges and the waiting curve continues to the right. Each full curve has total area one.](figures/ch09-densities.svg)

**A random position.** Spread the sand evenly over two units. Every strip of width 0.2 inside that interval gets one tenth of the sand. This is a **uniform distribution**. It describes when the photon arrived if we know exactly one arrived in a steady two-second exposure under our model.

**A signed measurement error.** Build a mound centered on zero. Small positive and negative errors get similar weight. Large errors are much less frequent. A particular symmetric bell called the **Gaussian distribution** can approximate some errors introduced when reading out a sensor.

**A waiting time.** Place the most sand near zero, then progressively less to the right. A first arrival in the tenth second requires nine empty seconds first. This helps explain the declining exponential density even when the light is steady.

The Poisson count needs a different picture. Put separate piles at $0,1,2,\ldots$ and give each pile its own probability. There is no pile at 2.5 photons.

<!-- page -->

## 4. Formal definitions and assumptions

### 4.1 Continuous uniform · A position in an interval

A **parameter** is a fixed number that selects a particular distribution from a family. The **support** here means the range where values can occur, including its limiting endpoints. Choose finite real endpoints $a<b$. Set $w=b-a$, the width. The continuous uniform distribution $X\sim\mathrm{Uniform}(a,b)$ has density

$$
f_X(x)=
\begin{cases}
1/w & a\le x\le b,\\
0 & \text{otherwise}.
\end{cases}
$$

The subscript $X$ tells us which variable the density belongs to. Every interval of the same width fully inside $[a,b]$ has the same probability. We assume no special locations inside that range and no possible values outside it.

Changing the density at a single endpoint leaves all areas unchanged. A computer often samples from $[0,1)$, which includes zero and excludes one. In the continuous model, both endpoints individually have probability zero.

### Two meanings of “choose at random”

A program can rotate a picture through any angle between $-2$ and $2$ degrees. If it samples a continuous uniform angle, the density is $1/4$ per degree. The event of an angle between $-0.5$ and $0.5$ has width one degree. Its probability is $1\cdot(1/4)=1/4$. An angle of exactly zero has probability zero.

A second program chooses equally from $-2,-1,0,1,2$ degrees. This is a **discrete uniform** choice. Each of five options has mass $1/5$. The interval $[-0.5,0.5]$ now contains only the zero option, so its probability is $1/5$.

| What is known? | What still needs checking? |
|:--|:--|
| The minimum and maximum | Whether equal widths receive equal probability |
| The angle is stored as an integer | Whether it was drawn as an integer or rounded afterward |

Rounding a continuous uniform angle to the nearest degree gives each endpoint only half a degree of input. It therefore produces a third distribution.

<!-- page -->

### 4.2 Gaussian · A bell with a center and a scale

The **Gaussian**, also called the **normal distribution**, has two parameters. The real number $\mu$ (mu) is its mean. The positive number $\sigma$ (sigma) is its standard deviation. We write $X\sim N(\mu,\sigma^2)$, putting the **variance** in the second position. For every real $x$ the density is

$$
f_X(x)=\frac{1}{\sigma\sqrt{2\pi}}
\exp\!\left[-\frac12\left(\frac{x-\mu}{\sigma}\right)^2\right].
$$

Here $\pi\approx3.14159$ is the ratio of a circle's circumference to its diameter. Section 5 shows why a circle enters the calculation.

Read the density from the inside out.

1. Subtract the center. $x-\mu$ gives the signed displacement.
2. Divide by the SD. The **standardized value** $z=(x-\mu)/\sigma$ counts how many standard deviations separate the value from the center. It has no units.
3. Square $z$ and multiply by $-1/2$. Opposite displacements now have the same exponent. The exponential gives a maximum of one at $z=0$.
4. Multiply by $1/(\sigma\sqrt{2\pi})$ so the entire area is one.

For $Z\sim N(0,1)$, the **standard normal**, we use a lowercase Greek letter phi for its density and an uppercase Phi for its CDF.

$$
\phi(z)=\frac{e^{-z^2/2}}{\sqrt{2\pi}},\qquad
\Phi(z)=P(Z\le z)=\int_{-\infty}^z\phi(u)\,du.
$$

The lower limit means we extend the left endpoint indefinitely. The **tails** are the far ends of the distribution. A Gaussian has positive density however far we go in either direction.

**Model check.** A signed reading error can be negative. A raw photon count cannot. Symmetry alone also leaves many possible shapes. Check the predicted frequency of large errors against data before relying on a Gaussian approximation.

<!-- page -->

### 4.3 Exponential · Time to the next event

Choose a rate $\lambda>0$ (lambda), measured in events per unit of time. A duration $T\sim\mathrm{Exponential}(\lambda)$ has density

$$
f_T(t)=
\begin{cases}
\lambda e^{-\lambda t} & t\ge0,\\
0 & t<0.
\end{cases}
$$

Here $t$ is the possible elapsed time, measured in the time unit used by the rate. For example, at $\lambda=3$ per minute, a wait of 20 seconds corresponds to $t=20/60=1/3$ minute. The product $\lambda t=1$ is a pure number. The density at that time is $3e^{-1}$ per minute.

**What stays constant?** Suppose we know the event has not happened yet. Under this model the chance of an arrival in the next second is the same after one second of waiting as after twenty. We will prove this **memoryless property**. It is a strong assumption about the mechanism that ends the wait.

**What changes?** The unconditional chance that the *first* arrival is in a given one-second interval decreases as we move that interval later. There is less chance of still waiting when the interval begins.

### Turning a sequence of waits into a stream

A **Poisson process with constant rate** $\lambda$ can be built as follows.

1. Start at time zero with no events counted.
2. Draw a wait $T_1$ from the exponential distribution above. The first event occurs at $T_1$.
3. Draw a new wait $T_2$ using the same rate, independently of the first. The second event occurs at $T_1+T_2$.
4. Continue indefinitely. Each new wait is independent of the whole previous sequence. Knowing any previous waits leaves its distribution unchanged.

This model allows very short gaps but gives zero probability to simultaneous arrivals. A detector that shuts off briefly after each detection would violate the model, as would a source whose intensity changes during the exposure.

<!-- page -->

### 4.4 Poisson · A count in a window

For a fixed positive number $m$, the Poisson distribution $K\sim\mathrm{Poisson}(m)$ assigns the following masses to whole numbers $k$.

$$
p_k=P(K=k)=e^{-m}\frac{m^k}{k!},
\qquad k=0,1,2,\ldots
$$

All other values have probability zero. The parameter $m$ is the expected count. We include $m=0$ by giving zero the entire probability in that case. This handles a closed shutter or a pixel with zero expected signal.

For a nonnegative integer $q$, the CDF at $q$ adds all masses through $q$.

$$
P(K\le q)=\sum_{k=0}^{q}p_k,\qquad
P(K\ge q+1)=1-\sum_{k=0}^{q}p_k.
$$

The symbol $\sum$ means we add one term for each integer index between its lower and upper limits. For a cutoff like 2.8, the count cannot take fractional steps, so $P(K\le2.8)=P(K\le2)$.

### Which number goes into the formula?

Write $N(t)$ for the number of events in $(0,t]$ in our Poisson process. The letter $N$ followed by one time here denotes a counter. We reserve $N(\mu,\sigma^2)$ with two parameters for a Gaussian distribution. We will prove

$$
N(t)\sim\mathrm{Poisson}(m),\qquad m=\lambda t.
$$

A Poisson model for **one** count specifies its probabilities. The process also says how counts in different time intervals relate. For example, it gives independent counts in windows that do not overlap.

> **The opening exposure.** At two photons per second for half a second, $m=2(0.5)=1$. The probability of an empty pixel is $p_0=e^{-1}1^0/0!=e^{-1}\approx0.3679$. Roughly 37 out of every 100 such exposures have no detected photon at this pixel. Some others record more than one.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 The uniform rectangle

**Step 1. Set the height.** A constant height $h$ on $[a,b]$ makes a rectangle of area $(b-a)h$. The total probability must be one. Solving $(b-a)h=1$ gives $h=1/(b-a)$. We call the step of setting the total to one **normalization**.

**Step 2. Accumulate area.** To the left of $a$ there is no area. Inside the interval, the rectangle to the left of $x$ has width $x-a$ and height $1/(b-a)$. At and beyond $b$ the rectangle is complete. Thus

$$
F_X(x)=
\begin{cases}
0 & x<a,\\
(x-a)/(b-a) & a\le x\le b,\\
1 & x>b.
\end{cases}
$$

For any $c<d$, subtract $F_X(c)$ from $F_X(d)$ to leave the area between them. Suppose $X$ is uniform on $[2,6]$ and we want $P(1<X\le3)$. Only one unit of the requested two lies inside the support. Using the correct branches gives

$$
F_X(3)-F_X(1)=\frac{3-2}{6-2}-0=\frac14.
$$

**Step 3. Build a generator.** Suppose all our computer supplies is a variable $U$ uniform on $[0,1]$. Its CDF is $F_U(u)=u$ for $0\le u\le1$. Stretch by the target width $w=b-a$ and shift by $a$. For $a\le x\le b$,

$$
\begin{aligned}
P(a+wU\le x)
&=P(wU\le x-a)\\
&=P\!\left(U\le\frac{x-a}{w}\right)\\
&=\frac{x-a}{w}.
\end{aligned}
$$

Dividing by positive $w$ preserves the inequality. The generated values are all between $a$ and $b$, so the outer branches agree too. Matching the entire CDF proves that $a+wU$ has the desired distribution.

<!-- page -->

### 5.2 Uniform mean, variance and quantiles

The **first moment** of a variable is its mean. The **second raw moment** is the mean of its square. For $U$ uniform on $[0,1]$ the density in this interval is one. Use the power rule in reverse for each integral.

$$
\begin{aligned}
E[U]&=\int_0^1 u\cdot1\,du
=\left[\frac{u^2}{2}\right]_0^1=\frac12,\\
E[U^2]&=\int_0^1 u^2\cdot1\,du
=\left[\frac{u^3}{3}\right]_0^1=\frac13,\\
\operatorname{Var}(U)&=\frac13-\left(\frac12\right)^2
=\frac4{12}-\frac3{12}=\frac1{12}.
\end{aligned}
$$

For $X=a+wU$, the rules for shifting and scaling from Chapter 7 give

$$
\begin{aligned}
E[X]&=a+wE[U]=a+\frac{b-a}{2}
=\frac{2a+b-a}{2}=\frac{a+b}{2},\\
\operatorname{Var}(X)&=w^2\operatorname{Var}(U)
=\frac{(b-a)^2}{12},\\
\operatorname{SD}(X)&=\frac{b-a}{\sqrt{12}}.
\end{aligned}
$$

Doubling the width multiplies the variance by four. The midpoint stays fixed if we spread both ends equally.

### Run a CDF backward

For $0<p<1$, a **$p$-quantile** is the smallest cutoff $q_p$ such that $F(q_p)\ge p$. For our strictly increasing continuous CDF inside $[a,b]$, we can solve $F(q_p)=p$ directly.

$$
\frac{q_p-a}{b-a}=p
\quad\Longrightarrow\quad q_p-a=(b-a)p
\quad\Longrightarrow\quad q_p=a+(b-a)p.
$$

This is exactly the formula from the previous page with the random draw $U$ replaced by a chosen probability $p$. For a uniform wait between 2 and 6 seconds, $q_{0.9}=2+4(0.9)=5.6$ seconds. Nine tenths of waits end by then.

**Simulation idea.** If a generator gives a random fraction of the total area, find the location that accumulates that fraction. This is called **inverse transform sampling**. We will do it next with a curved density.

<!-- page -->

### 5.3 How much waiting time remains?

Integrate the exponential density from zero to $t\ge0$. The derivative of $-e^{-\lambda s}$ is $\lambda e^{-\lambda s}$. With $s$ denoting the changing position inside the integral,

$$
\begin{aligned}
F_T(t)&=\int_0^t \lambda e^{-\lambda s}\,ds\\
&=[-e^{-\lambda s}]_0^t\\
&=-e^{-\lambda t}-(-e^0)=1-e^{-\lambda t},\\
S_T(t)&=1-F_T(t)=e^{-\lambda t}.
\end{aligned}
$$

For $t<0$, $F_T(t)=0$ and $S_T(t)=1$ because a negative wait is impossible. As $t$ grows, $e^{-\lambda t}$ tends to zero. The CDF tends to one, confirming normalization.

### Prove the memoryless property

For events $A,B$ with $P(B)>0$, the conditional probability $P(A\mid B)$ equals $P(A\cap B)/P(B)$, where $\cap$ means “both.” Let $s\ge0$ be the time already spent waiting and $t\ge0$ an additional duration. Waiting past $s+t$ already implies waiting past $s$. That makes the intersection especially simple.

$$
\begin{aligned}
P(T>s+t\mid T>s)
&=\frac{P(T>s+t,\ T>s)}{P(T>s)}\\
&=\frac{P(T>s+t)}{P(T>s)}\\
&=\frac{e^{-\lambda(s+t)}}{e^{-\lambda s}}\\
&=\frac{e^{-\lambda s}e^{-\lambda t}}{e^{-\lambda s}}
=e^{-\lambda t}=P(T>t).
\end{aligned}
$$

The denominator is positive for any finite $s$. Taking the complementary event, the chance of finishing in the next $t$ units is $1-e^{-\lambda t}$, regardless of $s$.

**Try a bounded wait instead.** If $T$ is uniform on $[0,10]$, then $P(T>2)=8/10$. Once nine seconds have passed with no event, the chance of waiting two more is zero. A fixed deadline can completely change the remaining wait.

<!-- page -->

### 5.4 Generate waits from random fractions

For $0<p<1$, find the time $t$ by which fraction $p$ of waits have ended.

$$
\begin{aligned}
1-e^{-\lambda t}&=p\\
e^{-\lambda t}&=1-p\\
-\lambda t&=\ln(1-p)\\
t&=-\frac{\ln(1-p)}{\lambda}.
\end{aligned}
$$

Because $0<1-p<1$, its logarithm is negative. The minus sign makes the duration positive. At $p=1/2$ this gives the **median**, the point with half the probability on either side.

$$
q_{0.5}=-\frac{\ln(1/2)}{\lambda}=\frac{\ln 2}{\lambda}.
$$

To simulate, replace $p$ with $U$ uniform on $[0,1)$. A draw of zero gives duration zero and a draw close to one gives a long wait. Excluding one keeps us from computing $\ln0$.

### Check the entire distribution

Set $W=-\ln(1-U)/\lambda$. For $t\ge0$, multiplying an inequality by a negative number reverses it. Exponentiation preserves order because the exponential increases. Apply these rules in sequence.

$$
\begin{aligned}
P(W\le t)
&=P(-\ln(1-U)\le\lambda t)\\
&=P(\ln(1-U)\ge-\lambda t)\\
&=P(1-U\ge e^{-\lambda t})\\
&=P(U\le1-e^{-\lambda t})\\
&=1-e^{-\lambda t}.
\end{aligned}
$$

The last line uses $F_U(u)=u$ between zero and one. For $t<0$ the probability is zero because $W\ge0$. Thus $W$ has the desired exponential CDF.

> **Hand check.** If $U=0.75$ and $\lambda=2$ per second, the simulated wait is $-\ln(0.25)/2=\ln4/2\approx0.6931$ seconds. The survival probability there is $e^{-\ln4}=1/4$. The other three quarters of the area lie to the left.

<!-- page -->

### 5.5 Exponential moments · Check the far endpoint

When computing the mean and variance we will meet products like $t^2 e^{-\lambda t}$. The square grows while the exponential shrinks. We need to know which effect wins.

**Step 1. Find lower bounds on growth.** For $x\ge0$, the function $e^x$ starts at one and increases. Since its derivative equals itself,

$$
e^x=1+\int_0^x e^u\,du.
$$

A lower bound on the height gives a lower bound on the area. First use $e^u\ge1$ for $u\ge0$. Then repeat with the new bounds.

$$
\begin{aligned}
e^x&\ge1+\int_0^x1\,du=1+x\ge x,\\
e^x&\ge1+\int_0^x u\,du=1+\frac{x^2}2\ge\frac{x^2}2,\\
e^x&\ge1+\int_0^x\frac{u^2}2\,du
=1+\frac{x^3}6\ge\frac{x^3}6.
\end{aligned}
$$

**Step 2. Put the growing quantity in the denominator.** For $t>0$, substitute $x=\lambda t$. A larger positive denominator gives a smaller fraction.

$$
\begin{aligned}
0\le t e^{-\lambda t}
&=\frac{t}{e^{\lambda t}}
\le\frac{2t}{\lambda^2 t^2}=\frac{2}{\lambda^2 t},\\
0\le t^2 e^{-\lambda t}
&=\frac{t^2}{e^{\lambda t}}
\le\frac{6t^2}{\lambda^3 t^3}=\frac{6}{\lambda^3 t}.
\end{aligned}
$$

Both right sides can be made as close to zero as we want by taking $t$ large. Both products are trapped between zero and a number approaching zero. This reasoning is called the **squeeze theorem**.

**Why this helps.** We can now evaluate antiderivatives containing a constant, a linear term and a quadratic term, all multiplied by $e^{-\lambda t}$. At the upper endpoint each of these terms tends to zero.

<!-- page -->

### 5.6 Exponential moments · Calculate the areas

**The first moment.** We need to integrate $t\lambda e^{-\lambda t}$. Differentiating $-t e^{-\lambda t}$ gives the desired term plus $-e^{-\lambda t}$. Adding $-e^{-\lambda t}/\lambda$ cancels that extra term. Check with the product rule.

$$
\begin{aligned}
\frac{d}{dt}\left[-(t+1/\lambda)e^{-\lambda t}\right]
&=-e^{-\lambda t}+(t+1/\lambda)\lambda e^{-\lambda t}\\
&=(-1+\lambda t+1)e^{-\lambda t}
=\lambda t e^{-\lambda t}.
\end{aligned}
$$

Using the endpoint result and $e^0=1$,

$$
E[T]=\int_0^\infty t\lambda e^{-\lambda t}\,dt
=\left[-(t+1/\lambda)e^{-\lambda t}\right]_0^\infty
=0-(-1/\lambda)=1/\lambda.
$$

**The second raw moment.** This time differentiating $-t^2e^{-\lambda t}$ leaves an extra $-2te^{-\lambda t}$. Multiply the first antiderivative by $2/\lambda$ to supply the missing $+2te^{-\lambda t}$. Combining them gives $-A(t)e^{-\lambda t}$, where

$$
A(t)=t^2+\frac{2t}{\lambda}+\frac{2}{\lambda^2},
\qquad A'(t)=2t+\frac{2}{\lambda}.
$$

The product rule gives the derivative explicitly.

$$
\begin{aligned}
(-A(t)e^{-\lambda t})'
&=(\lambda A(t)-A'(t))e^{-\lambda t}\\
&=(\lambda t^2+2t+2/\lambda-2t-2/\lambda)e^{-\lambda t}\\
&=\lambda t^2 e^{-\lambda t}.
\end{aligned}
$$

Therefore

$$
\begin{aligned}
E[T^2]&=\left[-A(t)e^{-\lambda t}\right]_0^\infty
=0-(-2/\lambda^2)=2/\lambda^2,\\
\operatorname{Var}(T)&=2/\lambda^2-(1/\lambda)^2=1/\lambda^2.
\end{aligned}
$$

The SD equals the mean $1/\lambda$. The mean exceeds the median $(\ln2)/\lambda$ because the long right tail pulls it upward.

<!-- page -->

### 5.7 From exponential gaps to a Poisson count

Write $p_k(t)=P(N(t)=k)$ for $t>0$. We know the time of the first arrival has density $\lambda e^{-\lambda s}$ at time $s\ge0$. Use the first arrival to divide a long counting problem into shorter ones.

**Zero arrivals.** For the count to be zero the first wait $T_1$ must last beyond $t$. The survival function immediately gives

$$
p_0(t)=P(T_1>t)=e^{-\lambda t}.
$$

**One arrival.** Imagine dividing $(0,t]$ into very short strips, each of width $\Delta s$. The chance of the first arrival in a strip starting at $s$ is approximately its density there times the width, $\lambda e^{-\lambda s}\Delta s$.

After the first arrival, the next wait is independent and has the original exponential distribution. If the arrival was at $s$, the remaining duration is $t-s$. The chance of **no more** arrivals in that duration is $p_0(t-s)=e^{-\lambda(t-s)}$. Multiply the two factors. Add over possible strips because the first arrival can belong to only one of them.

As the strips narrow, the variation within each strip shrinks. The sum becomes an integral. The changing probability of the first arrival and the changing probability of no more arrivals cancel each other's dependence on $s$.

$$
\begin{aligned}
p_1(t)
&=\int_0^t\lambda e^{-\lambda s}p_0(t-s)\,ds\\
&=\int_0^t\lambda e^{-\lambda s} e^{-\lambda(t-s)}\,ds\\
&=\int_0^t\lambda e^{-\lambda s-\lambda t+\lambda s}\,ds\\
&=\lambda e^{-\lambda t}\int_0^t1\,ds
=\lambda t e^{-\lambda t}.
\end{aligned}
$$

Notice what we multiplied. The first factor was a density and the second was a probability. Integrating over all possible first times converted their product to a probability. We never assigned a positive probability to one exact arrival time.

<!-- page -->

### 5.8 Derive every count probability

To see exactly $k\ge1$ events, we need a first event at some time $s$ and **exactly $k-1$ more** in the remaining time. The future gaps have the same independent distributions as before. Repeating the strip argument gives a **recurrence**, a rule expressing one answer in terms of an earlier answer.

$$
p_k(t)=\int_0^t\lambda e^{-\lambda s}p_{k-1}(t-s)\,ds.
$$

We can prove a formula for all counts by **induction**. Prove the starting case, then prove that each case gives the next. This works like a row of dominoes. The first falls, and each falling domino knocks over its neighbor.

**Start.** At $k=0$ we have $p_0(t)=e^{-\lambda t}=e^{-\lambda t}(\lambda t)^0/0!$ for $t>0$.

**Advance one step.** Assume the proposed formula works for $k-1$ at any positive duration. Apply it at duration $t-s$. Values at isolated endpoints have no effect on the integral.

$$
\begin{aligned}
p_k(t)
&=\int_0^t\lambda e^{-\lambda s}
 e^{-\lambda(t-s)}\frac{(\lambda(t-s))^{k-1}}{(k-1)!}\,ds\\
&=\frac{\lambda^k e^{-\lambda t}}{(k-1)!}
\int_0^t (t-s)^{k-1}\,ds.
\end{aligned}
$$

The derivative with respect to $s$ of $-(t-s)^k/k$ is $-k(t-s)^{k-1}(-1)/k=(t-s)^{k-1}$. Therefore

$$
\begin{aligned}
\int_0^t(t-s)^{k-1}\,ds
&=\left[-\frac{(t-s)^k}{k}\right]_0^t
=0-(-t^k/k)=t^k/k,\\
p_k(t)&=\frac{\lambda^k e^{-\lambda t}t^k}{k(k-1)!}
=e^{-\lambda t}\frac{(\lambda t)^k}{k!}.
\end{aligned}
$$

This completes the induction. Setting $m=\lambda t$ gives the Poisson mass formula. At $t=0$ our process starts with count zero, as required by the $m=0$ case.

<!-- page -->

### 5.9 Why these masses sum to one

Could we have infinitely many arrivals in a finite window? If so, adding the probabilities of finite counts could leave some probability unaccounted for. We can rule that out directly.

For **at least** $n$ arrivals by $t$, the sum $T_1+\cdots+T_n$ must be at most $t$. All the waits are nonnegative. Therefore every one of the first $n$ waits must itself be at most $t$. The reverse need not hold. Two waits of 0.8 seconds each fit individually inside one second but together take 1.6 seconds.

Independence lets us multiply probabilities for the individual waits.

$$
\begin{aligned}
P(N(t)\ge n)
&=P(T_1+\cdots+T_n\le t)\\
&\le P(T_1\le t,\ldots,T_n\le t)\\
&=\prod_{i=1}^{n}P(T_i\le t)=(1-e^{-\lambda t})^n.
\end{aligned}
$$

Here $\prod$ multiplies one factor for each index. For finite $t>0$, let $q=1-e^{-\lambda t}$. Then $0<q<1$. Its logarithm is negative, so $q^n=e^{n\ln q}$ tends to zero as $n$ increases. By the squeeze theorem $P(N(t)\ge n)$ also tends to zero.

The events of observing $0,1,\ldots,n-1$ arrivals are disjoint. Together they form the complement of at least $n$ arrivals. Thus

$$
\begin{aligned}
\sum_{k=0}^{n-1}p_k(t)&=1-P(N(t)\ge n),\\
\sum_{k=0}^{\infty}p_k(t)&=\lim_{n\to\infty}\sum_{k=0}^{n-1}p_k(t)=1-0=1.
\end{aligned}
$$

This proves normalization without assuming a formula for an infinite sum. In fact, multiplying the identity by $e^m$ gives one.

$$
\sum_{k=0}^{\infty}\frac{m^k}{k!}=e^m,\qquad m>0.
$$

<!-- page -->

### 5.10 Split the clock and locate a single photon

**Why disjoint windows have independent counts.** Pause at a fixed clock time $s$. Suppose we observed the whole record up to $s$. The current gap has already lasted some time $a$, measured from the most recent arrival or from zero if there has been none.

Suppose the record shows $k$ events. In our construction, the draw $T_{k+1}$ was independent of the first $k$ waits. Observing no further arrival by $s$ tells us $T_{k+1}>a$. Its remaining duration exceeds $u\ge0$ with probability

$$
P(T>a+u\mid T>a)=e^{-\lambda u}.
$$

This is the same for every possible age $a$. Later gaps are fresh independent draws. Starting from $s$, all the waits therefore have the original law, whatever the earlier record. The number of events in the next $u$ units has distribution $\mathrm{Poisson}(\lambda u)$ and is independent of the past. Repeating at each fixed boundary gives independence across disjoint windows.

**A new question.** Suppose exactly one photon arrived in $(0,t]$, with $t>0$. Call its time $A$ under this condition. For $0<s<t$, its arrival by $s$ means one count in $(0,s]$ and zero in $(s,t]$. Divide the probability of this combination by that of one count in the whole window.

$$
\begin{aligned}
P(T_1\le s\mid N(t)=1)
&=\frac{P(N(s)=1,\ N(t)-N(s)=0)}{P(N(t)=1)}\\
&=\frac{(\lambda s)e^{-\lambda s}\cdot e^{-\lambda(t-s)}}
{(\lambda t)e^{-\lambda t}}\\
&=\frac{\lambda s e^{-\lambda t}}{\lambda t e^{-\lambda t}}
=\frac{s}{t}.
\end{aligned}
$$

This is $F_A(s)=s/t$ inside the interval. The CDF is zero before the window and one at its end, so $A$ is uniform on $[0,t]$.

> **A change of information changes the answer.** Without the final count, the first wait has exponential density. Given exactly one arrival, the time of that single arrival is uniform. An early first arrival leaves a longer stretch that must stay empty.

<!-- page -->

### 5.11 Why the Poisson mean equals its variance

Let $K\sim\mathrm{Poisson}(m)$ with $m>0$ and write $p_k=P(K=k)$. For $k\ge1$, one factor cancels against the factorial.

$$
k p_k=k e^{-m}\frac{m^k}{k!}
=e^{-m}\frac{m^k}{(k-1)!}
=m e^{-m}\frac{m^{k-1}}{(k-1)!}=m p_{k-1}.
$$

Dividing by $k$ and replacing $k$ by $k+1$ gives the useful rule $p_{k+1}=mp_k/(k+1)$. For the mean, drop the zero term and relabel the summation index $j=k-1$.

$$
E[K]=\sum_{k=1}^{\infty} k p_k
=m\sum_{k=1}^{\infty}p_{k-1}
=m\sum_{j=0}^{\infty}p_j=m.
$$

For the second moment, observe that $k(k-1)=k^2-k$. For $k\ge2$ the cancellation works twice.

$$
k(k-1)p_k=(k-1)m p_{k-1}=m^2p_{k-2}.
$$

The terms with $k=0$ and $k=1$ contribute zero to the expectation of $K(K-1)$. Put $j=k-2$ for the remaining terms.

$$
\begin{aligned}
E[K(K-1)]&=\sum_{k=2}^{\infty} k(k-1)p_k
=m^2\sum_{j=0}^{\infty} p_j=m^2,\\
E[K^2]&=E[K(K-1)]+E[K]=m^2+m,\\
\operatorname{Var}(K)&=E[K^2]-(E[K])^2=m^2+m-m^2=m.
\end{aligned}
$$

When $m=0$ the count is always zero, so the mean and variance are both zero there too.

**Back to the camera.** At $m=4$, the SD is $\sqrt4=2$, half the mean. At $m=64$, the SD is 8, one eighth of the mean. The absolute fluctuation grows with light, while its size relative to the signal falls as $\sqrt m/m=1/\sqrt m$.

<!-- page -->

### 5.12 Another route · Many rare chances

Chapter 8 counted successes in a fixed number of independent trials, each with the same success probability. Suppose a scanner checks $n$ items. Each has probability $m/n$ of a rare fault, where $m>0$ is fixed and $n>m$. Here $m$ is the expected number of faults because $n(m/n)=m$.

The count $B_n$ is **binomial**. The probability of exactly $k$ faults includes a choice of which $k$ items fail, the probability of those failures and the probability that all the others pass. For a fixed nonnegative integer $k$ and $n\ge k$,

$$
P(B_n=k)=\frac{n!}{k!(n-k)!}
\left(\frac mn\right)^k\left(1-\frac mn\right)^{n-k}.
$$

**Step 1. Isolate the factors that vary with $n$.** Cancel $(n-k)!$ from $n!$. Divide each of the remaining $k$ factors by one of the $k$ copies of $n$ in $n^k$. For example, at $k=3$ this gives

$$
\frac{n(n-1)(n-2)}{n^3}
=\frac nn\frac{n-1}{n}\frac{n-2}{n}
=1\left(1-\frac1n\right)\left(1-\frac2n\right).
$$

In general, split the power $n-k$ into a power $n$ divided by a power $k$ to obtain

$$
P(B_n=k)=
\frac{m^k}{k!}
\left[\prod_{j=0}^{k-1}\left(1-\frac{j}{n}\right)\right]
\frac{(1-m/n)^n}{(1-m/n)^k}.
$$

At $k=0$ the product has no factors and equals one. For fixed $k$, each of the finitely many factors approaches one as $n$ grows. The denominator $(1-m/n)^k$ also approaches one. The remaining numerator $(1-m/n)^n$ requires care because its exponent grows too.

> **Read the numerator as a probability.** Each item passes with probability $1-m/n$. Independence makes $(1-m/n)^n$ the probability that all $n$ pass. A large batch makes it easier for at least one fault to occur, while the shrinking chance per item pushes the other way. Which effect wins?

<!-- page -->

### 5.13 The limit of the no-fault probability

**Step 2. Trap the logarithm.** For $0<u<1$, the function $1/x$ decreases on the interval from $1-u$ to 1. Its height lies between 1 and $1/(1-u)$. Multiply those bounds by the width $u$ to enclose the area.

$$
u\le\int_{1-u}^{1}\frac{dx}{x}\le\frac{u}{1-u}.
$$

The middle area equals $\ln1-\ln(1-u)=-\ln(1-u)$. Multiply by $-1$ and reverse both inequalities. Then put $u=m/n$ and multiply through by $n>0$.

$$
\begin{aligned}
-\frac{u}{1-u}&\le\ln(1-u)\le-u,\\
-\frac{m}{1-m/n}&\le n\ln(1-m/n)\le-m.
\end{aligned}
$$

Both bounds tend to $-m$. Therefore $n\ln(1-m/n)$ tends to $-m$. Since the exponential is continuous, we can undo the logarithm.

$$
(1-m/n)^n=\exp\!\big(n\ln(1-m/n)\big)\longrightarrow e^{-m}.
$$

**Step 3. Combine the factors.** The arrow means “approaches as $n$ increases without bound.” Substituting all three limits into the binomial formula gives

$$
P(B_n=k)\longrightarrow \frac{m^k}{k!}\cdot1\cdot\frac{e^{-m}}1
=e^{-m}\frac{m^k}{k!}.
$$

For $m=1$, the probability of zero faults approaches the same $e^{-1}$ we found for the camera.

| Trials $n$ | Fault probability $1/n$ | Exact chance of zero faults |
|--:|--:|--:|
| 2 | 0.5 | 0.250000 |
| 10 | 0.1 | 0.348678 |
| 100 | 0.01 | 0.366032 |
| 1,000 | 0.001 | 0.367695 |

For finite $n$ the binomial still has a hard maximum of $n$. A Poisson approximation can assign probability beyond that maximum. Keep the exact binomial when the number of opportunities is small or success is common.

<!-- page -->

### 5.14 Why a circle appears in a bell curve

We want the total area under $e^{-x^2/2}$, so that we can scale it to one. There is a way to do this using only rectangle areas and the area of a circle. First cut off the line at $-R$ and $R$, with $R>0$. Call the area $I_R$.

$$
I_R=\int_{-R}^R e^{-x^2/2}\,dx.
$$

**Step 1. Square the area.** Imagine approximating $I_R$ by adding rectangles of width $\Delta x$. For the second copy, call the coordinate $y$ and the width $\Delta y$. If the sums have sample locations $x_i$ and $y_j$, multiply every term of the first sum by every term of the second.

$$
\begin{aligned}
I_R^2&\approx
\left(\sum_i e^{-x_i^2/2}\Delta x\right)
\left(\sum_j e^{-y_j^2/2}\Delta y\right)\\
&=\sum_i\sum_j e^{-(x_i^2+y_j^2)/2}\Delta x\,\Delta y.
\end{aligned}
$$

The indices $i,j$ run through all the strips on their own axes. Each product $\Delta x\,\Delta y$ is the area of one little floor tile in the square $[-R,R]\times[-R,R]$. The multiplication sign between intervals means all pairs of coordinates from them. Put a column of height $e^{-(x_i^2+y_j^2)/2}$ on each tile. The sum adds their volumes. As the tile widths shrink to zero this volume becomes precisely $I_R^2$.

**Step 2. Find all places of equal height.** By the Pythagorean theorem the distance from $(0,0)$ to $(x,y)$ is $r=\sqrt{x^2+y^2}$. Each point at distance $r$ has the same height $e^{-r^2/2}$. Those points form a circle.

A **disk** is the circle together with its interior. A disk of radius $R$ fits inside our square. All four corners of the square are at distance $\sqrt{R^2+R^2}=\sqrt2R$, so the square fits inside a disk of radius $\sqrt2R$. This gives us two volumes that bound the answer.

<!-- page -->

### 5.15 Add the volumes of thin rings

**Step 3. Measure a ring.** The area of a disk of radius $r$ is $\pi r^2$. The extra floor area from increasing the radius by $\Delta r>0$ is

$$
\pi(r+\Delta r)^2-\pi r^2
=\pi(2r\Delta r+(\Delta r)^2)
=(2\pi r+\pi\Delta r)\Delta r.
$$

Per unit of radial width this approaches $2\pi r$. A thin ring at distance $r$ has nearly constant height $e^{-r^2/2}$. Multiplying height by ring area and adding thinner and thinner rings gives the volume $D(R)$ over the disk of radius $R$.

$$
D(R)=\int_0^R e^{-r^2/2}2\pi r\,dr.
$$

**Step 4. Integrate.** The derivative of $-r^2/2$ is $-r$. The chain rule gives $(e^{-r^2/2})'=-r e^{-r^2/2}$. Therefore

$$
D(R)=2\pi[-e^{-r^2/2}]_0^R=2\pi(1-e^{-R^2/2}).
$$

**Step 5. Use both disks.** All column heights are positive. A larger floor region containing a smaller one gives at least as much volume. Use the two disks from the previous page.

$$
\begin{aligned}
D(R)&\le I_R^2\le D(\sqrt2R),\\
2\pi(1-e^{-R^2/2})&\le I_R^2\le2\pi(1-e^{-R^2}).
\end{aligned}
$$

Both bounds approach $2\pi$ as $R$ increases without bound. The squeeze theorem gives $I_R^2\to2\pi$. The area $I_R$ is positive, so take the positive square root.

$$
\int_{-\infty}^{\infty} e^{-x^2/2}\,dx=\sqrt{2\pi}.
$$

Each half of the integral contributes equally by symmetry. Dividing the original height by this total gives $\phi(x)=e^{-x^2/2}/\sqrt{2\pi}$ and a total area of one. The circle supplied the factor $\pi$ through the areas of the rings.

<!-- page -->

### 5.16 Standard normal moments

Let $Z$ have density $\phi$. The chain rule gives an identity that saves work.

$$
\phi'(z)=\frac{1}{\sqrt{2\pi}}e^{-z^2/2}(-z)=-z\phi(z).
$$

**Mean.** On the positive half, the first moment contribution up to $R$ is

$$
\int_0^R z\phi(z)\,dz=[-\phi(z)]_0^R=\phi(0)-\phi(R).
$$

As $R$ grows, $\phi(R)$ tends to zero. On the negative half the same calculation gives $-\phi(0)+\phi(-R)$, which tends to $-\phi(0)$. Both contributions are finite and cancel exactly. Thus $E[Z]=0$.

**Second moment.** We want $z^2\phi(z)$. Multiplying the derivative identity by $-z$ gives $-z\phi'(z)=z^2\phi(z)$. Use the product rule to get a derivative of a whole product.

$$
\begin{aligned}
(-z\phi(z))'&=-\phi(z)-z\phi'(z)=-\phi(z)+z^2\phi(z),\\
z^2\phi(z)&=(-z\phi(z))'+\phi(z).
\end{aligned}
$$

Integrate both sides from $-R$ to $R$. Because $\phi(-R)=\phi(R)$,

$$
\begin{aligned}
\int_{-R}^R z^2\phi(z)\,dz
&=[-z\phi(z)]_{-R}^{R}+\int_{-R}^R\phi(z)\,dz\\
&=-2R\phi(R)+\int_{-R}^R\phi(z)\,dz.
\end{aligned}
$$

To check the boundary term, use $e^x\ge x$ for $x\ge0$ from Section 5.5. At $x=R^2/2$ we get

$$
0\le R\phi(R)=\frac{R}{\sqrt{2\pi}e^{R^2/2}}
\le\frac{2}{\sqrt{2\pi}R}\longrightarrow0.
$$

The remaining integral tends to one by normalization. So $E[Z^2]=1$ and $\operatorname{Var}(Z)=1-0^2=1$. This proves both numbers in $N(0,1)$.

<!-- page -->

### 5.17 Change the center and scale

Given $Z\sim N(0,1)$, set $X=\mu+\sigma Z$ with $\sigma>0$. Shifting and rescaling give

$$
\begin{aligned}
E[X]&=\mu+\sigma E[Z]=\mu+\sigma(0)=\mu,\\
\operatorname{Var}(X)&=\sigma^2\operatorname{Var}(Z)=\sigma^2(1)=\sigma^2.
\end{aligned}
$$

**Recover the CDF.** Subtract $\mu$ and divide by positive $\sigma$.

$$
F_X(x)=P(\mu+\sigma Z\le x)
=P\!\left(Z\le\frac{x-\mu}{\sigma}\right)
=\Phi\!\left(\frac{x-\mu}{\sigma}\right).
$$

**Recover the density.** By the fundamental theorem, $\Phi'=\phi$. The derivative of $(x-\mu)/\sigma$ is $1/\sigma$. Apply the chain rule.

$$
\begin{aligned}
f_X(x)&=F_X'(x)=\phi\!\left(\frac{x-\mu}{\sigma}\right)\frac1\sigma\\
&=\frac1{\sigma\sqrt{2\pi}}
\exp\!\left[-\frac12\left(\frac{x-\mu}{\sigma}\right)^2\right].
\end{aligned}
$$

This proves the full Gaussian density. The $1/\sigma$ factor shrinks the height when we stretch the horizontal axis, preserving area.

### A pocket table of cumulative areas

The bell is symmetric, so reflecting the area left of $-z$ gives the area right of $z$. Therefore $\Phi(-z)=1-\Phi(z)$. For positive cutoffs we can approximate the area from zero to $z$ by thin rectangles and add $1/2$. Section 7 shows the calculation in code. Here are rounded values.

| $z$ | $\Phi(z)$ | $z$ | $\Phi(z)$ | $z$ | $\Phi(z)$ |
|--:|--:|--:|--:|--:|--:|
| 0 | 0.50000 | 1.5 | 0.93319 | 2 | 0.97725 |
| 0.5 | 0.69146 | 1.645 | 0.95002 | 2.5 | 0.99379 |
| 1 | 0.84134 | 1.96 | 0.97500 | 3 | 0.99865 |

For example, $P(-1.96<Z<1.96)$ is approximately $0.97500-(1-0.97500)=0.95$. Each tail outside the interval contains about 0.025.

<!-- page -->

### 5.18 Generate a Gaussian using only uniform draws

To generate a Gaussian, we could search a table for the value matching a random cumulative area. Instead we will learn **rejection sampling**. Generate a candidate from an easy distribution and keep it with a probability chosen to produce the desired shape.

**Step 1. Propose a distance.** Generate $Y=-\ln(1-U)$ from a uniform draw $U$. By Section 5.4 this has exponential density $e^{-y}$ for $y\ge0$. We want the accepted distances to have density proportional to $e^{-y^2/2}$. Here **proportional** means “a fixed positive multiple of.”

**Step 2. Work out what fraction to keep.** Divide the shape we want by the density we have. Rewrite the exponent using $(y-1)^2=y^2-2y+1$.

$$
\frac{e^{-y^2/2}}{e^{-y}}
=e^{-y^2/2+y}
=e^{1/2}e^{-(y-1)^2/2}.
$$

This ratio reaches $e^{1/2}>1$ at $y=1$. A probability cannot exceed one. Divide by that maximum, which changes all heights by the same factor. Our acceptance probability is

$$
a(y)=e^{-(y-1)^2/2}.
$$

Draw a second independent uniform $V$ on $[0,1)$. Keep the candidate if $V<a(y)$, since $P(V<a(y))=a(y)$. Otherwise discard it and draw a fresh pair. Independence keeps the decision fair at each candidate value.

**Step 3. Check the resulting shape.** In a narrow strip of width $\Delta y$ near $y$, approximately $e^{-y}\Delta y$ of proposals land there. A fraction about $a(y)$ survive. Their product per unit width tends to

$$
\begin{aligned}
e^{-y}a(y)
&=e^{-y-(y^2-2y+1)/2}\\
&=e^{-y-y^2/2+y-1/2}=e^{-1/2}e^{-y^2/2}.
\end{aligned}
$$

This gives the probability per unit width of proposing a value **and** keeping it. To find the distribution **among** kept values we still need to divide by the probability of acceptance.

<!-- page -->

### 5.19 Normalize the accepted distances and add signs

**Step 4. Find the overall acceptance probability.** Call the event of acceptance $H$. Integrate the preceding result over all possible candidates. Symmetry and the area calculation in Section 5.15 give

$$
\begin{aligned}
P(H)&=\int_0^\infty e^{-1/2}e^{-y^2/2}\,dy\\
&=e^{-1/2}\frac12\int_{-\infty}^\infty e^{-y^2/2}\,dy\\
&=e^{-1/2}\frac{\sqrt{2\pi}}2\approx0.76017.
\end{aligned}
$$

About 76 candidates in every 100 should survive. For $y\ge0$, divide the accepted probability per unit width by $P(H)$, just as we divided the probability of two events by the probability of the given event in Chapter 4. Denote this density among retained values by $f_{Y\mid H}$.

$$
f_{Y\mid H}(y)
=\frac{e^{-1/2}e^{-y^2/2}}{e^{-1/2}\sqrt{2\pi}/2}
=2\frac{e^{-y^2/2}}{\sqrt{2\pi}}=2\phi(y).
$$

**Step 5. Assign the sign.** For each retained value draw a fresh independent uniform number. If it is below $1/2$, return the negative of the value. Otherwise return the positive value. Each side takes half of the probability.

For $z>0$ the density becomes $(1/2)2\phi(z)=\phi(z)$. For $z<0$ it becomes $(1/2)2\phi(-z)=\phi(z)$ by symmetry. The single point zero has no mass. We have produced a standard normal draw. Multiply by $\sigma$ and add $\mu$ for any other Gaussian.

> **Trace one proposal.** If $U=1-e^{-2}$ then $Y=2$. The acceptance probability is $e^{-(2-1)^2/2}=e^{-1/2}\approx0.6065$. A second draw of 0.4 keeps it. A sign draw of 0.2 sends it to $-2$. For $\mu=100$ and $\sigma=5$ the final reading is $100+5(-2)=90$.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Keep a sign inside a random crop

A **crop** keeps a smaller region of a photograph. A training program crops a picture of a road sign to teach a model to recognize the sign in different positions. The photograph is 1,000 pixels wide. The crop keeps the full height and a width of 500 pixels. The sign extends horizontally from position 550 to position 820, measured from the left edge.

What is the chance the whole sign survives? First allow the crop boundary to move continuously, even between pixels.

**Step 1. Locate the left edge.** Write $X$ for the starting position. The right edge is $X+500$. It must stay within the picture, so $X+500\le1000$. Subtracting 500 gives $X\le500$. Assume all equal lengths of allowed starting positions have equal probability. Then

$$
X\sim\operatorname{Uniform}(0,500).
$$

**Step 2. Cover both ends of the sign.** The crop must start at or before the sign’s left edge and extend at least to the sign’s right edge.

$$
X\le550,\qquad X+500\ge820,\qquad X\ge820-500=320.
$$

Every allowed start already satisfies $X\le550$. The successful interval is therefore $[320,500]$.

**Step 3. Divide lengths.** The density is $1/(500-0)=1/500$ per pixel, so

$$
P(320\le X\le500)=\frac{500-320}{500}=\frac{180}{500}=0.36.
$$

**Check the implementation.** If the program chooses uniformly among integer boundaries, there are $500-0+1=501$ possible starts and $500-320+1=181$ successes. The exact chance becomes $181/501\approx0.3613$. The two models differ because endpoints carry probability in the integer version.

<!-- page -->

### Example 2 · Easy · Read a Gaussian interval

Suppose a camera sensor gives a reading $X\sim N(100,5^2)$ for a fixed patch of light. Its mean is 100 units and its standard deviation is 5 units. What fraction of readings fall between 95 and 110?

**Step 1. Express both boundaries in standard deviations.** Subtract 100 throughout the inequality and divide by the positive number 5.

$$
95\le X\le110
\quad\Longleftrightarrow\quad
\frac{95-100}{5}\le\frac{X-100}{5}\le\frac{110-100}{5}.
$$

The left boundary becomes $-5/5=-1$ and the right becomes $10/5=2$. The middle quantity is the standard normal variable $Z$.

![The shaded area runs from one standard deviation below the mean to two above it.](figures/ch09-gaussian.svg)

**Step 2. Subtract cumulative areas.** Symmetry gives $\Phi(-1)=1-\Phi(1)$. Using standard normal table values,

$$
\begin{aligned}
\Phi(-1)&\approx1-0.84134=0.15866,\\
P(95\le X\le110)&=\Phi(2)-\Phi(-1)\\
&\approx0.97725-0.15866=0.81859.
\end{aligned}
$$

About **81.86%** of readings fall inside. The upper boundary is farther from the mean, so the area above 110 is only $1-0.97725=0.02275$.

<!-- page -->

### Example 3 · Intermediate · Set a recording deadline

A wildlife team records a clearing until the first bird lands. Assume landings follow a constant-rate Poisson process with 24 arrivals per hour. The camera can record for a whole number of minutes. How short can the recording limit be while still capturing one or more landings with probability at least 0.99?

**Step 1. Match the units.** Let $T$ measure minutes from the start to the first landing. Divide the hourly rate by 60 to get the rate per minute.

$$
\lambda=\frac{24}{60}=0.4,\qquad
T\sim\operatorname{Exponential}(0.4).
$$

The mean wait is $1/0.4=2.5$ minutes. This average alone gives no deadline guarantee.

**Step 2. Find the boundary.** For a limit of $d$ minutes the chance of a missed recording is $P(T>d)=e^{-0.4d}$. The allowed miss probability is $1-0.99=0.01$. The miss probability falls as $d$ grows. First find the time at which it reaches exactly 0.01.

$$
\begin{aligned}
e^{-0.4d}&=0.01,\\
\ln(e^{-0.4d})&=\ln(1/100),\\
-0.4d&=-\ln100,\\
d&=\frac{\ln100}{0.4}\approx\frac{4.60517}{0.4}\approx11.513.
\end{aligned}
$$

**Step 3. Check the two neighboring settings.** Subtract the chance of waiting past the limit from one.

$$
\begin{aligned}
P(T\le11)&=1-e^{-4.4}\approx0.9877,\\
P(T\le12)&=1-e^{-4.8}\approx0.9918.
\end{aligned}
$$

Eleven minutes miss the target. **Twelve minutes** is the smallest whole-minute setting that works.

> **Check the assumption.** If birds arrive together in flocks, several landings can occur almost at once. An hourly average of 24 alone cannot tell us how often the clearing stays empty for 12 minutes.

<!-- page -->

### Example 4 · Intermediate · Compute a Poisson upper tail

During a music performance, a program marks sudden changes in loudness. For this example assume marks follow a Poisson process with rate three per minute. A sound engineer inspects a 90-second passage when it contains at least four marks. How often does a passage qualify?

**Step 1. Name the count.** The passage lasts $90/60=1.5$ minutes. The expected count is $m=\lambda t=3(1.5)=4.5$. Write $X$ for the number of marks and $p_k=P(X=k)$ for the probability of exactly $k$.

**Step 2. Build masses from their neighbors.** Going from $k$ to $k+1$ adds one factor of $m$ in the numerator and one factor of $k+1$ in the denominator.

$$
p_{k+1}=\frac{e^{-m}m^{k+1}}{(k+1)!}
=\frac{e^{-m}m^k}{k!}\frac{m}{k+1}
=p_k\frac{m}{k+1}.
$$

Start at $p_0=e^{-4.5}$ and keep this common factor throughout.

$$
\begin{aligned}
p_1&=p_0(4.5/1)=4.5e^{-4.5},\\
p_2&=p_1(4.5/2)=10.125e^{-4.5},\\
p_3&=p_2(4.5/3)=15.1875e^{-4.5}.
\end{aligned}
$$

**Step 3. Take the complement.** An **upper tail** here means all counts at or above the threshold. Four belongs in the tail. Only zero through three belong in the sum we subtract.

$$
\begin{aligned}
P(X\ge4)&=1-(p_0+p_1+p_2+p_3)\\
&=1-(1+4.5+10.125+15.1875)e^{-4.5}\\
&=1-30.8125e^{-4.5}\approx0.6577.
\end{aligned}
$$

The engineer would inspect about **66%** of such passages under the model. In a real performance, changes may cluster around transitions between songs. A practical check is to compare the observed fraction of qualifying passages with this prediction.

<!-- page -->

### Example 5 · Hard · Infer activity from a count

A camera counts bee visits to a flower. During a two-minute recording the flower stays in one of two conditions, quiet or busy. Before watching, we assign a 0.25 probability to busy. Assume a Poisson process within each condition. Quiet flowers average half a visit per minute and busy ones average two. We observe exactly three visits. How likely is busy now?

**Step 1. Distinguish a condition from the evidence.** Let $B$ mean busy and $E$ mean exactly three visits. The complement $B^c$ means quiet. Its probability is $P(B^c)=1-0.25=0.75$. Convert both rates into expected counts for two minutes.

$$
m_{\mathrm{quiet}}=0.5(2)=1,\qquad m_{\mathrm{busy}}=2(2)=4.
$$

**Step 2. Evaluate the evidence under each condition.** The Poisson mass at three uses $3!=3\cdot2\cdot1=6$.

$$
\begin{aligned}
P(E\mid B^c)&=\frac{e^{-1}1^3}{6}=\frac{e^{-1}}6\approx0.061313,\\
P(E\mid B)&=\frac{e^{-4}4^3}{6}=\frac{64e^{-4}}6\approx0.195367.
\end{aligned}
$$

**Step 3. Weight both paths.** The chance of quiet and three visits is $0.75(0.061313)\approx0.045985$. The chance of busy and three visits is $0.25(0.195367)\approx0.048842$. The paths are disjoint and cover all ways to see three visits.

$$
P(E)\approx0.045985+0.048842=0.094827.
$$

**Step 4. Apply Bayes’ theorem.** Among recordings with three visits, keep the busy ones.

$$
P(B\mid E)=\frac{P(B)P(E\mid B)}{P(E)}
\approx\frac{0.048842}{0.094827}\approx0.5151.
$$

The observation raises the busy probability from 25% to about **51.5%**. Three visits favor busy, yet quiet flowers started three times as common. The two contributions end up almost equal.

<!-- page -->

### Example 6 · Hard · Where did the visits fall?

Now assume the flower is busy throughout, so $\lambda=2$ visits per minute. In a fresh two-minute recording, what is the probability of exactly two visits, both after the first 30 seconds? How does the answer change if we already know the total was two?

**Step 1. Split the recording.** The first 30 seconds last $30/60=0.5$ minute. The remaining $2-0.5=1.5$ minutes form a separate interval. Let $U$ and $V$ count visits in those intervals, respectively. Their expected counts are $2(0.5)=1$ and $2(1.5)=3$.

**Step 2. Specify both counts.** We need $U=0$ and $V=2$. Counts in disjoint intervals are independent for this Poisson process, so

$$
\begin{aligned}
P(U=0,V=2)&=P(U=0)P(V=2)\\
&=e^{-1}\frac{3^2e^{-3}}{2!}=\frac92e^{-4}\approx0.08242.
\end{aligned}
$$

**Step 3. Condition on the total.** The full recording has mean count $2(2)=4$, giving

$$
P(U+V=2)=\frac{4^2e^{-4}}{2!}=8e^{-4}.
$$

The event in Step 2 already guarantees this total. Divide its probability by the probability of the total.

$$
P(U=0,V=2\mid U+V=2)
=\frac{(9/2)e^{-4}}{8e^{-4}}=\frac9{16}=0.5625.
$$

**Step 4. Connect to uniform positions.** The final interval occupies $1.5/2=3/4$ of the recording. Two independent uniform points would both fall there with probability $(3/4)^2=9/16$. We can see why the same answer appears here. For any positive constant rate $\lambda$, the common exponential and factorial cancel, leaving

$$
\frac{e^{-2\lambda}(1.5\lambda)^2/2!}{e^{-2\lambda}(2\lambda)^2/2!}
=\left(\frac{1.5}{2}\right)^2.
$$

The rate affects how often we see two visits. Once we know there were two, only the fraction of time in the final interval matters for this question.

<!-- page -->

## 7. Python · From uniform numbers to four models

### 7.1 Start with the crop

Run these blocks in order, or run the companion Python file. The first seven blocks use NumPy with just **one** source of randomness, a stream of uniform numbers. We will then compare the results with SciPy formulas and NumPy's built-in samplers. The project also uses scikit-learn. In a Python environment with pip, the terminal command `python -m pip install numpy scipy scikit-learn` installs the required packages.

A **seed** is a starting number for a repeatable stream of simulated draws. NumPy's `default_rng` creates the generator. Its method `random(size)` returns that many numbers in $[0,1)$. The multiplication and addition act on every entry.

```python
import numpy as np

rng = np.random.default_rng(909)
n = 300_000

def uniform_draw(a, b, size):
    if b <= a:
        raise ValueError("Require a < b")
    return a + (b - a) * rng.random(size)

def report(name, values):
    print(name, values.mean(), values.var())

starts = uniform_draw(0, 500, n)
report("Crop start", starts)
crop_ok = ((starts <= 550) & (starts + 500 >= 820))
print("Whole sign", crop_ok.mean())
```

For a NumPy array, `mean()` adds its entries and divides by the number of entries. Here `var()` averages squared deviations from that sample mean, using the same divisor. We use this to describe the generated sample. The theoretical mean and variance are $250$ and $500^2/12\approx20{,}833.33$.

The operator `&` tests both conditions for each position. The comparisons must have their own parentheses. The resulting array contains true or false at each entry. Its mean is the fraction true because Python treats true as one and false as zero in arithmetic.

| Check | Theory | Simulation |
|:--|--:|--:|
| Mean starting position | 250 | 250.206 |
| Variance | 20,833.33 | 20,849.20 |
| Whole sign retained | 0.36000 | 0.36080 |

The reported run used NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Changing the seed, call order or library implementation can change the last column.

<!-- page -->

### 7.2 Simulate exponential waits and test memorylessness

Use $-\ln(1-U)/\lambda$ from Section 5.4. Computers store a limited number of digits. For a very small positive $u$, forming $1-u$ first can round the result to one and make the computed logarithm zero. NumPy's `log1p(x)` calculates $\ln(1+x)$ accurately even for small $x$. Pass `-u` to get $\ln(1-u)$.

```python
def waits(rate, size):
    if rate <= 0:
        raise ValueError("Rate must be positive")
    u = rng.random(size)
    return -np.log1p(-u) / rate

bird = waits(0.4, n)
report("First bird", bird)
print("By 11 and 12", (bird <= 11).mean(),
      (bird <= 12).mean())

still_waiting = bird[bird > 2]
print("Past 3 given past 2", (still_waiting > 3).mean())
print("Past 1", (bird > 1).mean())
```

The **mask** `bird > 2` is an array of true or false values. Using it in square brackets selects just the entries where the condition is true. The denominator for the conditional fraction is now the number of waits longer than two minutes. Among those selected waits, going beyond three minutes means at least one additional minute of waiting, except for an endpoint with probability zero.

| Check in minutes | Theory | Simulation |
|:--|--:|--:|
| Mean | 2.50000 | 2.50209 |
| Variance in minutes squared | 6.25000 | 6.28281 |
| $P(T\le11)$ | 0.98772 | 0.98761 |
| $P(T\le12)$ | 0.99177 | 0.99166 |
| $P(T>3\mid T>2)$ | 0.67032 | 0.67067 |
| $P(T>1)$ | 0.67032 | 0.67137 |

The last two theoretical answers both equal $e^{-0.4}$. We used some of the same waits for both estimates, so they can move together when the sample changes. Their agreement supports the code check. The proof that the probabilities coincide came from the survival function.

> **Experiment.** Change the selection to `bird > 5` and the test inside it to `still_waiting > 6`. The target is unchanged, but fewer waits survive long enough to help estimate it.

<!-- page -->

### 7.3 Simulate counts by adding gaps

Give each simulated exposure its own clock. First draw every clock's first arrival time. Save those values and make a separate copy for advancing through later arrivals. The loop counts each arrival inside the window, then schedules the next one by adding a fresh independent wait.

```python
def arrivals(rate, duration, size):
    if duration < 0:
        raise ValueError("Negative duration")
    first = waits(rate, size)
    time = first.copy()
    count = np.zeros(size, dtype=int)
    inside = time <= duration
    while inside.any():
        count[inside] += 1
        time[inside] += waits(rate, inside.sum())
        inside = time <= duration
    return first, count

first, count = arrivals(2, 0.5, n)
report("Photons", count)
assert np.array_equal(first > 0.5, count == 0)
print("Empty", (count == 0).mean(), np.exp(-1))

solo = first[count == 1]
print("One photon", len(solo), solo.mean())
print("First half", (solo <= 0.25).mean())
```

The array `count` starts with one integer zero per exposure. In `inside` each true entry marks a clock that has another event to count. The test `inside.any()` asks whether at least one such clock remains. The sum `inside.sum()` tells us exactly how many new waits to draw. Once an arrival falls outside the window, the clock stays outside because all added waits are nonnegative.

The instruction `assert` stops the program if its test is false. Here we require **array equality** across all 300,000 exposures. There should be no mismatch between a first arrival after 0.5 seconds and a zero count.

The mean count was 1.00151 and its variance 0.99831. Both targets are one. The empty fraction was 0.36655, close to $e^{-1}\approx0.36788$.

Of the 110,651 exposures with exactly one arrival, 50.22% had it in the first half. Its average location was 0.24897 seconds. A uniform position on $[0,0.5]$ predicts 50% in the first half and a mean of 0.25 seconds.

<!-- page -->

### 7.4 Check a tail without a factorial

For the sound example we need the masses through three. Begin at $p_0=e^{-m}$ and multiply successively by $m/1,m/2,m/3$. The function below takes a nonnegative mean and an integer `last` giving the largest count to include. The index `-1` reads the latest value in the list. The upper bound of `range` is excluded, so we use `last + 1`.

```python
def masses(m, last):
    if m < 0 or last < 0:
        raise ValueError("Need nonnegative inputs")
    p = [np.exp(-m)]
    for k in range(1, last + 1):
        p.append(p[-1] * m / k)
    return np.array(p)

_, marks = arrivals(3, 1.5, n)
report("Marks", marks)
p = masses(4.5, 3)
print("Masses", p)
print("At least 4", (marks >= 4).mean(), 1 - p.sum())
```

The underscore receives the first arrival times, which we do not need here. The array `marks` contains the total count for each 1.5-minute window at rate three per minute. We used two routes to the same probability. The simulation counts qualifying windows directly. The formula adds the masses at zero through three and subtracts that sum from one.

| Quantity | Formula | Simulation |
|:--|--:|--:|
| Mean count | 4.50000 | 4.49960 |
| Count variance | 4.50000 | 4.48566 |
| At least four marks | 0.65770 | 0.65878 |

### What can go wrong at larger scales?

**Computing the masses.** For a very large $m$, $e^{-m}$ may be too small for the computer to store. This is called **underflow**. If the initial value becomes exactly zero, multiplying by $m/k$ keeps producing zero. Our hand calculation is for moderate means. Use a tested library for extreme parameters.

**Generating the counts.** The loop in `arrivals` generates one wait for every event plus the first wait that overshoots each window. That becomes expensive when thousands of events are expected per window. A dedicated count generator can avoid constructing the full timeline.

<!-- page -->

### 7.5 Generate a bell curve by rejection

For each empty position in an output array, try one candidate distance. Copy the accepted values into consecutive positions. Repeat for the positions still empty. Once all positions have values, choose the signs independently.

```python
def standard_draw(size):
    z = np.empty(size)
    filled = 0
    tried = 0
    while filled < size:
        batch = size - filled
        y = waits(1, batch)
        chance = np.exp(-0.5 * (y - 1)**2)
        keep = y[rng.random(batch) < chance]
        stop = filled + len(keep)
        z[filled:stop] = keep
        filled = stop
        tried += batch
    z[rng.random(size) < 0.5] *= -1
    print("Proposals", tried, "Kept", size / tried)
    return z

z = standard_draw(n)
report("Standard normal", z)
readings = 100 + 5 * z
report("Readings", readings)
in_range = (readings >= 95) & (readings <= 110)
print("In range", in_range.mean())
```

NumPy's `empty` reserves space without setting initial values. Only positions before `filled` contain completed draws during the loop. The slice `z[filled:stop]` includes index `filled` and excludes `stop`. It has exactly enough room for the accepted values. Even a round with no acceptances is harmless because the next round uses fresh random draws.

The run retained 300,000 of 394,358 candidates, a fraction of 0.76073. Section 5.19 predicted 0.76017. The standardized draws had mean $-0.00057$ and variance $1.00044$.

| Sensor check | Theory | Simulation |
|:--|--:|--:|
| Mean | 100 | 99.99716 |
| Variance | 25 | 25.01112 |
| $P(95\le X\le110)$ | 0.81859 | 0.81855 |

For the last row, the code checks the original sensor units. The next page computes the reference probability in standard deviations.

<!-- page -->

### 7.6 Rebuild the Gaussian table with rectangles

To estimate $\Phi(z)$, start at $\Phi(0)=1/2$. Use symmetry to measure the area from zero to $|z|$, the absolute value of $z$. Add this area if $z$ is positive and subtract it if $z$ is negative.

We will use the **midpoint rule**. For each strip multiply its width by the value of the density halfway across it. For example, split $[0,1]$ into four strips of width $1/4$. The first starts at zero, the second at $1/4$, and so on. The midpoints are $1/8,3/8,5/8,7/8$.

```python
def phi(z):
    return np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)

def Phi(z, strips=10_000):
    width = abs(z) / strips
    middle = (np.arange(strips) + 0.5) * width
    area = width * phi(middle).sum()
    if z < 0:
        return 0.5 - area
    return 0.5 + area

print("Gaussian area", Phi(2) - Phi(-1))
for cut in [0, 0.5, 1, 1.5, 1.645, 1.96, 2, 2.5, 3]:
    print(cut, round(Phi(cut), 5))
```

The call `np.arange(strips)` produces indices from zero through `strips - 1`. Adding 0.5 moves each position to the middle of its strip. Multiplying by the width converts these positions to the horizontal coordinates used by the density.

For $z=1$ with four strips, our estimate is

$$
\frac12+\frac14\left[\phi(1/8)+\phi(3/8)+\phi(5/8)+\phi(7/8)\right]
\approx0.84198.
$$

With 10,000 strips it rounds to 0.84134. The area between $-1$ and 2 from the code is approximately 0.8185946144.

**Scope.** This demonstration covers moderate cutoffs near the center. Very wide intervals can leave too few strips near zero. In the far negative tail, subtracting nearly equal quantities can also erase significant digits. Production code should use a library CDF or survival function designed for the requested tail.

<!-- page -->

### 7.7 Check the two conditional examples

To study which flowers were busy, first draw the condition of each flower. Split the recordings into two groups and simulate visits at the appropriate rate. Store the counts back in the matching positions so the condition and count stay paired.

```python
def busy_draw(size):
    busy = rng.random(size) < 0.25
    visits = np.zeros(size, dtype=int)
    for flag, rate in [(False, 0.5), (True, 2)]:
        mask = busy == flag
        _, counts = arrivals(rate, 2, mask.sum())
        visits[mask] = counts
    return busy, visits

busy, visits = busy_draw(n)
print("Busy given 3", busy[visits == 3].mean())
early_time, total = arrivals(2, 2, n)
both_late = (total == 2) & (early_time > 0.5)
print("Two and late", both_late.mean())
print("Late given 2", both_late[total == 2].mean())
```

In the first calculation, `busy[visits == 3]` keeps only recordings with three visits. The average of these true or false condition labels estimates $P(B\mid E)$. Changing the selection to `visits[busy] == 3` and taking its mean would estimate $P(E\mid B)$, a different quantity.

In the second calculation, all flowers are busy. We require exactly two visits and a first arrival later than half a minute. If the first is late, the second must be too. We then average the same indicator over two different sets of recordings.

| Question | Hand result | Simulation |
|:--|--:|--:|
| Busy given three visits | 0.51506 | 0.51194 |
| Exactly two and both late | 0.08242 | 0.08218 |
| Both late given exactly two | 0.56250 | 0.56343 |

**Why is the first difference larger?** Only about $0.09483(300{,}000)\approx28{,}449$ recordings are expected to have exactly three visits. For a simulated fraction, a smaller denominator usually means a noisier answer. Chapter 13 will explain how the size of this fluctuation depends on the number of draws.

<!-- page -->

### 7.8 Library version · Ask SciPy for probabilities

A SciPy **distribution object** holds a family and fixed parameters together. Methods on that object compute probabilities, moments and cutoffs. Pay close attention to `scale` because its meaning changes across families.

| Object | Library parameter choice |
|:--|:--|
| `uniform` | `loc` is $a$ and `scale` is $b-a$ |
| `expon` | `scale` is the mean wait $1/\lambda$ |
| `norm` | `loc` is $\mu$ and `scale` is the SD $\sigma$ |
| `poisson` | `mu` is the expected count $m=\lambda t$ |

```python
from scipy.stats import uniform, expon, norm, poisson

crop = uniform(loc=0, scale=500)
bird_law = expon(scale=1/0.4)
sensor = norm(loc=100, scale=5)
photons = poisson(mu=1)
sound = poisson(mu=4.5)

print("Crop", crop.sf(320))
print("Deadline", bird_law.ppf(0.99))
print("Area", sensor.cdf(110) - sensor.cdf(95))
print("Empty", photons.pmf(0))
print("Marks", sound.sf(3))
print("Check heights", crop.pdf(320), sensor.pdf(100))

for law in (crop, bird_law, photons, sound, sensor):
    print(law.mean(), law.var())
```

**Read the outputs.** The survival function `sf(x)` computes $P(X>x)$. A continuous crop can start at exactly 320 with probability zero, so `crop.sf(320)` gives 0.36. For integer marks `sound.sf(3)` gives the probability of at least four, about 0.657704. Calling `sf` directly also avoids losing precision by subtracting a CDF close to one from one.

The **percent point function** `ppf(p)` returns the $p$-quantile. Here the deadline is 11.51293 minutes. The Gaussian CDF difference gives 0.818595 to six decimal places. The Poisson `pmf(0)` gives an empty probability of 0.367879.

The last two density heights are 0.002 per pixel and about 0.07979 per sensor unit. Neither is a probability of an exact value. The loop then returns the model means and variances to compare with the simulation tables.

<!-- page -->

### 7.9 Library version · Draw samples and test the formulas

NumPy provides a sampler for each model. Its `uniform` takes the two endpoints. The exponential sampler takes the mean wait, the Poisson sampler takes the mean count and the normal sampler takes the mean and SD. Here the last argument gives the number of draws.

```python
ref = np.random.default_rng(919)
report("Library crop", ref.uniform(0, 500, n))
report("Library wait", ref.exponential(1/0.4, n))
report("Library count", ref.poisson(1, n))
report("Library sensor", ref.normal(100, 5, n))

grid = np.arange(4)
np.testing.assert_allclose(p, sound.pmf(grid))
cuts = [-3, -1, 0, 1.5, 2, 3]
areas = [Phi(x) for x in cuts]
np.testing.assert_allclose(areas, norm.cdf(cuts),
                           rtol=0, atol=1e-8)
print("Formula checks passed")
```

We gave these samplers a separate seed. Different algorithms can produce different individual draws even when they sample from the same distribution. Compare their summaries.

| Variable | Target mean | Library mean | Target variance | Library variance |
|:--|--:|--:|--:|--:|
| Crop | 250 | 249.91514 | 20,833.33 | 20,842.28 |
| Wait | 2.5 | 2.49313 | 6.25 | 6.19735 |
| Count | 1 | 0.99991 | 1 | 0.99931 |
| Reading | 100 | 100.01036 | 25 | 25.03198 |

### Which differences count as failures?

The last lines use `assert_allclose`, which checks corresponding numbers within chosen tolerances. We compare the four recursively calculated masses with SciPy's PMF at counts zero through three. We also check six rectangle estimates against the standard normal CDF.

For those six CDF values, `rtol=0` disables a tolerance proportional to the reference magnitude. The setting `atol=1e-8` allows an absolute difference of $10^{-8}$, or 0.00000001. Both checks passed.

These checks compare calculations that use **no random draws**. Demanding this precision from a simulated fraction based on 300,000 trials would be misleading. Just one extra success changes that fraction by $1/300{,}000\approx0.00000333$.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Mistakes that change the event

**Confusing height with probability.** A uniform distribution on $[0,0.2]$ has density $1/0.2=5$ per unit. The interval $[0,0.05]$ has probability $5(0.05)=0.25$. The density can exceed one because the widths matter.

**Dropping an integer boundary.** If $K$ counts marks, “at least four” includes four. Its complement ends at three. For $m=4.5$, using $1-P(K\le4)$ would discard $P(K=4)=e^{-4.5}4.5^4/24\approx0.1898$ of the probability.

**Forgetting what is known.** A first wait in a fresh Poisson process is exponential. Knowing that exactly one event occurred inside a given window changes the question to the position of a single event. Knowing only that the wait has lasted two seconds is different again. Write the information after the conditioning bar before doing arithmetic.

### Mistakes that change the model

**Putting the wrong number into a function.** Use this translation check before typing any code.

| Given | Tempting input | Correct input |
|:--|:--|:--|
| Uniform from 5 to 8 | SciPy scale 8 | Width $8-5=3$ |
| $N(0,9)$ | NumPy scale 9 | SD $\sqrt9=3$ |
| 4 arrivals per minute | Exponential scale 4 | Mean $1/4$ minute |
| 4 per minute for 15 seconds | Poisson mean 4 | $4(15/60)=1$ |

**Assuming every count is Poisson.** A system with ten slots can never report more than ten occupied slots. A Poisson count with positive mean can exceed ten. Identify fixed opportunities, changing rates, groups and minimum gaps before choosing a model.

**Taking symmetry as proof of normality.** A uniform distribution on $[-1,1]$ is symmetric with mean zero. It gives zero probability outside that interval. A Gaussian with the same mean and variance gives some probability there. A decision based on rare large errors can depend on that distinction.

**Reading a simulation as a guarantee.** Similar averages can hide large differences in tail probabilities. Check the event the decision actually uses, such as an empty exposure or an overloaded queue. Test the assumptions against real observations when those are available.

<!-- page -->

## 9. Exercises and full solutions

Use $\Phi(z)=P(Z\le z)$ for a standard normal variable $Z$. Round final probabilities to four decimal places where needed.

### Easy

**1. Choose a model.** Cyclists pass a trail junction according to a constant-rate Poisson process. Which distribution describes the count over ten minutes? Which describes the wait for the next cyclist?

**2. Resize a scene.** A training program multiplies each photograph’s width by $X\sim\mathrm{Uniform}(0.8,1.2)$. Find the density at 1, $P(X=1)$ and $P(0.9\le X\le1.1)$.

**3. Convert rates.** Cyclists in Exercise 1 pass at 18 per hour. Express the rate per minute. Find the expected count in five minutes and the mean wait in minutes.

### Medium

**4. Weigh a loaf.** A loaf’s mass in grams follows $X\sim N(500,20^2)$. Find $P(470<X<520)$ using $\Phi(1)\approx0.8413$ and $\Phi(1.5)\approx0.9332$.

**5. Set a cutoff.** For Exercise 4, find the mass below which 95% of loaves fall. Use $\Phi(1.645)\approx0.95$.

**6. Wait for wind.** Minutes until the next gust follow an exponential distribution with mean eight. Given six minutes without a gust, find the chance of waiting at least four more.

**7. Count a crowd.** For Exercise 3, find the probability that at least three cyclists pass in five minutes.

### Hard

**8. Combine clues.** At the same junction, find the probability of zero cyclists in the first five minutes and a first arrival by minute eight. Are these two events independent?

**9. Size a queue.** An animation studio receives rendering jobs as a Poisson process averaging two per minute. Find the smallest whole number of available slots that accommodates one minute’s arrivals with probability at least 0.90. Each job occupies one slot through the minute’s end.

**10. Pool two sites.** Choose one of two parks with equal probability. At each park squirrel sightings follow a Poisson process with rates one and five per hour, respectively. Compare the true probability of zero sightings in an hour with a Poisson model using the average rate.

<!-- page -->

### Solutions 1–3

**1. Choose a model.** Let $\lambda>0$ denote the average number of cyclists per minute. Let $N(t)$ count arrivals during the first $t$ minutes. The count over ten minutes takes whole-number values starting at zero. A constant-rate Poisson process gives

$$
N(10)\sim\mathrm{Poisson}(m),\qquad m=\lambda\times10.
$$

Here $m$ is the expected count over the full observation window. For instance, the probability of exactly one cyclist is $e^{-m}m^1/1!=me^{-m}$.

Let $T$ denote the time in minutes until the next cyclist. This time can be fractional. Waiting beyond $t$ minutes means there were no arrivals by $t$. The zero-count formula gives

$$
P(T>t)=P(N(t)=0)=e^{-\lambda t}\frac{(\lambda t)^0}{0!}=e^{-\lambda t}
$$

for $t>0$. This is the exponential waiting rule, so $T\sim\mathrm{Exponential}(\lambda)$. The same arrival process answers both questions.

**2. Resize a scene.** The interval has width $1.2-0.8=0.4$. Total area one requires a constant density height $1/0.4=2.5$. Hence $f_X(1)=2.5$. The point 1 has width zero, so $P(X=1)=0$. The wider event has probability

$$
P(0.9\le X\le1.1)=(1.1-0.9)\times2.5=0.2\times2.5=0.5.
$$

A density above one is possible because probability comes from area. The middle half of the interval carries half the probability.

**3. Convert rates.** One hour contains 60 minutes. Divide the hourly rate by 60 to get $\lambda=18/60=0.3$ cyclists per minute. Multiply by five minutes for the expected count $m=0.3\times5=1.5$. An observed count is always an integer, but the average can be fractional.

For the mean waiting time, take the reciprocal of the rate. Thus $E[T]=1/\lambda=1/0.3=10/3$ minutes. The fraction $1/3$ of a minute is $60/3=20$ seconds, giving three minutes and 20 seconds.

<!-- page -->

### Solutions 4–6

**4. Weigh a loaf.** The Gaussian mean is $\mu=500$ grams. Its variance is $20^2=400$ grams squared, so the standard deviation is $\sigma=\sqrt{400}=20$ grams. Standardize by subtracting 500 and dividing by 20. The positive divisor preserves the inequality directions.

$$
\begin{aligned}
P(470<X<520)
&=P\left(\frac{470-500}{20}<Z<\frac{520-500}{20}\right)\\
&=P(-1.5<Z<1)=\Phi(1)-\Phi(-1.5).
\end{aligned}
$$

Symmetry puts as much probability below $-1.5$ as above $1.5$. Thus $\Phi(-1.5)=1-\Phi(1.5)\approx1-0.9332=0.0668$. The requested probability is approximately $0.8413-0.0668=0.7745$. Including the endpoints would give the same answer because each has zero mass.

**5. Set a cutoff.** Write $c$ for the cutoff in grams. We want the area to its left to be $0.95$. Standardizing gives $P(X\le c)=\Phi((c-500)/20)$. The supplied standard normal value places the cutoff about $1.645$ standard deviations above the mean. Undo the standardization.

$$
\frac{c-500}{20}\approx1.645,\qquad
c-500\approx20(1.645)=32.9,\qquad c\approx532.9.
$$

About 95% of loaves weigh less than 532.9 grams, leaving about 5% above that mass.

**6. Wait for wind.** Write $T$ for the whole waiting time. Its rate is $\lambda=1/8$ per minute. After six minutes, four additional minutes bring the total to ten. Any wait beyond ten also exceeds six, so the intersection reduces to the longer wait. A continuous time has zero probability of exactly ten minutes.

$$
P(T>10\mid T>6)
=\frac{P(T>10)}{P(T>6)}
=\frac{e^{-10/8}}{e^{-6/8}}
=e^{-(10-6)/8}=e^{-1/2}\approx0.6065.
$$

This equals $P(T>4)$. The elapsed six minutes leave the remaining waiting probability unchanged under the exponential model.

<!-- page -->

### Solutions 7–8

**7. Count a crowd.** Let $X=N(5)$ count cyclists in five minutes. The expected count from Exercise 3 is $m=1.5$. The event $X\ge3$ excludes precisely the counts 0, 1 and 2. Use the Poisson mass formula for each excluded count.

$$
\begin{aligned}
P(X=0)&=e^{-1.5}\frac{1.5^0}{0!}=e^{-1.5},\\
P(X=1)&=e^{-1.5}\frac{1.5^1}{1!}=1.5e^{-1.5},\\
P(X=2)&=e^{-1.5}\frac{1.5^2}{2!}=\frac{2.25}{2}e^{-1.5}=1.125e^{-1.5}.
\end{aligned}
$$

The counts are mutually exclusive. Add their masses and subtract from one.

$$
P(X\ge3)=1-(1+1.5+1.125)e^{-1.5}
=1-3.625e^{-1.5}\approx0.1912.
$$

This calculation keeps the mass at three. Subtracting the cumulative probability through three would instead give the chance of four or more.

**8. Combine clues.** Let $A$ mean zero arrivals by minute five and $B$ mean a first arrival by minute eight. Using $T$ for the first arrival time, $A$ is $T>5$ and $B$ is $T\le8$. Their intersection therefore requires $5<T\le8$. From all waits beyond five remove those beyond eight.

$$
\begin{aligned}
P(A\cap B)&=P(T>5)-P(T>8)\\
&=e^{-0.3(5)}-e^{-0.3(8)}=e^{-1.5}-e^{-2.4}\approx0.1324.
\end{aligned}
$$

To test independence, compare this with the product of the separate probabilities.

$$
P(A)P(B)=e^{-1.5}(1-e^{-2.4})\approx0.2029.
$$

The two numbers differ, so the events are dependent. Once the first five minutes are known to be empty, only three minutes remain for a cyclist to arrive by the deadline. Independence of counts in disjoint intervals does not justify multiplying probabilities for these overlapping windows.

<!-- page -->

### Solutions 9–10

**9. Size a queue.** Write $X$ for arrivals during one minute. Its expected count is $m=2\times1=2$. A capacity of $k$ slots accommodates all jobs when $X\le k$. Start with the Poisson probability $P(X=0)=e^{-2}$. For each subsequent count $j$, the mass is $e^{-2}2^j/j!$. Factor out $e^{-2}$ and add the remaining factors.

| $j$ | $2^j/j!$ | $P(X\le j)$ |
|---:|---:|---:|
| 0 | $1$ | $e^{-2}\approx0.1353$ |
| 1 | $2$ | $3e^{-2}\approx0.4060$ |
| 2 | $4/2=2$ | $5e^{-2}\approx0.6767$ |
| 3 | $8/6=4/3$ | $(19/3)e^{-2}\approx0.8571$ |
| 4 | $16/24=2/3$ | $7e^{-2}\approx0.9473$ |

Three slots fall short of 0.90, and every smaller capacity covers fewer outcomes. Four slots meet the target. Thus four is the smallest adequate capacity.

**10. Pool two sites.** Call the two parks A and B. For one hour the expected counts are $1\times1=1$ and $5\times1=5$. Write $X$ for the number seen. The two conditional zero-count probabilities are $e^{-1}$ and $e^{-5}$. Weight each by its park’s selection probability.

$$
P(X=0)=\frac12e^{-1}+\frac12e^{-5}
\approx\frac{0.367879+0.006738}{2}\approx0.1873.
$$

The average rate is $(1+5)/2=3$ sightings per hour. A single Poisson model with mean three gives zero-count probability $e^{-3}\approx0.0498$. It understates the chance of seeing nothing by about $0.1873-0.0498=0.1375$, or 13.75 percentage points.

Choosing a park fixes the rate for the whole visit. Half of all visits take place at the quiet park. Replacing both rates by their average preserves the mean count but loses the greater chance of an empty hour there.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Choose by the measurement

Let $w=b-a>0$ be an interval width, $\mu$ a center, $\sigma>0$ a standard deviation, $\lambda>0$ an event rate and $m$ an expected count.

| Measurement and model | Mean | Variance | Probability rule |
|:--------------------------|:-------------|:----------|:------------------------------|
| Position, uniform on $[a,b]$ | $(a+b)/2$ | $w^2/12$ | Overlap length divided by $w$ |
| Signed reading, $N(\mu,\sigma^2)$ | $\mu$ | $\sigma^2$ | $F(x)=\Phi((x-\mu)/\sigma)$ |
| Wait, exponential | $1/\lambda$ | $1/\lambda^2$ | $P(T>t)=e^{-\lambda t}$ for $t\ge0$ |
| Count, Poisson | $m$ | $m$ | $P(K=k)=e^{-m}m^k/k!$ |

The Poisson rule uses $m>0$ and integers $k\ge0$. For $m=0$ the count is always zero. The first three models assign zero probability to any single point.

### Four calculations worth keeping

1. **Uniform.** For $U$ uniform on $[0,1)$, set $X=a+wU$. Equal lengths inside the allowed interval receive equal probability.
2. **Gaussian.** Standardize both endpoints. With $\Phi$ the standard normal CDF and $\phi(z)=e^{-z^2/2}/\sqrt{2\pi}$ its density, for $c<d$ use

$$
P(c<X\le d)=\Phi\!\left(\frac{d-\mu}{\sigma}\right)
-\Phi\!\left(\frac{c-\mu}{\sigma}\right).
$$

3. **Exponential.** Generate $T=-\ln(1-U)/\lambda$. The chance of another $t$ units of waiting, given any time already spent waiting, is $e^{-\lambda t}$.
4. **Poisson.** Start with $p_0=e^{-m}$ and use $p_{k+1}=p_k m/(k+1)$. To get $P(K\ge k)$ for $k\ge1$, subtract the masses through $k-1$ from one.

### Connect them to a camera

Independent exponential gaps with the same rate give a Poisson process. In a window of length $t$ the mean count is $m=\lambda t$. Disjoint windows have independent counts. Given one detection in the window, its time is uniform there. A separate Gaussian term can describe signed read noise.

> **The empty exposure.** No arrival by $t$ is exactly the event that the first wait exceeds $t$. Both calculations give $e^{-\lambda t}$. At one expected photon this is about 36.8%. The mean alone would hide that risk.

<!-- page -->

### Mini project · How much light does a digit reader need?

A camera reads handwritten digits on a conveyor belt. Assume constant lighting and a stationary belt during each shot. Longer exposures collect more light but slow the belt.

**Your task.** Test three exposures that give a white pixel 4, 16 or 64 detected photons on average. Choose the shortest one that achieves at least 85% correct readings and average squared pixel error at most 0.025. Predict pixel error on paper, then decide using measured results.

### Step 1. Build a reader with clean images

Use the [scikit-learn digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each row holds an $8\times8$ image with a label giving its correct digit. Divide the 64 pixel values by 16 to scale brightness from 0 to 1. As in Chapter 7, use the first 1,200 rows for training and reserve the other 597 for testing.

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

def predict(images):
    scores = np.column_stack([
        ((images-t)**2).sum(axis=1) for t in templates
    ])
    return scores.argmin(axis=1)

clean = predict(test)
print((clean == truth).sum(), len(test), test.mean())
```

The loop averages matching training rows column by column into a **template**, one average image per digit. Each subtraction compares all images with one template. Summing along `axis=1` adds the 64 squared differences per image. Score columns follow digit order, so `argmin` returns the digit with the smallest score.

The reader gets 526 of 597 test images right, about 88.11%. This is our **baseline**, the result before adding noise. Keep the templates fixed.

<!-- page -->

### Step 2. Derive the error for one pixel

Fix a clean brightness $x$ between 0 and 1. Let $L>0$ be the expected number of photons detected at a white pixel, where $x=1$. At constant lighting, doubling the exposure time doubles $L$. Try $L=4,16,64$.

For this camera, brightness $x$ gives an expected count of $Lx$. Write $K$ for the actual count. The electronics add **read noise** $Z$, a random measurement error in count units. Assume $K$ and $Z$ are independent for this fixed pixel.

$$
K\sim\mathrm{Poisson}(Lx),\qquad Z\sim N(0,1).
$$

For $x=0$ set $K=0$ with certainty. Dividing the recorded count by $L$ returns it to the brightness scale. Denote the reading by $Y=(K+Z)/L$. Its average is

$$
E[Y]=\frac{E[K]+E[Z]}{L}=\frac{Lx+0}{L}=x.
$$

The **mean squared error** (MSE) for this pixel is $E[(Y-x)^2]$. To calculate it, put $U=K-Lx$, the count minus its mean. Now $E[U]=Lx-Lx=0$. Subtracting a constant preserves variance, so $E[U^2]=\operatorname{Var}(U)=\operatorname{Var}(K)=Lx$. Similarly $E[Z^2]=1$. Independence gives $E[UZ]=E[U]E[Z]=0$.

$$
\begin{aligned}
Y-x&=\frac{K+Z-Lx}{L}=\frac{U+Z}{L},\\
E[(Y-x)^2]&=\frac{E[U^2+2UZ+Z^2]}{L^2}\\
&=\frac{Lx+2(0)+1}{L^2}=\frac{x}{L}+\frac{1}{L^2}.
\end{aligned}
$$

**Try a half-bright pixel.** With $x=0.5$ and $L=4$, the photon term is $0.5/4=0.125$. The electronics contribute $1/16=0.0625$. The total is $0.1875$. At a black pixel only the electronics term remains.

<!-- page -->

### Step 3. Predict the error across all test images

Count each pixel position once for every test image. There are $N=597\times64=38{,}208$ positions. Number them from $1$ to $N$. At position $i$, write $x_i$ for the clean value and $Y_i$ for its simulated reading. The average clean brightness is $\bar x=(\sum_{i=1}^N x_i)/N$.

Let $Q$ be the average squared error from one pass over the test images. Use the fact that the expectation of a sum is the sum of the expectations.

$$
\begin{aligned}
Q&=\frac1N\sum_{i=1}^N(Y_i-x_i)^2,\\
E[Q]&=\frac1N\sum_{i=1}^N E[(Y_i-x_i)^2]\\
&=\frac1N\sum_{i=1}^N\left(\frac{x_i}{L}+\frac{1}{L^2}\right)\\
&=\frac{1}{NL}\sum_{i=1}^N x_i+\frac{N}{NL^2}
=\frac{\bar x}{L}+\frac{1}{L^2}.
\end{aligned}
$$

We can compute this prediction before generating a single random number.

```python
levels = [4, 16, 64]
expected = []
for L in levels:
    photon_term = test.mean() / L
    read_term = 1 / L**2
    expected.append(photon_term + read_term)
    print(L, photon_term, read_term, expected[-1])
```

The call `test.mean()` averages all entries. The index `-1` retrieves the most recently added prediction. Here $\bar x\approx0.30310570$. At $L=4$ we expect about $0.30310570/4+1/16=0.075776425+0.0625=0.138276425$. The code keeps the full precision.

**Make a prediction.** Going from $L=4$ to $L=16$ multiplies the exposure by four. The photon contribution falls to one quarter, and the read contribution falls to one sixteenth. Will the fraction of misread digits fall by a factor of four too?

<!-- page -->

### Step 4. Simulate 30 passes at each setting

Generate a fresh photon count and an independent read error at every pixel on every pass. Start the random number generator once so the experiment can be repeated. The method `poisson` accepts a separate mean for every entry of the image array. The method `standard_normal` supplies errors with mean zero and standard deviation one.

```python
camera = np.random.default_rng(910)
repeats = 30
results = []
for L in levels:
    hits = 0
    squared_error = 0.0
    for rep in range(repeats):
        photons = camera.poisson(L * test)
        read = camera.standard_normal(test.shape)
        observed = (photons + read) / L
        guess = predict(observed)
        if rep == 0:
            print("First pass", L, truth[3], guess[3])
        hits += (guess == truth).sum()
        squared_error += ((observed - test)**2).sum()
    accuracy = hits / (repeats * len(test))
    mse = squared_error / (repeats * test.size)
    results.append((hits, accuracy, mse))
    print(L, hits, accuracy, mse)
```

Keep readings below zero or above one. Forcing them back into the interval, called **clipping**, would change the model used in Step 2. The line with `rep == 0` records the true and predicted digits for the fourth test image on the first pass at each setting. Python starts counting at zero.

**Check the denominators.** Each correct prediction contributes one to `hits`. The **accuracy** is the fraction correct among $30\times597=17{,}910$ predictions. The measured MSE uses all $30\times38{,}208=1{,}146{,}240$ pixel readings. In NumPy, `len(test)` counts rows and `test.size` counts individual entries.

<!-- page -->

### Step 5. Compare one image with the whole experiment

The top row shows the fourth test image. We chose it because it is the first example the reader gets right on clean input and wrong on the first pass at $L=4$. Look at the dark gap on the right side of the upper stroke. A few bright pixels there can make the five look like a nine.

![The same handwritten five at three simulated exposures. The display uses a fixed color scale from zero to one. Calculations use the full readings. The lower rows summarize all 597 test images.](figures/ch09-project.png)

**Check the pixel model.** At $L=4$ the measured MSE exceeds the theoretical prediction by about $0.00027510$ when we subtract before rounding. At $L=64$ both round to $0.004980$. Their unrounded difference is about $0.0000000132$. Independent repetitions should give slightly different results.

**Check the reader.** It gets 13,501, 15,217 and 15,590 predictions right out of 17,910 at the three settings. The first increase in exposure reduces the number of mistakes from $17{,}910-13{,}501=4{,}409$ to $17{,}910-15{,}217=2{,}693$. That is a factor of about $4{,}409/2{,}693=1.64$, far short of four.

<!-- page -->

### Reference decision · Which exposure should we choose?

Check the original requirements using the unrounded results. The function `zip` pairs each exposure with the corresponding theoretical prediction and simulation result. The function `abs` gives the magnitude of their difference.

```python
eligible = []
for L, target, result in zip(levels, expected, results):
    hits, accuracy, mse = result
    print(L, abs(mse - target))
    if accuracy >= 0.85 and mse <= 0.025:
        eligible.append(L)

print("Choice", min(eligible) if eligible else "None")
```

At $L=4$ both tests fail. At $L=16$ the pixel error is low enough and the accuracy rounds to 85% if we report only whole percentages. Does it qualify?

$$
0.85\times17{,}910=15{,}223.5.
$$

The number correct must be an integer, so we need at least 15,224. The reader got 15,217 right, missing the target by **seven predictions**.

**Choose $L=64$ among these settings.** It achieved about 87.05% accuracy with a measured MSE of about 0.004980. It is the only setting that passed both checks in this run. Intermediate settings remain untested.

### Why the two measures tell different stories

Squared error gives every pixel the same weight. A change to one part of a stroke can switch the winning template even when most pixels barely change. Also, the clean reader already makes $597-526=71$ mistakes. More light alone cannot repair all the reader's weaknesses.

**Before buying a camera**, try intermediate exposures and repeat with new random seeds. A margin of seven predictions can be sensitive to chance. These 30 passes reuse the same handwritten examples. Test the chosen setting on fresh handwriting and real camera readings before relying on it.

> **Next chapter.** How often does a specific digit receive a specific prediction? In Chapter 10 we will study joint, marginal and conditional distributions to connect those two outcomes.
