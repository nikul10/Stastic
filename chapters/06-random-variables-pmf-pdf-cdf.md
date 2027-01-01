# Chapter 6 · Random variables, PMFs, PDFs and CDFs

## 1. Why it matters in AI

Suppose a system reads handwritten digits on forms. It can accept a reading automatically or send the image to a person for review. Two people want a number from you before the system goes live.

- The reviewer receives images in pairs. **How often will both images need attention?**
- The person running the software measures how long each prediction takes. **How often will a prediction take more than half a second but at most eight tenths of a second?**

Both questions ask for probabilities. The first counts reviews. The possible answers per pair are 0, 1 and 2. The second measures time. We can imagine finer and finer measurements between 0.5 and 0.8 seconds.

A **random variable** is a rule that turns the outcome of a chance experiment into a number. We choose the rule to match the question. For the reviewer we count referrals. For the software operator we read a clock. Once we choose a rule, we need a way to describe where its probability goes.

### A real example from handwriting recognition

Return to [scikit-learn’s handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each of the 1,797 images consists of 64 little squares called **pixels**. A pixel has a value from 0 through 16. Larger values represent stronger strokes. Call a pixel **bright** when its value is at least 8.

Suppose you want to inspect images that contain unusually many bright pixels. You can afford to check at most 10% of the collection. A colleague suggests choosing a cutoff that leaves at least 90% of images at or below it. Should you send images *at* the cutoff to the reviewer?

In the mini project you will see why that one word changes the queue by **121 images**. The images are real. The review policy and the timing models we use for practice are hypothetical.

> **Your goal.** Translate a sentence into an event about a number. Decide whether to add individual probabilities, measure an area or subtract two running totals. Explain exactly which endpoints you include.

<!-- page -->

## 2. Prerequisites and a short recap

### Start with outcomes

A **sample space** $\Omega$ (capital omega) lists the possible outcomes of an experiment. Write $\omega$ (lowercase omega) for a single outcome. An **event** is a collection of outcomes to which we can assign a probability. Write $P(A)$ for the probability of event $A$.

The **complement** $A^c$ contains everything outside $A$, so $P(A^c)=1-P(A)$. Two events are **disjoint** if they share no outcomes. We can add the probabilities of disjoint events. Two events are **independent** if the chance of both is the product of their probabilities.

### Read a function and an interval

A **function** is a rule with one output for each allowed input. For example, $g(t)=t^2$ means multiply the input by itself. At $t=0.5$ we get $g(0.5)=0.5\cdot0.5=0.25$. On a graph we read the input horizontally and the output vertically.

Let $a$ and $b$ be numbers with $a<b$. An **interval** is a stretch of the number line. A square bracket includes its end. A round parenthesis leaves that end out.

| Interval | Condition on a value $x$ | In words |
|:--|:--|:--|
| $(a,b]$ | $a<x\le b$ | Above $a$, at most $b$ |
| $[a,b)$ | $a\le x<b$ | At least $a$, below $b$ |
| $[a,b]$ | $a\le x\le b$ | Include both ends |
| $(a,b)$ | $a<x<b$ | Exclude both ends |

### Add a list and measure an area

The symbol $\sum$ (capital sigma) abbreviates addition. The **index** $i$ counts positions. For three numbers $w_1,w_2,w_3$,

$$
\sum_{i=1}^3 w_i=w_1+w_2+w_3.
$$

A rectangle of width $w$ and height $h$ has area $wh$. A diagonal splits it into two equal triangles, so each has area $wh/2$. These two facts will carry us through the timing calculations. We will build the calculus we need from them.

<!-- page -->

## 3. Intuition in plain English

### One tray for each possible count

Imagine a mailroom with three trays labeled 0, 1 and 2. Every envelope contains the decisions for two images in order. Write A for automatic acceptance and R for review. An envelope marked AR means the first image was accepted and the second was sent for review.

Assume each decision has a one-half chance of review, independently of the other. Each ordered pair has probability $(1/2)(1/2)=1/4$. Let $X$ count the R's. Sorting the envelopes by $X$ gives the picture below.

![Two different envelopes land in tray 1. Combining their chances gives that tray half the total probability.](figures/ch06-mapping.svg)

The answer to the reviewer’s opening question is $P(X=2)=1/4$. Only RR sends both images for review.

Close the envelopes. You can still answer “How often does exactly one image need review?” The middle tray holds half the probability. You can also answer “How often does at most one need review?” Add the first two trays to get $1/4+1/2=3/4$. But if you want to know *which* image needed review, the middle tray alone cannot tell you.

### Spread the same total over a strip

Now imagine spreading one scoop of sand along a strip marked in seconds. The sand is deeper where times are more common over short stretches. Slide a divider from left to right. The amount swept up so far answers “How often are we done by now?”

The two pictures suggest three ways to look at probability. We can weigh one tray, read the depth along the strip or keep a running total. Reading the depth alone misses the width of the stretch we want.

> **Pause here.** With the divider just past tray 1, the running total is $3/4$. Slide it to 1.9. No new tray has entered, so the total is still $3/4$. What changes at exactly 2?

<!-- page -->

## 4. Formal definitions

### 4.1 From an outcome to a number

Write $\mathbb R$ for the set of real numbers, the points on a number line. A real-valued **random variable** $X$ is a function from $\Omega$ to $\mathbb R$. In symbols,

$$
X:\Omega\longrightarrow\mathbb R,\qquad \omega\longmapsto X(\omega).
$$

The first arrow gives the input and output sets. The second says that a particular outcome $\omega$ produces the number $X(\omega)$. We require that for every real threshold $x$, the outcomes with $X(\omega)\le x$ form an event. This lets us ask the probability question at every threshold. In our finite examples every subset is an event.

The capital $X$ names the rule. A lowercase $x$ names a fixed number we might compare it with. The rule stays fixed while the outcome varies. In the mailroom, $X(\mathrm{AR})=1$ and $X(\mathrm{RA})=1$.

| Expression | What it means | In the mailroom |
|:--|:--|:--|
| $X$ | Rule applied to an envelope | Count R's |
| $X(\mathrm{RR})$ | A value of the rule | $2$ |
| $\{X=1\}$ | Event giving the value 1 | $\{\mathrm{AR},\mathrm{RA}\}$ |
| $P(X=1)$ | Probability of that event | $1/2$ |

The **distribution** of $X$ tells us the probabilities of its values falling in sets such as intervals. For a set of numbers $B$ such as $[0,1]$, the symbol $\in$ means “belongs to.” The event $X\in B$ collects all outcomes whose numbers land in $B$. Thus

$$
P(X\in B)=P\big(\{\omega\in\Omega:X(\omega)\in B\}\big).
$$

Read the colon inside the braces as “such that.” In the mailroom, $B=[0,1]$ collects AA, AR and RA.

**Can two rules have the same distribution?** Give the first image a 1 for review and a 0 otherwise. Do the same separately for the second. Both rules give 1 half the time. On AR the two outputs are 0 and 1. A distribution tells us how often a rule gives each answer. It need not identify the rule.

<!-- page -->

### 4.2 Discrete variables and probability mass

A set is **countable** if it is finite or its elements can be listed in a sequence indexed by the positive integers. For example, $0,1,2,\ldots$ is countable. A **discrete** random variable puts all its probability on a countable set. A count of reviews is discrete. So is a price recorded in whole cents, even when there are many possible prices.

The **probability mass function**, or **PMF**, of a discrete $X$ assigns a probability to each value $x$.

$$
p_X(x)=P(X=x).
$$

The subscript $X$ tells us which variable the function describes. Let $S$ be the list of values with positive mass. We call it the **discrete support** here. For our review count, $S=\{0,1,2\}$.

| $x$ | Outcomes that give $x$ | $p_X(x)$ |
|--:|:--|--:|
| 0 | AA | $1/4$ |
| 1 | AR, RA | $1/4+1/4=1/2$ |
| 2 | RR | $1/4$ |
| Any other number | None | $0$ |

A valid PMF obeys two checks. Each value is nonnegative and the total is one.

$$
p_X(x)\ge 0,\qquad \sum_{x\in S} p_X(x)=1.
$$

The sum visits each value in $S$ once. If the list is infinite, add its first few terms, then more and more. The running total must approach 1.

**Why the checks work.** Each mass is an event probability, so it cannot be negative. Events $X=x$ at different values are disjoint because a single outcome produces one number. Together the events over $S$ carry all the probability. Adding their masses therefore gives 1. In the example this reads $1/4+1/2+1/4=1$.

> **A useful distinction.** A PMF can take a number as input even if $X$ cannot produce it. Asking for $p_X(1.5)$ is legitimate. Its value is zero because no envelope goes in a tray labeled 1.5.

<!-- page -->

### 4.3 The running total for any random variable

The **cumulative distribution function**, or **CDF**, of $X$ is

$$
F_X(x)=P(X\le x).
$$

“Cumulative” means we keep everything up to and including the threshold. For the discrete example, add the masses of the trays already reached. On a graph a **filled dot** gives the actual value at a boundary. An **open dot** marks a value approached along a segment that excludes that endpoint.

![Each PMF stem contributes a jump of the same height to the CDF. The flat pieces extend until the next possible count.](figures/ch06-steps.svg)

For example, $F_X(1)=1/4+1/2=3/4$. Write $F_X(1^-)$ for the value approached from below, just before reaching 1. Here it is $1/4$. The increase is $3/4-1/4=1/2$, exactly the mass at 1. At 2 the running total finally reaches 1.

### What every CDF must do

- Its values lie between 0 and 1. Moving the threshold right can only add outcomes. A function that never decreases is **nondecreasing**.
- It approaches 0 far to the left and 1 far to the right. For a variable with no largest possible value, it may approach 1 without reaching it at any finite threshold.
- It is **right-continuous**. Approach a threshold from larger values and the CDF approaches its value at that threshold. A jump is allowed on arrival from the left.

The same definition will work for waiting times and even for a mixture of immediate and delayed responses.

<!-- page -->

### 4.4 A little calculus · From rectangles to an integral

We need a way to measure area under a curve. Start with a nonnegative height function $g(u)$, where $u$ is a position between $a$ and $b$. Divide $[a,b]$ into $n$ equal strips, with $n$ a positive integer. Write $\Delta u$ (“delta u”) for the width of each strip. The widths add up to $b-a$, so

$$
n\Delta u=b-a,\qquad \Delta u=\frac{b-a}{n}.
$$

The first strip ends at $a+\Delta u$, the second at $a+2\Delta u$ and strip $i$ at $u_i=a+i\Delta u$. Approximate each strip by a rectangle of height $g(u_i)$. Multiply height by width, then add the rectangles.

$$
A_n=\sum_{i=1}^n g(u_i)\Delta u.
$$

**Try four rectangles.** Let $g(u)=2u$ from 0 to 1. Take $n=4$, so $\Delta u=1/4$. The right ends are $1/4,1/2,3/4,1$. The heights are $1/2,1,3/2,2$. Thus

$$
A_4=\left(\frac12+1+\frac32+2\right)\frac14
=\frac54=1.25.
$$

The true area is a triangle of base 1 and height 2. It is $1\cdot2/2=1$. Using right ends overcounts because the line rises. In each strip the extra triangle has base $1/n$ and height $2/n$. Its area is $(1/n)(2/n)/2=1/n^2$. All $n$ triangles together add $n/n^2=1/n$ too much.

So $A_n=1+1/n$. At 100 strips we get 1.01. At 10,000 we get 1.0001. We can get as close to 1 as we wish by taking enough strips. We call 1 the **limit** of these sums.

The **definite integral** is the limiting area for the curves we will use. The symbol $\int$ is a stretched S for sum. The numbers on it mark the endpoints. The $du$ names the variable along the horizontal axis.

$$
\int_a^b g(u)\,du=\lim_{n\to\infty} A_n.
$$

Read $n\to\infty$ as “as the number of strips grows without bound.” For the simple bounded curves in this chapter, the limit is the same wherever we sample the height within each strip.

<!-- page -->

### 4.5 Probability density and continuous measurements

Let $T$ be the time a prediction takes, measured in seconds. Model it as able to vary continuously. A **probability density function**, or **PDF**, is a nonnegative function $f_T$ whose area gives the probability of every interval. For real $a<b$,

$$
P(a<T\le b)=\int_a^b f_T(u)\,du,\qquad
\int_{-\infty}^{\infty} f_T(u)\,du=1.
$$

The second integral covers the whole number line. Imagine extending the left boundary farther left and the right boundary farther right until the area approaches its total. The symbols $-\infty$ and $\infty$ describe those directions. All our densities vanish outside finite intervals.

We will call a variable with a PDF **continuous** in this chapter. The precise name is *absolutely continuous*. Some distributions with no jumps still lack a density. They lie beyond these examples.

### Why an exact time has probability zero

For a variable with a density, the area of a single point $t$ is zero. For instance, suppose a density never exceeds 2. Surround $t$ by a strip of positive width $w$. Any probability at $t$ must fit inside the strip, whose area is at most $2w$. We can make $w$ arbitrarily small, so no positive probability can sit at $t$.

It follows that including an endpoint makes no difference for a variable with a PDF. The density height itself has units of probability **per second**. Multiply the **average height** over an interval by its width in seconds to obtain the exact probability. The seconds cancel. Using just one height gives an approximation in general. A density can exceed 1.

### A distribution can have both parts

A **point mass** is positive probability at one exact value. A **mixed distribution** can have a point mass and a part spread out by a density. Imagine a timer that records zero extra computation when it reuses an earlier prediction, and a continuously varying duration otherwise. At zero the CDF jumps. Above zero it grows as area accumulates.

> **Choose the right description.** A list of point masses misses the spread-out part. Integrating an ordinary density misses the jump. The CDF records both. Use it whenever you are unsure how an endpoint behaves.

<!-- page -->

## 5. Derivations, step by step

### 5.1 Gather outcomes, then gather values

**Step 1. Find the outcomes behind one value.** In a finite sample space, let $B_x$ be the set of outcomes that give $X=x$. In the review example $B_1=\{\mathrm{AR},\mathrm{RA}\}$. Only one outcome occurs on a trial, so we can add the probabilities of its possible outcomes.

$$
p_X(x)=P(X=x)=P(B_x)=\sum_{\omega\in B_x}P(\{\omega\}).
$$

Here $\{\omega\}$ is the event containing just $\omega$. The formula works even if some outcomes are more likely than others. Only for equally likely outcomes can we divide the number in $B_x$ by the total number of outcomes.

**Step 2. Gather the values up to a threshold.** Each qualifying outcome belongs to exactly one $B_x$. For any discrete $X$ we therefore sum the masses of all qualifying values. Use $s$ for a value from the support $S$, reserving $x$ for the threshold.

$$
F_X(x)=P(X\le x)=\sum_{\substack{s\in S\\s\le x}}p_X(s).
$$

**Step 3. Write the whole rule.** In the example there are four regions. Start below the first mass with zero. Add the new mass when the threshold reaches each tray.

| Threshold | Trays included | Running total |
|:--|:--|:--|
| $x<0$ | None | $0$ |
| $0\le x<1$ | 0 | $0+1/4=1/4$ |
| $1\le x<2$ | 0 and 1 | $1/4+1/2=3/4$ |
| $x\ge2$ | All | $3/4+1/4=1$ |

A **piecewise function** gives a different expression in each region. Read the row whose condition holds.

$$
F_X(x)=
\begin{cases}
0 & x<0,\\
1/4 & 0\le x<1,\\
3/4 & 1\le x<2,\\
1 & x\ge2.
\end{cases}
$$

Check a value between trays. At $x=1.3$ the PMF is zero and the CDF is $3/4$. The two functions answer different questions about the same number.

<!-- page -->

### 5.2 Why a jump equals a point probability

**Step 1. Follow a moving threshold.** Fix $x$. Let the positive integer $n$ grow. The thresholds $x-1/n$ move up toward $x$ while staying strictly below it. Every number less than $x$ eventually falls below one of those thresholds. The number $x$ itself never does.

The corresponding events expand. Their probabilities approach the probability of everything they eventually include. To see why, keep the first event and then the **new** outcomes at each step. These pieces are disjoint. The sum of their probabilities up to step $n$ is the probability at that step. Adding all the pieces gives the probability of their union, by the addition rule for countably many disjoint events.

Thus the left-hand limit, written $F_X(x^-)$, is

$$
F_X(x^-)=\lim_{n\to\infty} P(X\le x-1/n)=P(X<x).
$$

**Step 2. Approach from the right.** The thresholds $x+1/n$ decrease toward $x$. This time use the complementary events $X>x+1/n$. They expand to include every value strictly greater than $x$. Subtract their probabilities from 1.

$$
\begin{aligned}
\lim_{n\to\infty} F_X(x+1/n)
&=1-\lim_{n\to\infty}P(X>x+1/n)\\
&=1-P(X>x)\\
&=P(X\le x)=F_X(x).
\end{aligned}
$$

All thresholds between $x$ and $x+1/n$ have CDF values between the same two bounds. This proves right continuity. The shrinking gap on the left likewise gives the left-hand limit.

**Step 3. Separate the equality case.** The event $X\le x$ includes the two disjoint possibilities $X<x$ and $X=x$. Add, substitute and subtract.

$$
\begin{aligned}
P(X\le x)&=P(X<x)+P(X=x),\\
F_X(x)&=F_X(x^-)+P(X=x),\\
P(X=x)&=F_X(x)-F_X(x^-).
\end{aligned}
$$

For integer-valued $X$ and an integer $k$, the last allowed value below $k$ is at most $k-1$. Thus $X<k$ means $X\le k-1$, and $p_X(k)=F_X(k)-F_X(k-1)$. This shortcut can fail if values occur between $k-1$ and $k$.

<!-- page -->

### 5.3 Use a CDF to measure an interval

Suppose $a<b$. We want $P(a<X\le b)$. Imagine the divider has already swept up everything at or below $b$. Which part do we need to take out?

**Step 1. Split the larger event.** For an outcome with $X\le b$, either $X\le a$ or $a<X\le b$. No value belongs to both pieces.

$$
P(X\le b)=P(X\le a)+P(a<X\le b).
$$

**Step 2. Subtract what we swept up too early.**

$$
\begin{aligned}
P(X\le b)-P(X\le a)&=P(a<X\le b),\\
P(a<X\le b)&=F_X(b)-F_X(a).
\end{aligned}
$$

**Step 3. Move either bracket.** To keep $a$, remove only $X<a$. To leave out $b$, start from $X<b$. Section 5.2 tells us the two strict probabilities are $F_X(a^-)$ and $F_X(b^-)$. This gives all four choices.

| Desired event | Start with | Remove | Result |
|:--|:--|:--|:--|
| $a<X\le b$ | $X\le b$ | $X\le a$ | $F_X(b)-F_X(a)$ |
| $a\le X\le b$ | $X\le b$ | $X<a$ | $F_X(b)-F_X(a^-)$ |
| $a<X<b$ | $X<b$ | $X\le a$ | $F_X(b^-)-F_X(a)$ |
| $a\le X<b$ | $X<b$ | $X<a$ | $F_X(b^-)-F_X(a^-)$ |

**Step 4. Keep only an upper tail.** An **upper tail** is the part above a cutoff, such as a wait longer than a deadline. Take the complement of the excluded part.

$$
\begin{aligned}
P(X>b)&=1-P(X\le b)=1-F_X(b),\\
P(X\ge b)&=1-P(X<b)=1-F_X(b^-).
\end{aligned}
$$

> **Check with the trays.** $P(X>1)=1-3/4=1/4$ keeps RR alone. $P(X\ge1)=1-1/4=3/4$ also keeps AR and RA. The difference $3/4-1/4=1/2$ is exactly the probability at the cutoff.

<!-- page -->

### 5.4 Build a density and its CDF from a line

Return to the timer. Let $T$ be the numerical time in seconds. Suppose all times fall between 0 and 1. We want a density that starts at zero and rises along a straight line. This is a model for practice. We would need measurements to justify it for a real service.

**Step 1. Choose the height scale.** A straight line through zero has the form $f_T(t)=ct$, where $c$ is an unknown positive multiplier and $t$ is a time between 0 and 1. Let the density be zero outside that interval. At 1 the height is $c\cdot1=c$. The triangle must have area 1.

$$
\frac{\text{base}\cdot\text{height}}{2}=1
\quad\Longrightarrow\quad
\frac{1\cdot c}{2}=1
\quad\Longrightarrow\quad c=2.
$$

Choosing the scale so that total probability is 1 is called **normalizing**. Our PDF, in units of probability per second, is

$$
f_T(t)=\begin{cases}
2t & 0\le t\le1,\\
0 & \text{otherwise}.
\end{cases}
$$

**Step 2. Accumulate area up to $t$.** At a threshold $t$ between 0 and 1, the smaller triangle begins at 0 and ends at $t$. Its base is $t-0=t$. Its height is $2t$. We use $u$ for a position inside the integral so $t$ remains the fixed upper endpoint.

$$
\begin{aligned}
F_T(t)&=P(T\le t)\\
&=\int_{-\infty}^{t} f_T(u)\,du\\
&=\int_0^t 2u\,du\\
&=\frac{t\cdot 2t}{2}=\frac{2t^2}{2}=t^2.
\end{aligned}
$$

**Step 3. Extend the CDF to every threshold.** Below zero no area has accumulated. At 1 all the area has accumulated and moving further right adds nothing.

$$
F_T(t)=\begin{cases}
0 & t<0,\\
t^2 & 0\le t\le1,\\
1 & t>1.
\end{cases}
$$

At two seconds this rule gives 1. Extending the middle formula to two seconds would give $2^2=4$, an impossible probability.

<!-- page -->

### 5.5 The timer question, two ways

What is the probability that a prediction takes more than 0.5 seconds but at most 0.8 seconds? This means $0.5<T\le0.8$.

![The shaded area under the density on the left equals the increase in the CDF on the right. Only the part between 0 and 1 second is shown.](figures/ch06-area.svg)

**Method 1. Subtract running totals.** Use the CDF because both endpoints are inside its middle region.

$$
\begin{aligned}
P(0.5<T\le0.8)&=F_T(0.8)-F_T(0.5)\\
&=0.8^2-0.5^2\\
&=0.64-0.25=0.39.
\end{aligned}
$$

**Method 2. Cut up the shaded area.** The left edge has height $2(0.5)=1$ and the right edge has height $2(0.8)=1.6$. Draw a horizontal line at height 1. Below it is a rectangle. Above it is a triangle. Both have width $0.8-0.5=0.3$.

$$
\begin{aligned}
\text{Rectangle}&=0.3(1)=0.30,\\
\text{Triangle}&=0.3(1.6-1)/2=0.3(0.6)/2=0.09,\\
\text{Probability}&=0.30+0.09=0.39.
\end{aligned}
$$

The height at 0.8 is 1.6 **per second**. The probability of exactly 0.8 seconds is zero. The probability of the whole shaded interval is 39%. These are three different readings of the same graph.

<!-- page -->

### 5.6 A little calculus · Recover density from a CDF

The **slope** of a line is the vertical change divided by the horizontal change. For a curve, first draw a line between two points. Let their horizontal positions be $t$ and $t+h$, where $h$ is a nonzero change in time. The **average slope** of the CDF between them is

$$
\frac{F_T(t+h)-F_T(t)}{(t+h)-t}
=\frac{F_T(t+h)-F_T(t)}{h}.
$$

For $h>0$ the numerator is $P(t<T\le t+h)$. Dividing by the width gives the **average density** on the strip. For $h<0$ the numerator and denominator both reverse sign, giving the average density on the strip to the left.

If the slopes approach the same finite number as $h$ approaches zero from either side, we call that number the **derivative** at $t$. Write it as $F_T'(t)$, read “F prime at t.”

**Find it for the timer.** Fix $0<t<1$. Take $h$ small enough to stay inside this interval. Expand the square before dividing.

$$
\begin{aligned}
\frac{F_T(t+h)-F_T(t)}{h}
&=\frac{(t+h)^2-t^2}{h}\\
&=\frac{t^2+2th+h^2-t^2}{h}\\
&=\frac{2th+h^2}{h}\\
&=\frac{h(2t+h)}{h}=2t+h.
\end{aligned}
$$

Canceling $h$ was allowed because $h\ne0$. Now take the limit.

$$
F_T'(t)=\lim_{h\to0}(2t+h)=2t=f_T(t).
$$

**Why this works more generally.** If a density is continuous at $t$, its heights on a sufficiently narrow strip are all as close to $f_T(t)$ as we wish. Their average lies between the lowest and highest bounds on those heights. As the strip shrinks, the average approaches $f_T(t)$. Thus the derivative of the CDF recovers the density at such points.

At 1 the timer CDF has slope 2 on approach from the left and 0 on the right. No single derivative exists there. Changing the PDF at that one point leaves every area unchanged. At a jump in a CDF we must measure the jump separately.

<!-- page -->

### 5.7 Read the CDF backward

We know how to ask what fraction of predictions finish by a deadline. Now reverse the question. **How short can a deadline be if at least 90% must finish by then?**

For a target fraction $q$ with $0<q<1$, the **quantile** $Q_X(q)$ is the smallest threshold $x$ with $F_X(x)\ge q$. The symbol $\min$ means the smallest member of a set.

$$
Q_X(q)=\min\{x\in\mathbb R:F_X(x)\ge q\}.
$$

A **percentile** expresses the target as a percentage. The 90th percentile uses $q=0.90$. Move a horizontal line at height $q$ across the CDF and take the first position where the running total reaches or passes the line. Right continuity makes the first crossing count.

**Step 1. Invert a rising curve.** For the timer, $0<q<1$ puts the first crossing inside $[0,1]$. Squaring preserves order for nonnegative numbers. The **square root** $\sqrt q$ is the nonnegative number whose square is $q$. Write $\Longleftrightarrow$ for “if and only if.” Each of the following conditions then implies the others.

$$
F_T(t)\ge q\quad\Longleftrightarrow\quad
t^2\ge q\quad\Longleftrightarrow\quad t\ge\sqrt q
\qquad(0\le t\le1).
$$

The smallest qualifying value is $Q_T(q)=\sqrt q$. For 90% this gives $\sqrt{0.90}\approx0.94868$ seconds. If deadlines come in whole hundredths, check both neighbors. At 0.94 we get $0.94^2=0.8836$. At 0.95 we get $0.95^2=0.9025$. Choose 0.95.

**Step 2. Handle a jump.** For the review count, $F_X(0)=0.25$ and $F_X(1)=0.75$. A target of 0.60 first succeeds at 1. The answer is $Q_X(0.60)=1$ even though the CDF never equals 0.60.

**Step 3. Know which way to round.** For an integer count, write the possible values in increasing order with the CDF beside each one. Start at the smallest value and stop at the first row where the running total meets the target. For example, $Q_X(0.75)=1$ because equality is enough. At $q=0.751$, tray 1 falls short, so $Q_X(0.751)=2$. A tiny change in the target can require an entire extra review slot.

> **A capacity rule.** If a team handles up to $c$ items, the chance of exceeding its capacity is $1-F_X(c)$. Choosing $c=Q_X(0.90)$ makes that chance at most 10%. A jump may leave unused capacity.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · How much time should a reviewer reserve?

The same two images arrive together. Independently, each has probability $1/2$ of needing review. Opening a batch costs 2 minutes if at least one image needs review. Each reviewed image then takes 3 minutes. Find the distribution of the total review time $Y$ in minutes. How often will 5 minutes be enough?

**Step 1. Translate the policy.** The count $X$ determines whether we open the batch. When $X=0$ there is no work. When $X>0$ we pay the opening cost once and add $3X$.

$$
Y=\begin{cases}
0 & X=0,\\
2+3X & X>0.
\end{cases}
$$

**Step 2. Apply the rule to every outcome.** The four ordered pairs are equally likely because both decisions have probability $1/2$ for each result and are independent.

| Outcome | $X$ | Minutes of work $Y$ | Probability |
|:--|--:|:--|--:|
| AA | 0 | $0$ | $1/4$ |
| AR | 1 | $2+3(1)=5$ | $1/4$ |
| RA | 1 | $2+3(1)=5$ | $1/4$ |
| RR | 2 | $2+3(2)=8$ | $1/4$ |

**Step 3. Group equal times.** Two different rows produce 5. Their probabilities add. The complete PMF is

$$
p_Y(0)=1/4,\qquad p_Y(5)=1/4+1/4=1/2,\qquad p_Y(8)=1/4,
$$

with zero at every other value. Its total is $1/4+2/4+1/4=1$.

**Step 4. Answer the scheduling question.** Five minutes suffice when the work finishes at or before minute 5.

$$
P(Y\le5)=F_Y(5)=p_Y(0)+p_Y(5)=1/4+1/2=3/4.
$$

If the reviewer must finish *before* minute 5, only AA qualifies. That probability is $1/4$. This is a time variable with a PMF. The kind of measurement alone cannot tell you which model to use.

<!-- page -->

### Example 2 · Intermediate · Reconstruct a score table

A program assigns a **score**, a number used to rank how urgently an image needs inspection. You receive only a CDF for the score $S$ of a randomly selected image. The number $s$ below is a possible cutoff.

$$
F_S(s)=\begin{cases}
0 & s<0.2,\\
0.35 & 0.2\le s<0.5,\\
0.80 & 0.5\le s<0.9,\\
1 & s\ge0.9.
\end{cases}
$$

Find the PMF. Compare the policies “inspect scores of at least 0.5” and “inspect scores above 0.5.” Find the 80th percentile.

**Step 1. Identify changes.** The CDF is constant except at 0.2, 0.5 and 0.9. Read the row before each threshold for the left limit, then the row that includes the threshold for the actual value.

| $s$ | $F_S(s^-)$ | $F_S(s)$ | Difference $p_S(s)$ |
|--:|--:|--:|:--|
| 0.2 | 0 | 0.35 | $0.35-0=0.35$ |
| 0.5 | 0.35 | 0.80 | $0.80-0.35=0.45$ |
| 0.9 | 0.80 | 1 | $1-0.80=0.20$ |

The three masses sum to $0.35+0.45+0.20=1$. There is no probability left elsewhere.

**Step 2. Compute the two queues.** A score at least 0.5 excludes only scores strictly below 0.5. A score above 0.5 excludes the entire first two groups.

$$
\begin{aligned}
P(S\ge0.5)&=1-F_S(0.5^-)=1-0.35=0.65,\\
P(S>0.5)&=1-F_S(0.5)=1-0.80=0.20.
\end{aligned}
$$

The first policy inspects an extra $0.65-0.20=0.45$ of all images. That is exactly the middle row's mass.

**Step 3. Find the first crossing.** Every threshold below 0.5 has cumulative probability at most 0.35. At 0.5 the CDF reaches 0.80. Therefore $Q_S(0.80)=0.5$. The numbers printed on the scores tell us their order. Their frequencies come from the distribution.

<!-- page -->

### Example 3 · Intermediate · Why does the timer show 0.80?

Assume the timer model $F_T(t)=t^2$ for $0\le t\le1$. A display rounds the time to the nearest hundredth of a second, with exact halfway cases going up. Let $R$ be the displayed number. Find $P(R=0.80)$ and compare it with $P(T=0.80)$.

**Step 1. Locate the display boundaries.** The neighboring readings are 0.79 and 0.81. The halfway points are

$$
\frac{0.79+0.80}{2}=\frac{1.59}{2}=0.795,\qquad
\frac{0.80+0.81}{2}=\frac{1.61}{2}=0.805.
$$

The lower tie rounds to 0.80. The upper tie rounds to 0.81. So the event $R=0.80$ is exactly $0.795\le T<0.805$.

**Step 2. Accumulate area.** The underlying time has a PDF, so either choice of endpoint inclusion gives the same probability.

$$
\begin{aligned}
P(R=0.80)
&=P(0.795\le T<0.805)\\
&=F_T(0.805)-F_T(0.795)\\
&=(0.805)^2-(0.795)^2\\
&=0.648025-0.632025\\
&=0.016.
\end{aligned}
$$

**Step 3. Check using geometry.** The interval is $0.805-0.795=0.010$ seconds wide. The two heights are $2(0.795)=1.59$ and $2(0.805)=1.61$ per second. Split the area into a rectangle and a triangle as in Section 5.5.

$$
1.59(0.010)+\frac{(1.61-1.59)(0.010)}2
=0.0159+0.0001=0.016.
$$

**Step 4. Interpret the two numbers.** The model assigns probability zero to any single unrounded instant, including $T=0.80$. The display collects a whole interval into one reading. That reading has mass 0.016, or 1.6%. On a log of displayed readings, an equality filter can return many matches.

<!-- page -->

### Example 4 · Hard · A system that sometimes answers immediately

A **cache** stores earlier answers for reuse. In a toy model 20% of requests find their answer there and need zero extra computation. The other 80% require a fresh prediction. Given a fresh prediction, the extra time follows our triangular density $2t$ on $[0,1]$. Let $W$ be the extra time in seconds for any request.

Find the CDF, compare the intervals $[0,0.5]$ and $(0,0.5]$, and find the median, here defined as $Q_W(0.5)$.

**Step 1. Split by the source of the answer.** Write $C$ for a cache hit. For $0\le w\le1$ every hit qualifies, so $P(W\le w\mid C)=1$. Among fresh predictions the chance of finishing by $w$ is $w^2$. Use the law of total probability from Chapter 4.

$$
\begin{aligned}
F_W(w)&=P(C)P(W\le w\mid C)+P(C^c)P(W\le w\mid C^c)\\
&=0.2(1)+0.8(w^2)=0.2+0.8w^2.
\end{aligned}
$$

For $w<0$ the CDF is zero. For $w>1$ it is one. At zero the value jumps from 0 to $0.2+0.8(0)^2=0.2$. Above zero the density of the continuous part is $0.8(2w)=1.6w$ up to 1. Its area is $1(1.6)/2=0.8$, leaving 0.2 at zero.

**Step 2. Move the lower bracket.** First compute $F_W(0.5)=0.2+0.8(0.25)=0.2+0.2=0.4$. Now subtract the unwanted part.

$$
\begin{aligned}
P(0\le W\le0.5)&=0.4-F_W(0^-)=0.4-0=0.4,\\
P(0<W\le0.5)&=0.4-F_W(0)=0.4-0.2=0.2.
\end{aligned}
$$

**Step 3. Find the median.** The jump to 0.2 falls short of 0.5. After the jump the curve rises steadily, so solve for equality there.

$$
\begin{aligned}
0.2+0.8w^2&=0.5,\\
0.8w^2&=0.5-0.2=0.3,\\
w^2&=0.3/0.8=0.375,\\
w&=\sqrt{0.375}\approx0.6124.
\end{aligned}
$$

The median is about 0.6124 seconds. The 10th percentile is zero because the very first jump already reaches 20%.

<!-- page -->

### Example 5 · Hard · A race between two servers

Two servers begin the same prediction together. We take the first answer. Write $T_1,T_2$ for their times. Both have the timer CDF $t^2$ on $[0,1]$. Assume the times are independent, meaning that events about one time are independent of events about the other. How often does racing the servers deliver an answer by 0.8 seconds?

**Step 1. Name the new variable.** The first answer arrives at $M=\min(T_1,T_2)$, the smaller time. If either server finishes by $t$, the race has finished by $t$. These two success events can overlap. It is easier to describe a late answer. Use $\cap$ to mean that both conditions hold.

$$
\{M>t\}=\{T_1>t\}\cap\{T_2>t\}.
$$

A late first answer requires **both** servers to be late.

**Step 2. Multiply the late probabilities.** For $0\le t\le1$, each server misses the deadline with probability $1-t^2$. Independence gives

$$
\begin{aligned}
P(M>t)&=P(T_1>t)P(T_2>t)\\
&=(1-t^2)(1-t^2)=(1-t^2)^2.
\end{aligned}
$$

**Step 3. Return to the CDF.** Subtract the late probability from one and expand the square.

$$
\begin{aligned}
F_M(t)&=1-(1-t^2)^2\\
&=1-(1-2t^2+t^4)=2t^2-t^4.
\end{aligned}
$$

Below 0 the CDF is 0. Above 1 it is 1. At 0.8 a single server succeeds with probability $0.8^2=0.64$. The race succeeds with probability

$$
1-(1-0.64)^2=1-0.36^2=1-0.1296=0.8704.
$$

**Step 4. Test the assumption.** Suppose both requests instead wait on the same busy machine and their times are identical. Then $M=\min(T_1,T_1)=T_1$. The chance of meeting the deadline stays at 0.64. Knowing both individual time distributions leaves the behavior of the pair unresolved. This will matter again in Chapter 10.

<!-- page -->

## 7. Python lab

### 7.1 Build a PMF and a CDF in NumPy

Run the code blocks in order, or run the companion Python file. The examples were tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Install the libraries with `python -m pip install numpy scipy scikit-learn`.

An **array** stores values in indexed positions. For the review count, give each possible value a position in one array. Store its mass in the matching position in another. The first function below returns one mass. The second adds all masses whose values are at most the threshold.

```python
import numpy as np

def review_pmf(x):
    values = np.array([0, 1, 2])
    masses = np.array([0.25, 0.50, 0.25])
    return masses[values == x].sum()

def review_cdf(x):
    return sum(review_pmf(k) for k in (0, 1, 2) if k <= x)

for x in [-1, 0, 1, 1.5, 2, 3]:
    print(x, review_pmf(x), review_cdf(x))
```

The comparison `values == x` creates a **mask**, an array of true or false answers. For `x = 1` it keeps only the middle mass. For `x = 1.5` it keeps nothing. Summing an empty selection gives zero. In `review_cdf`, Python's `sum` visits each count `k` that passes the condition.

| Threshold $x$ | PMF $p_X(x)$ | CDF $F_X(x)$ |
|--:|--:|--:|
| $-1$ | 0 | 0 |
| 0 | 0.25 | 0.25 |
| 1 | 0.50 | 0.75 |
| 1.5 | 0 | 0.75 |
| 2 | 0.25 | 1 |
| 3 | 0 | 1 |

**Check the edges first.** A CDF for this example should return zero below 0 and one from 2 onward. The PMF should vanish between integers. These checks catch a common coding error where an input such as 1.5 gets truncated to the array position 1.

<!-- page -->

### 7.2 Simulate the decisions that create the counts

A **simulation** uses random draws to imitate the experiment. Instead of drawing a count from our PMF, generate two decisions per pair. This checks our reasoning about how the decisions combine.

A **seed** fixes the starting state of the random number generator. Each draw from `random` is spread uniformly from 0 up to, but excluding, 1. In the ideal model, the probability of landing in a subinterval equals its width. Testing whether a draw is below 0.5 therefore gives a review half the time.

```python
rng = np.random.default_rng(606)
n = 500_000
decisions = rng.random((n, 2)) < 0.5
reviews = decisions.sum(axis=1)
frequency = np.bincount(reviews, minlength=3)
mass = frequency / n
cumulative = frequency.cumsum() / n
print(frequency, mass, cumulative)

minutes = np.where(reviews == 0, 0, 2 + 3 * reviews)
print((minutes <= 5).mean(), (minutes < 5).mean())
```

The shape `(n, 2)` gives one row per pair and two columns for the images. True counts as 1 and false as 0. The argument `axis=1` sums across columns within each row. The result is one count per pair.

The function `bincount` records how often each nonnegative integer occurs. The method `cumsum` adds counts running from left to right. Divide by $n$ to convert counts into fractions. We call a distribution computed from observed frequencies an **empirical distribution**.

| Reviews | Pairs | Empirical mass | Model mass | Empirical CDF |
|--:|--:|--:|--:|--:|
| 0 | 124,882 | 0.249764 | 0.25 | 0.249764 |
| 1 | 250,054 | 0.500108 | 0.50 | 0.749872 |
| 2 | 125,064 | 0.250128 | 0.25 | 1.000000 |

In Example 1, `np.where` assigns zero minutes when no reviews occur and $2+3X$ minutes otherwise. The simulated chances of finishing by minute 5 and strictly before it are 0.749872 and 0.249764. Compare those with $3/4$ and $1/4$.

> **Predict a change.** If both decisions were copies of one draw, only AA and RR could occur. Half the pairs would have zero reviews and half would have two. A count of one would disappear.

<!-- page -->

### 7.3 Reverse a step, then calculate an area

For Example 2, start with the CDF values at its three jumps. Put zero before the first value with `np.r_`. The function `np.diff` subtracts each entry from the next, recovering the masses.

```python
scores = np.array([0.2, 0.5, 0.9])
totals = np.array([0.35, 0.80, 1.00])
weights = np.diff(np.r_[0.0, totals])
draws = rng.choice(scores, size=n, p=weights)
print(weights)
print((draws >= 0.5).mean(), (draws > 0.5).mean())
print(scores[np.searchsorted(totals, 0.80, side="left")])
```

The recovered weights are $0.35,0.45,0.20$. The function `choice` samples from the score list with those probabilities. Taking the mean of a mask gives the fraction of true entries. We get 0.649452 for “at least 0.5” and 0.200630 for “above 0.5.” The theoretical values were 0.65 and 0.20.

On a sorted list, `searchsorted` with `side="left"` finds the first position where the stored value reaches or exceeds the target. For 0.80 this is position 1, counting from zero. Reading the score there gives 0.5.

### 7.4 Implement the timer functions

The PDF is zero outside $[0,1]$. Inside, return twice the input. The CDF uses the square of the time after restricting it to the range 0 through 1. The function `np.clip` replaces values below 0 by 0 and values above 1 by 1.

```python
def timer_pdf(t):
    t = np.asarray(t, dtype=float)
    return np.where((0 <= t) & (t <= 1), 2 * t, 0.0)

def timer_cdf(t):
    t = np.asarray(t, dtype=float)
    return np.clip(t, 0.0, 1.0) ** 2

grid = np.array([-0.1, 0, 0.5, 0.8, 1, 1.1])
print(timer_pdf(grid))
print(timer_cdf(grid))
exact = timer_cdf(0.8) - timer_cdf(0.5)
print(exact)
```

The `&` operator requires both comparisons to hold at each position. The PDF values are $0,0,1,1.6,2,0$. The CDF values are $0,0,0.25,0.64,1,1$. The interval answer may print as `0.3900000000000001`. Computers store many decimals approximately using a finite number of binary digits.

<!-- page -->

### 7.5 Test the integral and generate waiting times

First reproduce the rectangle calculation from Section 4.4. The function `np.arange(1, strips + 1)` lists the integers from 1 through the number of strips. Divide by that number to get the right edges. Multiply the sum of the heights by the width $1/n$ for $n$ strips.

```python
for strips in (4, 100, 10_000):
    right = np.arange(1, strips + 1) / strips
    area = timer_pdf(right).sum() / strips
    np.testing.assert_allclose(area, 1 + 1 / strips)
    print(strips, area)
```

The areas are 1.25, 1.01 and 1.0001. The check `assert_allclose` raises an error if the two numbers differ by more than a small numerical tolerance.

### Why a square root generates the timer model

Let $U$ be a uniform draw between 0 and 1. For $0\le u\le1$, we have $P(U\le u)=u$ because the interval from 0 to $u$ has length $u$. Define $T=\sqrt U$. For $0\le t\le1$ both sides of $\sqrt U\le t$ are nonnegative, so we can square them without changing their order.

$$
P(T\le t)=P(\sqrt U\le t)=P(U\le t^2)=t^2.
$$

This is exactly the timer CDF. The draw also stays in $[0,1]$, giving the correct probabilities outside that range. Generating a uniform draw and applying the quantile function is called **inverse transform sampling**.

```python
times = np.sqrt(rng.random(n))
in_range = (times > 0.5) & (times <= 0.8)
rounded = (times >= 0.795) & (times < 0.805)
print(in_range.sum(), in_range.mean())
print(rounded.sum(), rounded.mean())

def empirical_cdf(sample, x):
    return (sample <= x).mean()

step = empirical_cdf(times, 0.8) - empirical_cdf(times, 0.5)
np.testing.assert_allclose(in_range.mean(), step)
print(empirical_cdf(times, 0.95))
```

The **empirical CDF** at $x$ is the fraction of observations at or below $x$. Subtracting two such fractions must agree, up to numerical rounding, with counting the matching observations directly on the same sample. Agreement with the theoretical 0.39 is approximate. We counted 194,845 of 500,000 draws, or 0.389690.

The display in Example 3 read 0.80 on 8,011 draws, a fraction of 0.016022 against 0.016 by hand. The 0.95-second deadline covered 0.902584 of the draws against $0.95^2=0.9025$.

<!-- page -->

### 7.6 Simulate the cache and the race

For Example 4, generate a new random decision for each request. If it is a cache hit, replace its time by zero. Otherwise keep the simulated time. Drawing the cache decision independently ensures the times we keep still follow the timer model.

For Example 5, make a second array of times from fresh draws. The function `np.minimum` compares corresponding entries and keeps the smaller time for each pair. As a control, race the original array against a copy of itself.

```python
hit = rng.random(n) < 0.20
extra = np.where(hit, 0.0, times)
print((extra == 0).mean())
print((extra <= 0.5).mean())
print(((extra > 0) & (extra <= 0.5)).mean())
print(np.median(extra))

second = np.sqrt(rng.random(n))
assert not np.array_equal(second, times)
first = np.minimum(times, second)
copied = np.minimum(times, times)
print((times <= 0.8).mean(), (first <= 0.8).mean())
np.testing.assert_array_equal(copied, times)
```

| Quantity | By hand | Simulation |
|:--|--:|--:|
| $P(W=0)$ | 0.200000 | 0.200716 |
| $P(0\le W\le0.5)$ | 0.400000 | 0.400216 |
| $P(0<W\le0.5)$ | 0.200000 | 0.199500 |
| Median extra time in seconds | 0.612372 | 0.612266 |
| $P(T_1\le0.8)$ | 0.640000 | 0.638920 |
| $P(\min(T_1,T_2)\le0.8)$ | 0.870400 | 0.869686 |

The simulated difference $0.400216-0.199500=0.200716$ recovers the exact observed fraction of cache hits in this run. For an even sample size, `np.median` averages the two middle times. Our population median is the 0.5 quantile of the model. The sample result estimates it.

The last line of code checks equality entry by entry. Racing a time against itself returns exactly that time. The separate check on `second` catches accidental reuse of the first array. Two different arrays alone cannot establish independence.

> **What a simulation can check.** These results test our arithmetic under the specified model. Only evidence about the real servers could tell us whether they share delays or how often a real cache returns an answer.

<!-- page -->

### 7.7 Compare with SciPy

SciPy provides probability distributions with methods for evaluating functions and sampling. The call `rv_discrete` accepts values and corresponding masses. The call `triang` creates a triangular density. Here `loc=0` sets the lower end, `scale=1` sets the width and `c=1` puts the peak at the right end.

The methods `pmf`, `pdf` and `cdf` match the functions introduced above. The **percent point function**, abbreviated `ppf`, returns the quantile at a specified probability.

```python
from scipy import stats

review_law = stats.rv_discrete(
    values=([0, 1, 2], [0.25, 0.5, 0.25])
)
timer_law = stats.triang(c=1, loc=0, scale=1)
for x in [-1, 0, 1, 1.5, 2, 3]:
    np.testing.assert_allclose(review_law.pmf(x), review_pmf(x))
    np.testing.assert_allclose(review_law.cdf(x), review_cdf(x))

np.testing.assert_allclose(timer_law.pdf(grid), timer_pdf(grid))
np.testing.assert_allclose(timer_law.cdf(grid), timer_cdf(grid))
np.testing.assert_allclose(timer_law.ppf(0.9), np.sqrt(0.9))
np.testing.assert_allclose(review_law.ppf(0.6), 1)
print(timer_law.cdf(0.8) - timer_law.cdf(0.5))
```

All checks pass. The two timer CDF values differ by 0.39 to the displayed precision of our hand calculation. The review quantile at 0.6 is 1, even though the CDF jumps over 0.6.

### Repeat the experiment with library samplers

The method `rvs` produces random observations from a distribution. Use a separate generator here. We want a new set of observations so we can compare the fractions.

```python
library_rng = np.random.default_rng(607)
counts_lib = review_law.rvs(size=n, random_state=library_rng)
times_lib = timer_law.rvs(size=n, random_state=library_rng)
print(np.bincount(counts_lib) / n)
print(((times_lib > 0.5) & (times_lib <= 0.8)).mean())
```

The three review frequencies were $0.249760,0.500024,0.250216$. The timer interval contained a fraction of 0.389744. Both samplers agree closely with the theoretical values. They need not return identical lists because the random draws and sampling procedures can differ.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Reading a table or graph

**“There are three possible counts, so each has chance one third.”** Look one step earlier. Our experiment gives four equally likely ordered pairs. Two of them give one review. Counts inherit probability from the outcomes that lead to them. Listing the counts tells us which answers are possible.

**“The CDF at 1 is the chance of exactly 1.”** The CDF already includes the tray at zero. In the mailroom $F_X(1)=0.75$, while $P(X=1)=0.75-0.25=0.50$. At a single point read the size of the jump.

**“The density is 1.6, so something broke.”** Check the units first. A density of 1.6 per second equals $1.6/1000=0.0016$ per millisecond. The same strip of time becomes 1,000 times wider on the new scale. Its area stays fixed.

### Deciding what to include

**“All timings are continuous.”** A displayed time comes in steps. An exact zero may reflect a special route through the system. Ask what the instrument records and whether many inputs can produce the same reading.

**“An outcome with probability zero is impossible.”** In the ideal timer model, some exact time occurs on every run. Each fixed instant has probability zero. We can add probabilities over a finite or countably infinite list of disjoint events. The real numbers in an interval of positive length cannot all be listed that way. Integrating the density accounts for the whole interval.

**“Differentiating any CDF gives the full distribution.”** Between the jumps of a step function the slope is zero. The jumps carry the mass. For the cache, a slope calculation above zero recovers only 80% of the probability. Check for jumps as well as slopes.

### Choosing an operational threshold

**“A 90th percentile leaves exactly 10% above it.”** A CDF can jump past 0.90. Count both the values strictly above the threshold and the ties before you commit to a workload.

**“The data obey this curve because a simulation agrees.”** We built the timer generator from the curve itself. A successful check supports the implementation. To assess the model, compare its predictions with observations from the actual service, including the timing precision used there.

<!-- page -->

## 9. Exercises and full solutions

State which values count before calculating. Use exact probabilities where possible.

### Easy

**1. Count words.** A voice assistant replies “Done”, “All set”, “Very well” or “See you soon” with probabilities $0.1,0.2,0.4,0.3$, respectively. Find the probability mass function of the word count $X$.

**2. Scale the weights.** A podcast has $X=0,1,2$ breaks with respective masses $k,2k,3k$. Find $k$ and $P(X\ge1)$.

**3. Fix a step.** A proposed cumulative distribution function equals zero for $x\le4$ and one for $x>4$. Explain the error and repair the value at 4.

### Medium

**4. Read jumps.** A cumulative distribution function is zero below $-1$ and jumps to $0.25,0.85,1$ at $-1,0,2$, respectively. It stays flat between jumps. Recover every mass.

**5. Move the brackets.** For Exercise 4, compare $P(-1<X\le2)$, $P(-1\le X<2)$ and $P(-1<X<2)$ using cumulative probabilities.

**6. Change units.** A robot’s reach has constant density from 1 to 1.5 meters and zero elsewhere. Find the density height in meters and in centimeters. Verify the probability of reaching at least 130 centimeters both ways.

**7. Size a buffer.** A caption needs $X=2,5,9$ lines with probabilities $0.4,0.5,0.1$. Find $Q_X(0.90)$ and $Q_X(0.91)$. Explain the difference for screen design.

### Hard

**8. Measure a triangle.** A density falls linearly from height $h$ at zero to zero at 6 and vanishes elsewhere. Find $h$ and the probability of a value between 2 and 5.

**9. Cap a distance.** A scanner measures the distance to an object. The true distance $T$ has constant density on $[0,10]$ meters, zero elsewhere. It reports $X=\min(T,7)$, the smaller of the true distance and 7. Find $F_X(x)$ and the probability of reporting exactly 7.

**10. Audit a threshold.** A model score has constant density on $[0,1]$, zero elsewhere. A dashboard rounds to the nearest tenth, ties upward. A score of $0.6$ or higher passes. How often does the displayed score pass while the original fails? What fraction of displayed passes are these?

<!-- page -->

### Solutions 1–4

**1. Count words.** The outcomes are complete replies. The random variable assigns a number to each one. “Done” gives 1, “All set” and “Very well” both give 2, and “See you soon” gives 3.

The two replies of length 2 are separate ways to get the same value. Only one reply occurs, so their probabilities add.

$$
p_X(1)=0.1,\qquad p_X(2)=0.2+0.4=0.6,\qquad p_X(3)=0.3.
$$

Every other value has mass zero. The masses add to $0.1+0.6+0.3=1$. Counting two replies out of four would give $1/2$ for two words, but the replies have unequal probabilities.

**2. Scale the weights.** All the mass lies at three possible counts. Their probabilities must add to one. Collect the multiples of $k$ and divide by six.

$$
k+2k+3k=1,\qquad (1+2+3)k=1,\qquad 6k=1,\qquad k=\frac16.
$$

All three masses are nonnegative. At least one break means one or two, so $P(X\ge1)=2k+3k=5k=5/6$. The complement gives the same result, $1-P(X=0)=1-1/6=5/6$.

**3. Fix a step.** Right continuity means the value at 4 must agree with the value approached from larger inputs. Every input just above 4 gives one, but the proposed function gives zero at 4. Set $F_X(4)=1$. The repaired function is zero for $x<4$ and one for $x\ge4$. It describes a variable equal to 4 with certainty.

**4. Read jumps.** The value just before a jump excludes the mass at that point. Subtract it from the value at the jump.

$$
\begin{aligned}
p_X(-1)&=F_X(-1)-F_X((-1)^-)=0.25-0=0.25,\\
p_X(0)&=F_X(0)-F_X(0^-)=0.85-0.25=0.60,\\
p_X(2)&=F_X(2)-F_X(2^-)=1-0.85=0.15.
\end{aligned}
$$

These masses exhaust $0.25+0.60+0.15=1$, leaving zero elsewhere.

<!-- page -->

### Solutions 5–7

**5. Move the brackets.** Start with the probability up to the upper endpoint. If that endpoint is excluded, use the value just before it. Next subtract the part below the allowed interval. To include the lower endpoint, subtract only what lies strictly below it.

$$
\begin{aligned}
P(-1<X\le2)&=F_X(2)-F_X(-1)=1-0.25=0.75,\\
P(-1\le X<2)&=F_X(2^-)-F_X((-1)^-)=0.85-0=0.85,\\
P(-1<X<2)&=F_X(2^-)-F_X(-1)=0.85-0.25=0.60.
\end{aligned}
$$

Check against the masses. The first interval keeps 0 and 2. The second keeps $-1$ and 0. Only 0 survives in the third interval.

**6. Change units.** In meters the rectangle has width $1.5-1=0.5$. Its area must be one, so the height is $1/0.5=2$ per meter. In centimeters the same interval runs from 100 to 150. The width is now $150-100=50$, so the height is $1/50=0.02$ per centimeter.

The target distance is $130/100=1.30$ meters. Compute the area to its right in each unit.

$$
\begin{aligned}
\text{Meters}\quad &(1.50-1.30)\times2=0.20\times2=0.40,\\
\text{Centimeters}\quad &(150-130)\times0.02=20\times0.02=0.40.
\end{aligned}
$$

The numerical width grows by a factor of 100 while the numerical height shrinks by the same factor. The probability stays fixed.

**7. Size a buffer.** The cumulative probabilities at 2, 5 and 9 lines are $0.4$, $0.4+0.5=0.9$ and $0.9+0.1=1$. A quantile takes the smallest value reaching the target. Thus $Q_X(0.90)=5$. At every capacity from five through eight lines, 90% of captions fit. Reaching 91% requires the next jump, giving $Q_X(0.91)=9$. An extra four lines are needed because all remaining captions have length nine.

<!-- page -->

### Solutions 8–10

**8. Measure a triangle.** Let $T$ be the value. The area is half the base times the height, so $6h/2=1$, giving $3h=1$ and $h=1/3$. The height at $t$ is the fraction $(6-t)/6$ of $h$ because the line drops evenly. At 2 the height is $(4/6)(1/3)=2/9$. At 5 it is $(1/6)(1/3)=1/18$. Subtract the small right triangle from the larger one.

$$
P(2<T<5)=\frac{4(2/9)}2-\frac{1(1/18)}2
=\frac49-\frac1{36}=\frac{15}{36}=\frac5{12}.
$$

**9. Cap a distance.** Write $h$ for the density height. Total area gives $10h=1$, so $h=1/10$ per meter. The smaller of $T$ and 7 cannot be negative. For $0\le x<7$, reporting at most $x$ requires $T\le x$, giving area $x(1/10)$. At 7 every report qualifies, so

$$
F_X(x)=\begin{cases}
0 & x<0,\\
x/10 & 0\le x<7,\\
1 & x\ge7.
\end{cases}
$$

The jump is $F_X(7)-F_X(7^-)=1-0.7=0.3$. Every true distance from 7 through 10 produces the same report. This mixed distribution combines continuous density $1/10$ below the cap on $[0,7)$ with a point mass of $0.3$ at 7.

**10. Audit a threshold.** The score interval has width 1, so total area 1 requires height $1/1=1$. The midpoint between $0.5$ and $0.6$ is $(0.5+0.6)/2=0.55$. Ties round upward, so the dashboard passes all original scores from $0.55$ through 1. The extra passes occupy $[0.55,0.60)$. With density one, their probability is $0.60-0.55=0.05$.

The probability of a displayed pass is $1-0.55=0.45$. The extra passes form $0.05/0.45=5/45=1/9$ of this group. Thus rounding changes the decision for 5% of all cases and accounts for one in nine displayed passes. Applying the threshold before rounding avoids these changes.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · What question am I asking?

A random variable $X$ assigns a number to an outcome. Its distribution tells us how probability is allocated on the number line. Write $x$ for a value or threshold, and $a<b$ for interval endpoints.

| Question | Function to use | What to read |
|:--|:--|:--|
| Exactly $x$ for a discrete variable | PMF $p_X(x)$ | Mass at $x$ |
| In a range for a variable with a density | PDF $f_X(x)$ | Area over the range |
| At most $x$ for any variable | CDF $F_X(x)$ | Running total through $x$ |

### Between the functions

For a discrete variable, add masses up to $x$. For a variable with a PDF, accumulate area up to $x$. Each total must reach or approach one as $x$ grows.

$$
F_X(x)=\sum_{s\le x}p_X(s)\quad\text{over the discrete support},
\qquad
F_X(x)=\int_{-\infty}^{x}f_X(u)\,du\quad\text{with a PDF}.
$$

For a distribution with a PDF, $F_X'(x)=f_X(x)$ where the density is continuous. A point has zero area. Density has units of probability per unit of measurement. For a mixed distribution, include both the masses and the area of the continuous part.

### Decide the endpoints before calculating

$F_X(x^-)=P(X<x)$ is the total just before $x$. In a CDF, a jump gives a point mass. For any real-valued random variable,

$$
\begin{aligned}
P(X=x)&=F_X(x)-F_X(x^-),\\
P(a<X\le b)&=F_X(b)-F_X(a),\\
P(a\le X<b)&=F_X(b^-)-F_X(a^-),\\
P(X>b)&=1-F_X(b),\\
P(X\ge b)&=1-F_X(b^-).
\end{aligned}
$$

### Work backward from a target

The quantile $Q_X(q)$ is the first threshold with $F_X(x)\ge q$, for $0<q<1$. For observed data, the empirical CDF is the fraction of observations at or below the threshold. Count ties together.

> **Final check.** A complete PMF sums to 1. A complete PDF integrates to 1. A CDF never decreases, includes the current threshold and runs from 0 to 1. Every probability you report must lie between 0 and 1.

<!-- page -->

### Mini project · Build a review queue with a fixed budget

You have 1,797 handwritten digit images and enough time to inspect at most 10% of them. Prioritize images with the most bright pixels. Your deliverable is a list of image positions for review and a brief explanation of how you treated ties.

We use [scikit-learn’s digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) as the entire population for this question. Each image has an equal chance $1/1797$ of being drawn. Define $D$ as the number of pixels with intensity at least 8 in the chosen image. Each image has 8 rows and 8 columns. The possible counts fit between 0 and $8\cdot8=64$.

### Step 1. Build the distribution

Let $N$ be the number of images. For an integer $d$ from 0 to 64, let $n_d$ be the number of images with exactly $d$ bright pixels. Those images are disjoint possible draws, so

$$
p_D(d)=\frac{n_d}{N},\qquad
F_D(d)=\frac{n_0+n_1+\cdots+n_d}{N}.
$$

Continue from Section 7 with `np` and `stats` already imported. The first dimension of `digits.images` selects the image. The next two select its row and column. Summing over those two dimensions leaves one number per image.

```python
from sklearn.datasets import load_digits

digits = load_digits()
bright = digits.images >= 8
D = bright.sum(axis=(1, 2))
N = D.size
counts = np.bincount(D, minlength=65)
running = counts.cumsum()
pmf = counts / N
cdf = running / N
print(N, D.min(), D.max())
print(counts[23:26], running[23:26])

np.testing.assert_allclose(pmf.sum(), 1)
np.testing.assert_allclose(cdf[-1], 1)
assert np.all(np.diff(cdf) >= 0)
```

The collection has counts from 13 through 30. We allocate 65 positions to keep the index equal to the count, including the unused positions. The slice `23:26` visits 23, 24 and 25.

| Bright pixels $d$ | Exactly $d$ | At most $d$ | More than $d$ |
|--:|--:|--:|--:|
| 23 | 187 | 1,531 | 266 |
| 24 | 121 | 1,652 | 145 |
| 25 | 83 | 1,735 | 62 |

Before running the next block, decide which of the three rows first reaches 90% and how many images the reviewer can accept.

<!-- page -->

### Step 2. Find the cutoff and handle the ties

Choose the first $d$ with $F_D(d)\ge0.90$. If $r_d$ denotes the number of images at or below $d$, then $F_D(d)=r_d/N$. Multiply by the positive denominator $N$ and then by 10.

$$
\frac{r_d}{N}\ge\frac9{10}
\quad\Longleftrightarrow\quad
r_d\ge\frac{9N}{10}
\quad\Longleftrightarrow\quad
10r_d\ge9N.
$$

The integer comparison avoids decimal rounding. The function `np.flatnonzero` returns the positions of true entries. Choose the first for the cutoff. Integer division `N // 10` drops the fractional part of $N/10$, giving the largest number of whole images within budget.

```python
cut = int(np.flatnonzero(10 * running >= 9 * N)[0])
budget = N // 10
higher = np.flatnonzero(D > cut)
tied = np.flatnonzero(D == cut)
slots = budget - higher.size
print(cut, budget, higher.size, tied.size, slots)

assert 0 <= slots <= tied.size
lottery = np.random.default_rng(608)
extra_ids = lottery.choice(tied, size=slots, replace=False)
queue = np.concatenate([higher, extra_ids])
assert np.unique(queue).size == queue.size == budget
assert np.all(D[queue] >= cut)
```

The variable `higher` stores positions above the cutoff. The array `tied` stores positions at the cutoff. Fill spare places by choosing from the ties uniformly **without replacement**, so every tied image has the same chance and no image can be chosen twice. The seed makes the choice reproducible.

The function `concatenate` joins the two lists. Inspect `queue` to see the selected image positions. The check with `unique` compares the number of distinct positions with both the queue length and the budget. The last line checks that no selected image falls below the cutoff.

### Questions for your report

1. What are the probabilities of going strictly above the cutoff and of meeting or exceeding it? Explain their difference with a CDF jump.
2. What is a tied image's chance of entering the queue? What fraction of all images does the final queue contain?
3. Does the strict cutoff select a similar fraction of images labeled 4 and images labeled 8? Explain how much this tells us about recognition errors.

<!-- page -->

### Step 3. Check the result with library functions

SciPy's `ecdf` builds the empirical CDF directly from the individual observations. NumPy's `inverted_cdf` method for `quantile` chooses the first observed value whose running fraction reaches the target. Other methods may interpolate, meaning they can return a value between observed ones.

```python
empirical = stats.ecdf(D).cdf
library_cdf = empirical.evaluate(np.arange(65))
np.testing.assert_allclose(library_cdf, cdf)
quantile = np.quantile(D, 0.90, method="inverted_cdf")
assert quantile == cut

labels = digits.target
for label in [4, 8]:
    group = labels == label
    chosen = group & (D > cut)
    rate = chosen.sum() / group.sum()
    print(label, chosen.sum(), group.sum(), rate)
```

The numerical checks compare **all 65 thresholds** and the cutoff. The last loop uses the known digit labels only after the policy is defined. It measures the fraction in each group that would pass a strict cutoff, before adding any tied images.

![The PMF shows how many images share the cutoff. The enlarged CDF view shows the jump from below 90% to above it. The dashed horizontal line marks 90%.](figures/ch06-project.png)

### Read the graph before checking your report

On the left, the highlighted points represent the images strictly above the cutoff. On the right, the vertical axis starts above zero so we can see the jumps near the target. The filled dot at 24 includes the images with exactly 24 bright pixels. The open dot at 24 shows what the running fraction was before they entered.

<!-- page -->

### Mini project · Reference analysis

**1. Find the jump.** The 90% target is $0.90(1797)=1617.3$ images, so we need at least 1,618 at or below the cutoff. At 23 we have 1,531 and at 24 we have 1,652. The first crossing is therefore $Q_D(0.90)=24$.

$$
\begin{aligned}
P(D>24)&=1-F_D(24)\\
&=1-\frac{1652}{1797}=\frac{145}{1797}\approx8.07\%,\\
P(D\ge24)&=1-F_D(24^-)\\
&=1-\frac{1531}{1797}=\frac{266}{1797}\approx14.80\%.
\end{aligned}
$$

The queue grows by $266-145=121$ images if we include every tie. The change in probability is $121/1797\approx6.73\%$, which is the PMF at 24 and the size of the CDF jump there.

**2. Fill the budget.** Ten percent of 1,797 is 179.7. We can check 179 whole images. The strict cutoff sends 145, leaving $179-145=34$ places. Giving all 121 tied images the same chance means that each gets a share of the 34 places equal to $34/121\approx28.10\%$.

To see this by counting, imagine shuffling all 121 tied images and taking the first 34. Each particular image is equally likely to occupy any of 121 positions, and 34 positions qualify. The final queue contains $179/1797\approx9.96\%$ of the images.

**3. Inspect the groups.** Among 181 images labeled 4, only 2 exceed the cutoff. Among 174 images labeled 8, 29 exceed it.

| Label | Calculation | Fraction above 24 |
|:--|:--|--:|
| 4 | $2/181$ | 1.10% |
| 8 | $29/174=1/6$ | 16.67% |

The strict rule selects a larger share of eights. We have measured stroke coverage and selection frequency. We would need a recognizer's predictions and verified labels to measure errors. A different collection could also require a different cutoff.

> **Next step.** Suppose each automatic decision costs a fraction of a cent and each review costs several dollars. In Chapter 7 we will combine costs with their probabilities to find an average and measure how much the actual cost varies.
