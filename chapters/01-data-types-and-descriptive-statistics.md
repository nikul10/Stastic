# Chapter 1 · Data types, mean, median, variance and standard deviation

## 1. Why it matters in AI

A phone app uses an artificial intelligence (AI) **model**, a program that has learned from examples, to suggest the next word as you type. Each time the app asks for a suggestion, you wait. That elapsed time is the **latency**. We measure it in milliseconds (ms). A thousand milliseconds make one second.

Two versions of the model answer the same eight requests. These are invented timings so that we can check every calculation by hand.

| Version | Times in ms, arranged from fastest to slowest | Total |
|:--|:--|--:|
| A | 38, 39, 40, 40, 40, 41, 42, 120 | 400 ms |
| B | 48, 49, 49, 50, 50, 51, 51, 52 | 400 ms |

Both take $400/8=50$ ms on average. Now imagine two people reading the results.

- The designer asks, “Which version usually feels quicker?”
- The engineer asks, “Which version answered every request within 60 ms?”

**Pause and pick a version for each person.** Keep your answers for the mini project. There is a good reason the two people might choose differently.

### A real example from machine learning

A **feature** is a property given to a model as input. A **column** is one vertical set of entries in a table, often the values for one feature. For example, a spam filter might use the number of links in a message. A link count might range from 0 to 5 and a character count from 0 to 50,000. A program comparing messages by numerical distance could let the second feature dominate simply because its numbers are larger.

The Python library **scikit-learn** supplies a tool called `StandardScaler`. It measures the center and spread of each input column using the examples set aside for learning, called the **training data**. It then expresses each value in units of that column's spread. We will reproduce the [official four-row example](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#examples) by hand, then compare our answer with the software.

> **Your goal.** Given a new table, decide which arithmetic makes sense, calculate a center and a spread, and explain what each number leaves out.

<!-- page -->

## 2. Prerequisites and a short recap

You need arithmetic, the ability to sort numbers and a little Python. The algebra below is all we need. No calculus or matrix operations are required.

### A list, a position and a total

Let $x$ stand for the list $(2,4,9)$. We keep repeated values if there are any. The **size** $n$ is the number of entries, here $n=3$. A small number written below a letter is a **subscript**. In $x_i$, the letter $i$ tells us which position to read. Thus $x_1=2$, $x_2=4$ and $x_3=9$.

The Greek capital letter $\Sigma$ means “add.” Start with the position underneath it, stop at the position above it and include both ends.

$$
\sum_{i=1}^{n} x_i
= \sum_{i=1}^{3} x_i
= x_1+x_2+x_3
=2+4+9=15.
$$

The expression after the symbol tells us what to add. For example, if we add a fixed number $c$ once per entry, we get $\sum_{i=1}^n c=nc$. Multiplication is often written without a sign, so $nc$ means $n$ times $c$.

### Four operations we will use

| Operation | Meaning | Calculation |
|:--|:--|:--|
| Signed difference | Subtract a reference value. | $2-5=-3$ |
| Absolute value | Distance from zero, ignoring sign. | $\lvert-3\rvert=3$ |
| Square | Multiply a number by itself. | $(-3)^2=(-3)(-3)=9$ |
| Square root | Take the nonnegative number whose square gives the input. | $\sqrt{9}=3$ |

Parentheses matter. Squaring a sum gives $(a+b)^2=(a+b)(a+b)=a^2+ab+ba+b^2=a^2+2ab+b^2$ for any two numbers $a,b$. For example, $(2+4)^2=36$, whereas $2^2+4^2=20$. The symbol $\approx$ means “approximately equal,” as in $\sqrt{2}\approx 1.414$.

A **formula** is a rule written with symbols. We will use $=$ for equality, $\ne$ for “is different from,” $<$ for “less than” and $\leq$ for “less than or equal to.” Reverse the last two signs for “greater than” and “greater than or equal to.” A centered dot also means multiplication, so $2\cdot3=6$.

### Translating into Python

Python counts positions from zero. For `x = [2, 4, 9]`, the mathematical $x_1$ is `x[0]`. Use `len(x)` for $n$, `sum(x)` for the total and `(-3)**2` for the square. In Python, `^` performs a different operation.

<!-- page -->

## 3. Intuition through pictures

### Where would the ruler balance?

Imagine a ruler with negligible weight. Place three identical coins at marks 2, 4 and 9. Slide a fingertip under the ruler until it balances. A coin twice as far from your finger has twice the turning effect.

![The balance point and the middle coin answer different questions.](figures/ch01-mean-median.svg)

At 5, the left coins pull from 3 and 1 units away. Together they balance the right coin 4 units away. This balance point is the **arithmetic mean**, usually called the mean. We use “average” in this sense throughout the chapter.

Now walk along the ruler and count coins. The middle coin sits at 4. Its location is the **median**. With an even number of numerical values, we use the midpoint of the two central values.

### What if the last coin moves?

![Moving the largest value changes the balance while preserving the middle rank.](figures/ch01-extreme.svg)

Moving 9 to 24 adds 15 units to the total. Divide that extra amount among three coins and the balance shifts by 5. The coin at 4 still comes second. The median can move if the middle positions change.

<!-- page -->

### How much does the center hide?

Think of two archers. Each fires three arrows at a horizontal target. We record the position of each arrow along the target. Both archers center their shots at 5. Which archer is more consistent?

![Each dot represents one shot. The two rows share a scale and a center.](figures/ch01-variance.svg)

The first archer's outer shots are 1 unit from 5. The second archer's outer shots are 3 units away. To measure **spread**, the extent to which values differ, we need to preserve those distances.

Subtract the center from each shot. Each signed difference is a **deviation**. Simply adding the deviations lets left and right cancel.

| Shots | Deviations from 5 | Sum | Sum of squared deviations |
|:--|:--|--:|--:|
| $4,5,6$ | $-1,0,1$ | $0$ | $1+0+1=2$ |
| $2,5,8$ | $-3,0,3$ | $0$ | $9+0+9=18$ |

One solution is to square each deviation before averaging. The resulting average is called the **variance** of the list. Taking its square root gives the **standard deviation** (SD). This puts the spread back in the original units.

The two variances are $2/3$ and $18/3=6$. Stretching the distances by 3 multiplied the variance by $3^2=9$. The standard deviation grew by a factor of 3, just like the distances.

> **Try it mentally.** Move every shot two units right. The center also moves two units right, so each shot keeps its distance from the center. Both measures of spread stay the same.

Other measures of spread exist. We could average absolute distances. Squaring gives faraway points extra influence, a feature that matters when a very large error is especially costly.

<!-- page -->

## 4. Formal definitions

### 4.1 What does each value mean?

A **dataset** is a collection of recorded information. In a rectangular table, an **observation** is one case, usually a row. A **variable** is a property recorded across cases, usually a column. A **value** is the entry in one cell. A variable becomes a feature when we use it as an input to a model.

Here one observation is a request. A **category** is a label for a group. A **frequency** is the number of times a value occurs.

| Request ID | Device | Rating | Words typed | Latency (ms) |
|:--|:--|:--|--:|--:|
| 101 | Phone | Good | 7 | 40.2 |
| 102 | Tablet | Fair | 2 | 51.6 |
| 103 | Phone | Excellent | 9 | 39.8 |

A **categorical** variable records group membership. A **quantitative** variable records an amount. Ask what comparisons the recording process supports.

| Type | Test and example | Useful summaries |
|:--|:--|:--|
| Nominal | Categories have no natural order, such as phone and tablet. | Frequencies and proportions (counts divided by the total). |
| Ordinal | Categories have an order, such as Fair, Good, Excellent. Gaps need not be equal. | Ordered counts and middle categories. |
| Discrete quantitative | Values occur in separate steps we can list, such as 0, 1, 2 words. | Mean, median, variance and SD when differences are meaningful. |
| Continuous quantitative | Any value in a range is possible in principle, such as elapsed time. | The same four summaries, with units. |

An **identifier** distinguishes records. Treat request ID as a nominal label. Changing 101 to 9001 changes no property of the request. Averaging IDs would depend on an arbitrary naming scheme.

A **binary** variable has two possible values. A yes/no answer is categorical. If we deliberately encode “yes” as 1 and “no” as 0, the average of those codes has a useful interpretation. We will prove it in Section 6.

**Measurement and storage differ.** The app rounds time to tenths of a millisecond. Recorded times occur in steps even though the underlying duration is continuous. Conversely, storing a count as `7.0` leaves it a count.

<!-- page -->

### 4.2 Two definitions of center

Work with $n\geq 1$ finite numerical values $x_1,\ldots,x_n$ measured in compatible units. The dots mean “continue the pattern.” Each observation receives equal weight. Here “finite” excludes infinity. We assume no values are missing. The rules for describing a list do not require that the observations were collected at random.

The **arithmetic mean** $\bar{x}$, pronounced “x bar,” is the total divided by the count.

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i
       =\frac{x_1+x_2+\cdots+x_n}{n}.
$$

A mean can be a value nobody observed. Suppose one person owns no bicycle and two others own one each. Their mean is $2/3$ of a bicycle per person.

For the **median**, sort from smallest to largest. Parentheses around the subscript mark the position **after sorting**, so $x_{(1)}$ is the smallest and $x_{(n)}$ the largest. Keep ties, meaning equal values. Let $k$ be a whole number.

- For an odd count $n=2k+1$, exactly $k$ positions lie on each side of position $k+1$. Here $k$ can be zero.
- For an even count $n=2k$, positions $k$ and $k+1$ are the two central positions. Here $k$ is at least one.

Write $m$ for the usual numerical median. The large brace means to choose the line whose condition holds.

$$
m=
\begin{cases}
x_{(k+1)} & \text{if }n=2k+1,\\[5pt]
\dfrac{x_{(k)}+x_{(k+1)}}{2} & \text{if }n=2k.
\end{cases}
$$

For $(9,2,2,4)$ the sorted list is $(2,2,4,9)$. We have $n=4$, $k=2$ and $m=(2+4)/2=3$. At least half the values lie at or below the median and at least half at or above it. The inclusive wording matters when values tie.

**Ordinal data.** If the two middle ratings are “Fair” and “Good,” report those two middle categories or choose a stated lower or upper convention. The order alone does not define a numerical midpoint.

> **Smallest cases.** One number is its own mean and median. An empty list has neither. Dividing by a count of zero is undefined.

<!-- page -->

### 4.3 Two definitions of spread

The deviation of item $i$ from the mean is $d_i=x_i-\bar{x}$. Let $Q$ stand for the sum of its squared deviations over the entire list.

$$
Q=\sum_{i=1}^n d_i^2
  =\sum_{i=1}^n(x_i-\bar{x})^2.
$$

A **population** is the full group you want to describe. A **sample** is a collection of observations drawn from that group or from a process of interest. The same eight timings can be the entire group in yesterday's test or a sample used to learn about future traffic.

**Describe the observed list.** Its variance $v$ and standard deviation $\sqrt{v}$ are

$$
v=\frac{Q}{n},\qquad
\sqrt{v}=\sqrt{\frac{1}{n}\sum_{i=1}^n(x_i-\bar{x})^2}.
$$

If the list is the whole finite population with equal weights, we also write $\mu$ (mu) for its mean, $\sigma^2$ (sigma squared) for its variance and $\sigma$ (sigma) for its standard deviation. In this case $\mu=\bar{x}$ and $\sigma^2=v$.

**Estimate a larger population's variance.** An **estimate** uses the information in a sample to approximate an unknown quantity. The usual corrected **sample variance** $s^2$ and **sample standard deviation** $s$ require $n\geq 2$.

$$
s^2=\frac{Q}{n-1},\qquad s=\sqrt{\frac{Q}{n-1}}.
$$

The correction has a particular justification when each draw follows the same rule, one draw does not affect the others and the population variance is finite. Section 5 derives it for repeated draws from a finite list with replacement. Other sampling designs can require different reasoning.

| If the data are in ms | Units | Can it be negative? |
|:--|:--|:--|
| Mean and median | ms | Only if the scale permits negative values. |
| $v$ or $s^2$ | $\mathrm{ms}^2$ | No. Squares are nonnegative. |
| $\sqrt v$ or $s$ | ms | No. We take the nonnegative root. |

If every value is identical, every deviation is zero. Conversely, a sum of nonnegative squares can be zero only if every deviation is zero. Thus zero variance means all observed values coincide. A single observation has $v=0$ but cannot yield $s^2$.

<!-- page -->

## 5. Derivations, step by step

### 5.1 Why does dividing the total by the count give the balance point?

Call the proposed balance point $c$. An item at $x_i$ contributes the signed distance $x_i-c$. For equal weights, balance means that the total signed distance is zero. Let $T$ stand for the total of the observations.

$$
\begin{aligned}
0&=(x_1-c)+(x_2-c)+\cdots+(x_n-c)\\
 &= (x_1+x_2+\cdots+x_n)-(c+c+\cdots+c)\\
 &=T-nc.
\end{aligned}
$$

Add $nc$ to both sides to obtain $nc=T$. Divide by $n$, which is positive. The only possible answer is $c=T/n=\bar{x}$. Substituting it back gives the identity we will need next.

$$
\sum_{i=1}^n(x_i-\bar{x})=T-n\bar{x}=T-n(T/n)=T-T=0.
$$

### 5.2 Why measure squared distances from the mean?

Suppose a program has to guess the same number $c$ for every case. Write $Q(c)$ for the total squared error of this guess. Our earlier $Q$ is $Q(\bar{x})$. Add and subtract the mean inside each difference.

$$
x_i-c=x_i-\bar{x}+\bar{x}-c=(x_i-\bar{x})+(\bar{x}-c).
$$

Square the two terms using the rule in Section 2, then add over all $n$ cases. In the following calculation each $\sum$ runs from $i=1$ to $n$.

$$
\begin{aligned}
Q(c)&=\sum (x_i-c)^2\\
&=\sum \big[(x_i-\bar{x})^2+2(x_i-\bar{x})(\bar{x}-c)+(\bar{x}-c)^2\big]\\
&=\sum(x_i-\bar{x})^2+2(\bar{x}-c)\sum(x_i-\bar{x})+\sum(\bar{x}-c)^2\\
&=Q+2(\bar{x}-c)\cdot 0+n(\bar{x}-c)^2\\
&=Q+n(\bar{x}-c)^2.
\end{aligned}
$$

The middle term vanished by balance. The last term repeats the same square $n$ times. It is positive for every $c\ne\bar{x}$ and zero at $c=\bar{x}$. **The mean is the unique best constant guess under squared error.** Dividing all the errors by the same positive $n$ preserves which guess wins.

<!-- page -->

### 5.3 Why does absolute error lead to the median?

Suppose a mistake of 4 costs twice as much as a mistake of 2. The cost for one observation is now its absolute distance $\lvert x_i-c\rvert$ from our guess $c$. Start with just two observations $a\leq b$. Call their total cost $D(c)$.

**Between the observations**, $a\leq c\leq b$. The first distance is $c-a$ and the second is $b-c$. Their sum is

$$
D(c)=(c-a)+(b-c)=c-a+b-c=b-a.
$$

**Left of both**, $c<a$. Both distances now point right.

$$
D(c)=(a-c)+(b-c)=a+b-2c=(b-a)+2(a-c).
$$

**Right of both**, $c>b$. Both distances point left.

$$
D(c)=(c-a)+(c-b)=2c-a-b=(b-a)+2(c-b).
$$

Outside the interval, the added quantity is positive. Any guess inside the interval, including either endpoint, has the smallest possible cost.

### Apply the pair argument to a whole list

Sort the observations. Pair the smallest with the largest, the next smallest with the next largest, and so on. Each pair gives an interval of best guesses. Every inner interval is contained in all the outer ones.

- **Even count.** The final interval runs between the two central observations. Every point there minimizes every pair's cost at once. Outside it at least one pair costs more, and no other pair can cost less. The usual midpoint gives one convenient answer.
- **Odd count.** The one unpaired middle observation lies inside every pair's interval. Guessing its value makes its own cost zero while minimizing every pair's cost. Any other guess increases the middle observation's cost.

For $(2,4,9)$ the outer pair costs $9-2=7$ anywhere from 2 through 9. Guess 4 and the remaining cost is zero. Guess 5 and it is 1.

| Guess $c$ | Total absolute error | Total squared error |
|:--|:--|:--|
| Median $4$ | $2+0+5=7$ | $4+0+25=29$ |
| Mean $5$ | $3+1+4=8$ | $9+1+16=26$ |

> **Decision rule.** Ask what a mistake costs before choosing a center. The same three observations support two different best guesses.

<!-- page -->

### 5.4 A second formula for variance

Expand the square in $Q$. As before, an unmarked sum runs over the $n$ observations. The mean is fixed while $i$ changes.

$$
\begin{aligned}
Q &= \sum(x_i-\bar{x})^2\\
  &= \sum(x_i^2-2x_i\bar{x}+\bar{x}^2)\\
  &= \sum x_i^2-2\bar{x}\sum x_i+n\bar{x}^2\\
  &= \sum x_i^2-2\bar{x}(n\bar{x})+n\bar{x}^2\\
  &= \sum x_i^2-n\bar{x}^2.
\end{aligned}
$$

Divide through by $n$ to get $v=(\sum x_i^2)/n-\bar{x}^2$. In words, subtract the square of the mean from the mean of the squares. For $2,4,9$ this gives $(4+16+81)/3-25=101/3-75/3=26/3$. It is a useful hand check. On a computer, subtracting nearly equal large rounded numbers can destroy accuracy. We will use deviations directly.

### 5.5 Why does the sample correction exist?

Imagine a bag containing two cards marked 0 and 2. The population mean is $(0+2)/2=1$ and the population variance is $[(-1)^2+1^2]/2=1$.

Draw a card at random, giving each card the same chance. Record its value, return it and mix thoroughly before drawing again. This is **sampling with replacement**. The draws are **independent** here, meaning the first result leaves the chances on the next draw unchanged. All four ordered results are equally likely.

| Draws | $\bar{x}$ | $Q$ | $v=Q/2$ | $s^2=Q/1$ |
|:--|--:|:--|--:|--:|
| $0,0$ | 0 | $0+0=0$ | 0 | 0 |
| $0,2$ | 1 | $1+1=2$ | 1 | 2 |
| $2,0$ | 1 | $1+1=2$ | 1 | 2 |
| $2,2$ | 2 | $0+0=0$ | 0 | 0 |

The average of $v$ over the four rows is $(0+1+1+0)/4=1/2$. The average of $s^2$ is $(0+2+2+0)/4=1$. A rule is **unbiased** for a target if its average over repeated sampling equals that target. Here the corrected rule is unbiased even though **none** of its four answers equals 1.

<!-- page -->

### 5.6 Deriving the divisor $n-1$

Keep the same draw, return and mix rule. Allow any finite bag with equally likely cards, including repeated labels. Draw $n\geq2$ times. Call the population mean $\mu$ and variance $\sigma^2$. Write $A[\,\cdot\,]$ for an ordinary average over **all equally likely ordered sequences of cards**. This average adds across sums because we can sum a table by rows or columns and divide by the same number of rows.

**Step 1. Center on the true mean.** Set $z_i=x_i-\mu$ for draw $i$. Each card appears equally often in position $i$, so $A[z_i]=0$ by balance and $A[z_i^2]=\sigma^2$ by definition.

**Step 2. Average products of different draws.** Use $i$ and $j$ to label two positions from 1 through $n$. For $i\ne j$, hold the card in position $i$ fixed. In that group, every card appears equally often in position $j$. The average product in the group is the fixed $z_i$ times the average of $z_j$, giving $z_i\cdot0=0$. All groups give zero, hence $A[z_i z_j]=0$.

**Step 3. Measure how far the sample mean moves.** We have $\sum_i z_i=\sum_i x_i-n\mu=n(\bar{x}-\mu)$. Divide by $n$ and square. In multiplying the sum by itself, each square occurs once and each pair of distinct positions occurs twice. The notation $i<j$ counts each such pair once.

$$
\begin{aligned}
(\bar{x}-\mu)^2&=\frac{(z_1+\cdots+z_n)^2}{n^2}
=\frac{\sum_i z_i^2+2\sum_{i<j}z_i z_j}{n^2},\\
A[(\bar{x}-\mu)^2]&=\frac{\sum_i A[z_i^2]+2\sum_{i<j}A[z_i z_j]}{n^2}
=\frac{n\sigma^2+0}{n^2}=\frac{\sigma^2}{n}.
\end{aligned}
$$

**Step 4. Account for fitting the center.** Use Section 5.2 with $c=\mu$. It gives $\sum_i z_i^2=Q+n(\bar{x}-\mu)^2$. Rearrange, then average.

$$
\begin{aligned}
A[Q]&=\sum_i A[z_i^2]-nA[(\bar{x}-\mu)^2]\\
&=n\sigma^2-n(\sigma^2/n)=n\sigma^2-\sigma^2=(n-1)\sigma^2,\\
A[v]&=\frac{n-1}{n}\sigma^2,\qquad
A[s^2]=\frac{(n-1)\sigma^2}{n-1}=\sigma^2.
\end{aligned}
$$

**Sanity check.** With $n=2$, the multiplier $(n-1)/n$ is $1/2$, exactly as in the two-card table. With $n=100$ it is $99/100$. Estimating the center costs a smaller fraction of the total squared spread as the sample grows.

The proof concerns **variance**. In the card example, the sample SDs average $(0+\sqrt{2}+\sqrt{2}+0)/4=\sqrt{2}/2$, below the population SD of 1. Taking a square root need not preserve unbiasedness.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · How long is a typical reply?

A chatbot produces replies of 2, 4 and 9 words. Describe these three replies. A word count is discrete and quantitative. The full list is our target.

**Step 1. Find both centers.** The total is $2+4+9=15$ words. With $n=3$, the mean is $15/3=5$ words. The list is sorted, so its second value, 4 words, is the median.

**Step 2. Build a calculation table.** Keep the units in the column headings.

| Length (words) | Deviation (words) | Squared deviation (words$^2$) |
|--:|--:|--:|
| 2 | $2-5=-3$ | $(-3)^2=9$ |
| 4 | $4-5=-1$ | $(-1)^2=1$ |
| 9 | $9-5=4$ | $4^2=16$ |
| Total 15 | $-3-1+4=0$ | $9+1+16=26$ |

**Step 3. Compute the spread.** The variance is $v=26/3\approx8.67$ words squared. The SD is $\sqrt{26/3}\approx2.94$ words. The three absolute distances average $(3+1+4)/3=8/3\approx2.67$ words. That differs from the SD because the latter squares the distances before averaging.

### Example 2 · Intermediate · What changes after one long reply?

The last response expands from 9 words to 24. The total rises by $24-9=15$ to $15+15=30$ words. The mean becomes $30/3=10$. The median remains 4 because the sorted list is $2,4,24$.

$$
\begin{aligned}
Q&=(2-10)^2+(4-10)^2+(24-10)^2\\
 &=(-8)^2+(-6)^2+14^2\\
 &=64+36+196=296,\\
v&=296/3\approx98.67,\qquad \sqrt v\approx9.93.
\end{aligned}
$$

All three deviations changed because the center moved. The SD grew from about 2.94 to 9.93 words. If you pay per generated word, $3\times10=30$ recovers the new billable count. The median still describes the middle reply, but $3\times4=12$ would badly underestimate the billable count.

<!-- page -->

### Example 3 · Intermediate · Can we average a yes/no answer?

A **classifier** is a model that assigns a category to an input. Compare a classifier's six predictions with verified answers. Define a **correctness indicator**, a number that is 1 for a correct prediction and 0 otherwise. The recorded values are

$$
1,\quad 0,\quad 1,\quad 1,\quad 0,\quad 1.
$$

**Step 1. Count the successes.** The number of correct answers is $1+0+1+1+0+1=4$. **Accuracy** is the fraction answered correctly. It is $4/6=2/3\approx66.7\%$. The mean of the indicators gives the same number because only the ones contribute to the total.

**Step 2. Find the median and variance.** Sort to get $0,0,1,1,1,1$. The middle pair is $1,1$, so $m=(1+1)/2=1$. Each one is $1-2/3=1/3$ above the mean. Each zero is $0-2/3=-2/3$ relative to the mean.

$$
\begin{aligned}
Q&=4(1/3)^2+2(-2/3)^2=4/9+8/9=12/9=4/3,\\
v&=\frac{4/3}{6}=\frac{4}{18}=\frac{2}{9},\qquad
\sqrt{v}=\frac{\sqrt{2}}{3}\approx0.471.
\end{aligned}
$$

A median of 1 alone could describe six correct answers just as well as four. Accuracy distinguishes the two cases.

**Step 3. Generalize.** Let $p$ be the observed proportion of ones, so there are $np$ ones and $n-np=n(1-p)$ zeros. The mean is $np/n=p$. Group the squared deviations by value.

$$
\begin{aligned}
v&=\frac{np(1-p)^2+n(1-p)(0-p)^2}{n}\\
 &=p(1-p)^2+(1-p)p^2\\
 &=p(1-p)[(1-p)+p]\\
 &=p(1-p)\cdot1=p(1-p).
\end{aligned}
$$

**Check.** Substitute $p=2/3$ and get $(2/3)(1/3)=2/9$. If every answer is wrong or every answer is right, $p$ equals 0 or 1. Both give zero variance. Consistency alone tells us nothing about whether the model is useful.

<!-- page -->

### Example 4 · Hard · Reproduce a real preprocessing tool

**Preprocessing** means preparing values before giving them to a model. **Standardization** expresses each value as a signed number of standard deviations from the training mean. The result is called a **standard score** or **z-score**. In the scikit-learn example from Section 1, each row has two features.

| Training row | Feature 1 | Feature 2 |
|--:|--:|--:|
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 1 | 1 |
| 4 | 1 | 1 |

**Step 1. Fit the scaler.** To **fit** means to calculate the numbers the tool will retain for later use. Both columns happen to be identical. Do this calculation separately for each column, using all four training values.

$$
\begin{aligned}
\bar{x}&=(0+0+1+1)/4=2/4=0.5,\\
Q&=(-0.5)^2+(-0.5)^2+(0.5)^2+(0.5)^2\\
 &=0.25+0.25+0.25+0.25=1,\\
v&=1/4=0.25,\qquad \sqrt v=\sqrt{0.25}=0.5.
\end{aligned}
$$

**Step 2. Transform a value.** For a positive training SD, the standard score of a value $x$ is $z=(x-\bar{x})/\sqrt v$. Here 0 becomes $(0-0.5)/0.5=-1$ and 1 becomes $(1-0.5)/0.5=1$. The transformed training column has mean $(-1-1+1+1)/4=0$ and variance $(1+1+1+1)/4=1$.

**Step 3. Apply the stored rule to a new row.** For $(2,2)$ each score is $(2-0.5)/0.5=1.5/0.5=3$. The output is $(3,3)$. A score of 3 is allowed. It means three training SDs above the training mean.

**Step 4. Check the divisor.** If we wanted a corrected variance estimate from four independent draws, we would get $s^2=1/(4-1)=1/3$, giving $s\approx0.577$. The scaler's task is to describe the training columns, so it uses $1/4$ for the variance.

> **What if a column is constant?** Its SD is zero, so the formula would divide by zero. By default, `StandardScaler` uses a scale factor of 1 in that case. Centering then maps the constant training column to zeros.

<!-- page -->

## 7. Python lab

### 7.1 Calculate the summaries from scratch

Run the Python blocks in order. You need Python 3, NumPy and scikit-learn. You can install the two packages with `python -m pip install numpy scikit-learn`. The companion Python file contains all the runnable blocks, including the mini project.

**NumPy** provides an **array**, a collection of numbers on which one operation can act entry by entry. Here we use a one-dimensional array, a single list. Subtracting one number from this array subtracts it from every entry. We will build the statistics using sorting, addition, multiplication and division.

```python
import numpy as np

def describe(values, correction=0):
    x = np.asarray(values, dtype=float)
    n = x.size
    if x.ndim != 1 or n == 0 or not np.isfinite(x).all():
        raise ValueError("Use one nonempty list of finite numbers.")
    if correction not in (0, 1) or n <= correction:
        raise ValueError("Use 0 or 1 and keep n - correction positive.")

    mean = x.sum() / n
    ordered = np.sort(x)
    left = (n - 1) // 2
    right = n // 2
    median = (ordered[left] + ordered[right]) / 2
    deviations = x - mean
    q = (deviations * deviations).sum()
    variance = q / (n - correction)
    return mean, median, variance, variance ** 0.5

print(np.round(describe([2, 4, 9]), 4))
```

The four outputs (mean, median, variance, SD) in order are `[5. 4. 8.6667 2.9439]`. We rounded only for printing. A **float** stores an approximate real number. The checks reject empty lists, extra dimensions, missing numerical entries and infinities. The input must already represent meaningful quantities in a common unit.

**Why two positions?** In Python, `//` rounds the quotient down. With $n=3$, `left` and `right` both equal 1, the second position. With $n=4$, they are 1 and 2, the second and third positions. The same line therefore handles odd and even counts. The argument `correction=1` requests division by $n-1$.

<!-- page -->

### 7.2 Simulate repeated sampling

A **simulation** imitates a process in code. We will run 100,000 repetitions of the card experiment, then repeat the experiment with the cards 2, 4 and 9. A **seed** initializes the number generator so we can repeat the experiment. Each row of the array below is a new sample. The option `replace=True` puts the card back after every draw.

An array of rows and columns has two **axes**, or directions. For a table of samples, `sum(axis=1)` adds across the columns within each row. The option `keepdims=True` keeps one column of means so NumPy subtracts the appropriate mean from every value in its row.

```python
rng = np.random.default_rng(2026)

def simulate(cards, n, repeats=100_000):
    if n < 2:
        raise ValueError("Need at least two draws per sample.")
    draws = rng.choice(cards, size=(repeats, n), replace=True)
    means = draws.sum(axis=1, keepdims=True) / n
    errors = draws - means
    q = (errors * errors).sum(axis=1)
    # Each array below holds one result per sample.
    v = q / n
    corrected = q / (n - 1)
    return (means.sum() / repeats, v.sum() / repeats,
            corrected.sum() / repeats)

cards2 = simulate([0, 2], 2)
cards3 = simulate([2, 4, 9], 3)
print(np.round(cards2, 4))
print(np.round(cards3, 4))
```

**Predict the output first.** Each line averages three quantities over samples, in order $\bar{x}$, $v$ and $s^2$. For the first bag we expect $1,1/2,1$. For the second bag the population mean is 5 and variance is $26/3$. Section 5.6 predicts an average uncorrected variance of

$$
\frac{n-1}{n}\sigma^2=\frac{3-1}{3}\frac{26}{3}
=\frac{2}{3}\frac{26}{3}=\frac{52}{9}\approx5.7778.
$$

The corrected values should average near $26/3\approx8.6667$. The next page compares these predictions with the run.

<!-- page -->

### 7.3 Read the results and check the implementation

| Cards | Average of means | Average of $v$ | Average of $s^2$ |
|:--|--:|--:|--:|
| $0,2$ · theory | 1 | 0.5 | 1 |
| $0,2$ · simulated | 0.9982 | 0.4995 | 0.9990 |
| $2,4,9$ · theory | 5 | 5.7778 | 8.6667 |
| $2,4,9$ · simulated | 4.9940 | 5.7711 | 8.6567 |

These results use NumPy 2.3.5 and seed 2026. Two kinds of difference matter. Changing the seed changes the small fluctuations around each target. Running more repetitions tends to reduce these fluctuations. It cannot repair the systematic gap between the two variance targets when the sample size stays fixed. To shrink that gap, increase the number of cards drawn **per sample**.

### The library version

NumPy includes the four summaries. Its `ddof` argument means “delta degrees of freedom,” the amount subtracted from $n$ in the divisor. It defaults to zero. This name refers to how many deviations can vary freely. Once $n-1$ deviations from the sample mean are known, the last one is fixed because they sum to zero. We test our implementation against the library calls. An **assertion** checks a claim and raises an error if the claim fails. `assert_allclose` accepts small numerical rounding differences.

```python
def library(values, correction=0):
    x = np.asarray(values, dtype=float)
    return (np.mean(x), np.median(x),
            np.var(x, ddof=correction),
            np.std(x, ddof=correction))

cases = [[2, 4, 9], [2, 4, 24], [1, 0, 1, 1, 0, 1],
         [0, 0, 1, 1], [9, 2, 2, 4], [7, 7, 7]]
for case in cases:
    for correction in (0, 1):
        np.testing.assert_allclose(describe(case, correction),
                                   library(case, correction))
np.testing.assert_allclose(describe([6]), [6, 6, 0, 0])
print("All 13 summary checks passed.")
```

These tests cover the four worked examples, ties, an unsorted even list, a constant list and a single observation. They check arithmetic. They cannot tell whether someone accidentally supplied a list of device IDs.

<!-- page -->

### 7.4 Check a real tool, column by column

A two-dimensional array uses brackets around each row. In this example, `train[:, j]` reads every row of column `j`. The function `np.column_stack` places the resulting columns side by side.

```python
train = np.array([[0., 0.], [0., 0.], [1., 1.], [1., 1.]])
new = np.array([[2., 2.]])

def scale_column(column, future):
    center, _, _, sd = describe(column)
    scale = sd if sd > 0 else 1.0
    return (future - center) / scale

manual = np.column_stack([
    scale_column(train[:, j], new[:, j]) for j in range(2)
])
print(manual)
```

Here `_` marks a returned value we do not need. The two calls use the two training columns to transform the corresponding future values. We expect a single row containing two 3s.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(train)
np.testing.assert_allclose(scaler.mean_, [0.5, 0.5])
np.testing.assert_allclose(scaler.var_, [0.25, 0.25])
np.testing.assert_allclose(scaler.scale_, [0.5, 0.5])
np.testing.assert_allclose(manual, [[3., 3.]])
np.testing.assert_allclose(scaler.transform(new), manual)
print(scaler.transform(train))
```

The first block prints `[[3. 3.]]`. The second prints the standardized training rows.

```text
[[-1. -1.]
 [-1. -1.]
 [ 1.  1.]
 [ 1.  1.]]
```

**Why keep the training values?** Suppose you re-fit the tool on the one new row. Each new column would have mean 2 and zero spread. After centering, the unusual observation would look perfectly ordinary. To compare cases fairly, give them the same reference point and scale.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Choosing the wrong quantity

**“If Python can average it, the mean is meaningful.”** A model's predicted categories might be stored as 0 for cat, 1 for dog and 2 for bird. A cat and a bird then average to dog. Rename the codes and the answer changes. Use frequencies. An indicator works for a specific yes/no question because its sum counts the “yes” answers.

**“The median ignores every extreme value.”** An **outlier** is a value unusually far from the others in its context. Replacing 9 by 24 in $(2,4,9)$ keeps the median at 4. Adding 24 instead gives $(2,4,9,24)$, whose median is $(4+9)/2=6.5$. Verify unusual records before changing them. A slow response may reveal a real problem.

**“A typical case tells me the total.”** A median alone cannot recover a total. A mean times its count does. To combine groups, add their totals and divide by the combined count. Exercise 7 shows the size of the error when group sizes differ.

### Misreading the spread

**“An SD of 3 means every point lies within 3 units of the mean.”** For $(2,4,9)$ the SD is about 2.94 and the largest deviation is 4. An SD measures spread. In general, it does not bound the deviations. A claim about what fraction lies within one SD needs more information.

**“Divide by $n-1$ whenever the data come from a sample.”** You can describe a particular sample using $v$. Use the correction for the estimation task in Section 5.6. It cannot fix an unrepresentative sample. Measuring only fast devices still leaves slow devices out.

### Letting the program change the question

**“A blank time means zero.”** A blank may mean the timer failed. For times 40, 60 and one blank, the mean of recorded times is $(40+60)/2=50$ ms. Entering zero gives $100/3\approx33.33$ ms. Report the missing count and investigate why it is missing. Neither calculation recovers the unknown time.

**“Use all rows to fit the scaler.”** A **test set** is a group of examples held back to evaluate the model on unseen data. Using those examples to choose the scaling rule lets evaluation information influence training. This is called **data leakage**. Split the records first, fit on training rows, then apply the stored rule to both groups.

<!-- page -->

## 9. Exercises and full solutions

Work by hand first. Carry exact values until the final step. Include units whenever a quantity has them.

### Easy

**1. Read the columns.** A voice assistant records a device ID, a rating (poor, fair, good), a word count and a recording duration. Classify each variable. Which two have meaningful arithmetic means?

**2. Find the center.** Four generated replies contain $8,3,6,3$ words. Find the mean and median. Can a reply actually have either length?

**3. Predict the spread.** Three images each contain nine detected faces. Find the variance and standard deviation. What would happen if each count doubled?

### Medium

**4. Measure variation.** Four requests took $2,4,6,8$ seconds. Treat these as the entire list of interest. Calculate the mean, each deviation, the variance and the standard deviation.

**5. Change one value.** Five tasks took $2,3,3,4,8$ minutes. Replace $8$ with $108$. Find both centers before and after. Which center lets you recover the total time?

**6. Change the question.** Suppose the four times in Exercise 4 instead form a sample of independent draws from one stable service with finite variance. Estimate its population variance using $s^2$. Why did the answer change?

**7. Combine two groups.** Three short requests averaged $20$ milliseconds and nine long requests averaged $60$ milliseconds. Find the mean across all requests. Explain the error in averaging the two means directly.

### Hard

**8. Change the clock.** Each time $x_i$ in Exercise 4 includes a fixed one-second delay. Remove the delay and convert to milliseconds, giving $y_i=1000(x_i-1)$. Derive how the mean, variance and standard deviation change, then compute them.

**9. Combine two spreads.** In Exercise 7 every request took exactly its group's mean time. Find each group's variance and the combined variance, using full lists. Why does averaging group variances fail?

**10. Reconstruct a list.** List A contains $0,3,3,4$ errors per document. List B contains $1,a,b,4$, where $a$ and $b$ are integers with $1\leq a\leq b\leq4$. Both lists have the same mean and variance. Find $a,b$. Must the medians agree?

<!-- page -->

### Solutions 1–4

**1. Read the columns.** Ask what a difference of one unit means in each column.

- A device ID is **nominal**. It names a device. Device 42 has no measurable advantage of one unit over device 41.
- A rating is **ordinal**. The categories have an order, but the two steps from poor to fair and from fair to good need not represent equal improvements.
- A word count is **discrete numerical**. Each step adds one word.
- A duration is **continuous numerical**. A recording can last a fraction of a second, even if the device rounds the displayed time.

Word count and duration have meaningful means. Coding the three ratings as $1,2,3$ would introduce an equal-spacing assumption.

**2. Find the center.** Add the four lengths and divide by four.

$$
\bar x=\frac{8+3+6+3}{4}=\frac{20}{4}=5\text{ words}.
$$

In order the lengths are $3,3,6,8$. The middle two lengths are $3$ and $6$, so the median is $(3+6)/2=9/2=4.5$ words. A five-word reply is possible even though none appears here. A reply cannot contain exactly $4.5$ whole words. A summary can lie between possible observations.

**3. Predict the spread.** The mean is $(9+9+9)/3=9$. Each deviation is $9-9=0$. Thus $v=(0^2+0^2+0^2)/3=0$ and $\sqrt v=0$. Doubling every count gives $18,18,18$. Their mean is $18$, so every deviation is still zero. Identical values have zero spread at any level.

**4. Measure variation.** The mean is $(2+4+6+8)/4=20/4=5$ seconds.

| Time (s) | Deviation (s) | Squared deviation ($\mathrm{s}^2$) |
|---:|---:|---:|
| 2 | $2-5=-3$ | 9 |
| 4 | $4-5=-1$ | 1 |
| 6 | $6-5=1$ | 1 |
| 8 | $8-5=3$ | 9 |

The deviations sum to $-3-1+1+3=0$. Their squares sum to $9+1+1+9=20$. Dividing by four gives $v=20/4=5$ seconds squared. Taking the square root gives a standard deviation of $\sqrt 5\approx2.24$ seconds.

<!-- page -->

### Solutions 5–7

**5. Change one value.** Both lists are already in increasing order. With five entries, the third entry is the median. It remains $3$ minutes in both lists. For the means, the sums matter.

$$
\begin{aligned}
\text{Original total}&=2+3+3+4+8=20,\\
\text{Original mean}&=20/5=4,\\
\text{Revised total}&=20-8+108=120,\\
\text{Revised mean}&=120/5=24.
\end{aligned}
$$

The extra $100$ minutes raise the mean by $100/5=20$ minutes. Multiplying each mean by five recovers the corresponding total. The same median occurs with two different totals, so knowing the median and the number of tasks cannot determine the total.

**6. Change the question.** Exercise 4 gave a sum of squared deviations of $20$ seconds squared. The sample still has $n=4$ observations. To estimate the population variance, divide by $n-1=4-1=3$.

$$
s^2=\frac{20}{3}\approx6.67\text{ seconds squared}.
$$

Why subtract one? Once we use these times to compute their mean, the deviations must sum to zero. Here the first three sum to $-3-1+1=-3$, forcing the last to equal $3$. Only three deviations can vary freely. Fitting the mean to the sample makes the squared deviations systematically small on average. The divisor $n-1$ corrects this effect across repeated independent samples from the same population with finite variance. The value $5$ still describes the four observed times exactly.

**7. Combine two groups.** Recover the totals before combining the groups. The short requests took $3\times20=60$ milliseconds in total. The long requests took $9\times60=540$ milliseconds.

$$
\bar x=\frac{60+540}{3+9}=\frac{600}{12}=50\text{ milliseconds}.
$$

The direct average $(20+60)/2=40$ gives each group half the weight. Short requests account for only $3/12=1/4$ of all requests. The long requests account for $9/12=3/4$. Giving every request an equal vote pulls the answer closer to $60$.

<!-- page -->

### Solutions 8–10

**8. Change the clock.** Write $\bar y$ for the mean of the corrected times and $v_y$ for their full-list variance. Subtracting one second from each of $n$ times removes $n$ seconds from their sum. Converting the result to milliseconds multiplies it by $1000$.

$$
\bar y=\frac{1000(n\bar x-n)}{n}=1000(\bar x-1)=1000(5-1)=4000\text{ ms}.
$$

Subtract the new mean from each corrected time.

$$
y_i-\bar y=1000(x_i-1)-1000(\bar x-1)=1000(x_i-\bar x).
$$

The delay cancels. Squaring multiplies every squared deviation by $1000^2$, so their average changes by the same factor. Hence $v_y=1000^2v=5{,}000{,}000$ milliseconds squared. The standard deviation is $\sqrt{1000^2v}=1000\sqrt5\approx2236.07$ milliseconds.

**9. Combine two spreads.** Each time equals its own group mean, giving zero deviations and zero variance within each group. The combined mean is $50$ milliseconds. Relative to this mean the deviations are $20-50=-30$ and $60-50=10$ milliseconds.

$$
v=\frac{3(-30)^2+9(10)^2}{12}
=\frac{2700+900}{12}=300\text{ milliseconds squared}.
$$

Any weighted average of two zeros gives zero. Group variances miss the separation between the two group means.

**10. Reconstruct a list.** List A sums to $10$, so its mean is $10/4=2.5$. Its squared deviations sum to $6.25+0.25+0.25+2.25=9$, giving $v=9/4=2.25$.

List B must sum to $10$ too. Thus $1+a+b+4=10$, or $a+b=5$. The only allowed pairs are $(1,4)$ and $(2,3)$. The outside entries already contribute $(1-2.5)^2+(4-2.5)^2=4.5$ to the squared deviations. The middle entries must supply $9-4.5=4.5$.

- $(1,4)$ contributes $2.25+2.25=4.5$.
- $(2,3)$ contributes $0.25+0.25=0.5$.

So B is $1,1,4,4$. Its median is $(1+4)/2=2.5$, while A has median $(3+3)/2=3$. Equal means and variances can hide different medians.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Describing a column

**Start with the row.** What does one observation represent? Which values are missing? Are the units consistent? Does a difference of one unit have a stable meaning?

| Kind of value | Example | First summary to try |
|:--|:--|:--|
| Nominal | Device type | Counts and proportions |
| Ordinal | Poor, fair, good | Ordered counts, middle categories |
| Binary indicator | Correct $=1$, wrong $=0$ | Mean equals proportion correct |
| Discrete quantity | Word count | Center and spread in words |
| Continuous quantity | Response time | Center and spread in time units |

### Calculate with equal weights

Let $x_i$ be entry $i$ of $n$ finite numbers, $\bar{x}$ their mean and $Q$ their total squared deviation. Sum from $i=1$ to $n$.

$$
\bar{x}=\frac{\sum_i x_i}{n},\qquad
Q=\sum_i(x_i-\bar{x})^2,\qquad
\sum_i(x_i-\bar{x})=0.
$$

- **Mean** gives the balance point. It minimizes total squared error. Multiply by $n$ to recover the total.
- **Median** gives the middle after sorting. Average the two central numbers for even $n$. It minimizes total absolute error.
- **Variance** measures squared spread. **SD** takes the square root to restore the original units.

| Task | Variance | SD | NumPy divisor option |
|:--|:--|:--|:--|
| Describe this list, $n\geq1$ | $v=Q/n$ | $\sqrt{v}$ | `ddof=0` |
| Estimate population variance, $n\geq2$ | $s^2=Q/(n-1)$ | $s$ | `ddof=1` |

The second rule is unbiased for **variance** under independent sampling from the same population with finite variance. The SD column gives the corresponding square root.

### Checks before reporting

- Zero spread means all values coincide. SD need not be the largest distance.
- For a 0/1 list with fraction $p$ of ones, $v=p(1-p)$.
- For positive training SD, $z=(x-\bar{x})/\sqrt v$ uses the training mean and SD. Reuse both on future data.

> **Memory check.** For $2,4,9$, the mean is 5, median 4, $Q=26$, $v=26/3$, SD $\approx2.94$ and corrected sample variance $s^2=13$.

<!-- page -->

### Mini project · Which version should the app ship?

Return to the two versions from Section 1. The team has made its decision rule precise. A version qualifies if **every recorded response takes at most 60 ms**. Among qualifying versions, choose the one with the lower median. Report any tie.

Deliver a comparison table and a short recommendation. Treat the eight observations per version as the entire test run. You will use the function `describe` from Section 7.

**1. Make a prediction.** Find both medians by hand and count responses strictly above 60 ms. Explain why a response of exactly 60 ms would pass. Compare your prediction with your choice on the opening page.

**2. Build the report.** In NumPy the comparison `x > 60` produces one true or false value per observation. Adding these values counts true results as ones. The expression `x.size` gives the number of observations.

```python
times = {
    "A": [38, 39, 40, 40, 40, 41, 42, 120],
    "B": [48, 49, 49, 50, 50, 51, 51, 52],
}

def report(values):
    x = np.asarray(values, dtype=float)
    mean, median, variance, sd = describe(x)
    late = int((x > 60).sum())
    return mean, median, variance, sd, late, late / x.size

for name, values in times.items():
    print(name, np.round(report(values), 3).tolist())
```

Each line gives the mean, median, variance, SD, count over 60 ms and fraction over 60 ms. The call to `.tolist()` displays the rounded values as an ordinary list.

**3. Explain the decision.** Name the winner under the stated rule. Would the decision change if the team cared only about the median? Why might a customer care about the slowest request?

**4. Stress-test the conclusion.** Imagine a separate run where the 120 ms response takes 44 ms. Predict which statistics change and recompute them. Keep both runs. You have no evidence that the original observation was a mistake.

```python
alternative = times["A"][:-1] + [44]
print("Alternative A", np.round(report(alternative), 3).tolist())
```

The slice `[:-1]` copies all but the last entry of a Python list. Adding `[44]` appends the replacement in a new list. Write your recommendation before turning the page.

<!-- page -->

### Mini project · Reference analysis

![Each dot is one request. Stacked dots show repeated times. The dashed line marks the 60 ms limit.](figures/ch01-project.png)

| Run | Mean (ms) | Median (ms) | Variance ($\mathrm{ms}^2$) | SD (ms) | Over 60 ms |
|:--|--:|--:|--:|--:|--:|
| A | 50 | 40 | 701.25 | 26.48 | 1 of 8 |
| B | 50 | 50 | 1.50 | 1.22 | 0 of 8 |
| Alternative A | 40.5 | 40 | 3.00 | 1.73 | 0 of 8 |

**Check the table.** Both original totals are 400 ms. The middle positions are fourth and fifth. They give $(40+40)/2=40$ for A and $(50+50)/2=50$ for B. Using 50 as the common mean, the sums of squared deviations are

$$
\begin{aligned}
Q_A&=144+121+100+100+100+81+64+4900=5610,\\
Q_B&=4+1+1+0+0+1+1+4=12.
\end{aligned}
$$

Divide by 8 to obtain the two variances, then take square roots. A's single 120 ms request contributes $(120-50)^2=4900$ of its 5610 squared milliseconds. It accounts for $1/8=12.5\%$ of the requests.

**Recommendation.** Choose B for this test. Exactly 60 ms passes because only values strictly above 60 count as late. Its maximum of 52 ms satisfies the limit. A would win on median alone by 10 ms, but its slowest request takes twice the permitted time. Eight observations cannot guarantee how either system will behave tomorrow. Repeat the comparison across more devices and workloads.

**What changes in the alternative run?** The total becomes $400-120+44=324$ ms and the mean becomes $324/8=40.5$ ms. The squared deviations sum to $6.25+2.25+3(0.25)+0.25+2.25+12.25=24$. Thus $v=24/8=3$. The median stays 40 ms. Both versions now qualify, so alternative A wins. Keeping the runs separate makes it clear which observation drives the decision.
