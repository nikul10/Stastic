# Chapter 10 · Joint, marginal and conditional distributions

## 1. Why it matters in AI

Your digit reader says **9**. How much should you trust that answer?

A colleague says the system recognizes about 88% of handwritten nines. You inspect the images it called a nine and find that only 68% of them really are nines. Could both reports be correct?

### A real example from handwriting recognition

In Chapter 9 we built a program that compares a handwritten digit with ten average images, one for each possible digit. The **true label** is the digit recorded in the dataset. The **prediction** is the digit chosen by the program. We can record both for the same image.

Using the original images from [scikit-learn's handwritten digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), the program learned its averages from the first 1,200 images. We tested it on the remaining 597. Here is what happened on those 597 images before we added any simulated camera noise.

| Which images did we inspect? | Number inspected | Correct nines |
|:--|--:|--:|
| All test images | 597 | 51 |
| Images whose true label was 9 | 58 | 51 |
| Images the program called 9 | 75 | 51 |

Both reports use the **same 51 images**. The first report starts from the 58 genuine nines and asks how many were recognized. It gets $51/58\approx87.93\%$. The second starts from the 75 predictions of nine and asks how many were right. It gets $51/75=68\%$.

The second answer helps someone deciding whether to trust a displayed nine. The first helps someone looking for missed nines. Both describe this test collection. To use either for tomorrow's mail, we would need evidence that the new handwriting and mix of digits are similar.

In the mini project you will reproduce the complete table for all ten digits. You will use it to decide which predictions to send to a person when review time is limited.

> **Your goal.** Build a probability table for two observations on the same item. Read one cell, total a row or column, and turn part of the table into a new distribution. Then do the same calculations for pairs of continuous measurements.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 One draw can answer two questions

An **experiment** is a procedure whose result we observe. An **outcome** is one possible result. An **event** is a set of outcomes. We will often choose one item **uniformly** from a collection, meaning every item has the same chance of selection.

When we choose one of the 597 test images this way, the image is the outcome. The event “the true digit is nine” contains 58 outcomes. Its probability is $58/597$.

Use $P(A)$ for the probability of event $A$. For two events $A$ and $B$, these are the rules from Chapters 3 and 4 that we will use most.

| Notation | Meaning |
|:--|:--|
| $A\cap B$ | Both events occur |
| $A\cup B$ | At least one event occurs, possibly both |
| $A^c$ | Event $A$ does not occur |
| $P(A\mid B)$ | Probability of $A$ given that $B$ occurred |

Events are **disjoint** when they share no outcome. If $A$ and $B$ are disjoint, $P(A\cup B)=P(A)+P(B)$. Otherwise adding the two probabilities counts the overlap twice. Subtract one copy to get

$$
P(A\cup B)=P(A)+P(B)-P(A\cap B).
$$

If $P(B)>0$, the **conditional probability** rule is

$$
P(A\mid B)=\frac{P(A\cap B)}{P(B)}.
$$

Read the event on the right of the vertical bar first. It tells you which outcomes remain eligible. Two events are **independent** if $P(A\cap B)=P(A)P(B)$. For $P(B)>0$, division by $P(B)$ then gives $P(A\mid B)=P(A)$.

### From one event to a whole distribution

A **random variable** records one value for each outcome. For a numerical measurement this value is a number. We also use letters like $X$ for categories, which we can encode as numbers when we write code. A **distribution** specifies how probability is assigned across the possible values. We write $X$ for a variable and $x$ for one of its possible values. The event $X=x$ contains all outcomes whose recorded value equals $x$.

<!-- page -->

### 2.2 Adding masses and integrating densities

For a **discrete** variable, the possible values can be listed. The **probability mass function** (PMF) assigns a probability $p_X(x)=P(X=x)$ to each value. To find the probability of a set of values, add their masses. Write $\sum$ for a sum. For example, if $X$ takes only the values 1, 2 and 3,

$$
\sum_{i=1}^3 p_X(i)=p_X(1)+p_X(2)+p_X(3)=1.
$$

The letter $i$ is an **index**, a name that moves through the values as we add. We can also write $\sum_x$ to mean “sum over every possible value of $X$.”

For a continuous variable with a **probability density function** (PDF) $f_X$, a probability is an area. Let $a<b$ be two numbers. Divide the interval into small strips. Multiply the height in each strip by its width and add. As the widths approach zero, the sum approaches the integral

$$
P(a<X\le b)=\int_a^b f_X(x)\,dx.
$$

The $dx$ identifies the variable that moves through the interval. The density height is probability per unit on the horizontal axis. A single point has no width, so $P(X=x)=0$ for every $x$ in this model.

**Two area rules from Chapter 9.** A constant height $c$ over width $b-a$ gives area $c(b-a)$. The line of height $x$ from zero to $b>0$ makes a triangle of area $b^2/2$. For $0\le a<b$,

$$
\int_a^b c\,dx=c(b-a),\qquad
\int_a^b x\,dx=\frac{b^2}{2}-\frac{a^2}{2}.
$$

We may split sums into separate integrals and move constant factors outside. For example,

$$
\int_0^1 (2+3x)\,dx
=2(1-0)+3\left(\frac{1^2}{2}-\frac{0^2}{2}\right)
=2+\frac32=\frac72.
$$

For the exercises we also need the square rule from Chapter 9. The slope of $x^3/3$ is $x^2$, so $\int_a^b x^2\,dx=[x^3/3]_a^b=(b^3-a^3)/3$. Brackets with two limits mean evaluate at the upper limit and subtract the value at the lower one.

The **cumulative distribution function** (CDF) $F_X(a)=P(X\le a)$ adds all mass or area up to a cutoff. Later we will use two cutoffs at once.

<!-- page -->

### 2.3 The only new calculus tool · Add one direction at a time

An **ordered pair** $(x,y)$ records a first value $x$ and a second value $y$. Plot it by going to position $x$ along the horizontal axis and then to height $y$ along the vertical axis. A **region** is a set of such points.

Imagine covering a rectangular floor with small tiles. On each tile build a stack of height $h(x,y)$, a function of the two coordinates. A tile with side lengths $\Delta x$ and $\Delta y$ has area $\Delta x\,\Delta y$. The volume of the stack is approximately height times area.

To add all the volumes, start with the tiles at one horizontal position. Add along $y$ first, then move to the next $x$. As the tiles become finer, this two-stage sum becomes an **iterated integral**, one integral inside another. For a rectangle with $a\le x\le b$ and $c\le y\le d$,

$$
\text{volume}=\int_a^b\left[\int_c^d h(x,y)\,dy\right]dx.
$$

Read from the inside out. In the inner integral $x$ stays fixed, so treat it as an ordinary constant. The result can depend on $x$. The outer integral then allows $x$ to vary.

**Try it with a sloping surface.** Set $h(x,y)=x+2y$ on the unit square, where both coordinates run from zero to one. For each fixed $x$,

$$
\begin{aligned}
\int_0^1 (x+2y)\,dy
&=x(1-0)+2\left(\frac{1^2}2-\frac{0^2}2\right)\\
&=x+1.
\end{aligned}
$$

Now integrate the answer along $x$.

$$
\int_0^1(x+1)\,dx=\frac{1^2}2-\frac{0^2}2+1(1-0)=\frac32.
$$

A volume of $3/2$ is too large for a total probability. We could multiply every height by $2/3$ to make the total one. Rescaling a set of nonnegative weights so they sum or integrate to one is called **normalization**.

<!-- page -->

## 3. Intuition · A sorting desk

A document reader receives 100 forms. Each form is either printed or handwritten. The program must choose exactly one action. It can accept the form automatically, send it for human review, or reject it. These are invented counts for learning the method.

Think of a desk with six trays arranged in two rows and three columns. The format $X$ chooses the row. The action $Y$ chooses the column. Put each form in the one tray where its row and column meet.

![A sorting desk for 100 forms. The number inside a tray counts forms with both properties. The totals at the edges count forms with just one specified property.](figures/ch10-table.svg)

**Look inside a tray.** Sixteen forms are both handwritten and sent for review. Selecting one of the 100 forms at random gives a chance of $16/100$. A probability about two values occurring together is called a **joint probability**.

**Look along an edge.** Consider every handwritten form, regardless of action. Add the three trays in that row to get $12+16+12=40$. Its share is $40/100$. This is a **marginal probability**. Its name comes from the totals written in the margins of a table.

The review column works the same way. It contains $9+16=25$ forms, so a randomly selected form goes to review with probability $25/100$.

> Check the grand total in two ways. The rows give $60+40=100$. The columns give $60+25+15=100$. The margins summarize the trays. Adding them as extra trays would count each form several times.

<!-- page -->

### The tray stays the same. The available forms change.

Suppose someone covers the printed row and asks you to draw one form from the handwritten row. Each of the remaining 40 forms is equally likely. The review tray still holds 16 of them. Its share of the available forms is now $16/40$.

Reset the desk. This time cover the accept and reject columns. You can draw only from the 25 forms sent for review. The same tray now accounts for $16/25$ of the available forms.

![The same 16 forms occupy different fractions of two groups. Both strips represent the whole of the selected group.](figures/ch10-conditioning.svg)

**Question 1.** Given that a form is handwritten, how likely is review? The answer is $16/40=0.40$. This helps estimate the review workload for a batch of handwritten forms.

**Question 2.** Given that a form is in review, how likely is it handwritten? The answer is $16/25=0.64$. This helps decide what kind of forms a reviewer should expect.

We can go further. Among handwritten forms, the probabilities of accepting, reviewing and rejecting are

$$
\frac{12}{40}=0.30,\qquad \frac{16}{40}=0.40,\qquad
\frac{12}{40}=0.30.
$$

These add to one. Together they make a **conditional distribution**, a complete allocation of probability once we know something about the selected form.

> **A useful habit.** Ask “Among all reviewed forms, what fraction are handwritten?” Underline “all reviewed forms” to identify the denominator. Count only the handwritten members of that group in the numerator.

<!-- page -->

## 4. Formal definitions and assumptions

### 4.1 A joint probability mass function

Let $X$ and $Y$ describe the same experiment. Write $\mathcal X$ for the list of possible values of $X$ and $\mathcal Y$ for the list for $Y$. These lists may be finite or countably infinite, meaning the values can be numbered starting at one. In the desk example $X$ is the format and $Y$ is the action.

For discrete variables the **joint PMF** is the function

$$
p_{XY}(x,y)=P(X=x,\ Y=y)=P(\{X=x\}\cap\{Y=y\}).
$$

The comma inside the probability means “and.” The subscript $XY$ names the two variables in order. It does not multiply their values. The braces identify the set of outcomes that satisfies each condition.

A joint PMF must meet two requirements.

$$
p_{XY}(x,y)\ge0\quad\text{for every pair},\qquad
\sum_{x\in\mathcal X}\sum_{y\in\mathcal Y} p_{XY}(x,y)=1.
$$

The symbol $\in$ means “belongs to.” The inner sum goes across a row at fixed $x$. The outer sum adds the row totals. A table entry of zero is allowed. The **support** of a discrete pair is the set of pairs with positive mass.

### Turn counts into a probability model

Suppose $n>0$ items each receive exactly one row value and one column value. Write $n_{xy}$ for the number assigned to cell $(x,y)$. When we choose one item uniformly, each item has probability $1/n$. Thus

$$
p_{XY}(x,y)=\underbrace{\frac1n+\cdots+\frac1n}_{n_{xy}\ \text{terms}}
=\frac{n_{xy}}{n}.
$$

The result is called the **empirical distribution** because it uses observed frequencies. It is exact for this uniform draw from the recorded items. Using it to describe a larger population is an estimate. If selection favors some items, we must add their actual selection probabilities to get the cell mass.

**Pairing matters.** A true label and a prediction must belong to the same image. Independently reordering one list can preserve every row and column total while destroying the evidence about which predictions were correct.

<!-- page -->

### 4.2 Marginal and conditional mass functions

We will always put $X$ on the rows and $Y$ on the columns. A **marginal PMF** is the distribution of one variable considered alone. The formulas are

$$
p_X(x)=P(X=x)=\sum_y p_{XY}(x,y),\qquad
p_Y(y)=P(Y=y)=\sum_x p_{XY}(x,y).
$$

The operation of summing over a variable to remove it from the answer is called **marginalization**. A useful check is that the variable written under the sum disappears from the result. Summing over the possible actions leaves a distribution over formats.

A **conditional PMF** describes one variable after we learn a value of another. For $p_X(x)>0$, the distribution across the columns of row $x$ is

$$
p_{Y\mid X}(y\mid x)=P(Y=y\mid X=x)
=\frac{p_{XY}(x,y)}{p_X(x)}.
$$

Fixing a column instead requires $p_Y(y)>0$ and gives

$$
p_{X\mid Y}(x\mid y)=P(X=x\mid Y=y)
=\frac{p_{XY}(x,y)}{p_Y(y)}.
$$

In $p_{Y\mid X}(y\mid x)$ the first argument is the value we ask about. The second is the value we know. Keep the order of the subscripts and the arguments aligned. For one fixed $x$ we get one probability for **every** possible $y$.

| Question | Keep fixed | Divide each cell by |
|:--|:--|:--|
| Joint distribution of both | Nothing | Grand total of counts |
| Distribution of action given format | Format row | Its row total |
| Distribution of format given action | Action column | Its column total |

This table starts from counts. Starting from a joint PMF, each cell has already been divided by the grand total. Its row and column totals are probabilities.

**Empty groups.** If no forms are handwritten, the handwritten row is all zeros. Dividing those zeros by the row total would give $0/0$. The table supplies no distribution of actions for handwritten forms. A row of zeros cannot serve as one because its sum is zero.

<!-- page -->

### 4.3 Independence and the joint CDF

Two random variables $X,Y$ are **independent** when knowing one gives no information about events defined by the other. Precisely, for any sets of possible values $A$ and $B$ for which probabilities are defined,

$$
P(X\in A,\ Y\in B)=P(X\in A)P(Y\in B).
$$

For a discrete pair, it is enough to check every cell.

$$
p_{XY}(x,y)=p_X(x)p_Y(y)\quad\text{for every }x,y.
$$

A pair that fails this condition is **dependent**. One unequal cell proves dependence. Agreement at one cell alone generally cannot prove independence.

For a printed or handwritten form, the overall chance of review is $0.25$. The chance of a handwritten form is $0.40$. Independence would give $0.40(0.25)=0.10$ for the joint probability. The actual joint mass is $0.16$, so format and action are dependent in the recorded collection. This comparison alone cannot establish why.

### Two cutoffs at once

When both variables are numerical, their **joint CDF** is

$$
F_{XY}(a,b)=P(X\le a,\ Y\le b).
$$

Here $a$ is a cutoff for $X$ and $b$ a cutoff for $Y$. Imagine a point at $(a,b)$ on a graph. Include every location at or to its left and at or below its height. For a discrete pair, sum the masses in that region.

$$
F_{XY}(a,b)=\sum_{x\le a}\sum_{y\le b}p_{XY}(x,y).
$$

If both variables take values 0, 1 or 2, $F_{XY}(1,1)$ adds four cells, at $(0,0),(0,1),(1,0),(1,1)$. In contrast, $p_{XY}(1,1)$ uses just the last of those cells.

For categories such as printed or handwritten we can use the joint PMF without inventing a numerical order. A cumulative question needs an order that makes sense for the application.

<!-- page -->

### 4.4 Joint and marginal densities

For a pair of continuous measurements, suppose a **joint PDF** $f_{XY}(x,y)$ exists. It is a nonnegative function of two real inputs. Its volume above any region gives the probability that the pair falls in that region. In particular, if $a<b$ and $c<d$,

$$
P(a<X\le b,\ c<Y\le d)
=\int_a^b\left[\int_c^d f_{XY}(x,y)\,dy\right]dx.
$$

The total volume must be one. Writing $-\infty$ and $\infty$ for endpoints extended indefinitely to the left and right, we require

$$
\int_{-\infty}^{\infty}
\left[\int_{-\infty}^{\infty} f_{XY}(x,y)\,dy\right]dx=1.
$$

We will set the density to zero outside its allowed region. This lets us replace infinite bounds with finite ones whenever we know the range. For a small tile where the density changes very little, its probability is approximately $f_{XY}(x,y)\Delta x\,\Delta y$. If both axes measure seconds, the height has units of probability per second squared.

The **marginal densities** accumulate the height over the other coordinate.

$$
f_X(x)=\int_{-\infty}^{\infty}f_{XY}(x,y)\,dy,\qquad
f_Y(y)=\int_{-\infty}^{\infty}f_{XY}(x,y)\,dx.
$$

The **joint CDF** still asks for $P(X\le a,Y\le b)$. Integrating over the indicated region gives

$$
F_{XY}(a,b)=\int_{-\infty}^{a}
\left[\int_{-\infty}^{b} f_{XY}(x,y)\,dy\right]dx.
$$

**Why assume a joint density?** Suppose $X$ is uniform on $[0,1]$ and $Y=X$ exactly. Both individually have densities. Yet all pairs lie on the diagonal line $y=x$. That line has zero floor area, so an ordinary joint density cannot put probability one there. The joint CDF still works. Our density calculations concern pairs whose probabilities really can be represented by volume.

<!-- page -->

### 4.5 Conditional densities

In a table, one row can have positive probability. For a continuous $X$ with a density, even a very likely neighborhood contains individual values with $P(X=x)=0$. We cannot use the event formula with that zero denominator.

Instead, for a fixed $x$ with $0<f_X(x)<\infty$, take the height of the joint surface along that slice and divide it by the slice's total area. This gives the usual **conditional density** of $Y$ given $X=x$.

$$
f_{Y\mid X}(y\mid x)=\frac{f_{XY}(x,y)}{f_X(x)}.
$$

This is a density in the variable $y$. For any $c<d$, its area gives a conditional probability.

$$
P(c<Y\le d\mid X=x)=\int_c^d f_{Y\mid X}(y\mid x)\,dy.
$$

The reverse direction uses $f_{X\mid Y}(x\mid y)=f_{XY}(x,y)/f_Y(y)$ when $0<f_Y(y)<\infty$. If the marginal density vanishes, these formulas cannot choose a conditional distribution there.

### A slice and a band are different observations

If the instrument reports only that $a<X\le b$, we have observed a **band** of possible $X$ values. For a band of positive probability use the ordinary event rule.

$$
P(c<Y\le d\mid a<X\le b)
=\frac{P(a<X\le b,\ c<Y\le d)}{P(a<X\le b)}.
$$

For a smooth density near the chosen value, shrinking the band recovers the slice calculation. We will derive this link and specify the continuity it needs in Section 5.

**A detail about exact points.** Changing a joint density along one line leaves all its volumes unchanged. So probability data alone cannot prescribe a unique answer on every isolated slice. In our examples we use the given density formula at ordinary interior points where the relevant areas vary continuously. If all you know is a rounded reading, retain its actual band.

> For a continuous pair, a density that factors as $f_{XY}(x,y)=f_X(x)f_Y(y)$ except on a set of area zero gives independence. A change on a line cannot affect this test.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Why adding a row gives a marginal

**Step 1. Separate the ways an event can happen.** Fix a particular value $x$. Every outcome with $X=x$ has exactly one value of $Y$. If $Y$ can take three values $y_1,y_2,y_3$, then

$$
\{X=x\}=\{X=x,Y=y_1\}\cup\{X=x,Y=y_2\}\cup\{X=x,Y=y_3\}.
$$

These events are disjoint. A single form cannot receive two different actions under our sorting rule.

**Step 2. Add probabilities.** The probability of a union of disjoint events is the sum of their probabilities. Adding as many terms as there are possible values gives

$$
\begin{aligned}
P(X=x)&=P(X=x,Y=y_1)+P(X=x,Y=y_2)+\cdots\\
&=\sum_y P(X=x,Y=y)=\sum_y p_{XY}(x,y).
\end{aligned}
$$

For the other margin, fix $y$. Separate the event $Y=y$ into disjoint events according to $X$. Adding their probabilities gives $p_Y(y)=\sum_x p_{XY}(x,y)$.

**Step 3. Check the two distributions.** Every sum is nonnegative. Adding the sums in either order visits each cell once.

$$
\sum_x p_X(x)=\sum_x\sum_y p_{XY}(x,y)=1,\qquad
\sum_y p_Y(y)=\sum_y\sum_x p_{XY}(x,y)=1.
$$

Divide every tray count from Section 3 by 100. The six interior cells form the joint PMF. The last column and bottom row give its marginals.

| Format $X$ | Accept | Review | Reject | $p_X(x)$ |
|:--|--:|--:|--:|--:|
| Printed | 0.48 | 0.09 | 0.03 | 0.60 |
| Handwritten | 0.12 | 0.16 | 0.12 | 0.40 |
| $p_Y(y)$ | 0.60 | 0.25 | 0.15 | 1.00 |

For example, $P(Y=\text{reject})=0.03+0.12=0.15$. The marginal answers the rejection question even when no format is specified.

<!-- page -->

### 5.2 Why dividing a row gives a conditional distribution

**Step 1. Start from events.** Let $A$ be the event $Y=y$ and $B$ the event $X=x$. For $p_X(x)>0$, insert these events into the rule from Chapter 4.

$$
\begin{aligned}
p_{Y\mid X}(y\mid x)
&=P(A\mid B)=\frac{P(A\cap B)}{P(B)}\\
&=\frac{P(X=x,Y=y)}{P(X=x)}=\frac{p_{XY}(x,y)}{p_X(x)}.
\end{aligned}
$$

In counts, let $n_x=\sum_y n_{xy}$ be the number of items in row $x$. The grand total cancels.

$$
\frac{n_{xy}/n}{n_x/n}=\frac{n_{xy}}n\cdot\frac n{n_x}
=\frac{n_{xy}}{n_x}.
$$

**Step 2. Verify that we have a distribution.** All entries remain nonnegative. The denominator is constant while $y$ varies, so it comes outside the sum.

$$
\sum_y p_{Y\mid X}(y\mid x)
=\frac1{p_X(x)}\sum_y p_{XY}(x,y)
=\frac{p_X(x)}{p_X(x)}=1.
$$

Dividing each row of the desk table by its own mass gives

| Given format | Accept | Review | Reject | Sum |
|:--|--:|--:|--:|--:|
| Printed | $48/60=0.80$ | $9/60=0.15$ | $3/60=0.05$ | 1 |
| Handwritten | $12/40=0.30$ | $16/40=0.40$ | $12/40=0.30$ | 1 |

The whole table now sums to two. It contains two separate distributions over actions, one for each possible format.

**Step 3. Undo the division.** Multiply the first equation by $p_X(x)$.

$$
p_{XY}(x,y)=p_X(x)p_{Y\mid X}(y\mid x).
$$

This is the **product rule**. For example, the printed row has mass 0.60 and the acceptance probability within it is 0.80. Their product $0.60(0.80)=0.48$ recovers the first joint cell. Recovering a row requires both its share of the population and its internal proportions.

<!-- page -->

### 5.3 Combine groups, then reverse the question

**Step 1. Start with the column you want.** Suppose we know the proportion in each format and the action probabilities within each format. Take the marginal formula for one action $y$ and substitute the product rule into every cell.

$$
\begin{aligned}
p_Y(y)&=\sum_x p_{XY}(x,y)\\
&=\sum_{x:\,p_X(x)>0}p_X(x)p_{Y\mid X}(y\mid x).
\end{aligned}
$$

The second sum includes only positive rows. An empty row adds zero to the first sum and needs no conditional probability. This is the **law of total probability**. It forms a weighted average, giving each group's answer its share of the whole population.

For review, the probability is

$$
0.60(0.15)+0.40(0.40)=0.09+0.16=0.25.
$$

The plain average $(0.15+0.40)/2=0.275$ would describe a different experiment. It would first pick a format with equal probability and then draw uniformly within that format. Our desk has more printed forms.

**Step 2. Reverse the direction.** For $p_Y(y)>0$, divide the original joint cell by the new column total. Write $u$ for the index in the denominator, so we can distinguish the particular format $x$ from all formats being added.

$$
\begin{aligned}
p_{X\mid Y}(x\mid y)
&=\frac{p_{XY}(x,y)}{p_Y(y)}\\
&=\frac{p_X(x)p_{Y\mid X}(y\mid x)}
{\displaystyle\sum_{u:\,p_X(u)>0}p_X(u)p_{Y\mid X}(y\mid u)}.
\end{aligned}
$$

This form of **Bayes' theorem** applies for a positive row $x$. A zero row gives zero in a positive column directly. For a form known to be in review, the handwritten and printed shares are

$$
\frac{0.40(0.40)}{0.25}=0.64,\qquad
\frac{0.60(0.15)}{0.25}=0.36.
$$

The two shares add to one. Multiplying each by $0.25$ restores the original review column.

<!-- page -->

### 5.4 What the margins lose

Suppose two readers each classify 100 photos as a cat or a dog. There are 50 real cats and 50 real dogs. Each reader predicts 50 cats and 50 dogs. Can we tell how well they perform?

| Actual label | Reader A says cat | A says dog | Reader B says cat | B says dog |
|:--|--:|--:|--:|--:|
| Cat | 45 | 5 | 25 | 25 |
| Dog | 5 | 45 | 25 | 25 |

Both tables have exactly the stated margins. Reader A gets $(45+45)/100=0.90$ of the labels right. Reader B gets $(25+25)/100=0.50$ right. Reader B's predictions are independent of the true labels in this collection. Every cell has mass $0.25=0.50(0.50)$.

**Why the cell test is enough.** For discrete $X,Y$, suppose the equality $p_{XY}(x,y)=p_X(x)p_Y(y)$ holds at every cell. Choose any sets $A$ of row values and $B$ of column values. Sum the selected cells.

$$
\begin{aligned}
P(X\in A,Y\in B)
&=\sum_{x\in A}\sum_{y\in B}p_{XY}(x,y)\\
&=\sum_{x\in A}p_X(x)\sum_{y\in B}p_Y(y)\\
&=\left(\sum_{x\in A}p_X(x)\right)
  \left(\sum_{y\in B}p_Y(y)\right)\\
&=P(X\in A)P(Y\in B).
\end{aligned}
$$

For a given row, the factor $p_X(x)$ was constant across columns. The remaining column sum was constant across rows. This proves independence for all sets. Conversely, if independence holds for all sets, take $A=\{x\}$ and $B=\{y\}$ to obtain the cell test.

For a positive row, independence implies

$$
p_{Y\mid X}(y\mid x)=\frac{p_X(x)p_Y(y)}{p_X(x)}=p_Y(y).
$$

The converse follows by multiplying by $p_X(x)$ in each positive row. A zero row satisfies the cell test automatically since every joint mass there is zero.

<!-- page -->

### 5.5 Extend the product rule to a sequence

A prediction system might first read a form, then decide on an action, then record whether a person corrected it. Let $Z$ be a third discrete variable. We now have a **triple** $(X,Y,Z)$, an ordered record of three values. Write $p_{XYZ}(x,y,z)$ for the probability that all three specified values occur.

Treat the pair $(X,Y)$ as one observation. Among outcomes with that pair, the fraction with $Z=z$ is

$$
p_{Z\mid XY}(z\mid x,y)=\frac{p_{XYZ}(x,y,z)}{p_{XY}(x,y)}
\quad\text{when }p_{XY}(x,y)>0.
$$

Multiply by the denominator, then expand the pair using Section 5.2.

$$
\begin{aligned}
p_{XYZ}(x,y,z)
&=p_{XY}(x,y)p_{Z\mid XY}(z\mid x,y)\\
&=p_X(x)p_{Y\mid X}(y\mid x)p_{Z\mid XY}(z\mid x,y).
\end{aligned}
$$

This is the **probability chain rule**. It lets us describe a sequence one choice at a time. A history of zero mass already makes the triple impossible. We do not need a conditional distribution for the next step along that path.

**Try it at the desk.** Suppose a reviewer corrects six of the 16 handwritten forms sent to review. A uniformly selected form is handwritten, sent to review and corrected with probability

$$
\frac{40}{100}\cdot\frac{16}{40}\cdot\frac6{16}
=\frac{40\cdot16\cdot6}{100\cdot40\cdot16}
=\frac6{100}.
$$

Each successive denominator counts the outcomes left by the previous choice. Nothing requires the three observations to be independent.

**Connection to language models.** A **token** is a unit of text a model processes, such as a word or a piece of a word. To assign probability to the first three tokens of a message, multiply the probability of the first token, the probability of the second given the first, and the probability of the third given both earlier tokens. Repeating the same argument gives the rule for longer sequences in Chapter 26.

<!-- page -->

### 5.6 Recover a rectangle from four CDF values

A joint CDF accumulates probability from the lower left. What if we need a box that starts somewhere else? Let $a<b$ and $c<d$. We want $a<X\le b$ and $c<Y\le d$.

**Step 1. Keep a vertical strip.** Start with everything at or below $d$ and at or left of $b$. Remove the part at or left of $a$. The second region is contained in the first, so ordinary subtraction gives

$$
P(a<X\le b,\ Y\le d)=F_{XY}(b,d)-F_{XY}(a,d).
$$

**Step 2. Find the unwanted bottom of this strip.** Repeat with cutoff $c$ in place of $d$.

$$
P(a<X\le b,\ Y\le c)=F_{XY}(b,c)-F_{XY}(a,c).
$$

**Step 3. Subtract the second strip from the first.** Put parentheses around the entire second difference before expanding the minus sign.

$$
\begin{aligned}
&P(a<X\le b,\ c<Y\le d)\\
&\quad=[F_{XY}(b,d)-F_{XY}(a,d)]\\
&\qquad-[F_{XY}(b,c)-F_{XY}(a,c)]\\
&\quad=F_{XY}(b,d)-F_{XY}(a,d)-F_{XY}(b,c)+F_{XY}(a,c).
\end{aligned}
$$

Why add the last corner back? Removing everything too far left and everything too low removes the lower-left corner twice. One addition repairs that double subtraction.

| CDF value | Part of the calculation |
|:--|:--|
| $F_{XY}(b,d)$ | Start with the larger region |
| $F_{XY}(a,d)$ | Remove the left part |
| $F_{XY}(b,c)$ | Remove the bottom part |
| $F_{XY}(a,c)$ | Restore the overlap removed twice |

We used only the definition of the CDF. The formula works for discrete and continuous variables and even for pairs without a joint density. With discrete variables the open left and closed right endpoints determine exactly which masses remain.

<!-- page -->

### 5.7 Derive a marginal density from volume

We now leave the table for a surface. Suppose $X$ and $Y$ have a joint density. Imagine painting every point with horizontal coordinate between $a$ and $b$, with no restriction at all on its vertical coordinate.

**Step 1. Calculate the probability of the painted region.** At each fixed $x$, include all possible values of $Y$. The outer integral runs only over the painted width.

$$
P(a<X\le b)=\int_a^b\left[\int_{-\infty}^{\infty} f_{XY}(x,y)\,dy\right]dx.
$$

**Step 2. Name the inner area.** Define $g(x)=\int_{-\infty}^{\infty} f_{XY}(x,y)\,dy$. This function is nonnegative. Integrating it over the whole horizontal axis gives the total volume one. Moreover, the previous line shows that $\int_a^b g(x)\,dx$ gives the correct probability for every interval of $X$. These are precisely the properties we need for a density of $X$. Thus we can take

$$
f_X(x)=g(x)=\int_{-\infty}^{\infty} f_{XY}(x,y)\,dy.
$$

**Step 3. Exchange directions.** To keep $c<Y\le d$ instead, include every $x$ for each eligible $y$. We can add the same nonnegative tile volumes in either direction. This gives

$$
\begin{aligned}
P(c<Y\le d)&=\int_c^d\left[\int_{-\infty}^{\infty}
f_{XY}(x,y)\,dx\right]dy,\\
f_Y(y)&=\int_{-\infty}^{\infty} f_{XY}(x,y)\,dx.
\end{aligned}
$$

### A quick independence check

If $f_{XY}(x,y)=f_X(x)f_Y(y)$, integrate over a rectangle. Since $f_X(x)$ stays constant while we integrate in $y$, we obtain

$$
\int_a^b f_X(x)\left[\int_c^d f_Y(y)\,dy\right]dx
=P(c<Y\le d)\,P(a<X\le b).
$$

The same separation works for arbitrary allowed sets of $X$ and $Y$. Changes of density over a region of zero area leave the volume unchanged.

<!-- page -->

### 5.8 From a narrow band to a conditional density

Suppose a timer tells us $x<X\le x+h$ for a positive resolution $h$. Define $B_h$ to be this event and assume $P(B_h)>0$. We want the chance of $c<Y\le d$ given this reading.

**Step 1. Keep the band finite.** Let $u$ denote a moving horizontal position inside the band. Define $g(u)=\int_c^d f_{XY}(u,y)\,dy$, the area of the part of a slice satisfying the $Y$ restriction. The event rule gives

$$
\begin{aligned}
P(c<Y\le d\mid B_h)
&=\frac{P(B_h,\ c<Y\le d)}{P(B_h)}\\
&=\frac{\displaystyle\int_x^{x+h}g(u)\,du}
{\displaystyle\int_x^{x+h}f_X(u)\,du}.
\end{aligned}
$$

**Step 2. Divide each integral by the same width $h$.** This leaves the ratio unchanged. The numerator becomes the average of $g$ across the band. The denominator becomes the average of $f_X$ across the band.

**Step 3. Shrink the band.** Assume $g$ and $f_X$ are continuous at $x$ and $0<f_X(x)<\infty$. Continuity means that sufficiently close to $x$, all the heights are as close as we want to the height at $x$. Their average must be that close too. As $h$ approaches zero through positive values, the ratio therefore approaches

$$
\begin{aligned}
\frac{g(x)}{f_X(x)}
&=\frac1{f_X(x)}\int_c^d f_{XY}(x,y)\,dy\\
&=\int_c^d \frac{f_{XY}(x,y)}{f_X(x)}\,dy.
\end{aligned}
$$

This identifies the conditional density from Section 4.5. Check its total by allowing $y$ to run over the entire line.

$$
\int_{-\infty}^{\infty} f_{Y\mid X}(y\mid x)\,dy
=\frac{1}{f_X(x)}\int_{-\infty}^{\infty} f_{XY}(x,y)\,dy
=\frac{f_X(x)}{f_X(x)}=1.
$$

The denominator here is a density height. At every finite stage in the argument the denominator in the event rule was the probability of a band of positive width.

<!-- page -->

### 5.9 Find the limits before integrating

A video annotation program marks the start and finish of a clip inside a one-second recording. Let $X$ be the start time and $Y$ the finish time, both in seconds. We require $0<X<Y<1$. As a first model, assume regions of equal area within the allowed triangle have equal probability.

**Step 1. Draw the constraints.** Start with the unit square. A point below the line $y=x$ would finish before it starts. The line itself gives a clip of zero length. The allowed region is above the line.

![Two slices through the same set of possible clips. Holding the start fixed gives a vertical segment. Holding the finish fixed gives a horizontal segment.](figures/ch10-triangle.svg)

**Step 2. Describe each slice in words.** For a start at $x$, the finish must be later than $x$ and earlier than one. Thus $x<y<1$. For a finish at $y$, the start must be later than zero and earlier than $y$. Thus $0<x<y$.

**Step 3. Find the constant height.** A diagonal cuts a unit square into two triangles of equal area. Call the unknown density height $k$. The probability in our triangle must equal one, so

$$
k\cdot\frac12=1,\qquad k=2,\qquad
f_{XY}(x,y)=
\begin{cases}
2&0<x<y<1,\\
0&\text{otherwise}.
\end{cases}
$$

A height of two is possible because it sits over only half a square unit. The height is constant on the triangle, but the slice lengths change as we move. This will make both timing distributions nonuniform.

<!-- page -->

### 5.10 Find the start and finish distributions

**Step 1. Keep the start.** For $0<x<1$, the vertical slice runs from $y=x$ to $y=1$. Multiply its length $1-x$ by the density height.

$$
f_X(x)=\int_x^1 2\,dy=2(1-x).
$$

For $0<y<1$, the horizontal slice runs from $x=0$ to $x=y$, giving

$$
f_Y(y)=\int_0^y 2\,dx=2(y-0)=2y.
$$

Both densities vanish outside their indicated intervals. Early starts leave more possible finishes. Late finishes allow more possible starts.

**Step 2. Integrate each marginal up to a cutoff.** For $0\le t\le1$, use $u$ as the moving coordinate.

$$
\begin{aligned}
F_X(t)&=\int_0^t(2-2u)\,du
=2t-2\frac{t^2}2=2t-t^2,\\
F_Y(t)&=\int_0^t 2u\,du
=2\frac{t^2}2=t^2.
\end{aligned}
$$

At $t=1$, both CDFs reach one. At $t=1/2$ the start CDF is $1-1/4=3/4$ and the finish CDF is $1/4$. Three quarters of these clips begin by halfway, while only one quarter finish by halfway.

**Step 3. Normalize a single slice.** Divide by the marginal of the known measurement. Inside the triangle,

$$
\begin{aligned}
f_{Y\mid X}(y\mid x)
&=\frac{2}{2(1-x)}=\frac1{1-x},\qquad x<y<1,\\
f_{X\mid Y}(x\mid y)
&=\frac{2}{2y}=\frac1y,\qquad 0<x<y.
\end{aligned}
$$

For each fixed interior value the conditional density is zero outside the indicated range. Each conditional distribution is uniform along its own slice. The possible finishes change with the start, so the two times are dependent. For instance, if $X>0.8$ then $Y<0.5$ is impossible, even though each event separately has positive probability.

<!-- page -->

### 5.11 Two ways to generate a random clip

**Method 1. Sort two random marks.** Draw $U$ and $V$ independently and uniformly between zero and one. Their joint density is $1\cdot1=1$ on the unit square. Place the earlier mark at $X$ and the later one at $Y$.

Every small rectangular tile strictly above the diagonal can be reached in two ways. The pair $(U,V)$ could already lie in the tile. It could also lie in the tile reflected across the diagonal, in which case sorting swaps its coordinates. The two tiles have the same area and are disjoint. Their combined probability is twice the area of one. Ties have probability zero, so the sorted pair has exactly the density two on $0<x<y<1$.

**Method 2. Generate a start and then a finish.** Use the start CDF from Section 5.10. For a fraction $0<u<1$, solve $F_X(x)=u$.

$$
\begin{aligned}
2x-x^2&=u,\\
1-2x+x^2&=1-u,\\
(1-x)^2&=1-u,\\
1-x&=\sqrt{1-u},\\
x&=1-\sqrt{1-u}.
\end{aligned}
$$

We chose the positive square root since $1-x>0$. As in Chapter 9, replacing the fraction by a uniform draw gives the required distribution. For $0<t<1$, the transformation increases with $U$, so

$$
P(1-\sqrt{1-U}\le t)=P(U\le 2t-t^2)=2t-t^2.
$$

Given that start, stretch a fresh uniform number $V$ to width $1-X$ and shift by $X$. This gives $Y=X+(1-X)V$. The density along that slice is $1/(1-x)$. Multiplying by the start density gives $2(1-x)/(1-x)=2$, as required.

> **A tempting shortcut.** Choosing the start uniformly and then choosing the finish uniformly from the remaining time would give a start before halfway with probability $1/2$. The target is $3/4$. Getting the second step right cannot repair a wrong first step.

<!-- page -->

### 5.12 Average a quantity one group at a time

In Chapter 7 the **expectation** $E[Y]$ of a numerical variable was its probability-weighted average. Suppose $Y$ is the number of minutes a form needs and $X$ is its format. We may know the average time for each format before we know the overall average.

Use a finite set of values for now. For a row with positive mass, the **conditional expectation** $E[Y\mid X=x]$ is the average computed within that row.

$$
E[Y\mid X=x]=\sum_y y\,p_{Y\mid X}(y\mid x).
$$

Start with the overall mean, substitute the marginal formula, and regroup the terms by row.

$$
\begin{aligned}
E[Y]&=\sum_y y\,p_Y(y)\\
&=\sum_y y\sum_x p_{XY}(x,y)\\
&=\sum_x\sum_y y\,p_{XY}(x,y)\\
&=\sum_{x:\,p_X(x)>0}p_X(x)\sum_y y\,p_{Y\mid X}(y\mid x)\\
&=\sum_{x:\,p_X(x)>0}p_X(x)E[Y\mid X=x].
\end{aligned}
$$

We rearranged a finite sum, then used the product rule and moved the constant row mass outside the inner sum. This is the **law of total expectation**. Weight the group averages by their group probabilities.

### What if time is continuous?

For a conditional density, replace the sum over $y$ by an integral. The clip times are bounded, so these averages exist. If a clip starts at time $x$, its expected finish time is

$$
\begin{aligned}
E[Y\mid X=x]&=\int_x^1 y\,\frac1{1-x}\,dy\\
&=\frac{1-x^2}{2(1-x)}
=\frac{(1-x)(1+x)}{2(1-x)}
=\frac{1+x}{2}.
\end{aligned}
$$

This is halfway between $x$ and one, consistent with a uniform finish along that slice. For a start at 0.25 seconds, the expected finish is $(1+0.25)/2=0.625$ seconds.

<!-- page -->

### 5.13 One category and one continuous measurement

A system records a request type and a response time. A table can list the types, but it cannot have a separate positive mass for every possible time. We can combine a mass for the type with a density for the time.

Let $G$ denote a group in a finite list and $T$ a continuous time. Write $w_g=P(G=g)>0$ for each group's share, with $\sum_g w_g=1$. Let $f_g(t)$ be the density of $T$ given $G=g$.

**Step 1. Keep one group and a time interval.** For $a<b$, multiply the probability of the group by the conditional probability of the interval.

$$
\begin{aligned}
P(G=g,\ a<T\le b)
&=w_g\,P(a<T\le b\mid G=g)\\
&=w_g\int_a^b f_g(t)\,dt
=\int_a^b w_g f_g(t)\,dt.
\end{aligned}
$$

**Step 2. Remove the group.** Add over all disjoint group possibilities. Move the finite sum inside the integral.

$$
\begin{aligned}
P(a<T\le b)&=\sum_g\int_a^b w_g f_g(t)\,dt\\
&=\int_a^b\left[\sum_g w_g f_g(t)\right]dt.
\end{aligned}
$$

We have found the marginal density $f_T(t)=\sum_g w_g f_g(t)$. A weighted combination of component distributions like this is a **mixture**.

**Step 3. Infer the group from the time.** Take the interval $(t,t+h]$ with $h>0$. The probability that an observation in this band came from group $g$ is the first integral divided by the second. Divide both by $h$. If all the densities are continuous at $t$ and $f_T(t)>0$, their averages approach their respective heights as $h$ shrinks. Thus

$$
P(G=g\mid T=t)=\frac{w_g f_g(t)}{\sum_j w_j f_j(t)}.
$$

Here $j$ runs through the same groups as $g$. The numerator and denominator have the same units, so their ratio is a probability. A density gives evidence about a group once we account for the group's original share.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Keep the larger score

Two independent spinners each land on 1, 2 or 3 with equal probability. Let $X$ be the first score and $Y$ the larger of the two, using their common score in a tie. This larger value is called the maximum. Build the joint table, then find the chance of a first score of two given a maximum of three.

**Step 1. List the equally likely outcomes.** Each pair of original scores has probability $(1/3)(1/3)=1/9$. We must convert each outcome to the pair we record. For example, a first score of 2 and a second score of 1 give $(X,Y)=(2,2)$.

| First score | Second is 1 | Second is 2 | Second is 3 |
|--:|:--:|:--:|:--:|
| 1 | $(1,1)$ | $(1,2)$ | $(1,3)$ |
| 2 | $(2,2)$ | $(2,2)$ | $(2,3)$ |
| 3 | $(3,3)$ | $(3,3)$ | $(3,3)$ |

**Step 2. Count repeated pairs.** For each recorded pair, count its appearances in the first table and divide by nine. Add the entries across each row and down each column.

| $X$ | $Y=1$ | $Y=2$ | $Y=3$ | $p_X(x)$ |
|--:|--:|--:|--:|--:|
| 1 | $1/9$ | $1/9$ | $1/9$ | $3/9$ |
| 2 | $0$ | $2/9$ | $1/9$ | $3/9$ |
| 3 | $0$ | $0$ | $3/9$ | $3/9$ |
| $p_Y(y)$ | $1/9$ | $3/9$ | $5/9$ | $9/9$ |

The entries below the diagonal vanish because the maximum can never be smaller than the first score.

**Step 3. Restrict to the final column.** There are five outcomes with maximum three. Only one of those begins with two.

$$
P(X=2\mid Y=3)=\frac{1/9}{5/9}=\frac15.
$$

Reversing the condition gives $P(Y=3\mid X=2)=(1/9)/(3/9)=1/3$. The original spinners are independent, but $X$ and $Y$ are dependent. Once $X=3$ is known, $Y=3$ is certain.

<!-- page -->

### Example 2 · Easy · Use four cumulative probabilities

Keep the same two spinners. We want the maximum to be three and the first score to be at least two. Suppose we have access to the joint CDF rather than the individual cell masses.

**Step 1. Convert the words into a rectangle.** The scores are integers. “At least two” means $1<X\le3$, while “maximum three” here means $2<Y\le3$. These bounds have the open lower endpoints needed for Section 5.6.

**Step 2. Calculate the corner values.** Each corner collects a block of the previous probability table starting at the upper left, since the first row and column contain the smallest scores.

| Corner | Included outcomes | CDF |
|:--|:--|--:|
| $(3,3)$ | All nine spinner outcomes | $9/9$ |
| $(1,3)$ | The three outcomes with first score one | $3/9$ |
| $(3,2)$ | Both original scores at most two | $4/9$ |
| $(1,2)$ | First score one and second at most two | $2/9$ |

For example, both scores are at most two for original pairs $(1,1),(1,2),(2,1),(2,2)$. This accounts for the four ninths in the third line.

**Step 3. Apply the subtraction rule.**

$$
\begin{aligned}
&P(1<X\le3,\ 2<Y\le3)\\
&\quad=F_{XY}(3,3)-F_{XY}(1,3)-F_{XY}(3,2)+F_{XY}(1,2)\\
&\quad=\frac99-\frac39-\frac49+\frac29\\
&\quad=\frac{9-3-4+2}9=\frac49.
\end{aligned}
$$

**Check by direct addition.** The required cells in the joint PMF are $(2,3)$ with mass $1/9$ and $(3,3)$ with mass $3/9$. These sum to $4/9$. Missing the final addition in the CDF formula would give just $2/9$, because the two outcomes counted by $F_{XY}(1,2)$ would have been removed twice.

<!-- page -->

### Example 3 · Medium · Plan a review shift

A new office expects 1,000 forms. This time 80% are handwritten and 20% are printed. Suppose the action probabilities **within each format** stay exactly as in Section 5.2. How many reviews should the team expect? If each review takes four minutes, how many staff hours should it plan for on average?

**Step 1. Find the new joint distribution.** For printed forms use the row $(0.80,0.15,0.05)$ and multiply every entry by 0.20. For handwritten forms multiply $(0.30,0.40,0.30)$ by 0.80.

| Format | Accept | Review | Reject | Row total |
|:--|--:|--:|--:|--:|
| Printed | $0.20(0.80)$ | $0.20(0.15)$ | $0.20(0.05)$ | 0.20 |
| Handwritten | $0.80(0.30)$ | $0.80(0.40)$ | $0.80(0.30)$ | 0.80 |
| Total | $0.16+0.24$ | $0.03+0.32$ | $0.01+0.24$ | 1 |

The new action probabilities are $0.40,0.35,0.25$. The old review probability was $0.25$. Changing the format mix alone increased it by $0.35-0.25=0.10$, or ten percentage points.

**Step 2. Translate probability into workload.** Give each form a value of one if it goes to review and zero otherwise. This zero-or-one record is called an **indicator**. Its expected value is $1(0.35)+0(0.65)=0.35$. Add the 1,000 expectations.

$$
\begin{aligned}
\text{Expected reviews}&=1{,}000(0.35)=350,\\
\text{Expected minutes}&=350(4)=1{,}400,\\
\text{Expected hours}&=1{,}400/60=23+20/60.
\end{aligned}
$$

That is **23 hours and 20 minutes** of staff time on average. The actual workload can vary.

**Step 3. Inspect the new queue.** Of the 350 expected reviews, 320 come from handwritten forms. The probability of handwriting given review is $0.32/0.35=32/35\approx91.43\%$. The old answer was 64%. Both the size and composition of the queue have changed.

<!-- page -->

### Example 4 · Medium · Is the timer exact?

Use the clip model with density two on $0<x<y<1$. A program needs the probability of finishing after 0.75 seconds. Compare three different reports about the start.

**Report A. The start is unknown.** We use the marginal finish CDF, $F_Y(t)=t^2$ for $0\le t\le1$.

$$
P(Y>0.75)=1-(0.75)^2=1-0.5625=0.4375.
$$

**Report B. The start is exactly 0.25 seconds.** On this slice the finish is uniform from $0.25$ to 1. The eligible length is $1-0.25=0.75$. The favorable length is $1-0.75=0.25$.

$$
P(Y>0.75\mid X=0.25)=\frac{0.25}{0.75}=\frac13.
$$

**Report C. The timer only tells us $0.2<X\le0.4$.** The denominator is the probability of the whole band. Use $F_X(t)=2t-t^2$.

$$
\begin{aligned}
P(0.2<X\le0.4)
&=F_X(0.4)-F_X(0.2)\\
&=(0.8-0.16)-(0.4-0.04)\\
&=0.64-0.36=0.28.
\end{aligned}
$$

For the numerator, every finish after $0.75$ is later than every eligible start. Thus the region is a full rectangle. Its probability equals the density times the width times the height.

$$
\begin{aligned}
P(0.2<X\le0.4,\ Y>0.75)&=2(0.4-0.2)(1-0.75)=0.10,\\
P(Y>0.75\mid 0.2<X\le0.4)&=\frac{0.10}{0.28}=\frac5{14}\approx0.3571.
\end{aligned}
$$

The reports restrict the start in different ways, so three answers are appropriate. To simulate Report B, draw finishes directly from its conditional distribution. Filtering simulated starts for exact equality to 0.25 will usually leave you with no observations at all.

<!-- page -->

### Example 5 · Hard · A surface with changing height

A training program chooses two settings $X,Y$ between zero and one. Suppose their joint density is $f_{XY}(x,y)=x+y$ on the unit square and zero elsewhere. Does observing $X=1/4$ make a value of $Y$ above $1/2$ more or less likely?

**Step 1. Marginalize and check normalization.** For $0<x<1$, hold $x$ fixed and integrate vertically. Then add the slices.

$$
\begin{aligned}
f_X(x)&=\int_0^1(x+y)\,dy=x(1-0)+\frac12=x+\frac12,\\
\int_0^1 f_X(x)\,dx&=\int_0^1 x\,dx+\int_0^1\frac12\,dx
=\frac12+\frac12=1.
\end{aligned}
$$

The original surface is nonnegative. Its total volume one makes it a valid density.

**Step 2. Find the probability before learning $X$.** For $0<y<1$, integrate over $x$ to get $f_Y(y)=1/2+y$. Hence

$$
\begin{aligned}
P(Y>1/2)&=\int_{1/2}^1(1/2+y)\,dy\\
&=\frac12\left(1-\frac12\right)+\frac{1^2-(1/2)^2}{2}
=\frac14+\frac38=\frac58.
\end{aligned}
$$

**Step 3. Normalize the slice at $x=1/4$.** Its area is $1/4+1/2=3/4$. Divide its height by that area, then integrate the upper half.

$$
\begin{aligned}
f_{Y\mid X}(y\mid1/4)&=\frac{1/4+y}{3/4}\quad(0<y<1),\\
P(Y>1/2\mid X=1/4)
&=\frac{\frac14(1-1/2)+\frac12(1^2-(1/2)^2)}{3/4}\\
&=\frac{1/8+3/8}{3/4}=\frac12\cdot\frac43=\frac23.
\end{aligned}
$$

The chance rises by $2/3-5/8=(16-15)/24=1/24$. Every pair inside the square was possible. Dependence can arise from changing density heights even when the limits stay fixed.

<!-- page -->

### Example 6 · Hard · Which server handled a request?

A system sends 80% of requests to server A and 20% to server B. Given A, the response time $T$ is uniform from 0 to 2 seconds. Given B, it is uniform from 1 to 5 seconds. We observe the time and want to infer the server $G$.

**Step 1. Calculate both densities at 1.5 seconds.** Both ranges include 1.5. The first has width two and the second has width four. Their heights are

$$
f_A(1.5)=\frac1{2-0}=\frac12,\qquad
f_B(1.5)=\frac1{5-1}=\frac14.
$$

**Step 2. Weight the heights.** The two contributions to the time density are $0.8(1/2)=0.4$ and $0.2(1/4)=0.05$ per second. Their sum is $0.45$ per second. By Section 5.13,

$$
P(G=\text{B}\mid T=1.5)
=\frac{0.05}{0.4+0.05}=\frac{5}{45}=\frac19.
$$

The observation reduces the chance of B from $1/5$ to $1/9$. A generates requests more frequently and places them in a narrower range of times.

**Step 3. Replace the exact time with a recorded interval.** Suppose the log instead says $1.5<T\le2.5$. Call this event $D$. Only half a second of the interval overlaps A's range. All of it lies inside B's range. Divide each overlap by the width of the corresponding server's range.

$$
\begin{aligned}
P(D\mid G=\text{A})&=(2-1.5)/2=1/4,\\
P(D\mid G=\text{B})&=(2.5-1.5)/4=1/4,\\
P(D)&=0.8(1/4)+0.2(1/4)=1/4,\\
P(G=\text{B}\mid D)&=\frac{0.2(1/4)}{1/4}=0.2.
\end{aligned}
$$

This particular interval occurs equally often within both groups, so it leaves the group proportions unchanged. Other intervals can be decisive. For a time strictly between two and five seconds, only B has positive density.

<!-- page -->

## 7. Python · Build and test distributions

### 7.1 Start with a table of counts

Run the blocks in order or use the companion script. Use Python 3.10 or later. In a terminal, `python -m pip install numpy scipy scikit-learn` installs the libraries. The reported run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

A two-dimensional NumPy array stores rows and columns. For the sorting desk, row 0 is printed and row 1 is handwritten. Columns 0, 1 and 2 correspond to accept, review and reject. The **shape** is the pair of sizes, here two rows and three columns. In the code, `n` gives the number of simulated pairs we will draw later.

```python
import numpy as np

rng = np.random.default_rng(1010)
n = 300_000
desk = np.array([[48, 9, 3],
                 [12, 16, 12]])
p = desk / desk.sum()
row = p.sum(axis=1)
col = p.sum(axis=0)

def divide_rows(table):
    result = np.full(table.shape, np.nan)
    for i in range(len(table)):
        total = table[i].sum()
        if total > 0:
            result[i] = table[i] / total
    return result

by_format = divide_rows(desk)
by_action = divide_rows(desk.T).T
print(p, row, col, sep="\n")
print(by_format[1], by_action[:, 1])
print(divide_rows(np.array([[2, 3], [0, 0]])))
```

Calling `sum()` without an axis adds all cells. With `axis=1` the column index varies, leaving one total for each row. With `axis=0` the row index varies, leaving one total per column.

The function `divide_rows` starts with a table of `np.nan` values, markers for missing numerical results. Each positive row is divided by its sum. An empty row stays marked as undefined, as the last test demonstrates.

The **transpose** `desk.T` exchanges rows and columns. We turn the columns into rows, divide those rows by their own totals, then transpose back. The handwritten row of `by_format` is $[0.30,0.40,0.30]$. The review column of `by_action` is $[0.36,0.64]$.

<!-- page -->

### 7.2 Generate pairs from a row share and conditional rows

We started the random number generator with the **seed** 1010 so we can repeat the experiment. The method `rng.random(size)` returns the requested number of uniform draws from $[0,1)$. Use one draw to choose a format and a fresh one to choose the action within that format.

```python
def forms(hand_share, size):
    x = (rng.random(size) < hand_share).astype(int)
    u = rng.random(size)
    probs = by_format[x]
    edge1 = probs[:, 0]
    edge2 = edge1 + probs[:, 1]
    y = np.zeros(size, dtype=int)
    y[u >= edge1] = 1
    y[u >= edge2] = 2
    return x, y

def tally(x, y, shape):
    table = np.zeros(shape, dtype=int)
    for a, b in zip(x, y, strict=True):
        table[a, b] += 1
    return table

form, action = forms(0.4, n)
seen = tally(form, action, (2, 3))
print(seen)
print(seen / n)
print(divide_rows(seen)[1, 1])
print(divide_rows(seen.T)[1, 1])
```

The first comparison becomes an integer array through `astype(int)`, with one for handwritten and zero for printed. Indexing `by_format[x]` retrieves a row of three probabilities for each simulated form.

For a handwritten form the cutoffs are $0.30$ and $0.30+0.40=0.70$. Begin with action zero. A draw of 0.55 changes it to one. A draw of 0.85 passes both tests, so the second assignment changes it to two. The lengths of the three intervals give exactly the desired probabilities.

The function `zip` pairs corresponding entries. Setting `strict=True` raises an error if the lengths differ. Each pass through the loop adds one to the selected cell.

| Given information | Asked for | Exact | Simulated |
|:--|:--|--:|--:|
| Handwritten | Review | 0.40000 | 0.39963 |
| Review | Handwritten | 0.64000 | 0.63984 |

The estimates use the same 47,975 forms in the overlap. Their denominators are the handwritten row total and the review column total, respectively.

<!-- page -->

### 7.3 Change the mix and check the spinners

A **Boolean array** contains true or false for each observation. In `event[given]` we retain the event values only where the condition is true. Their mean gives the fraction of retained observations that satisfy the event. We explicitly check for an empty group before dividing.

```python
def fraction(event, given):
    if given.sum() == 0:
        raise ValueError("Empty conditioning group")
    return event[given].mean()

new_form, new_action = forms(0.8, n)
review = new_action == 1
print("Review", review.mean())
print("Handwritten", fraction(new_form == 1, review))
loads = review.reshape(300, 1000).sum(axis=1)
print("Reviews per batch", loads.mean(), loads.std())
print("Minutes per batch", 4 * loads.mean())

a = rng.integers(1, 4, n)
b = rng.integers(1, 4, n)
largest = np.maximum(a, b)
spins = tally(a - 1, largest - 1, (3, 3))
print(spins / n)
print("First is 2", fraction(a == 2, largest == 3))
print("Box", ((a > 1) & (largest > 2)).mean())
```

The new office generates 80% handwritten forms on average. The method `reshape(300, 1000)` groups 300,000 decisions into 300 rows of 1,000 without changing their order. Summing along each row gives one review count per batch. The mean was 349.13 reviews, or 1,396.53 minutes, close to the predicted 350 reviews and 1,400 minutes. The standard deviation of the simulated counts was 15.52 reviews. The share of handwritten forms in the queue was 0.91552, compared with $32/35\approx0.91429$.

For the spinners, `integers(1, 4, n)` includes one and excludes four. The function `maximum` compares corresponding entries. Subtracting one maps the scores 1, 2 and 3 to array positions 0, 1 and 2. The `&` operator requires both comparisons to be true for the same pair.

The simulated chance of a first score of two given a maximum of three was 0.19905, against $1/5$. The rectangle in Example 2 contained 0.44607 of the pairs, against $4/9\approx0.44444$.

<!-- page -->

### 7.4 Check two generators for the same triangle

The first method sorts each pair of marks with `minimum` and `maximum`. The second draws the start from its own CDF and then draws a finish within the allowed slice. We use fresh random numbers in the second experiment.

```python
def clip_report(start, finish):
    late = finish > 0.75
    band = (0.2 < start) & (start <= 0.4)
    print("Start by halfway", (start <= 0.5).mean())
    print("Late", late.mean())
    print("Given band", fraction(late, band))

u = rng.random(n)
v = rng.random(n)
start = np.minimum(u, v)
finish = np.maximum(u, v)
clip_report(start, finish)

s = 1 - np.sqrt(1 - rng.random(n))
t = s + (1 - s) * rng.random(n)
clip_report(s, t)

fixed = 0.25 + 0.75 * rng.random(n)
print("Fixed start", fixed.mean(), (fixed > 0.75).mean())
```

The final block generates a third collection with **every** start fixed at 0.25 seconds. Its finish distribution is uniform on the remaining interval. We stretch a unit draw by $1-0.25=0.75$ and add 0.25. This experiment directly answers Report B in Example 4.

| Event | Exact | Sorted marks | Start then finish |
|:--|--:|--:|--:|
| $X\le0.5$ | 0.75000 | 0.74931 | 0.74946 |
| $Y>0.75$ | 0.43750 | 0.43612 | 0.43746 |
| $Y>0.75$ given $0.2<X\le0.4$ | 0.35714 | 0.35402 | 0.35857 |

For the fixed start, the mean finish time was 0.62576 seconds against a target of 0.625. The fraction finishing after 0.75 was 0.33448, close to $1/3$.

A match in the first row alone would tell us very little about the generator's second step. Checking a second marginal and a conditional probability makes it harder for an incorrect pairing rule to go unnoticed.

<!-- page -->

### 7.5 How narrow should a time band be?

Start with the sorted marks from the preceding block. We will select starts in $0.25<X\le0.25+h$, letting the width $h$ shrink. At each width, compare the fraction ending after 0.75 with the exact answer **for that band**.

For $0<h\le0.5$, all eligible starts are at most 0.75. The part with a finish after 0.75 is a rectangle of width $h$ and height $1-0.75=0.25$. The density is two. Its probability is $2h(0.25)=0.5h$. For the whole band, subtract two values of $F_X(t)=2t-t^2$.

$$
\begin{aligned}
F_X(0.25+h)-F_X(0.25)
&=2h-\left[(0.25+h)^2-0.25^2\right]\\
&=2h-(0.5h+h^2)=h(1.5-h).
\end{aligned}
$$

Divide to obtain $0.5h/[h(1.5-h)]=0.5/(1.5-h)$. As $h$ shrinks to zero, this approaches $0.5/1.5=1/3$.

```python
for h in [0.20, 0.05, 0.01, 0.001]:
    group = (0.25 < start) & (start <= 0.25 + h)
    estimate = fraction(finish > 0.75, group)
    target = 0.5 / (1.5 - h)
    print(h, group.sum(), estimate, target)
```

| Band width $h$ | Pairs retained | Exact for band | Simulated |
|--:|--:|--:|--:|
| 0.200 | 77,774 | 0.38462 | 0.38152 |
| 0.050 | 21,639 | 0.34483 | 0.34526 |
| 0.010 | 4,422 | 0.33557 | 0.33401 |
| 0.001 | 453 | 0.33356 | 0.31567 |

**Read the last row carefully.** Its exact probability is closest to the single-slice answer. Its simulation happens to be the furthest from its own band target. Only 453 pairs remain, so changing one retained outcome shifts the estimate by $1/453\approx0.00221$.

Narrowing a band improves the mathematical approximation here but leaves fewer observations. When you know the conditional model, directly generating finishes for a fixed start can use all 300,000 draws for the question of interest.

<!-- page -->

### 7.6 Compute volume from small tiles

For the surface $f_{XY}(x,y)=x+y$ in Example 5, use rectangles inside the unit square. Split each axis into 500 equal strips and evaluate the height at the center of each tile. Summing height times tile area approximates the total probability. This is the **midpoint rule** from Chapter 9 applied in two directions.

```python
def surface(x, y):
    return x + y

def area(x0, x1, y0, y1, strips=500):
    dx = (x1 - x0) / strips
    dy = (y1 - y0) / strips
    y = y0 + (np.arange(strips) + 0.5) * dy
    total = 0.0
    for i in range(strips):
        x = x0 + (i + 0.5) * dx
        total += surface(x, y).sum() * dx * dy
    return total

print("Square", area(0, 1, 0, 1))
print("Upper half", area(0, 1, 0.5, 1))
candidates = rng.random(n)
height = surface(0.25, candidates)
kept = candidates[rng.random(n) < height / 1.25]
print("Given x", len(kept), (kept > 0.5).mean())
```

The function `arange(strips)` gives indices from zero to `strips - 1`. Adding 0.5 puts us halfway along each strip. For each fixed $x$, the expression `surface(x, y)` computes the heights across all the $y$ positions. Multiplying their sum by `dx * dy` gives the volume for one column of tiles. Adding the columns gave 1.00000 for the square and 0.62500 for its upper half.

### Simulate the conditional slice

At $x=0.25$, the height is $0.25+y$ and its largest value on $[0,1]$ is 1.25. Use **rejection sampling** from Chapter 9. Propose uniformly distributed $y$ values and keep each with probability $(0.25+y)/1.25$. This weighting makes the retained density proportional to $0.25+y$. The common factor $1/1.25$ cancels when we normalize.

There were 180,030 retained values. Of those, 0.66463 were above 0.5. The theoretical answer is $2/3\approx0.66667$.

<!-- page -->

### 7.7 Infer a discrete group from a continuous time

We now simulate Example 6. The first draw chooses the server. A second independent draw supplies the position within that server's time range. For server B, stretch a unit draw by four seconds and shift it by one. For A, stretch by two seconds.

```python
is_b = rng.random(n) < 0.2
u = rng.random(n)
time = np.where(is_b, 1 + 4 * u, 2 * u)
wide = (1.5 < time) & (time <= 2.5)
near = (1.4 < time) & (time <= 1.6)
print("Wide band", wide.mean(), fraction(is_b, wide))
print("Near 1.5", near.mean(), fraction(is_b, near))
```

The function `np.where(condition, first, second)` selects the first value wherever the condition is true and the second elsewhere. Each request gets one time and keeps its original server label.

**The wider band.** Among all requests, 0.24872 fell in $(1.5,2.5]$, compared with an exact probability of 0.25. Among those selected requests, the fraction from B was 0.20025. This agrees with the hand calculation of 0.20.

**The narrower band.** The interval $(1.4,1.6]$ lies completely inside both ranges. Each server's density is constant throughout the band. Its width is $1.6-1.4=0.2$ seconds. Multiplying group weight, density and width gives

$$
\begin{aligned}
P(G=\text{A},\ 1.4<T\le1.6)&=0.8(1/2)(0.2)=0.08,\\
P(G=\text{B},\ 1.4<T\le1.6)&=0.2(1/4)(0.2)=0.01.
\end{aligned}
$$

The exact probability of the band is $0.08+0.01=0.09$. The conditional probability of B is $0.01/0.09=1/9$. We observed 0.08952 in the band and a B fraction of 0.11126 among them.

**Why this band agrees exactly with the slice.** The same width multiplies both density contributions, so it factors out of the denominator and cancels against the numerator. This reasoning stops working for a band that crosses the end of A's range. That was precisely the difference in Example 6.

<!-- page -->

### 7.8 Library version · Recount pairs with SciPy

A **cross-tabulation** counts observations by combinations of categories. SciPy's `crosstab` constructs the table directly. Specify the lists of allowed row and column values with `levels` to keep the same order, including a category with zero observations. We also use SciPy's uniform densities to check the server calculation.

```python
from scipy.stats.contingency import crosstab
from scipy.stats import uniform

levels = [[0, 1], [0, 1, 2]]
result = crosstab(form, action, levels=levels)
np.testing.assert_array_equal(result.count, seen)

def cdf(x, y):
    return (spins[:x, :y] / n).sum()

box = cdf(3, 3) - cdf(1, 3) - cdf(3, 2) + cdf(1, 2)
np.testing.assert_allclose(box, spins[1:, 2].sum() / n)

server_a = uniform(loc=0, scale=2)
server_b = uniform(loc=1, scale=4)
part_a = 0.8 * server_a.pdf(1.5)
part_b = 0.2 * server_b.pdf(1.5)
print("Server B", part_b / (part_a + part_b))
```

The first check requires exact equality with the counts from our own loop. Both methods see exactly the same pairs. The comparison would be less useful if we drew a fresh set of forms before the library call.

**Read the CDF code.** The array `spins` stores score one at index zero, score two at index one and score three at index two. For integer cutoffs from zero to three, `spins[:x, :y]` keeps exactly the first `x` rows and first `y` columns. Dividing by `n` and summing gives the empirical CDF. The four-corner formula and the direct sum agree up to numerical rounding.

**Read the server code.** In SciPy, `loc` gives the left endpoint of a uniform distribution and `scale` gives the width. The method `pdf` returns a density height. The weighted heights at 1.5 seconds give 0.111111 for the probability of B after division by their sum.

> **Testing rule.** Use exact equality for the same integer counts. Use `assert_allclose` for nearly equal numerical calculations. Independent random samples have sampling fluctuations much larger than ordinary rounding errors.

<!-- page -->

### 7.9 Library version · Integrate with SciPy

**Numerical integration** estimates an integral by evaluating a function at selected points. SciPy's `quad` integrates in one variable and `dblquad` evaluates an iterated integral in two. Each returns a numerical estimate followed by an estimate of the absolute numerical error. We store the latter in `err1` through `err4`.

```python
from scipy.integrate import quad, dblquad

def triangle(y, x):
    return 2.0

band_mass, err1 = dblquad(triangle, 0.2, 0.4,
                          lambda x: x, lambda x: 1)
late_mass, err2 = dblquad(triangle, 0.2, 0.4,
                          lambda x: 0.75, lambda x: 1)
print("Band", band_mass, late_mass / band_mass)

def slice_height(y):
    return surface(0.25, y)

whole, err3 = quad(slice_height, 0, 1)
top, err4 = quad(slice_height, 0.5, 1)
answers = [band_mass, late_mass / band_mass, top / whole]
np.testing.assert_allclose(answers, [0.28, 5/14, 2/3])
print("Checks passed", answers)
```

### Check the order of arguments

The function passed to `dblquad` receives the **inner variable first**. That is why `triangle(y, x)` uses that order. We supply the outer bounds $0.2$ and $0.4$ for $x$. The two remaining arguments are functions giving the lower and upper $y$ bounds for each $x$.

The Python notation `lambda x: x` creates a function that takes $x$ and returns $x$. The expression `lambda x: 1` always returns one. The first call therefore integrates over the full band with $x<y<1$. The second keeps only $0.75<y<1$. The constant height 2 is valid because the bounds restrict the integration to the triangle.

The last calculation uses the separate surface from Example 5. We fix $x=0.25$ and integrate the slice over the entire interval, then over the upper half alone. Their ratio gives the conditional probability.

All checks passed. The band mass was 0.28, the conditional late fraction was about 0.357143 and the upper-half probability on the sloping slice was about 0.666667. These are numerical evaluations of the same integrals derived by hand.

<!-- page -->

## 8. Common mistakes and misinterpretations

### When reading or building a table

**Losing the pairing.** Suppose the true labels in order are $[0,0,1,1]$ and the predictions are $[1,1,0,0]$. All four are wrong. Sorting the predictions alone turns them into $[0,0,1,1]$, making all four appear correct. Each list still contains two zeros and two ones. Keep an identifier for each observation whenever you reorder, filter or combine data.

**Using the right cell with the wrong total.** “Among review cases” means the review column is the new population. “Among handwritten forms” means the handwritten row is the new population. Write down the group in words before dividing.

**Treating conditional rows as a joint table.** With two populated rows, separately normalizing both gives a total of two. Multiplying each row by its share of the full sample restores a joint table. Giving both rows weight $1/2$ assumes equally common groups.

**Assuming that missing means impossible.** A column with no examples gives no conditional distribution. A zero cell inside a positive column gives a conditional frequency of zero for the observed collection. The two situations answer different questions. Neither alone proves that a future system cannot produce the event.

### When working with continuous measurements

**Ignoring the limits.** A density can look like a product inside its allowed region and still describe dependence. In the clip example the height is always two inside the triangle. Extending that height to the entire unit square would give total mass two and allow clips that finish before starting.

**Substituting a point into a probability formula.** For continuous $X$, the event $X=x$ has probability zero. For a known density, normalize the relevant slice. For a measurement reported in a range, integrate over that range before dividing.

**Confusing a conditional relationship with a cause.** If slow requests often come from server B, that helps identify the origin of a request. It does not tell us how fast the same request would have been on A. Perhaps larger tasks are sent to B more often. Answering the causal question needs evidence about how requests are assigned.

> **Final check.** Identify one observation, state both variables, sketch the allowed pairs and label the known group. After calculating, check that the probabilities over all remaining possibilities add or integrate to one.

<!-- page -->

## 9. Exercises and full solutions

For Exercises 1–4, a library kiosk lends at most one novel and two comics per visit. Let $X$ count novels and $Y$ count comics. The joint probabilities per visit have a common multiplier $k$.

| $X$ | $Y=0$ | $Y=1$ | $Y=2$ |
|---:|---:|---:|---:|
| 0 | $k$ | $2k$ | $2k$ |
| 1 | $3k$ | $k$ | $k$ |

### Easy

**1. Normalize the table.** Find $k$ and the probability of borrowing exactly two books in total.

**2. Separate the counts.** Find both marginal distributions. Check that each sums to one.

**3. Switch directions.** Find $P(Y=1\mid X=1)$ and $P(X=1\mid Y=1)$. Explain the different answers.

### Medium

**4. Check a restriction.** Are $X$ and $Y$ independent? Can the table tell us $P(Y=1\mid X=2)$?

**5. Rebuild a table.** A music app picks folk, jazz or rock with probabilities $0.2,0.5,0.3$. The corresponding chances of a listener saving the track are $0.1,0.4,0.7$. Build the joint table and find the overall save probability.

**6. Audit a recommendation.** Given a saved track in Exercise 5, find the distribution of its genre. Does the most common genre change?

**7. Locate a cursor.** A cursor’s coordinates have density $f_{XY}(x,y)=4xy$ on $0<x<1$, $0<y<1$, zero elsewhere. Verify normalization and test independence.

### Hard

**8. Recover missing pairs.** For two variables taking values 0 and 1, $P(X=1)=0.6$ and $P(Y=1)=0.7$. Find all possible values of $P(X=1,Y=1)$. Which gives independence?

**9. Trace a curved boundary.** A point has constant density $c$ on $0<x<1$, $0<y<1-x^2$, zero elsewhere. Find $c$ and both marginal densities.

**10. Slice the region.** In Exercise 9 find $P(Y>1/2\mid X=1/2)$ and $P(Y>3/4)$. Explain the different integration limits.

<!-- page -->

### Solutions 1–3

**1. Normalize the table.** Every visit generates one pair of counts. Even a visit with no borrowing contributes to the table, in cell $(0,0)$. The six disjoint possibilities exhaust the visits, so their masses must add to one.

$$
(k+2k+2k)+(3k+k+k)=5k+5k=10k=1.
$$

Divide by ten to get $k=1/10$. All entries are now nonnegative. Exactly two books means two comics alone or a novel and one comic. Two novels would exceed the kiosk’s limit. Thus

$$
P(X+Y=2)=p_{XY}(0,2)+p_{XY}(1,1)=2k+k=3/10.
$$

**2. Separate the counts.** To keep only the novel count, sum across all comic counts in each row. To keep only the comic count, sum down each column.

$$
\begin{aligned}
p_X(0)&=(1+2+2)/10=0.5,& p_X(1)&=(3+1+1)/10=0.5,\\
p_Y(0)&=(1+3)/10=0.4,& p_Y(1)&=(2+1)/10=0.3,\\
p_Y(2)&=(2+1)/10=0.3.
\end{aligned}
$$

Every other value has probability zero. The novel masses sum to $0.5+0.5=1$, and the comic masses sum to $0.4+0.3+0.3=1$. Each calculation uses every visit exactly once.

**3. Switch directions.** The numerator in both directions is the mass of one novel together with one comic. That cell has mass $k=0.1$. The condition decides which visits supply the denominator.

$$
\begin{aligned}
p_{Y\mid X}(1\mid1)&=\frac{p_{XY}(1,1)}{p_X(1)}=\frac{0.1}{0.5}=\frac15,\\
p_{X\mid Y}(1\mid1)&=\frac{p_{XY}(1,1)}{p_Y(1)}=\frac{0.1}{0.3}=\frac13.
\end{aligned}
$$

The second group contains fewer visits. The same overlap therefore accounts for a larger fraction of that group.

<!-- page -->

### Solutions 4–5

**4. Check a restriction.** Independence requires $p_{XY}(x,y)=p_X(x)p_Y(y)$ at every pair. To disprove it, one mismatch suffices. The cell from Exercise 3 gives

$$
p_{XY}(1,1)=0.1,\qquad p_X(1)p_Y(1)=0.5(0.3)=0.15.
$$

Since $0.1\ne0.15$, the counts are dependent. Equivalently, knowing a novel was borrowed reduces the chance of exactly one comic from $0.3$ to $1/5=0.2$.

Now consider two novels. The kiosk never lends two, so $p_X(2)=0$. This also forces $p_{XY}(2,1)=0$. The proposed conditional probability would require the ratio $0/0$, which is undefined. There are no visits in the requested group. Assigning zero to every possible comic count in that group would produce a total mass of zero, violating normalization.

**5. Rebuild a table.** Let $G$ denote the genre and let $S$ equal one if the listener saves the track and zero otherwise. For a given genre $g$, multiply the genre probability by the corresponding save probability.

$$
p_{GS}(g,1)=p_G(g)p_{S\mid G}(1\mid g).
$$

The chance of skipping the save within each genre is one minus its save probability. For folk this gives $1-0.1=0.9$. For jazz it gives $1-0.4=0.6$, and for rock $1-0.7=0.3$.

| Genre | $S=0$ | $S=1$ | Total |
|:--|--:|--:|--:|
| Folk | $0.2(0.9)=0.18$ | $0.2(0.1)=0.02$ | $0.20$ |
| Jazz | $0.5(0.6)=0.30$ | $0.5(0.4)=0.20$ | $0.50$ |
| Rock | $0.3(0.3)=0.09$ | $0.3(0.7)=0.21$ | $0.30$ |

The three genres give disjoint paths to a save. By total probability,

$$
P(S=1)=0.02+0.20+0.21=0.43.
$$

The other column totals $0.18+0.30+0.09=0.57$. Together the two columns account for $0.43+0.57=1$.

<!-- page -->

### Solutions 6–7

**6. Audit a recommendation.** Keep the column for $S=1$. Its total, $0.43$, becomes the denominator for each genre. For example, $p_{G\mid S}(\text{folk}\mid1)=0.02/0.43$. Multiplying numerator and denominator by 100 gives the three masses

$$
\begin{aligned}
P(\text{folk}\mid S=1)&=2/43,\\
P(\text{jazz}\mid S=1)&=20/43,\\
P(\text{rock}\mid S=1)&=21/43.
\end{aligned}
$$

The sum is $(2+20+21)/43=1$. Before conditioning, jazz was the most common genre at $0.50$. Among saves, rock wins narrowly because $21/43>20/43$. The higher save rate for rock more than offsets its smaller share of recommendations.

**7. Locate a cursor.** Both coordinates lie between zero and one, so $4xy$ is nonnegative throughout the square. Hold $x$ fixed and integrate over $y$. Since $4x$ is constant during this step, pull it outside the integral.

$$
f_X(x)=\int_0^1 4xy\,dy=4x\left[\frac{y^2}{2}\right]_0^1
=4x\left(\frac12-0\right)=2x.
$$

Integrating the result over $x$ verifies normalization.

$$
\int_0^1 2x\,dx=[x^2]_0^1=1^2-0^2=1.
$$

For the other marginal, hold $y$ fixed. The horizontal slice runs from zero to one whatever the height inside the square.

$$
f_Y(y)=\int_0^1 4xy\,dx=4y\left[\frac{x^2}{2}\right]_0^1=2y.
$$

Each marginal vanishes outside its open unit interval. Inside the square their product is $(2x)(2y)=4xy=f_{XY}(x,y)$. Elsewhere the product and joint density are both zero. Thus the coordinates are independent. Each favors larger values, yet the observed horizontal position gives no information about the vertical one.

<!-- page -->

### Solution 8 · What the marginals leave open

**8. Recover missing pairs.** Set $u=p_{XY}(1,1)$. The known row total $p_X(1)=0.6$ leaves $0.6-u$ in the cell $(1,0)$. The known column total $p_Y(1)=0.7$ leaves $0.7-u$ in the cell $(0,1)$. The remaining cell is everything left over.

$$
p_{XY}(0,0)=1-u-(0.6-u)-(0.7-u)=u-0.3.
$$

| $X$ | $Y=0$ | $Y=1$ | Total |
|---:|---:|---:|---:|
| 0 | $u-0.3$ | $0.7-u$ | $0.4$ |
| 1 | $0.6-u$ | $u$ | $0.6$ |
| Total | $0.3$ | $0.7$ | $1$ |

Every entry must be nonnegative. The cell $(0,0)$ requires $u\ge0.3$, and the cell $(1,1)$ requires $u\ge0$. The other two require $u\le0.6$ and $u\le0.7$. Keeping the strongest lower and upper bounds gives

$$
0.3\le u\le0.6.
$$

Every value in this interval works because the table has the required margins and total regardless of $u$. At $u=0.3$, no pair has both values zero. At $u=0.6$, no pair has $X=1$ and $Y=0$. The same two marginal distributions therefore allow radically different pairings.

Independence requires $u=0.6(0.7)=0.42$. To verify that this choice works, check the other cells too.

$$
\begin{aligned}
p_{XY}(0,0)&=0.42-0.3=0.12=0.4(0.3),\\
p_{XY}(0,1)&=0.7-0.42=0.28=0.4(0.7),\\
p_{XY}(1,0)&=0.6-0.42=0.18=0.6(0.3).
\end{aligned}
$$

All four cells now equal the products of their row and column totals. Only $u=0.42$ gives independence.

<!-- page -->

### Solution 9 · Marginals from slice lengths

**9. Trace a curved boundary.** Picture the region as a strip under the curve $y=1-x^2$ and above the horizontal axis. Its width and height change depending on where we cut it. The constant density $c$ must make the total probability one.

**Step 1. Use vertical slices to find the total.** For $0<x<1$, the allowed values of $y$ start at zero and extend to $1-x^2$. Integrating the constant density along this slice gives

$$
\int_0^{1-x^2}c\,dy=[cy]_0^{1-x^2}=c(1-x^2).
$$

Add these contributions over $x$ and set the result equal to one.

$$
\begin{aligned}
1&=\int_0^1 c(1-x^2)\,dx
=c\left[x-\frac{x^3}{3}\right]_0^1\\
&=c\left(1-\frac13\right)=\frac{2c}{3}.
\end{aligned}
$$

Multiplying by three gives $3=2c$. Dividing by two gives $c=3/2$. The first integral was already the marginal density of $X$, so

$$
f_X(x)=\frac32(1-x^2),\qquad 0<x<1.
$$

**Step 2. Turn the slice sideways.** For fixed $0<y<1$, solve $y<1-x^2$ for $x$. Adding $x^2$ and subtracting $y$ gives $x^2<1-y$. Since $x$ is positive throughout the region, the allowed interval is $0<x<\sqrt{1-y}$. This gives

$$
f_Y(y)=\int_0^{\sqrt{1-y}}\frac32\,dx
=\frac32\sqrt{1-y},\qquad 0<y<1.
$$

As a quick check, at $y=3/4$ the slice has width $\sqrt{1-3/4}=1/2$, so its marginal density is $(3/2)(1/2)=3/4$.

Each density is zero outside the interval given. Both shrink toward the right endpoint because less of the other coordinate remains available. A constant joint density can therefore produce two nonconstant marginal densities.

<!-- page -->

### Solution 10 · A conditional and a marginal probability

**10. Slice the region.** The first question fixes a horizontal coordinate. The second asks for an entire region. Sketch the curve $y=1-x^2$ and mark the point $(1/2,3/4)$ to see why these calculations differ.

**Step 1. Fix $X=1/2$.** The vertical slice ends at $1-(1/2)^2=1-1/4=3/4$. The marginal density there is $f_X(1/2)=(3/2)(3/4)=9/8$. Divide the joint density by this positive marginal density.

$$
f_{Y\mid X}(y\mid1/2)=\frac{3/2}{9/8}
=\frac32\cdot\frac89=\frac43,\qquad 0<y<3/4.
$$

It vanishes elsewhere. The area from $1/2$ to the top of this slice is

$$
P(Y>1/2\mid X=1/2)=\frac43\left(\frac34-\frac12\right)
=\frac43\cdot\frac14=\frac13.
$$

This uses a conditional density. A ratio of point probabilities would require division by zero because $P(X=1/2)=0$.

**Step 2. Let $X$ vary.** A slice extends above $3/4$ only if $1-x^2>3/4$. Subtracting $3/4$ gives $x^2<1/4$, so $0<x<1/2$. Within each eligible slice keep only the height $(1-x^2)-3/4=1/4-x^2$.

$$
\begin{aligned}
P(Y>3/4)&=\int_0^{1/2}\frac32\left(\frac14-x^2\right)\,dx\\
&=\frac32\left[\frac{x}{4}-\frac{x^3}{3}\right]_0^{1/2}\\
&=\frac32\left(\frac18-\frac1{24}\right)
=\frac32\cdot\frac2{24}=\frac18.
\end{aligned}
$$

**Check the bounds.** The second region fits inside a rectangle of width $1/2$ and height $1-3/4=1/4$. At density $3/2$ even filling the entire rectangle would give only $(1/2)(1/4)(3/2)=3/16$. Our answer $1/8=2/16$ fits below this upper bound. A single normalized slice gave the first probability. The second required adding joint density over all slices that reached the target height.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · The denominator follows the question

Let $X$ label the rows, $Y$ the columns and $(x,y)$ one cell. Start with a count $n_{xy}$ for each pair of values observed on the same item. Let $n$ be the grand total, $r_x$ the row total and $c_y$ the column total. For a uniform draw from the items, use the following rules with positive denominators.

| Question | Probability | From counts |
|:--|:--|:--|
| Both values? | $p_{XY}(x,y)$ | $n_{xy}/n$ |
| Row alone? | $p_X(x)=\sum_y p_{XY}(x,y)$ | $r_x/n$ |
| Column alone? | $p_Y(y)=\sum_x p_{XY}(x,y)$ | $c_y/n$ |
| Column given row? | $p_{Y\mid X}(y\mid x)$ | $n_{xy}/r_x$ |
| Row given column? | $p_{X\mid Y}(x\mid y)$ | $n_{xy}/c_y$ |

The joint table sums to one. Each marginal sums to one. Every conditional distribution sums to one within the group that is known. A zero margin gives an undefined conditional distribution for that group.

### Rebuild and reverse

For positive margins, the two ways to reconstruct the same cell are

$$
p_{XY}(x,y)=p_X(x)p_{Y\mid X}(y\mid x)
=p_Y(y)p_{X\mid Y}(x\mid y).
$$

Multiply conditional rows by their group shares before adding them. Divide the resulting cells by the new column totals to reverse the direction. Independent variables satisfy $p_{XY}(x,y)=p_X(x)p_Y(y)$ in every cell. Margins alone generally leave the pairing unknown.

### Move from tables to surfaces

For a joint density, probability is volume. Integrate over the unwanted coordinate to obtain a marginal density. Divide a slice by its finite positive area to obtain a conditional density.

$$
f_X(x)=\int_{-\infty}^{\infty}f_{XY}(x,y)\,dy,\qquad
f_{Y\mid X}(y\mid x)=\frac{f_{XY}(x,y)}{f_X(x)}.
$$

Draw the region before picking limits. For a finite band of readings, divide the joint probability of the desired part of the band by the probability of the whole band.

> **Return to the digit reader.** Finding nines starts from a row of 58 true nines. Checking a prediction starts from a column of 75 predicted nines. The same 51 correct readings give $51/58\approx87.93\%$ and $51/75=68\%$.

<!-- page -->

### Mini project · Which predictions deserve a second look?

A team can check up to 80 of 597 handwritten digits. It must review **all images with one chosen prediction**. Which prediction catches the most mistakes?

Assume perfect review and equal costs for all mistakes. Recommend a digit, calculate the fraction of errors caught and count the remaining errors. Repeat with a limit of 60.

### Step 1. Pair each image with its prediction

Rebuild the clean reader from Chapter 9. Each row of the [scikit-learn digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains 64 pixel values. The label is the true digit. Divide by 16 to put brightness on a scale from zero to one. Keep the dataset in its original order. Train on the first 1,200 rows and predict on the remaining 597.

```python
import numpy as np
from sklearn.datasets import load_digits

pixels, labels = load_digits(return_X_y=True)
pixels = pixels / 16
train, test = pixels[:1200], pixels[1200:]
actual = labels[1200:]
templates = []
for digit in range(10):
    group = train[labels[:1200] == digit]
    templates.append(group.mean(axis=0))

scores = np.column_stack([
    ((test - t)**2).sum(axis=1) for t in templates
])
guess = scores.argmin(axis=1)
print(len(test), (actual == guess).sum())
```

Each **template** averages the training images of one digit pixel by pixel. Summing along `axis=1` adds squared pixel differences per image. The function `column_stack` puts the ten score columns side by side in digit order. The method `argmin` returns the position with the lowest score. Since the columns run from zero to nine, that position is the predicted digit.

The reader gets 526 images right, leaving $597-526=71$ mistakes.

<!-- page -->

### Step 2. Build the joint distribution

Select one of the 597 test rows uniformly. Let $X$ be the true digit and $Y$ the prediction. A **confusion matrix** is a table of counts recording which labels the reader assigns to each true class. Use row $x$ for $X=x$ and column $y$ for $Y=y$.

```python
n = len(test)
counts = np.zeros((10, 10), dtype=int)
for x, y in zip(actual, guess):
    counts[x, y] += 1

joint = counts / n
px = joint.sum(axis=1)
py = joint.sum(axis=0)
rows = counts.sum(axis=1)
cols = counts.sum(axis=0)
print(rows, cols)
print(joint[1, 9], px[1], py[9])
np.testing.assert_allclose(joint.sum(), 1)

from sklearn.metrics import confusion_matrix

check = confusion_matrix(actual, guess, labels=range(10))
np.testing.assert_array_equal(counts, check)
```

The loop pairs each label with its prediction. The instruction `+= 1` adds one to the corresponding cell. Each image enters exactly one cell, so dividing by $n=597$ gives the joint probabilities for our draw.

The sum across columns, `axis=1`, leaves one value per row. The sum down rows, `axis=0`, leaves one per column. Thus `px` and `py` contain the two marginal distributions. The arrays `rows` and `cols` hold the corresponding counts.

**Check the construction.** The first test verifies that all probabilities add to one within rounding tolerance. The second compares every count with [scikit-learn's confusion matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html). Passing the actual labels first and requesting digit order fixes both axes.

<!-- page -->

### Step 3. Follow a single error through the table

Start at row 1. Of 61 true ones, the reader gets 47 right and calls 12 of them nines. The other two become a five and an eight. Moving down column 9 instead shows every true digit that received the prediction nine.

![Counts for the 597 clean test images. Darker cells have larger counts. The outlined cell contains 12 ones read as nines. The margins give the row and column totals.](figures/ch10-project.png)

Write $C_{xy}$ for the count in row $x$, column $y$. The outlined cell and its two margins give three probabilities for the same random draw.

$$
\begin{aligned}
P(X=1,Y=9)&=12/597\approx 2.01\%,\\
P(X=1)&=(47+1+1+12)/597=61/597\approx10.22\%,\\
P(Y=9)&=(12+1+5+6+51)/597=75/597\approx12.56\%.
\end{aligned}
$$

**Test your reading.** Find $C_{91}$. The count of nines read as ones is zero here. Reversing the two digits describes a different event. An empty cell in this collection leaves open the possibility of that mistake on a future image.

<!-- page -->

### Step 4. Change which digit is known

On the **diagonal** of the table, the row and column labels match. The cell $C_{99}=51$ answers two questions once we specify a denominator. Among the 58 true nines, how often does the reader say nine? Among the 75 predictions of nine, how often is it right?

$$
\begin{aligned}
P(Y=9\mid X=9)&=\frac{51/597}{58/597}=\frac{51}{58}\approx87.93\%,\\
P(X=9\mid Y=9)&=\frac{51/597}{75/597}=\frac{51}{75}=68\%.
\end{aligned}
$$

Build both conditional distributions for every digit. This collection contains all ten labels and all ten predictions. Check that before dividing. A zero margin would make the corresponding conditional distribution undefined.

```python
assert (rows > 0).all() and (cols > 0).all()
given_x = np.zeros((10, 10))
given_y = np.zeros((10, 10))
for d in range(10):
    given_x[d, :] = counts[d, :] / rows[d]
    given_y[:, d] = counts[:, d] / cols[d]

np.testing.assert_allclose(given_x.sum(axis=1), 1)
np.testing.assert_allclose(given_y.sum(axis=0), 1)
for x, y in [(9, 9), (1, 9)]:
    print(x, y, given_x[x, y], given_y[x, y])
```

The slice `[d, :]` selects all columns of row `d`. The slice `[:, d]` selects all rows of column `d`. Each row in `given_x` sums to one, and each column in `given_y` sums to one. Both arrays keep $X$ on the rows and $Y$ on the columns.

### The same twelve images

Among true ones, the fraction read as nines is $12/61\approx19.67\%$. Among predicted nines, the fraction that were actually ones is $12/75=16\%$. The routing software knows the prediction before any review. The second fraction tells us what share of the review queue to expect from this particular mistake if we select predicted nines.

<!-- page -->

### Step 5. Search the eligible columns

For a predicted digit $d$, the workload $w_d$ equals the sum of column $d$. Its diagonal entry $C_{dd}$ counts the images where the true and predicted digits agree. All other entries in that column are errors. Reviewing the column would therefore catch

$$
e_d = w_d-C_{dd}
=\sum_{x=0}^{9}C_{xd}-C_{dd}.
$$

A digit is eligible if its workload fits the limit. Among eligible digits, choose the largest $e_d$.

```python
correct = counts.diagonal()
errors = cols - correct
print(errors)
assert errors.sum() == (actual != guess).sum()

def choose(limit):
    options = np.flatnonzero(cols <= limit)
    if len(options) == 0:
        return None
    best = errors[options].argmax()
    return options[best]

for cap in [80, 60]:
    d = choose(cap)
    if d is not None:
        caught = errors[d]
        left = errors.sum() - caught
        print(d, cols[d], caught, left, caught / errors.sum())
```

The call `flatnonzero` lists the digits whose workloads fit. If the list is empty, the function returns `None`. The method `argmax` finds the position of the largest error count within the eligible list. Looking up that position in `options` recovers the digit. Ties go to the first eligible digit in ascending order.

**Explain your choice.** Report both the fraction of reviewed images that need fixing and the fraction of all mistakes that review resolves. Identify a specific group of errors that the chosen rule leaves untouched.

<!-- page -->

### Reference decision · Route predicted nines

At a limit of 80, every column fits. Subtract each correct count from its column total.

| Predicted digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Workload | 60 | 52 | 53 | 58 | 58 | 62 | 60 | 66 | 53 | 75 |
| Correct | 58 | 47 | 52 | 50 | 57 | 53 | 59 | 58 | 41 | 51 |
| Errors | 2 | 5 | 1 | 8 | 1 | 9 | 1 | 8 | 12 | 24 |

The largest error count is $75-51=24$. The incorrect images have true labels 1, 2, 5 and 8, with counts 12, 1, 5 and 6. The ones alone account for $12/24=50\%$ of the errors caught.

**Workload and benefit.** Reviewing predicted nines uses 75 slots. The five unused slots cannot take part of another column under our rule. Among reviewed images, $24/75=32\%$ need correction. Among all 71 errors, $24/71\approx33.80\%$ are caught. That leaves $71-24=47$ errors. The reader and reviewer together get $526+24=550$ right, or $550/597\approx92.13\%$.

All seven true nines missed by the reader remain wrong. Two were called threes, four were called fives and one was called a seven. They never reach the selected queue.

**With only 60 slots**, exclude columns 5, 7 and 9 because they need 62, 66 and 75 reviews. The best remaining choice is predicted eight. Its 53 reviews catch $53-41=12$ errors, so $12/53\approx22.64\%$ of the reviewed images need correction. This catches $12/71\approx16.90\%$ of the total errors, leaving $71-12=59$.

**Using the rule on new images.** We chose and scored the rule on the same labeled collection. Its benefit here is a retrospective calculation. Freeze the rule, try it on a fresh batch and measure both workload and corrections. New handwriting could change the error pattern, and the next batch might contain more than 80 predicted nines.

> **Next chapter.** We will use covariance and correlation to measure how two numerical variables vary together.
