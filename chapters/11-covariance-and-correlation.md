# Chapter 11 · Covariance and correlation

## 1. Why it matters in AI

A team is building a program to identify a flower's species from its measurements. A **feature** is a recorded property a program can use as input. Two features in this project are the length and width of a **sepal**, one of the outer parts of a flower that protects the developing bud.

A teammate reports that longer sepals tend to be wider. You check all 150 flowers together and see a slight tendency in the opposite direction. Could both observations be accurate?

### A real example from the Iris dataset

We measured the relationship using [scikit-learn's copy of the Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). It contains measurements in centimeters for 50 flowers from each of three species. A **positive association** here means that above-average lengths tend to go with above-average widths, and below-average lengths with below-average widths. A **negative association** means the two measurements tend to fall on opposite sides of their averages.

| Which flowers did we compare? | Number | Direction of the straight-line trend |
|:--|--:|:--|
| Setosa | 50 | Positive |
| Versicolor | 50 | Positive |
| Virginica | 50 | Positive |
| All species together | 150 | Negative |

The two features are paired correctly in all four calculations. What changed is the reference point for deciding whether a flower is long or wide. A flower can be long for its species and still be shorter than the average flower in the full collection.

This matters when an engineer inspects features before training a model. A weak overall relationship can hide useful structure within groups. A strong relationship between two inputs also cannot tell us by itself how well either predicts a species.

We will start with four small files and the time an AI system takes to process them. By the end of the chapter, you will be able to calculate both parts of the flower puzzle and identify the one that changes the sign.

> **Your goal.** Measure how two features vary together. Predict what happens when you change units, rearrange the pairs or combine groups. Explain precisely what a value near zero can tell you.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Keep observations paired

An **observation** is one item we measure. For each item we record two numbers. A pair $(x_i,y_i)$ stores the two readings for item $i$, where the index $i$ runs from 1 to the number of items $n$. Changing the order of complete pairs leaves their relationship intact. Moving one column independently can change it completely.

Consider four files. Let $x_i$ be file size in megabytes (MB) and $y_i$ the time in seconds for one fixed system to process it. These are teaching data.

| File $i$ | Size $x_i$ in MB | Run time $y_i$ in seconds |
|--:|--:|--:|
| 1 | 1 | 1 |
| 2 | 2 | 3 |
| 3 | 3 | 2 |
| 4 | 4 | 4 |

A bar over a letter denotes the **arithmetic mean**. The summation sign $\sum$ instructs us to add one term per index.

$$
\begin{aligned}
\bar x&=\frac1n\sum_{i=1}^n x_i=\frac{1+2+3+4}{4}=2.5,\\
\bar y&=\frac1n\sum_{i=1}^n y_i=\frac{1+3+2+4}{4}=2.5.
\end{aligned}
$$

A **deviation** is a value minus its mean. **Centering** a column means replacing each value by its deviation. For the second file the two deviations are $2-2.5=-0.5$ MB and $3-2.5=0.5$ seconds.

### Why deviations sum to zero

When we subtract the mean from every value, we subtract $n$ copies of the same number. Since $n\bar x=\sum_i x_i$,

$$
\sum_{i=1}^n(x_i-\bar x)
=\sum_{i=1}^n x_i-n\bar x=n\bar x-n\bar x=0.
$$

The same calculation works for $y$. Simply averaging the deviations from either column always gives zero. We need an operation that preserves information about how the two columns move together.

<!-- page -->

### 2.2 From a collection of items to a random pair

A **random variable** assigns a number to the outcome of an experiment. Write $X$ and $Y$ for two variables recorded on the same outcome. The **joint distribution** from Chapter 10 tells us how probable each pairing is. For discrete values, write $p_{XY}(x,y)=P(X=x,Y=y)$ for the probability of a particular pair.

**Expectation** $E$ means a probability-weighted average. For a function $g$ of both variables and a finite set of pairs, multiply each output by its joint probability and add.

$$
E[g(X,Y)]=\sum_x\sum_y g(x,y)p_{XY}(x,y).
$$

For example, choose one of the four files uniformly, so each has probability $1/4$. The product $XY$ uses the size and time of the same file.

$$
E[XY]=\frac{1(1)+2(3)+3(2)+4(4)}4=\frac{29}4=7.25.
$$

The product of the two averages is $E[X]E[Y]=2.5(2.5)=6.25$. The difference between these two answers will turn out to measure exactly what we want.

### Spread around a mean

Let $\mu_X=E[X]$ and $\mu_Y=E[Y]$, where the Greek letter $\mu$ is read “mu.” The **variance** measures average squared deviation. The **standard deviation** (SD) is its nonnegative square root. We use $\sigma$, read “sigma,” for an SD.

$$
\sigma_X^2=\operatorname{Var}(X)=E[(X-\mu_X)^2],
\qquad \sigma_X=\sqrt{\operatorname{Var}(X)}.
$$

The same definitions apply to $Y$. Squaring the four file size deviations gives $2.25$, $0.25$, $0.25$ and $2.25$. Their average is $5/4$ square MB. The size SD is $\sqrt{5/4}\approx1.118$ MB. The times give the same numerical spread in seconds.

**Rule from Chapter 7.** For fixed numbers $a,b,c$, we have $E[aX+bY+c]=aE[X]+bE[Y]+c$ whenever the means exist. This is **linearity of expectation**. It works even when the variables are dependent.

<!-- page -->

### 2.3 Three algebra tools we will use

**Expand a square.** A square is a product of two copies of the same expression. For any numbers $u,v$,

$$
\begin{aligned}
(u+v)^2&=(u+v)(u+v)=u^2+uv+vu+v^2\\
&=u^2+2uv+v^2,\\
(u-v)^2&=(u-v)(u-v)=u^2-uv-vu+v^2\\
&=u^2-2uv+v^2.
\end{aligned}
$$

The term $2uv$ appears because we can select $u$ in one factor and $v$ in the other in two different ways. This term will control the variation of a sum or difference.

**Take the square root of a square.** The **absolute value** $|a|$ is the distance of $a$ from zero. A square root is nonnegative, so $\sqrt{a^2}=|a|$. For instance, $\sqrt{(-3)^2}=\sqrt9=3$. The sign of a scale factor matters when we study direction.

**Use the fact that a square cannot be negative.** Since $(u-v)^2\ge0$, expanding and moving $2uv$ to the other side gives $2uv\le u^2+v^2$. Using $(u+v)^2\ge0$ also gives $-2uv\le u^2+v^2$. Whichever sign the product has, we get

$$
2|uv|\le u^2+v^2.
$$

This inequality tells us when our probability calculations make sense. A variable has a **finite second moment** if the average of its square is finite. If $E[X^2]$ and $E[Y^2]$ are finite, the inequality bounds the average size of their product.

$$
E[|XY|]\le\frac{E[X^2]+E[Y^2]}2<\infty.
$$

We are comparing numerical values after choosing fixed units for each column. The same reasoning applies to deviations when the two variances are finite. Thus the averages of products we use will exist. Finite lists of ordinary, finite readings automatically satisfy this requirement.

<!-- page -->

## 3. Intuition · Which side of average?

Imagine two people walking on parallel paths. Each has a marker at the middle of their own path. When both stand beyond their markers, or both stand short of them, they are on matching sides. When only one has crossed, they are on opposite sides.

For a dataset the two markers are the column means. Draw a **scatterplot** by placing one dot at each pair of measurements. A vertical line at the mean size and a horizontal line at the mean time split the plot into four regions called **quadrants**.

![The four files measured relative to the mean size and mean time. Each rectangle extends from the crossing of the two mean lines to one observation. Signs appear in the rectangles and the table gives each product in MB times seconds.](figures/ch11-products.svg)

A dot above and to the right has two positive deviations. A dot below and to the left has two negative deviations. Both products are positive. In the other two quadrants only one deviation is negative, giving a negative product.

The size of each contribution is the rectangle's area. The sign tells us whether to add or subtract that area. A point on either mean line contributes zero.

$$
\frac{2.25-0.25-0.25+2.25}{4}=\frac{4}{4}=1.
$$

This average of the signed products is the **covariance** for a uniform draw from the four files. Two dots contribute each sign, yet the average is positive because the two positive rectangles are larger.

<!-- page -->

### Same measurements, three different pairings

Keep the four file sizes in order. Imagine that someone separated the time records from the file names. Each assignment below uses exactly the same four times once each.

![Three pairings of the same size and time values. The number r summarizes the direction and strength of the straight-line pattern.](figures/ch11-pairing.svg)

| Size order | Time order | What the dots show |
|:--|:--|:--|
| 1, 2, 3, 4 | 1, 3, 2, 4 | A rising trend |
| 1, 2, 3, 4 | 2, 4, 1, 3 | Signed products cancel |
| 1, 2, 3, 4 | 4, 2, 3, 1 | A falling trend |

Each column alone has the same mean and variance in all three versions. Even a perfect summary of each separate column cannot tell us which picture we have.

### Make the scale comparable

If we record the times in milliseconds, every vertical distance becomes 1,000 times as large numerically. Every rectangle's area and the covariance become 1,000 times as large too. Yet nothing about the files or the system has changed.

We can measure each distance in standard deviations of its own column. The time SD grows by the same factor of 1,000, so the conversion cancels. The average product of these scaled deviations is **Pearson correlation**, labeled $r$ for a data collection. It measures how closely the points follow a straight-line pattern and which direction the pattern takes.

> A middle value of zero means the positive and negative contributions balance. A pattern can still be present. In the middle panel, learning the exact file size even tells us the exact time for that small collection.

<!-- page -->

## 4. Formal definitions and assumptions

### 4.1 Population covariance

A **population** is the collection or probability model we want to describe. We might choose a file uniformly from a fixed list or draw a new request from a model of future traffic. Each case specifies the joint distribution of $X$ and $Y$.

Assume $X$ and $Y$ have finite second moments. Their **population covariance** is

$$
\operatorname{Cov}(X,Y)=E[(X-\mu_X)(Y-\mu_Y)].
$$

We sometimes write $\sigma_{XY}$ for this quantity. The subscripts name the two variables. Compare $\sigma_{XY}$ with $\sigma_X\sigma_Y$, which means the product of two standard deviations.

For a discrete pair we use the joint probabilities from Chapter 10.

$$
\operatorname{Cov}(X,Y)
=\sum_x\sum_y (x-\mu_X)(y-\mu_Y)p_{XY}(x,y).
$$

For a pair with joint probability density $f_{XY}$, replace the weighted sum by an integral. Add over all allowed $y$ values for each $x$, then over $x$.

$$
\operatorname{Cov}(X,Y)=
\int\!\left[\int (x-\mu_X)(y-\mu_Y) f_{XY}(x,y)\,dy\right]dx.
$$

Here bounds have been left off to indicate the full range of each variable. The density is zero outside the allowed region.

### Read the sign and the units

- A positive covariance means the contributions from matching signs outweigh those from opposite signs.
- A negative covariance means the opposite signs carry more weight.
- Zero covariance means the signed products average to zero. Variables with zero covariance are called **uncorrelated**.

Covariance has the product of the two measurements' units. For size and time that is MB times seconds. For two lengths in centimeters it is square centimeters. There is no universal numerical threshold for a large covariance.

If $Y$ is constant, $Y-\mu_Y=0$ with probability one. Every centered product then vanishes, and the covariance is zero regardless of $X$.

<!-- page -->

### 4.2 Population correlation

For a variable with finite positive SD, its **standardized value**, also called a **z-score**, is the signed number of standard deviations it lies from its mean. For our two variables write

$$
Z_X=\frac{X-\mu_X}{\sigma_X},\qquad
Z_Y=\frac{Y-\mu_Y}{\sigma_Y}.
$$

The **Pearson correlation coefficient** is the average product of these standardized values. Write $\rho$ (rho) or $\operatorname{Corr}(X,Y)$ for the population coefficient.

$$
\rho=E[Z_X Z_Y]=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}.
$$

The denominator is a fixed positive number. Dividing by it preserves the sign and cancels the measurement units. Throughout this chapter “correlation” without a qualifier means Pearson correlation.

Two further points matter when reading the formula.

**Both SDs must be positive.** For a constant column, covariance is zero but the denominator is also zero. Correlation is **undefined**. A computer may represent this missing result as `NaN`, short for “not a number.”

**Linearity is about shape.** In this chapter a straight-line relationship means $Y=a+bX$ for fixed numbers $a$ and $b$. The **intercept** $a$ is the height at $X=0$. The **slope** $b$ is the change in $Y$ for a one-unit increase in $X$. A graph that curves can have a very predictable pattern while its Pearson correlation is small.

| Population coefficient | What follows for a pair with positive SDs |
|:--|:--|
| $\rho=1$ | All probability lies on a line with positive slope. |
| $0<\rho<1$ | There is a positive linear association. |
| $\rho=0$ | The centered product has mean zero. |
| $-1<\rho<0$ | There is a negative linear association. |
| $\rho=-1$ | All probability lies on a line with negative slope. |

Section 5 will prove why these are all the possibilities. A correlation of 0.8 is a unitless number. It does not specify a slope, an accuracy of 80% or the probability that both values increase.

<!-- page -->

### 4.3 What to calculate from data

Suppose we have $n$ complete pairs, giving each pair equal weight. Define three **centered sums**. The two identical subscripts indicate squares. Different subscripts indicate a product from the same row.

$$
\begin{aligned}
S_{xx}&=\sum_{i=1}^n(x_i-\bar x)^2,\\
S_{yy}&=\sum_{i=1}^n(y_i-\bar y)^2,\\
S_{xy}&=\sum_{i=1}^n(x_i-\bar x)(y_i-\bar y).
\end{aligned}
$$

**Describe the recorded pairs.** If our experiment is a uniform draw from these $n$ rows, the **descriptive covariance** is

$$
C_n=\frac{S_{xy}}n.
$$

The corresponding variances are $S_{xx}/n$ and $S_{yy}/n$. These are exact summaries of the recorded collection, even when repeated values occur.

**Estimate a wider population.** A **sample** is a set of observations used to learn about that population. The usual **sample covariance** and **sample variances** for $n\ge2$ are

$$
s_{XY}=\frac{S_{xy}}{n-1},\qquad
s_X^2=\frac{S_{xx}}{n-1},\qquad s_Y^2=\frac{S_{yy}}{n-1}.
$$

We will justify this divisor for pairs drawn independently from the same distribution. The two measurements **within** a pair can be dependent.

**Calculate the Pearson coefficient.** When $S_{xx}>0$ and $S_{yy}>0$, the data correlation, commonly called the **sample correlation**, is

$$
r=\frac{S_{xy}}{\sqrt{S_{xx}S_{yy}}}.
$$

The same value results from dividing either covariance by its matching pair of SDs. A mismatch in divisors can even produce an apparent correlation larger than one.

> **Before computing.** Decide what one row stands for, whether all rows carry the same weight, and whether you want a description of these rows or an estimate for a larger population. Check that both measurements are present in each row you use.

<!-- page -->

### 4.4 Store several covariances together

A **matrix** is a rectangular table of numbers. We describe its size by the number of rows followed by the number of columns. An entry in position $(i,j)$ is the number in row $i$, column $j$. In the mathematical notation here the first index is one.

Put the variables in the order $X,Y$ along both edges. The **covariance matrix** $\Sigma$ (capital sigma) stores the covariance for each row and column pair. It is a $2\times2$ table in this example.

$$
\Sigma=
\begin{pmatrix}
\operatorname{Cov}(X,X)&\operatorname{Cov}(X,Y)\\
\operatorname{Cov}(Y,X)&\operatorname{Cov}(Y,Y)
\end{pmatrix}
=
\begin{pmatrix}
\sigma_X^2&\sigma_{XY}\\
\sigma_{XY}&\sigma_Y^2
\end{pmatrix}.
$$

To read it, first look at the **main diagonal**, the entries from the upper left to the lower right. Each compares a variable with itself. Multiplying a deviation by itself gives its square, so these entries are variances.

The two remaining entries are equal because changing the order of multiplication leaves the product unchanged. A square table for which swapping row and column indices leaves every entry unchanged is called **symmetric**.

If both variances are positive we can also store the correlations in a **correlation matrix** $R$.

$$
R=
\begin{pmatrix}
1&\rho\\
\rho&1
\end{pmatrix}.
$$

For instance, $\operatorname{Corr}(X,X)=\sigma_X^2/(\sigma_X\sigma_X)=1$. This explains the ones on the diagonal.

### Reading a table with more features

For $p$ numerical features $X_1,\ldots,X_p$, the covariance matrix has $p$ rows and $p$ columns. Entry $(i,j)$ is $\operatorname{Cov}(X_i,X_j)$. If the features are length, width and weight in that order, entry $(2,3)$ compares width and weight. Entry $(3,2)$ repeats it.

These tables compress information. They retain pairwise variation and leave out many details of the joint distribution. We will see how different pictures can lead to the same correlation matrix.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 Why the product of the means appears

To compute covariance we can average centered products, or we can compare two different kinds of averages. Here is why the answers agree.

**Step 1. Multiply out the two deviations.** Distribute each term in the first factor across the second one.

$$
\begin{aligned}
(X-\mu_X)(Y-\mu_Y)
&=X(Y-\mu_Y)-\mu_X(Y-\mu_Y)\\
&=XY-X\mu_Y-\mu_XY+\mu_X\mu_Y.
\end{aligned}
$$

**Step 2. Take the expectation term by term.** The population means $\mu_X$ and $\mu_Y$ are constants. Pull them outside each expectation. The expectation of a constant is that constant.

$$
\begin{aligned}
\operatorname{Cov}(X,Y)
&=E[XY-X\mu_Y-\mu_XY+\mu_X\mu_Y]\\
&=E[XY]-\mu_Y E[X]-\mu_X E[Y]+\mu_X\mu_Y.
\end{aligned}
$$

**Step 3. Substitute the definitions of the means.** There are two negative copies of $\mu_X\mu_Y$ and one positive copy.

$$
\begin{aligned}
\operatorname{Cov}(X,Y)
&=E[XY]-\mu_Y\mu_X-\mu_X\mu_Y+\mu_X\mu_Y\\
&=E[XY]-\mu_X\mu_Y\\
&=E[XY]-E[X]E[Y].
\end{aligned}
$$

For the four files, Section 2 gave $E[XY]=7.25$ and $E[X]E[Y]=6.25$. The difference is $1$ MB times seconds, just as we obtained by adding signed rectangle areas.

**Set $Y=X$ as a check.** Now both deviations are the same. Their product is the squared deviation from the mean, so we recover a familiar formula.

$$
\operatorname{Cov}(X,X)=\operatorname{Var}(X)=E[X^2]-(E[X])^2.
$$

The difference formula is convenient on paper. If the two terms are very large and close together, a computer can lose useful digits in their subtraction. We will check this in Section 7.

<!-- page -->

### 5.2 Independence implies zero covariance

For independent variables, the probability of any joint event formed by one restriction on each variable equals the product of their separate probabilities. For a discrete pair from Chapter 10, independence means

$$
p_{XY}(x,y)=p_X(x)p_Y(y).
$$

Here $p_X$ and $p_Y$ are the **marginal probabilities** obtained by adding the joint table across each row or down each column.

**Step 1. Substitute this product into the expectation.** For clarity start with finite lists of values.

$$
\begin{aligned}
E[XY]&=\sum_x\sum_y xy\,p_{XY}(x,y)\\
&=\sum_x\sum_y xy\,p_X(x)p_Y(y)\\
&=\sum_x x p_X(x)\left(\sum_y y p_Y(y)\right).
\end{aligned}
$$

In the inner sum, $x$ is fixed. That is why $x p_X(x)$ can be taken outside it.

**Step 2. Recognize the separate expectations.** The term in parentheses is $E[Y]$, the same number for every $x$. Pull that constant outside the outer sum.

$$
E[XY]=E[Y]\sum_x x p_X(x)=E[Y]E[X].
$$

**Step 3. Subtract the product of means.**

$$
\operatorname{Cov}(X,Y)=E[X]E[Y]-E[X]E[Y]=0.
$$

For independent variables with densities $f_X,f_Y$, the joint density is their product. The same separation works with integrals.

$$
\begin{aligned}
E[XY]&=\int x f_X(x)\left[\int y f_Y(y)\,dy\right]dx\\
&=E[Y]\int x f_X(x)\,dx=E[Y]E[X].
\end{aligned}
$$

The finite second moments assumed in Section 4 guarantee the finite averages we need. The identity also holds for independent variables with other kinds of distributions.

> **Direction of reasoning.** A nonzero population covariance rules out independence. The proof started by assuming independence, so we still need to check whether zero covariance is enough to conclude independence.

<!-- page -->

### 5.3 The converse fails, even for a perfect rule

In both panels below, $X$ takes $-2,-1,0,1,2$ with equal probabilities. In the first panel $Y$ is an independent draw from that same list. In the second panel set $Y=X^2$.

![In the grid, learning X leaves the distribution of Y unchanged. On the curve, learning X fixes Y exactly. Both Pearson correlations are zero.](figures/ch11-curves.svg)

The first covariance is zero by independence. In the second panel the joint distribution has just five possible pairs. Compute each mean using weight $1/5$.

$$
\begin{aligned}
E[X]&=(-2-1+0+1+2)/5=0,\\
E[Y]&=(4+1+0+1+4)/5=2,\\
E[XY]&=(-8-1+0+1+8)/5=0.
\end{aligned}
$$

Thus $\operatorname{Cov}(X,Y)=0-0(2)=0$. Both variables vary, so dividing by their positive SDs gives correlation zero as well.

To test independence, consider $X=0$ and $Y=0$. The same one pair satisfies both conditions.

$$
P(X=0,Y=0)=\frac15,\qquad P(X=0)P(Y=0)=\frac15\frac15=\frac1{25}.
$$

The probabilities differ. The curve shows dependence that the signed products miss. Negative inputs and positive inputs of the same size give identical outputs, and their contributions cancel.

<!-- page -->

### 5.4 Change the origin or change the units

A change of measurement scale often has the form $U=a+bX$ and $V=c+dY$. The numbers $a,c$ shift the origins and $b,d$ multiply the readings. All four are fixed. The two multipliers may even be negative.

**Step 1. Recompute the means.** By linearity,

$$
E[U]=a+b\mu_X,\qquad E[V]=c+d\mu_Y.
$$

**Step 2. Subtract the new means.** Each shift appears twice with opposite signs.

$$
\begin{aligned}
U-E[U]&=(a+bX)-(a+b\mu_X)=b(X-\mu_X),\\
V-E[V]&=(c+dY)-(c+d\mu_Y)=d(Y-\mu_Y).
\end{aligned}
$$

**Step 3. Multiply the deviations and average.** Each product contains one factor of $b$ and one of $d$.

$$
\begin{aligned}
\operatorname{Cov}(U,V)
&=E[b(X-\mu_X)d(Y-\mu_Y)]\\
&=bd\,E[(X-\mu_X)(Y-\mu_Y)]\\
&=bd\,\operatorname{Cov}(X,Y).
\end{aligned}
$$

**Step 4. Work out the new SDs.** In the variance both factors come from the same variable, so both copies of its multiplier appear.

$$
\begin{aligned}
\operatorname{Var}(U)&=E[b^2(X-\mu_X)^2]=b^2\sigma_X^2,\\
\sigma_U&=\sqrt{b^2\sigma_X^2}=|b|\sigma_X,\\
\operatorname{Var}(V)&=d^2\sigma_Y^2,\qquad \sigma_V=|d|\sigma_Y.
\end{aligned}
$$

For the file example, adding a fixed one-second startup cost to every run leaves covariance unchanged. Converting all run times to milliseconds multiplies the covariance and time SD by 1,000. Expressing both file size and run time in units a thousand times smaller would multiply the covariance by a million.

<!-- page -->

### 5.5 Why standardization removes positive scale factors

Suppose $\sigma_X,\sigma_Y>0$. Start with the standardized variable $Z_X$ from Section 4.2. Its mean is

$$
E[Z_X]=\frac{E[X]-\mu_X}{\sigma_X}
=\frac{\mu_X-\mu_X}{\sigma_X}=0.
$$

Because the mean is zero, its variance equals its second moment.

$$
\operatorname{Var}(Z_X)=E[Z_X^2]
=\frac{E[(X-\mu_X)^2]}{\sigma_X^2}
=\frac{\sigma_X^2}{\sigma_X^2}=1.
$$

The same calculation gives $E[Z_Y]=0$ and $E[Z_Y^2]=1$. Their product has mean

$$
\begin{aligned}
E[Z_XZ_Y]
&=E\!\left[\frac{(X-\mu_X)(Y-\mu_Y)}{\sigma_X\sigma_Y}\right]\\
&=\frac{E[(X-\mu_X)(Y-\mu_Y)]}{\sigma_X\sigma_Y}\\
&=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}=\rho.
\end{aligned}
$$

Thus correlation is the covariance of the standardized variables. Now take the transformed variables $U=a+bX$ and $V=c+dY$ from the previous page. For $b,d$ both nonzero,

$$
\begin{aligned}
\operatorname{Corr}(U,V)
&=\frac{bd\operatorname{Cov}(X,Y)}{|b|\sigma_X\,|d|\sigma_Y}\\
&=\frac{b}{|b|}\frac{d}{|d|}\rho.
\end{aligned}
$$

Each multiplier divided by its absolute value is either $+1$ or $-1$.

| What changes? | Result for the correlation |
|:--|:--|
| Both scales positive | $\rho$ |
| One scale negative, the other positive | $-\rho$ |
| Both scales negative | $\rho$ |
| Either scale zero | Undefined because a column is constant |

Positive unit conversions leave correlation unchanged. Replacing a score by the points remaining to reach 100 reverses the direction of that scale. If only one score is reversed, the correlation changes sign.

<!-- page -->

### 5.6 Why the answer stays between minus one and one

We need only the two square expansions in Section 2.3. The standardized variables have mean zero, second moment one and expected product $\rho$.

**Upper bound.** The square of the difference is nonnegative for every outcome. Its expectation must be nonnegative too.

$$
\begin{aligned}
0&\le E[(Z_X-Z_Y)^2]\\
&=E[Z_X^2]-2E[Z_XZ_Y]+E[Z_Y^2]\\
&=1-2\rho+1=2-2\rho.
\end{aligned}
$$

Add $2\rho$ to both sides to obtain $2\rho\le2$. Divide by two to get $\rho\le1$.

**Lower bound.** Use the square of the sum to change the sign of the product.

$$
\begin{aligned}
0&\le E[(Z_X+Z_Y)^2]\\
&=E[Z_X^2]+2E[Z_XZ_Y]+E[Z_Y^2]\\
&=1+2\rho+1=2+2\rho.
\end{aligned}
$$

Subtract two to obtain $-2\le2\rho$ and divide by two to get $-1\le\rho$. Together these calculations give

$$
-1\le\rho\le1,\qquad
|\operatorname{Cov}(X,Y)|\le\sigma_X\sigma_Y.
$$

The second inequality follows by multiplying $|\rho|\le1$ by the positive SD product. It also holds if an SD is zero because the covariance is then zero. This covariance bound is an instance of the **Cauchy–Schwarz inequality**, a bound on the average product in terms of average squares.

**How close are the standardized measurements?** Rearranging the first calculation gives

$$
E[(Z_X-Z_Y)^2]=2(1-\rho).
$$

If $\rho=0.8$, the average squared gap in standardized units is $2(0.2)=0.4$. Correlations closer to one correspond to smaller average squared gaps after centering and scaling each measurement.

<!-- page -->

### 5.7 What happens at exactly one or minus one?

A nonnegative random quantity with expectation zero must be zero **with probability one**. This phrase allows exceptional outcomes whose total probability is zero.

To see why, call the quantity $W$. If $W$ were positive with positive probability, then at least one of the events $W\ge1$, $W\ge1/2$, $W\ge1/3$, and so on would have positive probability. Together they cover every positive value. If all had probability zero their union would have probability zero too. For a positive integer $k$ with $P(W\ge1/k)>0$ we would have

$$
E[W]\ge \frac1k P(W\ge1/k)>0.
$$

This contradicts the assumed mean of zero.

**When $\rho=1$.** Section 5.6 gives $E[(Z_X-Z_Y)^2]=2-2(1)=0$. The squared difference is nonnegative, so it is zero with probability one. Hence $Z_X=Z_Y$ with probability one. Undo the standardization.

$$
\begin{aligned}
\frac{Y-\mu_Y}{\sigma_Y}&=\frac{X-\mu_X}{\sigma_X},\\
Y-\mu_Y&=\frac{\sigma_Y}{\sigma_X}(X-\mu_X),\\
Y&=\left(\mu_Y-\frac{\sigma_Y}{\sigma_X}\mu_X\right)
+\frac{\sigma_Y}{\sigma_X}X.
\end{aligned}
$$

This is a line with positive slope $\sigma_Y/\sigma_X$.

**When $\rho=-1$.** We have $E[(Z_X+Z_Y)^2]=2+2(-1)=0$. This time $Z_Y=-Z_X$ with probability one. Multiplying by $\sigma_Y$ and adding $\mu_Y$ gives

$$
Y=\mu_Y-\frac{\sigma_Y}{\sigma_X}(X-\mu_X)
=\left(\mu_Y+\frac{\sigma_Y}{\sigma_X}\mu_X\right)
-\frac{\sigma_Y}{\sigma_X}X.
$$

The slope is negative. Conversely, if $Y=a+bX$ with $b\ne0$ and $\sigma_X>0$, Section 5.5 gives $\operatorname{Corr}(X,Y)=(b/|b|)\operatorname{Corr}(X,X)=b/|b|$. This proves the relationship in both directions.

<!-- page -->

### 5.8 How covariance controls the spread of a sum

Suppose $X$ and $Y$ are two prediction errors in the same units. We want to understand a **weighted sum** $T=aX+bY$ with fixed coefficients $a,b$. Start from $E[T]=a\mu_X+b\mu_Y$. Subtract this mean before squaring.

$$
\begin{aligned}
T-E[T]&=aX+bY-a\mu_X-b\mu_Y\\
&=a(X-\mu_X)+b(Y-\mu_Y).
\end{aligned}
$$

Let $U=X-\mu_X$ and $V=Y-\mu_Y$. Multiply the two copies of the sum term by term.

$$
\begin{aligned}
(T-E[T])^2
&=(aU+bV)(aU+bV)\\
&=a^2U^2+abUV+abVU+b^2V^2\\
&=a^2U^2+2abUV+b^2V^2.
\end{aligned}
$$

The expectation of each square is a variance and the expectation of $UV$ is the covariance. Thus

$$
\begin{aligned}
\operatorname{Var}(aX+bY)
&=a^2E[U^2]+2abE[UV]+b^2E[V^2]\\
&=a^2\sigma_X^2+2ab\operatorname{Cov}(X,Y)+b^2\sigma_Y^2.
\end{aligned}
$$

No independence assumption appears in this calculation. Set $a=1$ and choose $b=1$ for the sum or $b=-1$ for the difference.

$$
\begin{aligned}
\operatorname{Var}(X+Y)&=\sigma_X^2+\sigma_Y^2+2\operatorname{Cov}(X,Y),\\
\operatorname{Var}(X-Y)&=\sigma_X^2+\sigma_Y^2-2\operatorname{Cov}(X,Y).
\end{aligned}
$$

Positive covariance increases the spread of the sum and decreases the spread of the difference relative to the zero-covariance case.

**Check a limiting case.** Take $Y=X$. The difference is always zero. The formula gives $\sigma_X^2+\sigma_X^2-2\sigma_X^2=0$. The sum is $2X$, so the variance is $4\sigma_X^2$, just as the plus formula gives.

<!-- page -->

### 5.9 When does averaging two models help?

An **ensemble** combines predictions from several models. For a numerical prediction, define its **error** as the prediction minus the actual value. Suppose two models predict $P_1$ and $P_2$ for the same outcome $L$. Their errors are $X=P_1-L$ and $Y=P_2-L$. The error of their average prediction is

$$
\frac{P_1+P_2}{2}-L
=\frac{P_1-L+P_2-L}{2}=\frac{X+Y}{2}.
$$

Assume the two errors have mean zero and the same positive SD $\sigma$. Write $\rho$ for the correlation of the **errors** on shared cases. The definition gives $\operatorname{Cov}(X,Y)=\rho\sigma^2$. Put $a=b=1/2$ into the previous result.

$$
\begin{aligned}
\operatorname{Var}\!\left(\frac{X+Y}{2}\right)
&=\frac14\sigma^2+2\left(\frac12\right)\left(\frac12\right)\rho\sigma^2
+\frac14\sigma^2\\
&=\frac{2\sigma^2+2\rho\sigma^2}{4}\\
&=\frac{\sigma^2(1+\rho)}2.
\end{aligned}
$$

With equal error variances, the average has a smaller variance than either individual error whenever $\rho<1$.

| Error correlation | Variance of the average | Fraction of original variance |
|--:|--:|--:|
| $1$ | $\sigma^2$ | 100% |
| $0.8$ | $0.9\sigma^2$ | 90% |
| $0$ | $0.5\sigma^2$ | 50% |
| $-0.5$ | $0.25\sigma^2$ | 25% |
| $-1$ | $0$ | 0% |

**Why mention zero mean?** For any error $D$, its **mean squared error** is $E[D^2]$. Rearranging $\operatorname{Var}(D)=E[D^2]-(E[D])^2$ gives

$$
E[D^2]=\operatorname{Var}(D)+(E[D])^2.
$$

The variance calculation itself needs no zero-mean assumption. Zero means let us read the table as a comparison of mean squared errors. A shared tendency to overpredict can survive averaging even if the variance decreases.

<!-- page -->

### 5.10 Match the divisors in a sample correlation

For the observed pairs, suppose we use the same positive divisor $D$ in each covariance and variance. We might choose $D=n$ or, for $n\ge2$, $D=n-1$. For two nonconstant columns,

$$
\begin{aligned}
\frac{S_{xy}/D}{\sqrt{S_{xx}/D}\sqrt{S_{yy}/D}}
&=\frac{S_{xy}/D}{\sqrt{S_{xx}S_{yy}/D^2}}\\
&=\frac{S_{xy}/D}{\sqrt{S_{xx}S_{yy}}/D}\\
&=\frac{S_{xy}}{D}\frac{D}{\sqrt{S_{xx}S_{yy}}}\\
&=\frac{S_{xy}}{\sqrt{S_{xx}S_{yy}}}=r.
\end{aligned}
$$

The square root of $D^2$ is $D$ because the divisor is positive. This is why the correlation is exactly the same for either consistent choice.

### A diagnostic for incorrect code

For the four files, $S_{xx}=S_{yy}=5$ and $S_{xy}=4$. With divisor four the covariance is one and the SD product is $5/4$. With divisor three the covariance is $4/3$ and the SD product is $5/3$.

| Covariance | SD product | Quotient |
|--:|--:|--:|
| $4/4$ | $5/4$ | $4/5=0.8$ |
| $4/3$ | $5/3$ | $4/5=0.8$ |
| $4/3$ | $5/4$ | $16/15\approx1.067$ |

The third calculation mixes two definitions. Its result exceeds one, which the bound in Section 5.6 forbids. For a smaller true correlation the same mistake might stay inside the allowed interval and be harder to detect.

**Why the bound applies to data.** Give each row probability $1/n$. The first quotient is the population correlation of that finite distribution. The derivation above shows that $r$ equals it. Thus $-1\le r\le1$ for any paired data with variation in both columns.

<!-- page -->

### 5.11 Why estimating the means costs one divisor unit

Suppose we repeatedly draw samples of size $n\ge2$ from the same population. The pairs $(X_i,Y_i)$ are independent across rows and have the same joint distribution. Within a row, the covariance is $\sigma_{XY}$. We want a rule whose average over repeated samples equals $\sigma_{XY}$. Such a rule is called an **unbiased estimator**.

Before we draw a sample, its entries and means are random, so write them with capital letters. In this derivation $S_{xy}$ is also random. Define the deviations from the true population means by

$$
U_i=X_i-\mu_X,\qquad V_i=Y_i-\mu_Y.
$$

These have mean zero and $E[U_iV_i]=\sigma_{XY}$. Let $\bar U=(\sum_i U_i)/n$ and define $\bar V$ similarly. Averaging the deviations gives $\bar U=\bar X-\mu_X$, so

$$
U_i-\bar U=(X_i-\mu_X)-(\bar X-\mu_X)=X_i-\bar X.
$$

The same relation holds for the other column. We can now rewrite the sum centered at the sample means.

$$
\begin{aligned}
S_{xy}
&=\sum_{i=1}^n(U_i-\bar U)(V_i-\bar V)\\
&=\sum_i U_iV_i-\bar V\sum_i U_i-\bar U\sum_i V_i
+\sum_i\bar U\bar V\\
&=\sum_i U_iV_i-\bar V(n\bar U)-\bar U(n\bar V)
+n\bar U\bar V\\
&=\sum_i U_iV_i-n\bar U\bar V.
\end{aligned}
$$

There are $n$ products centered at the true means in the first term. Each has expectation $\sigma_{XY}$. Taking expectations gives

$$
E[S_{xy}]=n\sigma_{XY}-nE[\bar U\bar V].
$$

It remains to find the average value of the adjustment. The two sample means share the same rows. Assuming they are independent would discard the very dependence we are trying to measure.

<!-- page -->

### 5.12 Separate matching and different rows

Expand the product of the averages by choosing one row $i$ for $U$ and one row $j$ for $V$. There are $n^2$ terms.

$$
\begin{aligned}
E[\bar U\bar V]
&=E\!\left[\left(\frac1n\sum_i U_i\right)
             \left(\frac1n\sum_j V_j\right)\right]\\
&=\frac1{n^2}\sum_{i=1}^n\sum_{j=1}^n E[U_iV_j].
\end{aligned}
$$

For $n=3$ the nine expected products have this arrangement.

| | $V_1$ | $V_2$ | $V_3$ |
|:--|--:|--:|--:|
| $U_1$ | $\sigma_{XY}$ | 0 | 0 |
| $U_2$ | 0 | $\sigma_{XY}$ | 0 |
| $U_3$ | 0 | 0 | $\sigma_{XY}$ |

**Matching indices.** For $i=j$, both measurements came from the same row. Each of the $n$ such terms contributes $\sigma_{XY}$.

**Different indices.** For $i\ne j$, the rows were sampled independently. Each of the $n^2-n$ such terms gives $E[U_i]E[V_j]=0(0)=0$. It follows that

$$
E[\bar U\bar V]=\frac{n\sigma_{XY}+(n^2-n)0}{n^2}
=\frac{\sigma_{XY}}n.
$$

Substitute into the expression from the previous page and divide by each proposed divisor.

$$
\begin{aligned}
E[S_{xy}]&=n\sigma_{XY}-n\frac{\sigma_{XY}}n=(n-1)\sigma_{XY},\\
E[C_n]&=\frac{n-1}{n}\sigma_{XY},\\
E[s_{XY}]&=\frac{n-1}{n-1}\sigma_{XY}=\sigma_{XY}.
\end{aligned}
$$

This proves the $n-1$ correction for estimating population covariance under the stated sampling model. Setting $Y_i=X_i$ gives the corresponding result for sample variance. The proof makes no claim that the nonlinear ratio $r$ is unbiased for $\rho$, or that the correction removes dependence between repeated measurements of one subject.

<!-- page -->

### 5.13 Pooling groups changes the center

**Pooling** means combining the records from several groups. In our opening example the groups are flower species. To understand how a sign can reverse, we will separate each global deviation into a part measured within the group and a part due to the group's position.

Split $n$ records into nonempty groups. Each record belongs to exactly one group. Let $g$ be a group label, $n_g$ its size and $w_g=n_g/n$ its share of all records. Write $\bar x_g,\bar y_g$ for its means and $\bar x,\bar y$ for the overall means. Define the group offsets

$$
d_g=\bar x_g-\bar x,\qquad e_g=\bar y_g-\bar y.
$$

**Step 1. Insert the group means.** For record $i$ in group $g$, add and subtract its group mean in each column. Call the within-group deviations $u_i=x_i-\bar x_g$ and $v_i=y_i-\bar y_g$.

$$
\begin{aligned}
x_i-\bar x&=(x_i-\bar x_g)+(\bar x_g-\bar x)=u_i+d_g,\\
y_i-\bar y&=(y_i-\bar y_g)+(\bar y_g-\bar y)=v_i+e_g.
\end{aligned}
$$

**Step 2. Expand one centered product.**

$$
\begin{aligned}
(x_i-\bar x)(y_i-\bar y)
&=(u_i+d_g)(v_i+e_g)\\
&=u_iv_i+u_i e_g+d_gv_i+d_ge_g.
\end{aligned}
$$

**Step 3. Add over one group.** Write $\sum_{i\in g}$ for the sum over rows in group $g$. The offsets $d_g,e_g$ stay fixed throughout that group. By Section 2.1, $\sum_{i\in g}u_i=\sum_{i\in g}v_i=0$. Therefore

$$
\begin{aligned}
&\sum_{i\in g}(x_i-\bar x)(y_i-\bar y)\\
&\quad=\sum_{i\in g}u_iv_i+e_g\sum_{i\in g}u_i
+d_g\sum_{i\in g}v_i+n_gd_ge_g\\
&\quad=\sum_{i\in g}u_iv_i+n_gd_ge_g.
\end{aligned}
$$

The two mixed terms vanish on summation even though they can be large for individual records.

<!-- page -->

### 5.14 Put the groups back together

**Step 4. Recognize the group covariance.** In this calculation we describe the records themselves. Use divisor $n_g$ for each group and call the result $C_g$.

$$
C_g=\frac{1}{n_g}\sum_{i\in g}u_iv_i
\quad\Longrightarrow\quad \sum_{i\in g}u_iv_i=n_gC_g.
$$

**Step 5. Add all the group sums and divide by the total size.** Substitute $n_gC_g$ into the final line of Section 5.13.

$$
\begin{aligned}
C_n&=\frac1n\sum_g\sum_{i\in g}(x_i-\bar x)(y_i-\bar y)\\
&=\frac1n\sum_g(n_gC_g+n_gd_ge_g)\\
&=\sum_g\frac{n_g}{n}C_g+\sum_g\frac{n_g}{n}d_ge_g\\
&=\underbrace{\sum_g w_g C_g}_{W}
+\underbrace{\sum_g w_g d_ge_g}_{B}.
\end{aligned}
$$

The **within-group contribution** $W$ is a weighted average of group covariances. The **between-group contribution** $B$ measures how the group means vary together. To see why the overall mean is the correct center for those group means, add up all the values of $x$ one group at a time.

$$
\bar x=\frac1n\sum_g\sum_{i\in g}x_i
=\frac1n\sum_g n_g\bar x_g=\sum_g w_g\bar x_g.
$$

The same argument yields $\bar y=\sum_g w_g\bar y_g$. Thus $B$ is the covariance of the group centers, giving each center its group's share of the observations. The identity $C_n=W+B$ is the finite-data version of the **law of total covariance**.

If every $C_g$ is positive, then $W>0$. A negative $B$ with $|B|>W$ still makes the overall covariance negative. This reversal of association on combining groups is one form of **Simpson's paradox**. Both calculations are correct for their own comparison. The question determines whether comparing within groups or across the entire collection is more useful.

<!-- page -->

### 5.15 A different question about order

Suppose two scoring systems use different scales. We may care whether they put the same items near the top even if one system spreads its highest scores much farther apart. A **rank** is a position in sorted order. We give the smallest value rank one, the next smallest rank two and so on.

A **tie** occurs when two or more values are equal. Equal values share the average of the positions they occupy. For the four values $10,5,5,1$, the sorted values are $1,5,5,10$. The two fives occupy positions 2 and 3, so each receives rank $(2+3)/2=2.5$. Putting those ranks back into the **original row order** gives $4,2.5,2.5,1$.

**Spearman rank correlation** $r_s$ is the Pearson correlation of the two rank columns. Let $R_i$ be the rank of $x_i$ and $T_i$ the rank of $y_i$. With $\bar R$ and $\bar T$ their means, the calculation is

$$
r_s=\frac{\sum_i(R_i-\bar R)(T_i-\bar T)}
{\sqrt{\left[\sum_i(R_i-\bar R)^2\right]
       \left[\sum_i(T_i-\bar T)^2\right]}}.
$$

The earlier Pearson bounds still apply because we use the same calculation on new numbers. A column of identical values has identical ranks and gives an undefined correlation.

### Why order can survive a curved transformation

A function is **strictly increasing** if larger inputs always give larger outputs. It preserves every ordering and every tie. A strictly increasing change to either column leaves its ranks unchanged, so the numerator and denominator above stay unchanged too.

For example, the scores $1,2,3,4$ and $1,4,9,16$ have identical ranks. Their Spearman correlation is one, even though the points lie on a curve and their Pearson correlation is below one.

Rank correlation can capture a consistent rising or falling order. It can still miss patterns that reverse direction, such as the square function over both negative and positive inputs. Neither coefficient replaces a plot of the paired observations.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Audit the four processing times

An engineer sees a reported correlation of $0.8$ between file size and run time. Check the value, then express the time in milliseconds. We use all four files with equal weight.

**Step 1. Center the readings.** Section 2 gave $\bar x=2.5$ MB and $\bar y=2.5$ seconds. Write $u=x-2.5$ and $v=y-2.5$ for the deviations in each row.

| $x$ | $y$ | $u$ | $v$ | $u^2$ | $v^2$ | $uv$ |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 1 | $-1.5$ | $-1.5$ | 2.25 | 2.25 | 2.25 |
| 2 | 3 | $-0.5$ | 0.5 | 0.25 | 0.25 | $-0.25$ |
| 3 | 2 | 0.5 | $-0.5$ | 0.25 | 0.25 | $-0.25$ |
| 4 | 4 | 1.5 | 1.5 | 2.25 | 2.25 | 2.25 |
| Sum | | 0 | 0 | 5 | 5 | 4 |

**Step 2. Calculate the two measures.**

$$
\begin{aligned}
C_4&=\frac{S_{xy}}4=\frac44=1\ \text{MB}\cdot\text{s},\\
r&=\frac{4}{\sqrt{5(5)}}=\frac4{\sqrt{25}}=\frac45=0.8.
\end{aligned}
$$

**Step 3. Change units.** Let $t=1000y$ be time in milliseconds. The new mean is 2,500 milliseconds. Each time deviation becomes $1000v$, so the cross-product sum becomes $1000(4)=4{,}000$. The time sum of squares becomes $1000^2(5)=5{,}000{,}000$.

$$
\begin{aligned}
C_4^{\text{new}}&=\frac{4{,}000}4=1{,}000\ \text{MB}\cdot\text{ms},\\
r_{\text{new}}&=\frac{4{,}000}{\sqrt{5(5{,}000{,}000)}}
=\frac{4{,}000}{5{,}000}=0.8.
\end{aligned}
$$

The correlation agrees with the report in either unit. Four files are enough to verify the arithmetic. Whether they represent the next thousand files is a separate question.

<!-- page -->

### Example 2 · Easy · One more point changes the result

Consider the middle pairing in Figure 2. We observe $(1,2),(2,4),(3,1),(4,3)$. Then a fifth file arrives with measurements $(20,20)$. How much can that one record change the correlation?

**Step 1. Check the original pairing.** Both means are 2.5. The two sums of squares are five as before. The centered product sum is

$$
\begin{aligned}
S_{xy}
&=(-1.5)(-0.5)+(-0.5)(1.5)\\
&\quad +(0.5)(-1.5)+(1.5)(0.5)\\
&=0.75-0.75-0.75+0.75=0.
\end{aligned}
$$

The original correlation is $0/\sqrt{5(5)}=0$.

**Step 2. Recompute both centers.** In each column the old sum is ten. With the new pair the sum is $10+20=30$, so the new mean is $30/5=6$. This changes every row's contribution.

| $x$ | $y$ | $x-6$ | $y-6$ | $(x-6)^2$ | $(y-6)^2$ | Product |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 2 | $-5$ | $-4$ | 25 | 16 | 20 |
| 2 | 4 | $-4$ | $-2$ | 16 | 4 | 8 |
| 3 | 1 | $-3$ | $-5$ | 9 | 25 | 15 |
| 4 | 3 | $-2$ | $-3$ | 4 | 9 | 6 |
| 20 | 20 | 14 | 14 | 196 | 196 | 196 |
| Sum | | 0 | 0 | 250 | 250 | 245 |

**Step 3. Calculate the new coefficient.**

$$
r=\frac{245}{\sqrt{250(250)}}=\frac{245}{250}=0.98.
$$

An **outlier** is a record unusually far from the rest. This outlier supplies $196/245=80\%$ of the new product sum. Check its units, its source and whether such files belong in the intended workload. If the record is genuine, report how much the result depends on it. Deleting a valid record solely because it changes the answer would hide information.

<!-- page -->

### Example 3 · Medium · Count two kinds of error

Two programs label the same pictures. Exactly 20% of the time program A is wrong, 30% of the time B is wrong, and 12% of the time both are wrong. These probabilities are hypothetical. How much do the mistakes overlap compared with independent errors?

**Step 1. Define two indicators.** An **indicator** is one when an event occurs and zero otherwise. Let $X$ indicate an error by A and $Y$ an error by B. Start at the cell $P(X=1,Y=1)=0.12$. Subtract it from each error probability to fill the neighboring cells.

$$
\begin{aligned}
P(X=1,Y=0)&=0.20-0.12=0.08,\\
P(X=0,Y=1)&=0.30-0.12=0.18,\\
P(X=0,Y=0)&=1-0.08-0.18-0.12=0.62.
\end{aligned}
$$

**Step 2. Use the zero-or-one property.** The average of each indicator is the probability of one. Squaring an indicator leaves it unchanged. Its product with another indicator is one only when both are one. Therefore

$$
\begin{aligned}
E[X]&=0.20,\qquad E[Y]=0.30,\qquad E[XY]=0.12,\\
\operatorname{Cov}(X,Y)&=0.12-0.20(0.30)=0.06,\\
\operatorname{Var}(X)&=0.20-0.20^2=0.16,\\
\operatorname{Var}(Y)&=0.30-0.30^2=0.21.
\end{aligned}
$$

**Step 3. Scale and interpret.**

$$
\rho=\frac{0.06}{\sqrt{0.16(0.21)}}
=\frac{0.06}{\sqrt{0.0336}}\approx0.3273.
$$

The chance of both programs failing is $0.12$, twice the $0.06$ expected under independence. Among A's errors, B is wrong with probability $0.12/0.20=0.60$, compared with B's overall error rate of 0.30. If we rely on B to catch A's mistakes, that conditional probability directly addresses the risk.

<!-- page -->

### Example 4 · Medium · Should two forecasts be averaged?

Two programs predict tomorrow's number of deliveries. Their errors $X$ and $Y$ both have mean zero. The error SDs are two and four deliveries, respectively, and the error correlation is $0.5$. Is a simple average better than the first program alone in mean squared error?

**Step 1. Recover the covariance.** Multiply correlation by the two SDs.

$$
\operatorname{Cov}(X,Y)=\rho\sigma_X\sigma_Y=0.5(2)(4)=4.
$$

**Step 2. Find the variance of the average.** The SDs differ, so we need the general formula from Section 5.8. Substituting $a=b=1/2$ gives

$$
\begin{aligned}
\operatorname{Var}\!\left(\frac{X+Y}2\right)
&=\frac14(2^2)+\frac14(4^2)+2\left(\frac12\right)\left(\frac12\right)4\\
&=1+4+2=7.
\end{aligned}
$$

Both errors have mean zero, so their average has mean $(0+0)/2=0$. Its mean squared error is $7$ deliveries$^2$. The first program alone has mean squared error $2^2=4$ deliveries$^2$. The average is worse for this comparison.

**Step 3. Find when the decision would change.** Keep the SDs fixed and allow the correlation to vary. The covariance becomes $2(4)\rho=8\rho$. Thus

$$
\begin{aligned}
\operatorname{Var}\!\left(\frac{X+Y}2\right)
&=\frac{4+16+2(8\rho)}4\\
&=\frac{20+16\rho}4=5+4\rho.
\end{aligned}
$$

To beat the first program, we need $5+4\rho<4$. Subtract five to get $4\rho<-1$, then divide by four to obtain $\rho<-1/4$.

> **Decision.** Between the two choices offered, keep the first program. At correlation $-0.25$ the choices would tie. An equal average helps here only when the two errors move in sufficiently opposite directions. Other weights would require their own comparison.

<!-- page -->

### Example 5 · Medium · Compare score order with score spacing

Two systems give four search results the following scores. Higher scores are better. Do the systems agree more closely in their ordering or in their straight-line relationship?

| Item | Score $x$ | Score $y$ | Rank $R$ of $x$ | Rank $T$ of $y$ |
|:--|--:|--:|--:|--:|
| A | 1 | 1 | 1 | 1 |
| B | 2 | 3 | 2 | 2.5 |
| C | 3 | 3 | 3 | 2.5 |
| D | 4 | 10 | 4 | 4 |

**Step 1. Calculate Pearson correlation of the scores.** The two means are $10/4=2.5$ and $17/4=4.25$. The deviations of $y$ are $-3.25,-1.25,-1.25,5.75$. For $x$ we have the same deviations as in Example 1.

$$
\begin{aligned}
S_{xx}&=5,\\
S_{yy}&=3.25^2+1.25^2+1.25^2+5.75^2\\
&=10.5625+1.5625+1.5625+33.0625=46.75,\\
S_{xy}&=(-1.5)(-3.25)+(-0.5)(-1.25)\\
&\quad+(0.5)(-1.25)+(1.5)(5.75)\\
&=4.875+0.625-0.625+8.625=13.5,\\
r&=13.5/\sqrt{5(46.75)}\approx0.8830.
\end{aligned}
$$

**Step 2. Calculate Pearson correlation of the ranks.** B and C tie in the second system, so each takes the average of positions two and three. Both rank means are 2.5. The deviations of $T$ are $-1.5,0,0,1.5$.

$$
\begin{aligned}
S_{RR}&=5,\qquad S_{TT}=2.25+0+0+2.25=4.5,\\
S_{RT}&=(-1.5)(-1.5)+0+0+(1.5)(1.5)=4.5,\\
r_s&=4.5/\sqrt{5(4.5)}\approx0.9487.
\end{aligned}
$$

The rank coefficient is closer to one. Both systems put D first when showing the best results, but only one distinguishes B from C. The large score jump from 3 to 10 affects the raw Pearson calculation more than the ranks.

<!-- page -->

### Example 6 · Hard · Start and finish times of a video clip

Return to Chapter 10. The start $X$ and finish $Y$ in seconds have joint density two on $0<x<y<1$ and zero elsewhere. Compute the correlation. First recall the power rule for an integral. For positive integers $k$, an antiderivative of $t^k$ is $t^{k+1}/(k+1)$, so

$$
\int_0^1 t^k\,dt=\left[\frac{t^{k+1}}{k+1}\right]_0^1
=\frac{1^{k+1}-0^{k+1}}{k+1}=\frac1{k+1}.
$$

**Step 1. Find the marginal moments.** At fixed $x$, integrating the constant height two over $x<y<1$ gives $f_X(x)=2(1-x)$. At fixed $y$, integrating over $0<x<y$ gives $f_Y(y)=2y$. Thus

$$
\begin{aligned}
E[X]&=\int_0^1(2x-2x^2)\,dx=1-\frac23=\frac13,\\
E[Y]&=\int_0^1 2y^2\,dy=\frac23,\\
E[X^2]&=\int_0^1(2x^2-2x^3)\,dx=\frac23-\frac12=\frac16,\\
E[Y^2]&=\int_0^1 2y^3\,dy=\frac12.
\end{aligned}
$$

Subtracting the squared means gives $\sigma_X^2=1/6-1/9=1/18$ and $\sigma_Y^2=1/2-4/9=1/18$.

**Step 2. Average the product over the allowed triangle.** Hold $x$ fixed while integrating over $y$. The brackets mean upper value minus lower value.

$$
\begin{aligned}
E[XY]&=\int_0^1\left[\int_x^1 2xy\,dy\right]dx
=\int_0^1 x\left[y^2\right]_x^1\,dx\\
&=\int_0^1(x-x^3)\,dx=\frac12-\frac14=\frac14.
\end{aligned}
$$

**Step 3. Center and scale.** The covariance is $1/4-(1/3)(2/3)=9/36-8/36=1/36$ square seconds. The SD product is $\sqrt{(1/18)(1/18)}=1/18$. Hence $\rho=(1/36)/(1/18)=1/2$. A late start restricts the finish to later times, giving a positive relationship.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Compute from centered products in NumPy

Run the blocks in order or use the companion script. The terminal command `python -m pip install numpy scipy scikit-learn` installs the packages. The reported run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

The function below accepts two columns in matching order. It returns covariance and Pearson correlation. We calculate each centered sum explicitly. The option `ddof` specifies how much to subtract from $n$ in the covariance divisor.

```python
import numpy as np

def pair_stats(x, y, ddof=0):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Supply two matched columns")
    if ddof not in (0, 1) or len(x) <= ddof:
        raise ValueError("Check the divisor")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Use finite paired observations")
    u = x - x.mean()
    v = y - y.mean()
    xx = (u * u).sum()
    yy = (v * v).sum()
    xy = (u * v).sum()
    cov = xy / (len(x) - ddof)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0, np.nan
    return cov, xy / (np.sqrt(xx) * np.sqrt(yy))

size = np.array([1, 2, 3, 4])
time = np.array([1, 3, 2, 4])
print(pair_stats(size, time))
print(pair_stats(size, time, ddof=1))
print(pair_stats(size, [5, 5, 5, 5]))
```

The function `asarray` converts each column to an array of decimal-valued numbers. The attribute `ndim` counts its dimensions and `shape` records their sizes. We require two one-dimensional arrays of equal length. The `isfinite` checks reject missing or infinite values.

The function `ptp` subtracts the smallest value from the largest. A zero range identifies a constant column. We return zero covariance and `np.nan` for its undefined correlation.

The first two calls give covariances 1 and $4/3$, each with $r\approx0.8$. The third gives zero covariance and an undefined correlation.

<!-- page -->

### 7.2 Change a pairing, an observation and a unit

Keep the original sizes. Run the three pairings from Figure 2, then add the unusual observation from Example 2. The slice `time[::-1]` reads the array backward. The function `np.append` returns a new array with the extra value at the end.

```python
middle = np.array([2, 4, 1, 3])
for times in [time, middle, time[::-1]]:
    print("Pairing", pair_stats(size, times))

print("Extra file", pair_stats(np.append(size, 20),
                               np.append(middle, 20)))
print("Milliseconds", pair_stats(size, 1000 * time))
print("Reversed", pair_stats(size, 10 - time))

big_x = size + 1e9
big_y = time + 1e9
raw = (big_x * big_y).mean() - big_x.mean() * big_y.mean()
print("Subtract first", pair_stats(big_x, big_y))
print("Subtract last", raw)
```

The last two ordinary transformations convert seconds to milliseconds and replace time by the seconds left in a ten-second allowance.

| Data | $C_n$ | $r$ |
|:--|--:|--:|
| Original pairs | 1 | 0.80 |
| Middle pairing | 0 | 0 |
| Reversed times | $-1$ | $-0.80$ |
| Middle pairing with $(20,20)$ added | 49 | 0.98 |
| Original times in milliseconds | 1,000 | 0.80 |
| Seconds remaining | $-1$ | $-0.80$ |

### A numerical trap

The notation `1e9` means $10^9$, or one billion. Adding this constant to both columns must preserve their covariance. Centering first returned 1, as expected. Multiplying the large values first and subtracting the product of the means last returned **0** on this run.

Computers store a limited number of significant digits in a floating-point number. Near $10^{18}$, two numbers just one unit apart can round to the same stored value. Their subtraction can then erase the entire covariance. This loss of accuracy is called **cancellation**.

The algebraic identity remains exact. For these inputs, centering first lets us multiply deviations of size 0.5 or 1.5, where the relevant detail is easy to represent. If a file has already rounded away the original differences, later centering cannot recover them.

<!-- page -->

### 7.3 Test the $n-1$ correction

Treat the four original files as our entire population. We know the population covariance is one. Draw 200,000 samples of four files each, **with replacement**, so the same file can appear several times in one sample. A **seed** is the starting number for a repeatable stream of simulated draws.

```python
rng = np.random.default_rng(1111)
trials = 200_000
index = rng.integers(0, 4, size=(trials, 4))
xs = size[index]
ys = time[index]
print("First sample", index[0], xs[0], ys[0])

def center_rows(values):
    means = values.mean(axis=1, keepdims=True)
    return values - means

products = center_rows(xs) * center_rows(ys)
sums = products.sum(axis=1)
print("Mean with n", (sums / 4).mean())
print("Mean with n - 1", (sums / 3).mean())
```

The generator's `integers(0, 4, ...)` chooses indices 0 through 3. The array `index` has one row per sample and four columns per row. The first row was $[3,3,3,2]$. Reading **both** columns with these indices gave sizes $[4,4,4,3]$ and times $[4,4,4,2]$.

In `center_rows`, `axis=1` averages across columns, giving each sample its own mean. The option `keepdims=True` keeps a one-column array of means. NumPy automatically repeats the correct mean across the four entries of its row when subtracting. This rule for matching array sizes is called **broadcasting**.

Each entry of `sums` is now a centered product sum for one sample. Dividing the same array two ways isolates the effect of the divisor.

| Estimate | Expected over repeated samples | Observed average |
|:--|--:|--:|
| Divide by 4 | $(4-1)(1)/4=0.75$ | 0.75014 |
| Divide by 3 | $(4-1)(1)/3=1$ | 1.00019 |

An individual sample can give a very different result. In particular, drawing the same file four times gives zero covariance with either divisor. The expectation in Section 5.12 concerns the average over all possible samples, including those constant samples.

<!-- page -->

### 7.4 Check independence and the square pattern

First reproduce Figure 3 exactly. The expression `np.arange(-2, 3)` gives five integers, from $-2$ through 2. Repeating each integer five times creates the first coordinate of the grid. Repeating the entire list five times creates the second coordinate.

```python
grid = np.arange(-2, 3)
x_grid = np.repeat(grid, 5)
y_grid = np.tile(grid, 5)
print("Grid", pair_stats(x_grid, y_grid))
print("Curve", pair_stats(grid, grid**2))

x = rng.integers(-2, 3, size=trials)
y = x**2
print("Sampled curve", pair_stats(x, y))
print("Zero overall", (y == 0).mean())
print("Zero given x=0", (y[x == 0] == 0).mean())
print("Squared feature", pair_stats(x**2, y))
```

In the grid, `x_grid` begins with five copies of $-2$ while `y_grid` runs through every possible value. All 25 pairs appear exactly once. In the second calculation we use just five pairs, with the second coordinate equal to the square of the first. The operator `**2` squares every entry.

Both exact calculations returned zero covariance and zero correlation. The joint distributions are different. We can reveal that difference by asking about one particular output.

**Simulated curve.** We generated 200,000 inputs, then computed their squares. Its covariance was about $-0.0000544$ and its correlation about $-0.0000230$. The random sample has slightly unequal counts at opposite inputs, so the cancellation is imperfect.

**Conditional check.** The expression `y[x == 0]` keeps only entries where the input was zero. Comparisons produce true or false values, whose mean is the fraction true. Overall, a fraction 0.200855 of the outputs were zero. Among inputs equal to zero the fraction was 1. Independence would require equal probabilities.

**Try a different feature.** The last line compares $X^2$ directly with $Y$. It gives correlation one, because the two columns are now identical and nonconstant. This change of feature exposes the rule that the original Pearson coefficient missed.

<!-- page -->

### 7.5 Generate a discrete pair and a continuous pair

To reproduce the two error indicators, divide the unit interval into four parts. A uniform draw lands in each interval with probability equal to its length. Use one draw per image to decide **both** indicators.

| Draw interval | A wrong? | B wrong? | Length |
|:--|:--|:--|--:|
| $[0,0.12)$ | Yes | Yes | 0.12 |
| $[0.12,0.20)$ | Yes | No | 0.08 |
| $[0.20,0.38)$ | No | Yes | 0.18 |
| $[0.38,1)$ | No | No | 0.62 |

```python
draw = rng.random(trials)
wrong_a = draw < 0.20
wrong_b = (draw < 0.12) | ((0.20 <= draw) & (draw < 0.38))
print("Both wrong", (wrong_a & wrong_b).mean())
print("B given A", wrong_b[wrong_a].mean())
print("Error indicators", pair_stats(wrong_a, wrong_b))

u = rng.random(trials)
v = rng.random(trials)
start = np.minimum(u, v)
finish = np.maximum(u, v)
print("Clip times", pair_stats(start, finish))
```

For NumPy comparisons, `&` means both conditions and `|` means either or both. Each comparison needs its own parentheses. Among A's errors we observed a B error fraction of about 0.59690. The hand calculation gave 0.60.

For a video clip, the earlier of two independent marks becomes the start and the later one becomes the finish. Chapter 10 showed that sorting in this way gives density two on the allowed triangle. Each small region above the diagonal receives its own probability plus the probability of its mirror image below the diagonal.

| Quantity | Theory | Simulation |
|:--|--:|--:|
| Both programs wrong | 0.12000 | 0.11926 |
| Error covariance | 0.06000 | 0.05923 |
| Error correlation | 0.32733 | 0.32310 |
| Clip covariance in square seconds | 0.02778 | 0.02779 |
| Clip correlation | 0.50000 | 0.50012 |

Separate independent draws for A and B with error rates 0.20 and 0.30 would produce joint error probability $0.20(0.30)=0.06$. That would discard the overlap specified in Example 3.

<!-- page -->

### 7.6 Construct errors with a chosen correlation

For Example 4 we want mean-zero errors with SDs two and four and correlation 0.5. We can build that pair from two independent random signs $A,B$. Each sign is equally likely to be $-1$ or $1$, so its mean is $(-1+1)/2=0$ and its variance is $(1+1)/2-0^2=1$.

**Step 1. Include a shared source of variation.** Set $X=2A$. For the second error, try $Y=4(qA+cB)$ with $-1\le q\le1$. Here $q$ controls the shared term and $c$ controls the separate term. Both errors have mean zero by linearity.

**Step 2. Choose $c$ to keep the variance correct.** The covariance of the independent signs is zero. Use Section 5.8 to calculate

$$
\begin{aligned}
\operatorname{Var}(X)&=2^2(1)=4,\\
\operatorname{Var}(Y)&=4^2\left(q^2(1)+2qc(0)+c^2(1)\right)\\
&=16(q^2+c^2).
\end{aligned}
$$

We need $q^2+c^2=1$, so $c^2=1-q^2$. Choose $c=\sqrt{1-q^2}$. This is a real number because $q^2\le1$.

**Step 3. Verify the correlation.** The means are zero. Since $E[A^2]=1$ and $E[AB]=E[A]E[B]=0$,

$$
\begin{aligned}
\operatorname{Cov}(X,Y)&=E[XY]=E[2A\cdot4(qA+cB)]\\
&=8qE[A^2]+8cE[AB]\\
&=8q(1)+8c(0)=8q,\\
\operatorname{Corr}(X,Y)&=\frac{8q}{2(4)}=q.
\end{aligned}
$$

We can now set $q=0.5$ and compare the simulation with the hand calculation. This construction has only four possible sign pairs. Many different distributions share these same means, variances and correlation. Here we need just one model satisfying the requested summaries.

<!-- page -->

### 7.7 Simulate two forecasts and their average

The function `signs` turns a uniform choice of zero or one into a uniform choice of $-1$ or $1$. It multiplies by two and subtracts one. We draw two independent arrays and reuse the first one in both errors. The code calls our chosen value of $q$ by the name `rho`.

```python
def signs(n):
    return 2 * rng.integers(0, 2, size=n) - 1

a = signs(trials)
b = signs(trials)
rho = 0.5
error1 = 2 * a
error2 = 4 * (rho * a + np.sqrt(1 - rho**2) * b)
average = (error1 + error2) / 2
print("Forecast errors", pair_stats(error1, error2))
for values in [error1, error2, average]:
    print("Mean squared error", (values**2).mean())
```

Here $c=\sqrt{1-0.5^2}=\sqrt{0.75}\approx0.8660$. If one draw gives $A=1,B=-1$, the resulting errors are

$$
X=2,\qquad Y=4(0.5-0.8660)\approx-1.464.
$$

Averaging these particular predictions gives an error of about $(2-1.464)/2=0.268$. On other cases the errors may point in the same direction. The simulated means below include every draw.

| Quantity | Theory | Simulation |
|:--|--:|--:|
| Error covariance | 4 | 3.98878 |
| Error correlation | 0.5 | 0.49895 |
| First model mean squared error | 4 | 4.00000 |
| Second model mean squared error | 16 | 15.97755 |
| Average model mean squared error | 7 | 6.98878 |

The first model's squared error is always four because its only possible errors are $-2$ and 2. This is why the simulated value matches exactly. For the other model and for the average, squared errors vary between draws.

> **Try a change.** Keep the same $A,B$ arrays and change `rho` to $-0.5$. Example 4 predicts a mean squared error of $5+4(-0.5)=3$ for the average. The two individual error variances should remain four and sixteen.

<!-- page -->

### 7.8 Compute ranks without a ranking library

For each value, count the entries strictly below it and the entries equal to it. If $b$ entries are below and $t$ are tied, the tied positions run from $b+1$ through $b+t$. Consecutive positions are symmetric around their midpoint, so their average is the midpoint $(b+1+b+t)/2$.

```python
def ranks(values):
    values = np.asarray(values)
    result = np.empty(len(values))
    for i, value in enumerate(values):
        below = (values < value).sum()
        tied = (values == value).sum()
        first = below + 1
        last = below + tied
        result[i] = (first + last) / 2
    return result

score_a = np.array([1, 2, 3, 4])
score_b = np.array([1, 3, 3, 10])
rank_a = ranks(score_a)
rank_b = ranks(score_b)
print("Ranks", rank_a, rank_b)
pearson = pair_stats(score_a, score_b)[1]
spearman = pair_stats(rank_a, rank_b)[1]
print("Coefficients", pearson, spearman)
```

The function expects a one-dimensional list of finite scores. The call `enumerate` supplies each original index and its value. The loop writes the rank back at that index so the two columns remain paired. For a score of three in the second column, one score is lower and two are tied. Its positions are two through three, so the assigned rank is 2.5.

| Quantity | Result |
|:--|:--|
| First rank column | $1,\ 2,\ 3,\ 4$ |
| Second rank column | $1,\ 2.5,\ 2.5,\ 4$ |
| Pearson correlation of scores | 0.882994 |
| Spearman correlation of scores | 0.948683 |

The index `[1]` selects the second number returned by `pair_stats`. We use it once on the scores themselves and once on the ranks.

This short rank calculation compares each entry with the entire list twice, so doubling the list length roughly quadruples the work. A library routine that sorts the values is preferable for large datasets.

<!-- page -->

### 7.9 Library version · NumPy covariance tables

NumPy's `cov` returns a covariance matrix. The option `ddof=0` divides by $n$. The option `ddof=1` divides by $n-1$, which is the usual default for `np.cov`. NumPy's `corrcoef` returns a correlation matrix. Compare these results with the original file calculations.

```python
print("Covariance, n")
print(np.cov(size, time, ddof=0))
print("Covariance, n - 1")
print(np.cov(size, time, ddof=1))
print("Correlation")
print(np.corrcoef(size, time))

files = np.column_stack([size, time])
from_columns = np.cov(files, rowvar=False, ddof=0)
np.testing.assert_allclose(from_columns,
                           np.cov(size, time, ddof=0))
for adjustment in [0, 1]:
    c, r = pair_stats(size, time, ddof=adjustment)
    table = np.cov(size, time, ddof=adjustment)
    np.testing.assert_allclose(c, table[0, 1])
    ref_r = np.corrcoef(size, time)[0, 1]
    np.testing.assert_allclose(r, ref_r)
```

The three tables, in order, are

$$
\begin{pmatrix}1.25&1\\1&1.25\end{pmatrix},
\qquad
\begin{pmatrix}5/3&4/3\\4/3&5/3\end{pmatrix},
\qquad
\begin{pmatrix}1&0.8\\0.8&1\end{pmatrix}.
$$

Python numbers the rows and columns starting at zero. The position `[0, 1]` is the top-right cell. It compares size with time. The position `[0, 0]` instead compares size with itself.

**Watch the orientation.** The call `column_stack` puts file size and time in two columns. There are now four rows and two columns. NumPy's covariance function normally expects each variable along a separate row, so `rowvar=False` tells it to read the columns as variables. Omitting this option for `files` would produce a four-by-four table comparing rows.

The checks use `assert_allclose` to require agreement within a small numerical tolerance. The last loop checks each divisor separately and verifies that the corresponding Pearson result stays unchanged.

<!-- page -->

### 7.10 Library version · Verify both coefficients with SciPy

SciPy provides routines for Pearson correlation, ranks with ties and Spearman correlation. The attribute `statistic` selects the calculated coefficient from the result of a correlation call. The functions also return information for hypothesis tests. We will learn how to interpret such tests in Chapter 18.

```python
from scipy.stats import pearsonr, rankdata, spearmanr

reference_r = pearsonr(score_a, score_b).statistic
reference_s = spearmanr(score_a, score_b).statistic
np.testing.assert_allclose(rank_b, rankdata(score_b))
np.testing.assert_allclose(pearson, reference_r)
np.testing.assert_allclose(spearman, reference_s)
print("SciPy", reference_r, reference_s)

for left, right in [(start, finish), (error1, error2)]:
    c, r = pair_stats(left, right)
    ref_c = np.cov(left, right, ddof=0)[0, 1]
    np.testing.assert_allclose(c, ref_c)
    ref_r = pearsonr(left, right).statistic
    np.testing.assert_allclose(r, ref_r)
print("Library checks passed")
```

The first three checks compare the ranks and coefficients for the four scores. The last loop compares our own calculations with the libraries for the 200,000 simulated clips and the 200,000 pairs of forecast errors.

**What the tests establish.** For the same inputs, our results agree with NumPy and SciPy within numerical tolerance. For example, SciPy gave 0.8829944192 for Pearson correlation and 0.9486832981 for Spearman correlation in the ranking example. Both match our results to the digits shown.

### Three different kinds of check

| Check | What should agree? |
|:--|:--|
| Arithmetic | A small table calculated by hand and the same table in code |
| Implementation | Two algorithms applied to the same pairs, within rounding tolerance |
| Simulation | Estimates from random samples and predictions of the proposed model, approximately |

Changing the seed or the order of the random calls can change the simulated values. A small discrepancy from a population target is expected. A substantial discrepancy between two methods applied to exactly the same pairs deserves investigation.

**Before using real data**, check the number of complete pairs, which dimension contains the observations and whether each column varies. A coefficient calculated without errors can still answer the wrong question if the two columns are misaligned.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Problems with the data

**Breaking the pairs.** If one list of readings is missing the third file and another is missing the fifth, dropping missing values from each column separately may leave equal lengths with different files in each position. Match the records by an identifier first. Report how many pairs you exclude. Missing measurements may be more frequent for certain kinds of files.

**Ignoring a single influential observation.** Example 2 changed from $r=0$ to $r=0.98$ after adding one file. Inspect the scatterplot and compare the calculation with and without the point. An unusual file may be a measurement error or an important part of the workload.

**Numbering unrelated categories.** If a label means red, blue or green, encoding the colors as 1, 2 and 3 imposes an arbitrary order and spacing. Renumbering them could reverse the sign. Use a joint table as in Chapter 10 when both columns are unordered labels.

### Problems with the calculation

**Comparing covariance magnitudes across units.** A covariance of 1 in MB times seconds and 1,000 in MB times milliseconds can describe exactly the same pairs. Always include units.

**Treating undefined correlation as zero.** Check both spreads. A column with no variation gives a zero denominator. Even with two varying columns, two observations always lie perfectly on one line, so $|r|=1$ for two distinct pairs that differ in both coordinates. There is very little evidence in two observations.

**Mixing divisors.** By default `np.std` divides by $n$ to compute the variance before taking its square root, while `np.cov` normally uses $n-1$. Set the options explicitly when combining outputs.

### Problems with the conclusion

**Calling a small correlation proof of independence.** Look for curves, clusters and changes in spread. In Figure 3 the output on the curve can be predicted perfectly from the input.

**Reading correlation as a cause.** Large AI requests might take longer and cost more. Both measurements may increase with the amount of work. This pairing alone cannot establish that making a request wait longer would increase its cost.

**Assuming the pooled answer applies within groups.** State which population and which group shares you used. A change in the mix can change the sign, even when the relationships inside every group stay fixed.

<!-- page -->

## 9. Exercises and full solutions

For Exercises 1–4, a packing robot records parcel mass $X$ in kilograms and foam thickness $Y$ in millimeters. The four paired readings are $(1,8)$, $(2,4)$, $(3,6)$ and $(4,2)$.

### Easy

**1. Read the sign.** Find both means and the four centered products. What does their sum suggest about heavier parcels?

**2. Choose the divisor.** Calculate the descriptive covariance $C_n$ and the sample covariance $s_{XY}$. Give their units. Which describes a uniform draw from the four parcels?

**3. Measure the strength.** Calculate the Pearson correlation $r$. What happens to $r$ if all foam readings are replaced by 5?

### Medium

**4. Change the scales.** Use the original readings. Convert mass to grams with $U=1000X$. Record the unused part of a 10 mm allowance as $V=10-Y$. Find $C_n$ and $r$ for $(U,V)$.

**5. Check two bike docks.** At a random instant, $X$ equals one if dock A is empty and zero otherwise. Define $Y$ similarly for dock B. Find the population covariance and correlation from this joint probability table.

| $X$ | $Y=0$ | $Y=1$ |
|---:|---:|---:|
| 0 | 0.50 | 0.25 |
| 1 | 0.10 | 0.15 |

**6. Score shortages.** For Exercise 5, an operator assigns a penalty of $2X+3Y$ points. Find its variance. How much would assuming independence change the result?

**7. Question a report.** Two measurements in meters have standard deviations 2 and 3. Could their difference have variance 27 square meters? Find the largest possible variance.

### Hard

**8. Move one step.** A robot moves one unit from the origin, equally likely north, east, south or west. Find the correlation of its final coordinates and test independence.

**9. Pool two routes.** Each pair gives distance in kilometers and climb in meters. Route A has trips $(2,40),(4,80)$ and route B has $(6,10),(8,50)$. Compute descriptive covariance within each route and overall. Explain the sign change using route means.

**10. Check three pairs.** Can three variables with variance one each have correlation $-0.6$ for every pair? Find the smallest possible common correlation and construct an example that attains it.

<!-- page -->

### Solutions 1–2

**1. Read the sign.** Each row of measurements belongs to a single parcel. Average each column separately to obtain the two centers.

$$
\bar x=\frac{1+2+3+4}{4}=\frac{10}{4}=2.5,\qquad
\bar y=\frac{8+4+6+2}{4}=\frac{20}{4}=5.
$$

Subtract the corresponding center from each reading, then multiply the two differences on the same row.

| Mass $x$ | Foam $y$ | $x-\bar x$ | $y-\bar y$ | Product |
|---:|---:|---:|---:|---:|
| 1 | 8 | $-1.5$ | 3 | $-4.5$ |
| 2 | 4 | $-0.5$ | $-1$ | $0.5$ |
| 3 | 6 | $0.5$ | 1 | $0.5$ |
| 4 | 2 | $1.5$ | $-3$ | $-4.5$ |

The sum of centered products is

$$
S_{xy}=-4.5+0.5+0.5-4.5=-8.
$$

Two products are positive and two are negative. The negative contributions are larger in magnitude. Heavier parcels tend to have thinner foam in these records, though the 3 kg parcel has thicker foam than the 2 kg parcel.

**2. Choose the divisor.** The descriptive covariance gives each of the four recorded parcels equal weight $1/4$. The sample covariance uses $n-1=4-1=3$ in the denominator. Both use the same sum from Exercise 1.

$$
C_n=\frac{S_{xy}}{n}=\frac{-8}{4}=-2,\qquad
s_{XY}=\frac{S_{xy}}{n-1}=\frac{-8}{3}\approx-2.667.
$$

The products have units of kilograms times millimeters, written $\mathrm{kg}\cdot\mathrm{mm}$. Both divisors are pure numbers, so both covariances retain these units.

For a uniform draw from the four parcels, $C_n=-2$ gives the exact population covariance. If these four pairs were independent draws from the same larger population, $s_{XY}$ would estimate that population's covariance without bias. This means its average over repeated samples would equal the population covariance.

<!-- page -->

### Solutions 3–4

**3. Measure the strength.** Square the centered entries in each column from Exercise 1 and add down the column.

$$
\begin{aligned}
S_{xx}&=(-1.5)^2+(-0.5)^2+0.5^2+1.5^2\\
&=2.25+0.25+0.25+2.25=5,\\
S_{yy}&=3^2+(-1)^2+1^2+(-3)^2=9+1+1+9=20.
\end{aligned}
$$

Divide the centered product sum by the square root of the product of these two sums.

$$
r=\frac{S_{xy}}{\sqrt{S_{xx}S_{yy}}}
=\frac{-8}{\sqrt{5(20)}}=\frac{-8}{10}=-0.8.
$$

If every foam reading becomes 5, the foam mean is still 5. All four foam deviations become zero. Then $S_{yy}=0$ and $S_{xy}=0$, so the covariance is zero and the correlation is undefined. Its formula would require $0/\sqrt{5(0)}=0/0$.

**4. Change the scales.** Return to the original readings. The transformed means are $\bar u=1000(2.5)=2500$ grams and $\bar v=10-5=5$ millimeters. Centering the transformed observations gives

$$
\begin{aligned}
u-\bar u&=1000x-1000\bar x=1000(x-\bar x),\\
v-\bar v&=(10-y)-(10-\bar y)=-(y-\bar y).
\end{aligned}
$$

Every centered product gains a factor of $-1000$. Its average is therefore $(-1000)(-2)=2000$ grams times millimeters. For the correlation, squaring the first deviation contributes a factor $1000^2$, while squaring the second contributes $(-1)^2=1$.

$$
r_{UV}=\frac{(-1000)(-8)}{\sqrt{1000^2(5)(20)}}
=\frac{8000}{1000(10)}=0.8.
$$

Converting mass to grams preserves the correlation. Measuring unused space reverses the foam direction. In this batch, heavier parcels tend to leave more space unused.

<!-- page -->

### Solutions 5–6

**5. Check two bike docks.** Add the last row for the chance of an empty A and the last column for the chance of an empty B. For a zero-or-one variable the mean equals the probability of one.

$$
E[X]=0.10+0.15=0.25,\qquad E[Y]=0.25+0.15=0.40.
$$

The product $XY$ equals one only when both docks are empty. Its mean is the bottom-right entry, $0.15$. Therefore

$$
\operatorname{Cov}(X,Y)=E[XY]-E[X]E[Y]=0.15-0.25(0.40)=0.05.
$$

Squaring zero or one leaves it unchanged. Thus $E[X^2]=E[X]$ and $E[Y^2]=E[Y]$. Subtract the squared means to obtain the variances, then divide the covariance by the product of standard deviations.

$$
\begin{aligned}
\sigma_X^2&=0.25-0.25^2=0.1875,\\
\sigma_Y^2&=0.40-0.40^2=0.24,\\
\rho&=\frac{0.05}{\sqrt{0.1875(0.24)}}
=\frac{0.05}{\sqrt{0.045}}\approx0.2357.
\end{aligned}
$$

Simultaneous shortages occur with probability $0.15$, higher than the $0.10$ predicted by independence.

**6. Score shortages.** Each weight enters its own variance term squared. The two cross products each contribute the product of the weights times the covariance.

$$
\begin{aligned}
\operatorname{Var}(2X+3Y)
&=2^2\sigma_X^2+3^2\sigma_Y^2+2(2)(3)\operatorname{Cov}(X,Y)\\
&=4(0.1875)+9(0.24)+12(0.05)\\
&=0.75+2.16+0.60=3.51.
\end{aligned}
$$

The variance is $3.51$ points squared. Assuming independence while retaining the same individual shortage probabilities would set the covariance to zero. The result would then be $0.75+2.16=2.91$ points squared, an underestimate of $3.51-2.91=0.60$ points squared.

<!-- page -->

### Solutions 7–8

**7. Question a report.** Write $X$ and $Y$ for the two measurements. Their covariance is $\rho\sigma_X\sigma_Y=\rho(2)(3)=6\rho$. For their difference the cross term has a minus sign.

$$
\begin{aligned}
\operatorname{Var}(X-Y)
&=\sigma_X^2+\sigma_Y^2-2\operatorname{Cov}(X,Y)\\
&=2^2+3^2-2(6\rho)=13-12\rho.
\end{aligned}
$$

A variance of 27 would require $13-12\rho=27$. Subtract 13 to get $-12\rho=14$. Dividing by $-12$ gives $\rho=-7/6$, below the lower bound of $-1$.

The expression $13-12\rho$ increases as $\rho$ falls, so its maximum occurs at $\rho=-1$. The largest variance is $13-12(-1)=25$ square meters. To attain it, let $Z$ take values $-1$ and $1$ with equal probability. Then $E[Z]=0$ and $\operatorname{Var}(Z)=1$. Choosing $X=2Z$ and $Y=-3Z$ gives the stated standard deviations and $X-Y=5Z$, whose variance is $5^2(1)=25$.

**8. Move one step.** Let $X$ measure eastward movement and $Y$ northward movement. The four equally likely pairs are $(0,1),(1,0),(0,-1),(-1,0)$. Opposite movements cancel in each mean, and each product is zero.

$$
E[X]=E[Y]=0,\qquad E[XY]=0,\qquad
\operatorname{Cov}(X,Y)=0-0(0)=0.
$$

Each coordinate has square one on two moves and zero on two. Both variances are $2/4-0^2=1/2$, so $\rho=0/\sqrt{(1/2)(1/2)}=0$.

Now test the chance of both coordinates being zero. The robot always leaves the origin.

$$
P(X=0,Y=0)=0,\qquad P(X=0)P(Y=0)=\frac24\cdot\frac24=\frac14.
$$

The probabilities differ, proving dependence. Learning that the robot moved horizontally tells us its vertical coordinate exactly.

<!-- page -->

### Solution 9 · How the route means change the sign

**9. Pool two routes.** Write $X$ for distance and $Y$ for climb. A descriptive covariance here uses every trip in the chosen set with equal weight. Its units are kilometers times meters.

**Step 1. Center each route separately.** Route A has means $(2+4)/2=3$ and $(40+80)/2=60$. Route B has means $(6+8)/2=7$ and $(10+50)/2=30$. Both routes therefore have the same two centered pairs, $(-1,-20)$ and $(1,20)$. Their separate covariances are

$$
C_2^{(A)}=C_2^{(B)}=\frac{(-1)(-20)+(1)(20)}2
=\frac{20+20}2=20.
$$

**Step 2. Use one center for all four trips.** The overall means are $\bar x=(2+4+6+8)/4=5$ and $\bar y=(40+80+10+50)/4=45$. Recompute the products with these centers.

| Route | Distance $x$ | Climb $y$ | $(x-5)(y-45)$ |
|:--|--:|--:|--:|
| A | 2 | 40 | $(-3)(-5)=15$ |
| A | 4 | 80 | $(-1)(35)=-35$ |
| B | 6 | 10 | $(1)(-35)=-35$ |
| B | 8 | 50 | $(3)(5)=15$ |

$$
C_4=\frac{15-35-35+15}{4}=\frac{-40}{4}=-10.
$$

**Step 3. Locate the negative contribution.** Each route supplies half the trips, so their average within-route covariance is $(20+20)/2=20$. Relative to the overall center, the route means differ by $(3-5,60-45)=(-2,15)$ and $(7-5,30-45)=(2,-15)$. The covariance of those two centers is

$$
\frac{(-2)(15)+(2)(-15)}{2}=\frac{-30-30}{2}=-30.
$$

Adding the two contributions gives $20+(-30)=-10$. Within either route, the longer trip climbs more. Across routes, the route with longer trips on average has less climbing on average. That second pattern outweighs the first.

<!-- page -->

### Solution 10 · Check the variance of the sum

**10. Check three pairs.** Let the variables be $X,Y,Z$ and their common pairwise correlation be $q$. Each standard deviation is $\sqrt{1}=1$, so each covariance equals $q(1)(1)=q$.

**Step 1. Bound the common correlation.** The square of a sum of three centered variables contains three squares and twice each of the three pair products. Taking expectations gives

$$
\begin{aligned}
\operatorname{Var}(X+Y+Z)
&=\operatorname{Var}(X)+\operatorname{Var}(Y)+\operatorname{Var}(Z)\\
&\quad+2\operatorname{Cov}(X,Y)+2\operatorname{Cov}(X,Z)
+2\operatorname{Cov}(Y,Z)\\
&=1+1+1+2q+2q+2q=3+6q.
\end{aligned}
$$

For $q=-0.6$, this would be $3-3.6=-0.6$. A variance is an average squared deviation, so it cannot be negative. The requirement $3+6q\ge0$ gives $6q\ge-3$, hence $q\ge-1/2$.

**Step 2. Build a triple at the bound.** Choose uniformly from the three rows below. Every row sums to zero, so the random variable $A+B+C$ is always zero and has variance zero.

| First coordinate $A$ | Second $B$ | Third $C$ |
|---:|---:|---:|
| 2 | $-1$ | $-1$ |
| $-1$ | 2 | $-1$ |
| $-1$ | $-1$ | 2 |

Every column has mean $(2-1-1)/3=0$ and variance $(4+1+1)/3=2$. For any two columns, the three products are $-2,-2,1$ in some order. Thus

$$
\operatorname{Cov}(A,B)=\operatorname{Cov}(A,C)
=\operatorname{Cov}(B,C)=\frac{-2-2+1}3=-1.
$$

**Step 3. Set each variance to one.** Take $X=A/\sqrt2$, $Y=B/\sqrt2$ and $Z=C/\sqrt2$. Every variance becomes $2(1/\sqrt2)^2=1$. Every covariance becomes $(-1)(1/\sqrt2)^2=-1/2$. Dividing each by the product of the two unit standard deviations gives the common correlation $-1/2$. This attains the lower bound.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Measure paired variation

For numerical variables $X,Y$ with finite second moments, let $\mu_X,\mu_Y$ be their means and $\sigma_X,\sigma_Y$ their standard deviations. Covariance averages products of deviations from the two means.

$$
\begin{aligned}
\operatorname{Cov}(X,Y)&=E[(X-\mu_X)(Y-\mu_Y)]\\
&=E[XY]-E[X]E[Y],\\
\rho&=\frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}
\qquad (\sigma_X,\sigma_Y>0).
\end{aligned}
$$

Matching signs make positive contributions. Opposite signs make negative ones. Covariance has product units. Pearson correlation has no units and satisfies $-1\le\rho\le1$. A constant column makes correlation undefined.

### From $n$ complete pairs

Write $u_i=x_i-\bar x$ and $v_i=y_i-\bar y$. Compute $S_{xx}=\sum_i u_i^2$, $S_{yy}=\sum_i v_i^2$ and $S_{xy}=\sum_i u_iv_i$.

| Goal | Calculation |
|:--|:--|
| Describe the recorded collection | $C_n=S_{xy}/n$ |
| Estimate population covariance from independent pairs drawn from the same law | $s_{XY}=S_{xy}/(n-1)$ for $n\ge2$ |
| Measure linear association | $r=S_{xy}/\sqrt{S_{xx}S_{yy}}$ for varying columns |
| Compare order | Pearson correlation of ranks, averaging tied positions |

### Rules to carry forward

- For $U=a+bX$ and $V=c+dY$, covariance is multiplied by $bd$. Positive unit conversions preserve correlation. Reversing exactly one scale reverses its sign.
- Independence gives zero covariance. The reverse can fail. Perfect correlation in magnitude requires a straight line with nonzero slope.
- For groups, add the weighted mean of within-group covariances and the covariance of the group centers using the same weights.

For fixed weights $a,b$, the spread of a combination depends on the pairing.

$$
\operatorname{Var}(aX+bY)=a^2\sigma_X^2+b^2\sigma_Y^2
+2ab\operatorname{Cov}(X,Y).
$$

> **Before reporting a number**, plot the pairs. Check units, missing records, unusual points and groups. Identify the population the answer describes.

<!-- page -->

### Mini project · Does one correlation describe three species?

A team is building a program to identify flowers from their measurements. A teammate says, “Longer sepals tend to be narrower.” A **sepal** is one of the outer parts of a flower that enclose its bud.

**Your task.** Check the claim using all flowers together, then separately for each species. Explain any change in direction numerically. Test whether converting centimeters to millimeters changes your conclusion.

### Step 1. Keep each pair together

Use [scikit-learn’s Iris collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). Let $X$ be sepal length and $Y$ sepal width, both in centimeters. Give each recorded flower equal weight. Our covariance $C_n$ divides by the number $n$ of rows being summarized.

```python
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
print(iris.feature_names)
length = iris.data[:, 0]
width = iris.data[:, 1]
species = iris.target
names = iris.target_names
print(names, np.bincount(species))

def describe(a, b):
    da = a - a.mean()
    db = b - b.mean()
    c = (da * db).mean()
    r = c / (a.std() * b.std())
    return c, r

pooled, pooled_r = describe(length, width)
print(length.mean(), width.mean(), pooled, pooled_r)
```

Each row contains one flower. The first two columns are the sepal measurements. The species codes are 0, 1 and 2. The function `bincount` counts how often each code appears.

The function `describe` returns $C_n$ and Pearson correlation $r$. Both measurements vary in every group here, so the standard deviations are positive. The default `std()` uses divisor $n$.

<!-- page -->

### Step 2. Compare pooled and separate results

**Pooling** means combining the records from all groups. For the 150 flowers together, the mean length is about $5.8433$ cm and the mean width about $3.0573$ cm. The covariance is about $-0.04215$ square centimeters. The standard deviations are about $0.82530$ cm and $0.43441$ cm, giving

$$
r\approx\frac{-0.04215}{0.82530(0.43441)}\approx-0.118.
$$

Now select one species at a time. The loop pairs each numerical code with its name. Apply the same selection `keep` to both measurements. Compute new means for the selected group each time.

```python
groups = []
for code, name in enumerate(names):
    keep = species == code
    group_x = length[keep]
    group_y = width[keep]
    weight = len(group_x) / len(length)
    c, r = describe(group_x, group_y)
    mx, my = group_x.mean(), group_y.mean()
    groups.append((weight, mx, my, c))
    print(name, len(group_x), mx, my, c, r)
    check_r = np.corrcoef(group_x, group_y)[0, 1]
    np.testing.assert_allclose(r, check_r)
```

The library check compares the hand-coded correlation with NumPy’s result for the same pairs. The entry `[0, 1]` gives the correlation between the first and second variables. Each species has 50 observations, so its weight in the full collection is $50/150=1/3$.

| Species | Mean length (cm) | Mean width (cm) | $C_n$ ($\text{cm}^2$) | $r$ |
|:--|--:|--:|--:|--:|
| Setosa | 5.006 | 3.428 | 0.097232 | 0.743 |
| Versicolor | 5.936 | 2.770 | 0.083480 | 0.526 |
| Virginica | 6.588 | 2.974 | 0.091888 | 0.457 |

All three correlations are positive. The sign reverses when we pool the flowers. Which part of the covariance calculation changed?

<!-- page -->

### Step 3. Locate the change of center

Look at the horizontal and vertical guides. In each panel they cross at the mean length and mean width of the flowers shown. The axes keep the same limits so that the different positions of the group centers remain visible.

![Sepal measurements of 150 flowers, pooled and then separated by species. Each species panel contains 50 flowers. Repeated measurements at a location contribute separately to every calculation.](figures/ch11-project.png)

**Trace a single flower.** The first record is a setosa with length 5.1 cm and width 3.5 cm. Relative to its species means, both measurements are above average. Its product of deviations is

$$
(5.1-5.006)(3.5-3.428)=0.094(0.072)=0.006768.
$$

Relative to the full collection, this same flower is shorter and wider than average. Using rounded pooled means, its product becomes

$$
(5.1-5.8433)(3.5-3.0573)=(-0.7433)(0.4427)\approx-0.3291.
$$

The measurements have stayed fixed. Moving the center changed both the sign and the size of this flower’s contribution.

<!-- page -->

### Step 4. Account for the sign reversal by hand

Let $g$ identify a species, $w_g$ its share of the records and $C_g$ its covariance using that group’s own size as divisor. Write $\bar x_g,\bar y_g$ for its two means and $\bar x,\bar y$ for the pooled means.

**Within species.** Call the weighted mean of the three group covariances $W$. Because each weight is $1/3$,

$$
\begin{aligned}
W&=\sum_g w_g C_g\\
&=\frac{0.097232+0.083480+0.091888}{3}\\
&=\frac{0.272600}{3}\approx0.090867.
\end{aligned}
$$

**Between species.** Each group center also has a position relative to the pooled center. Let $d_g=\bar x_g-\bar x$ and $e_g=\bar y_g-\bar y$ be its length and width offsets. For setosa the offsets are approximately $5.006-5.843333=-0.837333$ cm and $3.428-3.057333=0.370667$ cm.

| Species | $d_g$ (cm) | $e_g$ (cm) | $d_g e_g$ ($\text{cm}^2$) |
|:--|--:|--:|--:|
| Setosa | $-0.837333$ | $0.370667$ | $-0.310372$ |
| Versicolor | $0.092667$ | $-0.287333$ | $-0.026626$ |
| Virginica | $0.744667$ | $-0.083333$ | $-0.062056$ |

The entries are rounded after calculation. Call the weighted average of the products $B$.

$$
\begin{aligned}
B&=\sum_g w_g d_g e_g\\
&\approx\frac{-0.310372-0.026626-0.062056}{3}
=-0.133018,\\
C_{150}&=W+B\approx0.090867-0.133018=-0.042151.
\end{aligned}
$$

Each group center contributes a negative product. The setosa center contributes the largest in magnitude. Together the negative between-species contribution outweighs the positive within-species one.

<!-- page -->

### Step 5. Verify the decomposition with the original data

The list `groups` holds the share, mean length, mean width and covariance of each species. The loop unpacks these four entries into `weight`, `mx`, `my` and `c`. It accumulates $W$ and $B$ without rounding.

```python
within = 0.0
between = 0.0
for weight, mx, my, c in groups:
    within += weight * c
    offset_x = mx - length.mean()
    offset_y = my - width.mean()
    between += weight * offset_x * offset_y

print(within, between, within + between)
np.testing.assert_allclose(within + between, pooled)
check = np.cov(length, width, ddof=0)
np.testing.assert_allclose(check[0, 1], pooled)
```

The first check compares the two contributions added together with the covariance calculated directly from 150 pairs. The second compares the same direct result with NumPy’s covariance table. Both checks pass.

| Quantity | Value in square centimeters |
|:--|--:|
| Within species, $W$ | $0.090866667$ |
| Between species, $B$ | $-0.133017778$ |
| Sum, $W+B$ | $-0.042151111$ |
| Direct calculation, $C_{150}$ | $-0.042151111$ |

**Why specify `ddof=0`?** This sets the divisor to the number of rows. The usual sample covariance from `np.cov` divides by $n-1$. That would multiply the pooled result by $150/149$ and each group result by $50/49$. Dividing by the number of flowers in each calculation preserves the equal-record identity we derived.

**What would averaging the three correlations give?** Their average, about $(0.743+0.526+0.457)/3\approx0.575$, ignores differences between the group centers. It also combines three quantities scaled by different pairs of standard deviations. To obtain the pooled correlation, first compute the pooled covariance and then divide by the product of the two pooled standard deviations.

<!-- page -->

### Step 6. Test new units and report a decision

One centimeter is ten millimeters. Multiplying every length by ten multiplies its mean by ten. The new deviation of a length $x$ is $10x-10\bar x=10(x-\bar x)$. The covariance therefore picks up a factor of ten when only length changes units and a factor of one hundred when both measurements change.

```python
one_mm, r1 = describe(10 * length, width)
both_mm, r2 = describe(10 * length, 10 * width)
print(one_mm, r1)
print(both_mm, r2)
np.testing.assert_allclose(one_mm, 10 * pooled)
np.testing.assert_allclose(both_mm, 100 * pooled)
np.testing.assert_allclose([r1, r2], [pooled_r, pooled_r])
```

The two correlations `r1` and `r2` agree with the original pooled correlation. Each positive factor in the covariance also appears in the product of the standard deviations and cancels.

| Length unit | Width unit | Covariance | Correlation |
|:--|:--|--:|--:|
| cm | cm | $-0.042151$ $\text{cm}^2$ | $-0.117570$ |
| mm | cm | $-0.421511$ mm $\,\cdot\,$ cm | $-0.117570$ |
| mm | mm | $-4.215111$ $\text{mm}^2$ | $-0.117570$ |

### Reference decision

**Keep the species breakdown in the report.** The original claim describes a weak negative linear association across this collection. Within each of the three species, longer sepals tend to be wider. The difference between species means explains the sign reversal. Changing units preserves all four directions.

**What should the modeling team do?** Keep both measurements as candidates. To decide if using both helps identify the species, compare prediction results using length alone, width alone and both together on the same unseen flowers. The species label was useful for this analysis. It is the unknown answer when the program receives a new flower.

These records alone cannot tell us that changing a flower’s length would cause its width to change. A collection with different species proportions would also change the weights and could change the pooled result.

> **Next chapter.** The multivariate Gaussian uses several means, variances and covariances to describe the shape of a cloud of measurements.
