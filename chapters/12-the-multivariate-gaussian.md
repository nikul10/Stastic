# Chapter 12 · The multivariate Gaussian

## 1. Why it matters in AI

A camera follows a small robot across a factory floor. A program predicts the robot's position in the next frame. Two bright spots appear near that position.

- Spot A is 2 cm to the right and 2 cm above the prediction.
- Spot B is 2 cm to the right and 2 cm below it.

Each spot is $\sqrt{2^2+2^2}=\sqrt8$ cm from the prediction. Should the program consider the two matches equally plausible?

Suppose past errors usually point up and right or down and left. A mistake in one direction then gives us information about the other direction. Spot A follows the familiar pattern. Spot B cuts across it. We need a probability model that can represent both the size and the direction of these errors.

### A real example from video tracking

A **tracker** is a program that links observations of the same object across video frames. In [Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402), Wojke, Bewley and Paulus describe Deep SORT, a tracker that compares new detections with predictions. One part of its matching rule accounts for how uncertain each prediction is in different directions. The system also uses appearance information.

Our two-spot problem is a simplified teaching example. We will use two position measurements, assign a model to the errors and calculate how much more plausible one location is under that model. We will also see why this alone cannot tell us which spot is the robot.

### A second use for the same mathematics

In Chapter 11 we found that sepal length and width tended to increase together within each species of iris. A **sepal** is one of the outer parts of a flower that protects its bud. If we know a flower's species and sepal length but its width is missing, can we predict the width and describe the remaining uncertainty?

The mini project will hide the widths of 15 flowers, make predictions using the other 35 flowers of the same species, and compare our answers with the actual measurements.

> **Your goal.** Generate related measurements from independent random numbers. Explain the center, tilt and width of their point cloud. Use the model to compare observations and predict one coordinate given another.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 From one Gaussian to a pair

A **random variable** assigns a numerical value to the outcome of an experiment. Its **distribution** describes the probabilities of those values. A capital letter like $X$ denotes the variable and a lowercase letter like $x$ denotes a possible value.

The **mean** $\mu_X=E[X]$ is the probability-weighted average. The **variance** $\sigma_X^2=E[(X-\mu_X)^2]$ is the average squared deviation. The **standard deviation** (SD) $\sigma_X$ is the nonnegative square root of the variance.

Chapter 9 introduced the **Gaussian**, also called the **normal distribution**. The notation $X\sim N(\mu_X,\sigma_X^2)$ means that $X$ has a Gaussian distribution with the stated mean and variance. For $\sigma_X>0$ its probability density is

$$
f_X(x)=\frac{1}{\sigma_X\sqrt{2\pi}}
\exp\!\left[-\frac12\left(\frac{x-\mu_X}{\sigma_X}\right)^2\right].
$$

Here $\pi\approx3.14159$ is the circle constant, and $\exp(t)=e^t$ uses the base $e\approx2.71828$. A density gives probability per unit of measurement. An interval's probability is the area under the density over that interval.

### Make a standard draw useful

The **standard normal** $Z\sim N(0,1)$ has mean zero, variance one and density $\phi(z)=e^{-z^2/2}/\sqrt{2\pi}$. To generate $X$ from $Z$, multiply by the desired SD and add the desired mean.

$$
X=\mu_X+\sigma_X Z,\qquad
Z=\frac{X-\mu_X}{\sigma_X}.
$$

The second equation reverses the first. It expresses distance from the mean in SDs, with a sign for direction.

For example, if $X\sim N(10,4)$, then $\sigma_X=\sqrt4=2$. A draw $Z=1.5$ produces $X=10+2(1.5)=13$. Reversing the calculation gives $(13-10)/2=1.5$. We will build the same two operations for several measurements at once.

<!-- page -->

### 2.2 Probability and spread in two directions

A **joint distribution** describes a pair $(X,Y)$ measured on the same outcome. If the pair has a joint density $f_{XY}$, probability is volume under that surface. For example, over a rectangle $l<X\le r$ and $s<Y\le t$,

$$
P(l<X\le r,\ s<Y\le t)
=\int_l^r\left[\int_s^t f_{XY}(x,y)\,dy\right]dx.
$$

Chapter 10 built this integral from tiny tiles. A tile of side lengths $\Delta x$ and $\Delta y$ near $(x,y)$ has probability approximately $f_{XY}(x,y)\Delta x\,\Delta y$ when the height varies little across it. The integral adds these contributions as the tiles become finer.

The **marginal density** $f_X(x)$ describes $X$ alone. Add over the entire vertical slice to get it. The **conditional density** describes $Y$ after a value $X=x$ is given. For the smooth models here, divide the slice by its area when that area is positive and finite.

$$
f_X(x)=\int_{-\infty}^{\infty} f_{XY}(x,y)\,dy,\qquad
f_{Y\mid X}(y\mid x)=\frac{f_{XY}(x,y)}{f_X(x)}.
$$

The limits $-\infty,\infty$ mean that we extend both ends indefinitely. Independent continuous variables have joint density equal to the product of their marginal densities.

### What Chapter 11 tells us

The **covariance** $c$ and **correlation** $\rho$ measure how the variables vary together. Assume positive, finite SDs when using $\rho$.

$$
c=E[(X-\mu_X)(Y-\mu_Y)],\qquad
\rho=\frac{c}{\sigma_X\sigma_Y},\qquad -1\le\rho\le1.
$$

A **linear combination** is a sum of multiples of variables. For fixed weights $u,v$ we have

$$
\operatorname{Var}(uX+vY)=u^2\sigma_X^2+2uvc+v^2\sigma_Y^2.
$$

Independence gives covariance zero. Zero covariance by itself usually leaves open the possibility of dependence. We will establish an important exception in this chapter.

<!-- page -->

### 2.3 Vectors · One column for one observation

A **vector** is an ordered list of numbers. The number of entries is its **dimension**, written $d$. We use bold lowercase letters for fixed vectors. A **column vector** stacks the entries vertically. For two coordinates,

$$
\mathbf x=\begin{pmatrix}x_1\\x_2\end{pmatrix},
\qquad
\boldsymbol\mu=\begin{pmatrix}\mu_1\\\mu_2\end{pmatrix}.
$$

Here $x_1,x_2$ are readings and $\mu_1,\mu_2$ are their means. A **scalar** is a single number. Add or subtract vectors component by component. Multiply by a scalar by multiplying each component.

$$
\begin{pmatrix}5\\1\end{pmatrix}
-\begin{pmatrix}3\\3\end{pmatrix}
=\begin{pmatrix}2\\-2\end{pmatrix},
\qquad
2\begin{pmatrix}2\\-2\end{pmatrix}
=\begin{pmatrix}4\\-4\end{pmatrix}.
$$

A column can describe a point or a displacement from one point to another. The displacement from the mean is $\mathbf x-\boldsymbol\mu$. Subtracting the mean is called **centering**. A centered variable has mean zero.

### Length, direction and the dot product

A superscript $T$ means **transpose**, which exchanges rows and columns. Thus $\mathbf x^T=(x_1,x_2)$ is a row. The **dot product** of two vectors of equal dimension is the sum of the products of matching entries.

$$
\mathbf u^T\mathbf v=\sum_{i=1}^d u_i v_i.
$$

The index $i$ moves from the first coordinate to the last. The **Euclidean length** $\|\mathbf u\|$ is the ordinary straight-line distance from zero. The Pythagorean theorem gives $\|\mathbf u\|^2=\mathbf u^T\mathbf u$. For $(2,-2)^T$ the squared length is $4+4=8$.

A **unit vector** has length one. Divide a nonzero vector by its length to make a unit vector pointing in the same direction. Two nonzero vectors are **orthogonal**, meaning perpendicular, when their dot product is zero. For instance, $(1,1)^T$ and $(1,-1)^T$ have dot product $1-1=0$.

To see why the dot product tests perpendicularity, expand the squared distance between the tips of two vectors.

$$
\begin{aligned}
\|\mathbf u-\mathbf v\|^2
&=\sum_i(u_i-v_i)^2=\sum_i(u_i^2-2u_iv_i+v_i^2)\\
&=\|\mathbf u\|^2-2\mathbf u^T\mathbf v+\|\mathbf v\|^2.
\end{aligned}
$$

The Pythagorean identity holds exactly when the middle term is zero.

<!-- page -->

### 2.4 Matrices · Several weighted sums at once

A **matrix** is a rectangular table of numbers. In an $m\times d$ matrix $A$, $m$ counts rows and $d$ counts columns. The entry $A_{ij}$ lies in row $i$, column $j$. The transpose $A^T$ has entry $A_{ji}$ in position $(i,j)$.

Add or subtract matrices of the same shape entry by entry. Multiplication or division by a scalar acts on every entry, with division allowed only for a nonzero scalar.

**Matrix times vector.** For $\mathbf z$ with $d$ entries, each row of $A$ has the right length to take a dot product with $\mathbf z$. Stack those $m$ results to form $A\mathbf z$. For example,

$$
A=\begin{pmatrix}2&0\\1&3\end{pmatrix},\qquad
\mathbf z=\begin{pmatrix}1\\-2\end{pmatrix},
$$

$$
A\mathbf z
=\begin{pmatrix}2(1)+0(-2)\\1(1)+3(-2)\end{pmatrix}
=\begin{pmatrix}2\\-5\end{pmatrix}.
$$

**Matrix times matrix.** Apply $A$ to each column of the second matrix $B$. The result is $AB$. To find its entry $(i,j)$, use row $i$ of $A$ and column $j$ of $B$. If $A$ has $d$ columns, $B$ needs $d$ rows.

$$
(AB)_{ij}=\sum_{k=1}^d A_{ik}B_{kj}.
$$

The sum runs over the shared dimension. In particular,

$$
\begin{aligned}
AA^T
&=\begin{pmatrix}2&0\\1&3\end{pmatrix}
  \begin{pmatrix}2&1\\0&3\end{pmatrix}\\
&=\begin{pmatrix}
2(2)+0(0)&2(1)+0(3)\\
1(2)+3(0)&1(1)+3(3)
\end{pmatrix}
=\begin{pmatrix}4&2\\2&10\end{pmatrix}.
\end{aligned}
$$

Each entry of $AA^T$ is a dot product of two rows of $A$. Interchanging those rows leaves the dot product unchanged, so $AA^T$ is **symmetric**, meaning equal to its transpose. We will use this property to construct covariance matrices.

<!-- page -->

### 2.5 Undoing a transformation

The **identity matrix** $I_d$ has ones on its main diagonal and zeros elsewhere. Its $i$th row picks out coordinate $i$, so $I_d\mathbf x=\mathbf x$. A square matrix $A$ has an **inverse** $A^{-1}$ if $A^{-1}A=AA^{-1}=I_d$. An inverse undoes the original transformation.

If $A\mathbf z=\mathbf w$, we can recover $\mathbf z$ by solving the equations. With the matrix from Section 2.4 we obtain

$$
\begin{aligned}
2z_1&=w_1                    &&\Longrightarrow z_1=w_1/2,\\
z_1+3z_2&=w_2                &&\Longrightarrow z_2=(w_2-z_1)/3.
\end{aligned}
$$

For $\mathbf w=(2,-5)^T$ this gives $z_1=1$ and $z_2=(-5-1)/3=-2$. A matrix with all entries above the diagonal zero is **lower triangular**. When its diagonal entries are nonzero, recover the unknowns in order by this procedure, called **forward substitution**.

### A general two-by-two inverse

For a matrix $M$ with rows $(p,q)$ and $(r,s)$ the **determinant** is $\det M=ps-qr$. This number tells us whether the system can be undone. To solve $pz_1+qz_2=w_1$ and $rz_1+sz_2=w_2$, eliminate one variable at a time.

$$
\begin{aligned}
s w_1-q w_2&=spz_1+sqz_2-qrz_1-qsz_2=(ps-qr)z_1,\\
p w_2-r w_1&=prz_1+psz_2-rpz_1-rqz_2=(ps-qr)z_2.
\end{aligned}
$$

Dividing by the determinant when it is nonzero gives

$$
M^{-1}=\frac1{ps-qr}\begin{pmatrix}s&-q\\-r&p\end{pmatrix}.
$$

If $ps=qr$, one row is a multiple of the other or a row is zero. The two equations cannot uniquely recover two unknowns. A square matrix without an inverse is called **singular**.

<!-- page -->

### 2.6 Read a quadratic expression as a sequence of steps

We will often encounter a **quadratic form**, an expression $\mathbf w^T M\mathbf w$ with the same vector on both sides of a square matrix. The result is one number. Start on the right by multiplying the matrix by $\mathbf w$. Then take the dot product with $\mathbf w$.

For $M$ symmetric with rows $(a,c)$ and $(c,b)$ and $\mathbf w=(u,v)^T$,

$$
\begin{aligned}
M\mathbf w&=\begin{pmatrix}au+cv\\cu+bv\end{pmatrix},\\
\mathbf w^T M\mathbf w&=u(au+cv)+v(cu+bv)\\
&=au^2+2cuv+bv^2.
\end{aligned}
$$

This is exactly the shape of the variance formula in Section 2.2. The off-diagonal entry $c$ contributes twice because it occurs in two positions.

### Why a transpose reverses the order

For any product of compatible matrices $A,B$, the rule is $(AB)^T=B^TA^T$. To check it, look at the entry in row $i$, column $j$. The index $k$ runs over the shared dimension.

$$
\begin{aligned}
{[(AB)^T]}_{ij}
&=(AB)_{ji}=\sum_k A_{jk}B_{ki}\\
&=\sum_k (B^T)_{ik}(A^T)_{kj}=(B^TA^T)_{ij}.
\end{aligned}
$$

The middle step exchanges the order of two ordinary numbers in each product. Exchanging the order of two whole matrices generally changes the answer.

Products of compatible matrices can be grouped either way. For example, the $i$th entry of $A(B\mathbf z)$ is

$$
\sum_j A_{ij}\left(\sum_k B_{jk}z_k\right)
=\sum_k\left(\sum_j A_{ij}B_{jk}\right)z_k.
$$

We only rearranged a finite sum. The final expression is entry $i$ of $(AB)\mathbf z$. The same reasoning applied to each column works for a third matrix. This is why we can group adjacent factors to undo a transformation later.

<!-- page -->

## 3. Intuition in plain English

### 3.1 A pen with two controls

Imagine a pen suspended over graph paper. One control moves the pen sideways. A second control moves it up and down. At each trial, return the pen to the origin, give each control an independent standard normal setting and stamp a dot. You would expect a round patch with more dots near the center.

Now connect the first control to both motors. Each rightward move gives the pen an upward push as well. Turn down the second motor just enough to keep the overall vertical spread the same. The patch tilts upward. Reverse the link and the patch tilts downward.

A **point cloud** is the collection of dots. A **contour** joins points of equal density. The label $D^2$ on a contour measures squared distance from the center after undoing the controls. We will calculate it shortly.

![Changing the link between the controls changes the tilt. Each panel uses the same 250 pairs of input settings.](figures/ch12-clouds.svg)

### A test with two shadows

Imagine pushing every dot straight down onto the horizontal axis. That shadow shows the values of $X$ alone. Pushing dots sideways shows $Y$ alone. The model gives each shadow the same standard normal distribution in all three panels, although the samples vary.

The correlations printed above the panels belong to the models. Only the paired dots show which large values go together. If someone handed you two separate lists with the pairing erased, you could lose the very information the tracker needs.

<!-- page -->

### 3.2 A map of the tracker's errors

Think of a hill with a long, gentle ridge. Walk the same distance from its peak in two directions. One path follows the ridge. The other takes you down a steep slope. A map with lines of equal elevation shows which route loses height faster.

For our tracker, height represents density. Let $X$ be horizontal error, positive to the right, and $Y$ vertical error, positive upward. Measure both in centimeters. Suppose each has mean zero and SD 2, and their correlation is $0.75$.

$$
\operatorname{Var}(X)=\operatorname{Var}(Y)=2^2=4,\qquad
c=0.75(2)(2)=3.
$$

The contours of this Gaussian model are **ellipses**, the shapes you get by stretching a circle along a direction. The two dashed lines mark their long and short directions.

![Spot A sits close to the inner contour. Spot B lies beyond the outer contour despite being equally far from the origin in centimeters.](figures/ch12-ellipse.svg)

Read the map along the dashed lines. The long direction lets us travel farther before crossing a given contour. That direction corresponds to larger variation. An error of the same length in the narrow direction is more surprising.

**Make a prediction.** Put a finger at $X=2$ on the horizontal axis and trace a vertical line upward. Where would you expect the most likely neighborhood of $Y$ to be? Keep your estimate for Section 5.

<!-- page -->

## 4. Formal definitions and assumptions

### 4.1 A random vector and its parameters

A **random vector** $\mathbf X=(X_1,\ldots,X_d)^T$ is an ordered column of $d$ random variables measured together. One outcome gives a fixed column $\mathbf x$. We assume $d$ is a positive integer, all measurements are real and all second moments $E[X_i^2]$ are finite.

The **mean vector** lists the coordinate means. The **covariance matrix** lists all pairwise covariances. We write the latter as the Greek capital letter sigma, $\Sigma$. An expectation applied to a vector or matrix takes the mean of each entry.

$$
\boldsymbol\mu=E[\mathbf X],\qquad \mu_i=E[X_i],
$$

$$
\Sigma=E[(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^T],
\qquad
\Sigma_{ij}=E[(X_i-\mu_i)(X_j-\mu_j)].
$$

The column times the row forms a table. Its entry $(i,j)$ multiplies deviation $i$ by deviation $j$. The diagonal contains variances because $i=j$ there. The table is symmetric because exchanging the two factors leaves each product unchanged.

### Two coordinates

**Bivariate** means having two variables. For a pair $\mathbf X=(X,Y)^T$ we use these short names throughout.

$$
\boldsymbol\mu=\begin{pmatrix}\mu_X\\\mu_Y\end{pmatrix},
\qquad \Sigma=\begin{pmatrix}a&c\\c&b\end{pmatrix},
\qquad \Delta=\det\Sigma=ab-c^2.
$$

| Symbol | Meaning | Tracker value |
|:---|:---|---:|
| $a$ | Variance of $X$ | $4$ cm² |
| $b$ | Variance of $Y$ | $4$ cm² |
| $c$ | Covariance of $X,Y$ | $3$ cm² |
| $\Delta$ | Determinant of the covariance matrix | $7$ cm$^4$ |

With different units, $c$ carries one unit from each measurement. Correlation $\rho=c/\sqrt{ab}$ is unitless when both variances are positive.

<!-- page -->

### 4.2 Which tables can describe uncertainty?

For a fixed column of weights $\mathbf w$, the scalar $S=\mathbf w^T\mathbf X$ is a weighted sum. When $\mathbf w$ is a unit vector, $S$ is the **projection** onto that direction, the signed distance along that axis to the point's perpendicular shadow.

To locate that shadow for a fixed $\mathbf x$, put its tip at $t\mathbf w$. The remaining displacement must have zero dot product with $\mathbf w$. Thus $0=\mathbf w^T(\mathbf x-t\mathbf w)=\mathbf w^T\mathbf x-t\|\mathbf w\|^2$. For a unit vector this gives $t=\mathbf w^T\mathbf x$.

For any fixed weights, the mean of $S$ is $\sum_i w_i E[X_i]=\mathbf w^T\boldsymbol\mu$ by linearity of expectation. To get the variance, put $H_i=X_i-\mu_i$. Then $S-E[S]=\sum_i w_i H_i$. Multiplying the two copies of this sum gives

$$
\begin{aligned}
\operatorname{Var}(S)
&=E\left[\left(\sum_i w_i H_i\right)\left(\sum_j w_j H_j\right)\right]\\
&=E\left[\sum_i\sum_j w_i w_j H_i H_j\right]\\
&=\sum_i\sum_j w_i w_j E[H_i H_j]\\
&=\sum_i w_i\left(\sum_j \Sigma_{ij}w_j\right)
=\mathbf w^T\Sigma\mathbf w .
\end{aligned}
$$

Both indices run from $1$ through $d$. All sums are finite. In the third line the weights are constants, so they come outside the expectation.

### Two useful tests

A symmetric matrix is **positive semidefinite** if $\mathbf w^T\Sigma\mathbf w\ge0$ for every $\mathbf w$. Every covariance matrix must pass this test because a variance is an average of squares.

A symmetric matrix is **positive definite** if $\mathbf w^T\Sigma\mathbf w>0$ for every **nonzero** $\mathbf w$. In this case there is genuine spread along every direction.

If some nonzero $\mathbf w$ gives zero variance, $S$ equals its mean with probability one. Any positive probability of a nonzero deviation would give a positive average square. The points must therefore satisfy an exact linear equation, $\mathbf w^T\mathbf X=\mathbf w^T\boldsymbol\mu$, with probability one. For example, if $Y=2X$, then $2X-Y=0$ and the entire cloud lies on a line.

<!-- page -->

### 4.3 The multivariate Gaussian as a recipe

Take $k$ independent standard normal variables $Z_1,\ldots,Z_k$ and stack them into $\mathbf Z$. Independence here is joint, so their density is the product of all $k$ standard normal densities. Let $A$ be a fixed real $d\times k$ matrix and $\boldsymbol\mu$ a fixed $d$-component column.

A random vector has a **multivariate Gaussian distribution** if it can be generated in the form

$$
\mathbf X=\boldsymbol\mu+A\mathbf Z,
\qquad
X_i=\mu_i+\sum_{j=1}^k A_{ij}Z_j.
$$

The word **jointly Gaussian** means that the coordinates together follow such a law. We write

$$
\mathbf X\sim N_d(\boldsymbol\mu,\Sigma),
\qquad \Sigma=AA^T .
$$

Section 5 proves the formula for $\Sigma$ and shows how to generate the same law from its mean and covariance. The notation $N_d$ records the number of outputs $d$. The number of independent inputs $k$ can differ from $d$.

**Example.** With two inputs, let $X=3+2Z_1$ and $Y=5+Z_1+3Z_2$. The first input moves both outputs. The second moves only $Y$.

$$
\mathbf X=\begin{pmatrix}3\\5\end{pmatrix}
+\begin{pmatrix}2&0\\1&3\end{pmatrix}
\begin{pmatrix}Z_1\\Z_2\end{pmatrix}.
$$

The row products from Section 2.4 give variances $4,10$ and covariance $2$. Later we will recover the same recipe from those three numbers.

**Degenerate cases.** We include constants as $N(m,0)$, where $m$ is the constant. A Gaussian with a zero-variance direction is called **degenerate** or **singular**. One input can generate $(Z_1,2Z_1)^T$. Such a pair has a probability law but no ordinary density per unit area. A line has area zero, yet here it carries all the probability.

<!-- page -->

### 4.4 The density for positive definite covariance

In $d$ dimensions, a small rectangular box has **volume** equal to the product of its $d$ side lengths. A density gives probability per unit volume. For a square matrix $M$, the absolute determinant $|\det M|$ is the factor by which the transformation $\mathbf z\mapsto M\mathbf z$ multiplies volume. The sign records whether orientation is reversed. For example, a reflection in one coordinate reverses orientation.

In two dimensions the unit square maps to a parallelogram. With columns $(p,r)^T,(q,s)^T$, its base length is $\sqrt{p^2+r^2}$. For a nonzero base, its height is the absolute projection of the other side onto the perpendicular unit vector $(-r,p)^T/\sqrt{p^2+r^2}$. Multiplying gives $|ps-qr|$, as in Section 2.5. A zero base gives zero area.

Assume from here that $\Sigma$ is positive definite when using an ordinary joint density. Its determinant is positive and it has an inverse, as we will see in Section 5. For a point $\mathbf x$ define the **squared Mahalanobis distance** from the mean by

$$
D^2(\mathbf x)=(\mathbf x-\boldsymbol\mu)^T\Sigma^{-1}
(\mathbf x-\boldsymbol\mu).
$$

The distance $D$ is the nonnegative square root. It measures the displacement in units adjusted for spread and dependence. The multivariate Gaussian density is

$$
f_{\mathbf X}(\mathbf x)=
\frac{1}{(2\pi)^{d/2}\sqrt{\det\Sigma}}\,
\exp\!\left(-\frac{D^2(\mathbf x)}{2}\right).
$$

The factor in front makes the total probability one. The exponent $d/2$ is shorthand for multiplying $\sqrt{2\pi}$ by itself $d$ times in the denominator. At the center the exponential equals one. On a contour $D^2=q$, the height is $e^{-q/2}$ times the peak, where $q$ is a nonnegative number.

**One-coordinate check.** For $d=1$ and $\Sigma=(\sigma^2)$ with $\sigma>0$, the inverse is $(1/\sigma^2)$ and $\sqrt{\det\Sigma}=\sigma$. Thus $D^2=(x-\mu)^2/\sigma^2$ and we recover exactly the density in Section 2.1.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 How shared inputs set the covariance

Start with the recipe $\mathbf X=\boldsymbol\mu+A\mathbf Z$. Each row uses a different set of weights on the same independent standard normal inputs. Take expectations one row at a time.

$$
\begin{aligned}
E[X_i]&=E\left[\mu_i+\sum_{\ell=1}^k A_{i\ell}Z_\ell\right]\\
&=\mu_i+\sum_{\ell=1}^k A_{i\ell}E[Z_\ell]
=\mu_i+\sum_{\ell=1}^k A_{i\ell}(0)=\mu_i.
\end{aligned}
$$

Now multiply two centered rows. Use indices $\ell$ and $h$ for inputs so that we include every possible pair of terms.

$$
\begin{aligned}
\Sigma_{ij}
&=E\left[\left(\sum_{\ell=1}^k A_{i\ell} Z_\ell\right)
          \left(\sum_{h=1}^k A_{jh} Z_h\right)\right]\\
&=\sum_{\ell=1}^k\sum_{h=1}^k A_{i\ell} A_{jh} E[Z_\ell Z_h].
\end{aligned}
$$

There are only two types of expectations to evaluate.

- If $\ell\ne h$, independence gives $E[Z_\ell Z_h]=E[Z_\ell]E[Z_h]=0$.
- If $\ell=h$, then $E[Z_\ell^2]=\operatorname{Var}(Z_\ell)+E[Z_\ell]^2=1+0=1$.

Only the matching indices survive. This leaves a dot product of rows.

$$
\Sigma_{ij}=\sum_{\ell=1}^k A_{i\ell}A_{j\ell}
=\sum_{\ell=1}^k A_{i\ell}(A^T)_{\ell j}
=(AA^T)_{ij}.
$$

So $\Sigma=AA^T$. Each variance is the sum of squares of one row. Each covariance adds the products of weights placed on shared inputs. Opposite signs can make contributions cancel.

**Check.** For $X=Z_1+Z_2$ and $Y=Z_1-Z_2$, the covariance is $1(1)+1(-1)=0$. Each variance is $1^2+1^2=2$. We will return to this pair when we study independence.

<!-- page -->

### 5.2 A validity test for two measurements

Suppose someone proposes $\Sigma$ with rows $(a,c)$ and $(c,b)$. Because variances are nonnegative, we need $a,b\ge0$. What else must hold?

For real weights $u,v$, the variance of $uX+vY$ must obey

$$
Q(u,v)=au^2+2cuv+bv^2\ge0 .
$$

First take $a>0$. We can **complete the square**, which means adding and subtracting the missing term in a squared expression.

$$
\begin{aligned}
Q(u,v)
&=a\left(u^2+2\frac ca uv\right)+bv^2\\
&=a\left(u^2+2\frac ca uv+\frac{c^2}{a^2}v^2\right)
  -\frac{c^2}{a}v^2+bv^2\\
&=a\left(u+\frac ca v\right)^2
 +\left(b-\frac{c^2}{a}\right)v^2 .
\end{aligned}
$$

Set $v=1$ and $u=-c/a$. The first square vanishes, so the second coefficient must be nonnegative. Conversely, if it is nonnegative, both terms are always nonnegative. Since $a>0$,

$$
b-\frac{c^2}a\ge0
\quad\Longleftrightarrow\quad ab-c^2\ge0 .
$$

If the inequality is strict, every nonzero pair gives $Q>0$. Indeed, a nonzero $v$ makes the second term positive, and $v=0,u\ne0$ makes the first term positive. Equality leaves a zero-variance direction.

**What if $a=0$?** We need $Q(u,1)=2cu+b\ge0$ for every $u$. If $c\ne0$, choosing $u=-(b+1)/(2c)$ would give $Q=-1$. Thus $c=0$. Set $X=\mu_X$ with probability one. We can choose $Y=\mu_Y+\sqrt b\,Z_2$ for any $b\ge0$.

| Kind of symmetric two-by-two matrix | Exact test |
|:---|:---|
| Positive semidefinite | $a,b\ge0$ and $\Delta=ab-c^2\ge0$ |
| Positive definite | $a>0$ and $\Delta>0$ |

We next build an actual Gaussian for every pair that passes the first test. This proves that the conditions suffice for a covariance matrix.

<!-- page -->

### 5.3 Build the two controls

Assume $a>0$ and $\Delta\ge0$. Use independent standard normals $Z_1,Z_2$. Let $X$ use only the first input. Let $Y$ share part of that input and add a new one. Write the unknown weights as $s,t,h$, with $s>0$ and $h\ge0$.

$$
X=\mu_X+sZ_1,\qquad Y=\mu_Y+tZ_1+hZ_2 .
$$

By Section 5.1 the rows $(s,0)$ and $(t,h)$ give three equations. Solve them in order.

$$
\begin{aligned}
s^2+0^2=a &\quad\Longrightarrow\quad s=\sqrt a,\\
st+0h=c &\quad\Longrightarrow\quad t=c/s=c/\sqrt a,\\
t^2+h^2=b &\quad\Longrightarrow\quad h^2=b-t^2=b-c^2/a,\\
&\quad\Longrightarrow\quad h=\sqrt{b-c^2/a}.
\end{aligned}
$$

The last square root is real because $b-c^2/a=\Delta/a\ge0$. Our lower triangular matrix $L$ and its check are

$$
L=\begin{pmatrix}\sqrt a&0\\c/\sqrt a&\sqrt{b-c^2/a}\end{pmatrix},
\qquad
LL^T=\begin{pmatrix}
a&c\\c&c^2/a+(b-c^2/a)
\end{pmatrix}=\Sigma .
$$

For $a,b>0$, substitute $a=\sigma_X^2$, $b=\sigma_Y^2$ and $c=\rho\sigma_X\sigma_Y$. Then $c/\sqrt a=\rho\sigma_Y$ and $b-c^2/a=\sigma_Y^2(1-\rho^2)$. The controls from the pen analogy are

$$
\begin{aligned}
X&=\mu_X+\sigma_X Z_1,\\
Y&=\mu_Y+\sigma_Y\left(\rho Z_1+\sqrt{1-\rho^2}\,Z_2\right).
\end{aligned}
$$

The squared weights inside the parentheses add to $\rho^2+(1-\rho^2)=1$. This is how the second control keeps vertical variance fixed as we change the tilt. At $\rho=\pm1$ the second weight vanishes. The points lie on the line $Y-\mu_Y=(c/a)(X-\mu_X)$.

<!-- page -->

### 5.4 Why adding Gaussian inputs still gives a Gaussian

The preceding algebra used only means, variances and independence. To establish the shape of the distribution, take two independent standard normals $U,V$. Their joint density at $(u,v)$ is

$$
\phi(u)\phi(v)=\frac{1}{2\pi}e^{-(u^2+v^2)/2}.
$$

It depends only on squared distance from the origin. We will turn the coordinate axes so that a chosen sum becomes the first coordinate.

Choose constants $p,q$, at least one nonzero, and put $r=\sqrt{p^2+q^2}$. Define two new coordinates

$$
S=\frac{pU+qV}{r},\qquad T=\frac{-qU+pV}{r}.
$$

The rows of weights have length one, and their dot product is $(-pq+qp)/r^2=0$. This is a rotation. To check lengths directly, use lowercase values $s,t$ for the transformed $u,v$.

$$
\begin{aligned}
s^2+t^2
&=\frac{(pu+qv)^2+(-qu+pv)^2}{r^2}\\
&=\frac{p^2u^2+2pquv+q^2v^2+q^2u^2-2pquv+p^2v^2}{r^2}\\
&=\frac{(p^2+q^2)(u^2+v^2)}{r^2}=u^2+v^2.
\end{aligned}
$$

The determinant is $(p/r)(p/r)-(q/r)(-q/r)=1$. Every tiny tile rotates into a tile of equal area at the same radius. It carries the same probability. Dividing that probability by area and letting tile sizes shrink gives the new density

$$
f_{ST}(s,t)=\frac{1}{2\pi}e^{-(s^2+t^2)/2}=\phi(s)\phi(t).
$$

Consequently $S,T$ are again independent standard normals. In particular $pU+qV=rS\sim N(0,p^2+q^2)$. If both weights vanish, the sum is simply zero.

<!-- page -->

### 5.5 All weighted sums and all subsets

We can now handle a sum of any number of independent standard normals. Combine the first two terms into a single scaled standard normal as in Section 5.4. The new variable is independent of all unused inputs because it depends only on the first two.

For three inputs with weights $p,q,h$ and $r=\sqrt{p^2+q^2}>0$, the two successive steps give

$$
\begin{aligned}
pZ_1+qZ_2+hZ_3
&=r S+hZ_3\\
&=\sqrt{r^2+h^2}\,W
=\sqrt{p^2+q^2+h^2}\,W,
\end{aligned}
$$

where $W$ is standard normal. Each additional term adds the square of its coefficient to the variance. Skip zero coefficients. If all vanish, the result is constant.

For $\mathbf X=\boldsymbol\mu+A\mathbf Z$, expand an arbitrary weighted sum of the outputs. Define $g_j=\sum_i w_i A_{ij}$, the total coefficient on input $j$.

$$
\begin{aligned}
\mathbf w^T\mathbf X
&=\sum_i w_i\left(\mu_i+\sum_j A_{ij}Z_j\right)\\
&=\sum_i w_i\mu_i+\sum_j\left(\sum_i w_iA_{ij}\right)Z_j\\
&=\mathbf w^T\boldsymbol\mu+\sum_j g_j Z_j .
\end{aligned}
$$

The last expression is Gaussian. Its variance is $\sum_j g_j^2$, which is also $\mathbf w^T\Sigma\mathbf w$ by Section 4.2. Thus

$$
\mathbf w^T\mathbf X\sim
N(\mathbf w^T\boldsymbol\mu,\mathbf w^T\Sigma\mathbf w).
$$

**Marginals.** Choose one weight equal to one and all others zero. We obtain $X_i\sim N(\mu_i,\Sigma_{ii})$. To keep several coordinates, keep the corresponding rows of $A$ and entries of $\boldsymbol\mu$. The remaining vector is jointly Gaussian by the recipe itself. Its covariance is the table of dot products of the retained rows, so we keep the matching rows **and** columns of $\Sigma$.

<!-- page -->

### 5.6 Why the mean and covariance determine the Gaussian

Could two different input matrices $A$ with the same $AA^T$ produce different Gaussian laws? We will show that we can rewrite either recipe in the same lower triangular form. We first need a way to remove a coefficient without changing the output.

Suppose two input columns have coefficients $p,q$ in the row we are working on. Use Section 5.4 to replace the two inputs $U,V$ with $S,T$. The contribution $pU+qV$ becomes $rS+0T$. The inputs are still independent standard normals. To update **all** the other rows, undo the rotation.

$$
\begin{aligned}
pS-qT&=[p(pU+qV)-q(-qU+pV)]/r=rU,\\
qS+pT&=[q(pU+qV)+p(-qU+pV)]/r=rV.
\end{aligned}
$$

The contribution in a different row with coefficients $g,h$ therefore becomes

$$
gU+hV=\frac{gp+hq}{r}S+\frac{-gq+hp}{r}T .
$$

In particular, two zero coefficients stay zero. Skip the operation if $r=0$.

### Work down the rows

1. If there are fewer than $d$ inputs, add independent ones with zero coefficients until there are $d$.
2. Work through rows $i=1,\ldots,d$. At the start of **each** row, inspect its entries from column $i$ onward. If they are all zero, insert an all-zero column at $i$, shifting the old columns right. Supply a fresh independent input for that column and go to the next row.
3. Otherwise, combine column $i$ with each later column in turn. This moves all remaining weight in row $i$ into column $i$. For example, row 1 finishes with zeros after column 1. Working on row 2 uses columns 2 onward, preserving those zeros in row 1.
4. If a diagonal coefficient remains negative, reverse the sign of that entire column and its normal input. A standard normal has the same density at $z$ and $-z$. Discard unused columns beyond $d$.

The result is a lower triangular matrix $L$ with nonnegative diagonal. Each rotation preserved the outputs and the joint law of the inputs. The new representation therefore preserves the distribution of every measurement.

<!-- page -->

### 5.7 A unique triangular recipe

Why insert a zero column when a row has no remaining variation? If the first reading is constant and the second is $Z_1$, the input $Z_1$ still matters for the second row. By inserting a zero first column, we can use this input in column 2. No later row uses the new input multiplied by the zero column. We now have $LL^T=\Sigma$ by Section 5.1.

This convention makes $L$ computable from $\Sigma$ alone. Suppose columns $1,\ldots,i-1$ have been calculated. In row $i$ there are zeros after column $i$. Matching its squared length gives

$$
\Sigma_{ii}=\sum_{k=1}^{i-1}L_{ik}^2+L_{ii}^2,\qquad
L_{ii}=\sqrt{\Sigma_{ii}-\sum_{k=1}^{i-1}L_{ik}^2}.
$$

A sum with no terms is zero. For each later row $j>i$, match its dot product with row $i$. When $L_{ii}>0$,

$$
\begin{aligned}
\Sigma_{ji}&=\sum_{k=1}^{i-1}L_{jk}L_{ik}+L_{ji}L_{ii},\\
L_{ji}L_{ii}&=\Sigma_{ji}-\sum_{k=1}^{i-1}L_{jk}L_{ik},\\
L_{ji}&=\frac{\Sigma_{ji}-\sum_{k=1}^{i-1}L_{jk}L_{ik}}{L_{ii}} .
\end{aligned}
$$

When $L_{ii}=0$, use the zero column convention. Every entry is now fixed by the covariance. All Gaussian recipes with these parameters therefore give the same distribution, even if individual draws from the recipes look different.

For positive definite $\Sigma$, this factorization $\Sigma=LL^T$ with positive diagonal is called the **Cholesky factorization**. The matrix $L$ is the Cholesky factor. We have proved how to find it if a generator exists. We still need to show that the procedure works when someone gives us only a proposed covariance matrix.

<!-- page -->

### 5.8 Why every valid covariance has a generator

Consider a symmetric positive semidefinite table with $d$ rows. The case $d=1$ is just a variance $a\ge0$ and factor $\sqrt a$. For $d>1$, group its entries into four rectangular pieces, called **blocks**.

$$
\Sigma=\begin{pmatrix}a&\mathbf r^T\\\mathbf r&B\end{pmatrix}.
$$

Here $a$ is the first variance, $\mathbf r$ lists the covariances below it, and $B$ contains the last $d-1$ rows and columns after removing the first of each. For weights consisting of a number $u$ followed by a column $\mathbf v$, the variance expression is

$$
a u^2+2u\,\mathbf r^T\mathbf v+\mathbf v^T B\mathbf v.
$$

If $a>0$, set $u=-\mathbf r^T\mathbf v/a$. Write $t=\mathbf r^T\mathbf v$. Substitution gives

$$
\begin{aligned}
0&\le a(t^2/a^2)-2t^2/a+\mathbf v^TB\mathbf v\\
&=\mathbf v^TB\mathbf v-t^2/a
=\mathbf v^T(B-\mathbf r\mathbf r^T/a)\mathbf v .
\end{aligned}
$$

The last step uses $t^2=(\mathbf v^T\mathbf r)(\mathbf r^T\mathbf v)$. Thus $C=B-\mathbf r\mathbf r^T/a$ is itself positive semidefinite. For positive definite $\Sigma$, $a>0$ by taking only the first weight nonzero. Then every nonzero $\mathbf v$ gives strict inequality, so $C$ is positive definite too.

Repeat with the smaller table $C$ until only one number remains. If $C=HH^T$ is the factorization obtained this way, form

$$
L=\begin{pmatrix}\sqrt a&\mathbf 0^T\\ \mathbf r/\sqrt a&H\end{pmatrix},
\qquad LL^T=
\begin{pmatrix}a&\mathbf r^T\\\mathbf r&\mathbf r\mathbf r^T/a+C\end{pmatrix}
=\Sigma .
$$

Here $\mathbf 0$ is a column of zeros. If $a=0$, each two-coordinate test in Section 5.2 forces the corresponding entry of $\mathbf r$ to vanish. Use a zero first column and factor $B$ directly. It passes the same test on all weights by taking $u=0$. This completes the construction in every case.

<!-- page -->

### 5.9 Density from the controls, one row at a time

Assume positive definite $\Sigma$ and take its Cholesky factor $L$. Write $\mathbf X=\boldsymbol\mu+L\mathbf Z$. Given a point $\mathbf x$, we can uniquely recover all the inputs. At step $i$ the earlier ones are already known.

$$
x_i=\mu_i+\sum_{j=1}^{i-1}L_{ij}z_j+L_{ii}z_i,
\qquad
z_i=\frac{x_i-\mu_i-\sum_{j=1}^{i-1}L_{ij}z_j}{L_{ii}}.
$$

For the first row, $X_1=\mu_1+L_{11}Z_1$ has density $\phi(z_1)/L_{11}$. For row $i$, fixing the earlier readings fixes the first $i-1$ inputs. The new input $Z_i$ is independent of those readings. Its coefficient $L_{ii}$ is positive, so Section 2.1 gives the conditional density

$$
f_{X_i\mid X_1,\ldots,X_{i-1}}(x_i\mid x_1,\ldots,x_{i-1})
=\frac{\phi(z_i)}{L_{ii}} .
$$

Why multiply these densities? Write $f_{1:i}$ for the joint density of the first $i$ outputs at their given values. By the conditional density rule the $i$th factor is $f_{1:i}/f_{1:i-1}$ for $i>1$. Multiplying the first three gives $f_{1:1}(f_{1:2}/f_{1:1})(f_{1:3}/f_{1:2})=f_{1:3}$. Every intermediate density cancels in the same way.

The symbol $\prod$ means multiply the indexed factors. Multiplying all $d$ terms and collecting their exponents gives

$$
\begin{aligned}
f_{\mathbf X}(\mathbf x)
&=\prod_{i=1}^d\frac{e^{-z_i^2/2}}{\sqrt{2\pi}\,L_{ii}}\\
&=\frac{\exp(-\tfrac12\sum_{i=1}^d z_i^2)}
{(2\pi)^{d/2}\prod_{i=1}^d L_{ii}}.
\end{aligned}
$$

This expression is already a practical algorithm. Solve for the inputs, add their squares and multiply the diagonal entries. The next page explains the compact formula from Section 4.

<!-- page -->

### 5.10 Why the determinant and inverse appear

**The volume factor.** In a triangular transformation the first coordinate scales by $L_{11}$. At fixed first coordinate the second scales by $L_{22}$ plus a fixed shift. The shift moves the slice without changing its length. Continuing down the rows, each new side contributes a factor $L_{ii}$ to the volume. Thus a unit box has transformed volume $\prod_i L_{ii}$. All these factors are positive and there is no reversal.

The transpose $L^T$ has zeros below its diagonal. Reading the coordinates in reverse order gives the same argument and the same volume factor. Applying $L^T$ and then $L$ multiplies the two factors. Therefore

$$
\det\Sigma=\det(LL^T)=\left(\prod_i L_{ii}\right)^2>0,
\qquad
\sqrt{\det\Sigma}=\prod_i L_{ii}.
$$

**The distance.** Put $\mathbf h=\mathbf x-\boldsymbol\mu$. Forward substitution gives $\mathbf z=L^{-1}\mathbf h$. To undo $LL^T$, first undo $L$ and then $L^T$. Transposing $L^{-1}L=I_d$ and $LL^{-1}=I_d$ shows that $(L^{-1})^T$ undoes $L^T$ from either side. Hence $\Sigma^{-1}=(L^{-1})^TL^{-1}$.

$$
\begin{aligned}
\sum_i z_i^2
&=\mathbf z^T\mathbf z=(L^{-1}\mathbf h)^T(L^{-1}\mathbf h)\\
&=\mathbf h^T(L^{-1})^TL^{-1}\mathbf h\\
&=\mathbf h^T\Sigma^{-1}\mathbf h=D^2(\mathbf x).
\end{aligned}
$$

Substitute these two identities into the last line of Section 5.9.

$$
f_{\mathbf X}(\mathbf x)=
\frac{\exp(-D^2(\mathbf x)/2)}{(2\pi)^{d/2}\sqrt{\det\Sigma}} .
$$

The transformation $\mathbf x\mapsto L^{-1}(\mathbf x-\boldsymbol\mu)$ is called **whitening**. Here it recovers independent standard normals. To see why the transformed covariance is the identity, write $K=L^{-1}$. For any centered input $\mathbf H$ of covariance $\Sigma$, the output $K\mathbf H$ has mean zero and covariance

$$
\begin{aligned}
E[(K\mathbf H)(K\mathbf H)^T]
&=K E[\mathbf H\mathbf H^T]K^T=K\Sigma K^T\\
&=KLL^TK^T=(KL)(KL)^T=I_d I_d^T=I_d.
\end{aligned}
$$

Thus whitening removes linear correlation even for non-Gaussian data, although the outputs can remain dependent.

<!-- page -->

### 5.11 Expand the two-coordinate density

Use the short names from Section 4.1 with $a>0$ and $\Delta=ab-c^2>0$. Subtract the means and write the offsets as $u=x-\mu_X$ and $v=y-\mu_Y$. From the two-by-two inverse in Section 2.5,

$$
\Sigma^{-1}=\frac1\Delta\begin{pmatrix}b&-c\\-c&a\end{pmatrix}.
$$

Multiply on the right by the column of offsets, then on the left by its transpose.

$$
\begin{aligned}
D^2
&=\frac1\Delta\begin{pmatrix}u&v\end{pmatrix}
\begin{pmatrix}bu-cv\\-cu+av\end{pmatrix}\\
&=\frac{bu^2-cuv-cuv+av^2}{\Delta}
=\frac{bu^2-2cuv+av^2}{ab-c^2}.
\end{aligned}
$$

For $d=2$, $(2\pi)^{d/2}=2\pi$. The complete density is

$$
f_{XY}(x,y)=\frac{1}{2\pi\sqrt{\Delta}}
\exp\!\left[-\frac{bu^2-2cuv+av^2}{2\Delta}\right].
$$

The minus sign **inside** the quadratic is important. When $c>0$ and the offsets have matching signs, the product $cuv$ is positive. Subtracting $2cuv$ reduces the distance compared with flipping one sign. This is why A and B have different heights on the map.

### A second way to compute the same distance

Undo the two controls from Section 5.3 in order. The first gives $z_1=u/\sqrt a$. Substituting it into the second gives

$$
v=\frac{c}{\sqrt a}\frac{u}{\sqrt a}+\sqrt{b-c^2/a}\,z_2,
\qquad z_2=\frac{v-(c/a)u}{\sqrt{b-c^2/a}} .
$$

Since $D^2=z_1^2+z_2^2$,

$$
D^2=\frac{u^2}{a}+\frac{[v-(c/a)u]^2}{b-c^2/a}.
$$

The second term measures the remaining surprise in $Y$ after seeing $X$.

<!-- page -->

### 5.12 Predict a missing coordinate

Assume $a>0$ and $\Delta>0$. When we know $X=x$, the equation $X=\mu_X+\sqrt a\,Z_1$ fixes $Z_1=(x-\mu_X)/\sqrt a$. Independence leaves $Z_2$ standard normal. In the second row substitute for $Z_1$.

$$
\begin{aligned}
Y\mid X=x
&=\mu_Y+\frac{c}{\sqrt a}\frac{x-\mu_X}{\sqrt a}
  +\sqrt{b-c^2/a}\,Z_2\\
&=\mu_Y+\frac ca(x-\mu_X)+\sqrt{b-c^2/a}\,Z_2 .
\end{aligned}
$$

Write $m(x)=\mu_Y+(c/a)(x-\mu_X)$ and $s^2=b-c^2/a$. The conditional distribution is $N(m(x),s^2)$. To justify fixing an exact continuous reading, use the smooth conditional density from Section 2.2. We know $\Delta=a s^2$ and the last expression for $D^2$ in Section 5.11. Thus

$$
\begin{aligned}
f_{XY}(x,y)
&=\frac{e^{-u^2/(2a)}}{\sqrt{2\pi a}}
  \frac{e^{-(y-m(x))^2/(2s^2)}}{\sqrt{2\pi s^2}},\\
f_X(x)&=\frac{e^{-u^2/(2a)}}{\sqrt{2\pi a}},\\
f_{Y\mid X}(y\mid x)&=\frac{f_{XY}(x,y)}{f_X(x)}
=\frac{e^{-(y-m(x))^2/(2s^2)}}{\sqrt{2\pi s^2}}.
\end{aligned}
$$

Here $f_X(x)>0$ for every real $x$. The division cancels the first factor. We never divide by the zero probability of a single point.

**Two consequences.** The slope $c/a$ gives the change in predicted mean per unit of $X$. Also $s^2=b[1-c^2/(ab)]=b(1-\rho^2)$. This remaining variance is the same at every $x$ in the model. To predict in reverse, exchange the names $X,Y$ and $a,b$. The covariance $c$ stays the same, giving

$$
X\mid Y=y\sim N\!\left(\mu_X+\frac cb(y-\mu_Y),\,a-c^2/b\right).
$$

<!-- page -->

### 5.13 Read the slice through the tracker

For the tracker, $a=b=4$, $c=3$ and both means are zero. At $X=2$ the conditional mean and variance are

$$
m(2)=0+\frac34(2-0)=1.5,\qquad
s^2=4-\frac{3^2}{4}=\frac74 .
$$

The most likely neighborhood is around $Y=1.5$ cm. The remaining SD is $\sqrt7/2\approx1.323$ cm, down from 2 cm. Compare the point you chose in Section 3.2 with the orange dot.

![At left the line fixes a horizontal error of 2 cm. At right the orange curve shows the vertical error after that reading. Both curves have area one.](figures/ch12-slice.svg)

The density of $Y$ alone uses all horizontal errors. The conditional curve uses a single slice of the joint hill and rescales its area to one. This is why the orange peak can be higher than the green peak.

### Why use the conditional mean as a prediction?

Choose a prediction $t$ and measure the cost by squared error $(Y-t)^2$. At the given $x$, write $m=m(x)$. Add and subtract $m$ and expand.

$$
\begin{aligned}
E[(Y-t)^2\mid X=x]
&=E[((Y-m)+(m-t))^2\mid X=x]\\
&=s^2+2(m-t)E[Y-m\mid X=x]+(m-t)^2\\
&=s^2+2(m-t)(m-m)+(m-t)^2\\
&=s^2+(m-t)^2 .
\end{aligned}
$$

The smallest possible expected cost is $s^2$, attained at $t=m$. This argument needs only a finite conditional variance. The Gaussian assumption supplied the simple formula for $m(x)$.

<!-- page -->

### 5.14 Condition on several coordinates

Suppose we have $d$ jointly Gaussian readings with positive definite covariance. We observe $m$ coordinates, where $1\le m<d$. Move them to the front by reordering the mean and the same rows and columns of the covariance. Compute the Cholesky factor **after** reordering.

Call the observed vector $\mathbf O$ and the remaining vector $\mathbf R$. Split the inputs into the first $m$ standard normals $\mathbf U$ and the other $d-m$ standard normals $\mathbf V$. The two groups are independent. Write the corresponding pieces of the mean as $\boldsymbol\mu_O,\boldsymbol\mu_R$. The lower triangular factor has this form.

$$
L=\begin{pmatrix}F&0\\G&H\end{pmatrix},
\qquad
\begin{aligned}
\mathbf O&=\boldsymbol\mu_O+F\mathbf U,\\
\mathbf R&=\boldsymbol\mu_R+G\mathbf U+H\mathbf V.
\end{aligned}
$$

Here $F$ is $m\times m$, $G$ is $(d-m)\times m$, $H$ is $(d-m)\times(d-m)$ and $0$ denotes an $m\times(d-m)$ rectangle of zeros. This block ensures that the observed readings use none of $\mathbf V$. Given $\mathbf O=\mathbf o$, proceed in three steps.

1. Solve $F\mathbf u=\mathbf o-\boldsymbol\mu_O$ by forward substitution. The diagonal entries of $F$ are positive, so this fixes every component of $\mathbf U$.
2. Put these values into the second equation. Only $H\mathbf V$ remains random. By independence its distribution is unchanged.
3. Its mean is zero. Its covariance is $HH^T$ by the row calculation in Section 5.1.

For instance, the first remaining reading uses the first row of $G$ as weights on the known inputs, and the first row of $H$ as weights on the new inputs. We repeat this row by row. Consequently

$$
\mathbf R\mid\mathbf O=\mathbf o\sim
N_{d-m}(\boldsymbol\mu_R+G\mathbf u,\,HH^T).
$$

**Check with two measurements.** For $m=1,d=2$ we have $F=(\sqrt a)$, $G=(c/\sqrt a)$ and $H=(\sqrt{b-c^2/a})$. The first step gives $u=(x-\mu_X)/\sqrt a$, so $Gu=c(x-\mu_X)/a$. The final covariance is $b-c^2/a$. These are exactly the two terms from Section 5.12.

<!-- page -->

### 5.15 Independence and a trap with normal marginals

For a **jointly Gaussian** pair with positive variances, zero covariance implies independence. To see why, set $c=0$ in the two controls of Section 5.3.

$$
X=\mu_X+\sqrt a\,Z_1,\qquad
Y=\mu_Y+\sqrt b\,Z_2 .
$$

These use independent inputs separately. If one variance is zero, that coordinate is constant and independent of the other as well. Conversely, independence implies zero covariance whenever the second moments exist. In higher dimensions, a diagonal covariance gives independent Gaussian coordinates by choosing $L$ diagonal with entries $\sqrt{\Sigma_{ii}}$.

### A pair that fools two separate checks

Draw a standard normal $U$ and independently flip a fair coin. Let $S=1$ for heads and $S=-1$ for tails. Set $X=U$ and $Y=SU$.

- $X$ is standard normal. For $Y$, half the time we use $U$ and half the time $-U$. The two distributions coincide by symmetry, so $Y$ is also standard normal.
- Both means are zero. Independence of the sign and input gives

$$
\begin{aligned}
\operatorname{Cov}(X,Y)
&=E[XY]=E[SU^2]=E[S]E[U^2]\\
&=[(1/2)(1)+(1/2)(-1)](1)=0 .
\end{aligned}
$$

Yet $|Y|=|X|$ always. For a direct test, let $p=P(|X|\le1)$, with $0<p<1$. Then $P(|X|\le1,|Y|\le1)=p$, while independence would give $p^2<p$.

We can prove the failure of joint Gaussianity in another way. The variance of $X+Y$ is $1+2(0)+1=2$. A jointly Gaussian pair would give $X+Y\sim N(0,2)$, with probability zero of being exactly zero. In our experiment $X+Y=0$ every time the coin shows tails, and on heads $2U=0$ has probability zero. So $P(X+Y=0)=1/2$.

> Two ordinary bell-shaped shadows can come from a cloud shaped like a cross. Examine the pairs and their projections before trusting the model.

<!-- page -->

### 5.16 Find the directions of the ellipse

We want perpendicular directions in which the two projections have zero covariance. The following idea lets the covariance matrix tell us where to look.

An **eigenvector** of a square matrix $\Sigma$ is a nonzero column $\mathbf e$ satisfying $\Sigma\mathbf e=\lambda\mathbf e$ for a number $\lambda$ called its **eigenvalue**. Multiplying by $\Sigma$ scales that vector along its own line. Divide by the length to make $\mathbf e$ a unit vector. Then

$$
\operatorname{Var}(\mathbf e^T\mathbf X)
=\mathbf e^T\Sigma\mathbf e
=\mathbf e^T(\lambda\mathbf e)=\lambda\|\mathbf e\|^2=\lambda .
$$

In particular $\lambda>0$ for positive definite $\Sigma$. In two dimensions write $\mathbf e=(p,r)^T$. Before choosing the length, solve for the possible $\lambda$.

$$
\begin{aligned}
ap+cr=\lambda p&\quad\Longrightarrow\quad (a-\lambda)p+cr=0,\\
cp+br=\lambda r&\quad\Longrightarrow\quad cp+(b-\lambda)r=0.
\end{aligned}
$$

If the coefficient matrix were invertible, multiplying by its inverse would force $p=r=0$. A nonzero solution needs determinant zero, which makes the equations dependent or leaves a zero row. Expand the determinant and complete the square.

$$
\begin{aligned}
(a-\lambda)(b-\lambda)-c^2&=0,\\
\lambda^2-(a+b)\lambda&=c^2-ab,\\
\left(\lambda-\frac{a+b}{2}\right)^2
&=c^2-ab+\frac{a^2+2ab+b^2}{4}\\
&=\frac{(a-b)^2+4c^2}{4}.
\end{aligned}
$$

Take both square roots and add $(a+b)/2$ to obtain the two values

$$
\lambda_\pm=\frac{a+b\pm\sqrt{(a-b)^2+4c^2}}{2}.
$$

For $c\ne0$, choose $p=c,r=\lambda-a$. The first equation gives $(a-\lambda)c+c(\lambda-a)=0$. The second gives $c^2-(b-\lambda)(a-\lambda)=0$ by the determinant condition. Normalize this vector to length one. For $c=0$ the coordinate axes already work.

<!-- page -->

### 5.17 Read the lengths of the axes

Let $\mathbf e_+,\mathbf e_-$ be unit eigenvectors for distinct eigenvalues $\lambda_+,\lambda_-$. Since $\Sigma$ is symmetric, the same product can be read two ways.

$$
\begin{aligned}
\mathbf e_+^T\Sigma\mathbf e_-&=\lambda_-\mathbf e_+^T\mathbf e_-,\\
(\Sigma\mathbf e_+)^T\mathbf e_-&=\lambda_+\mathbf e_+^T\mathbf e_- .
\end{aligned}
$$

The left sides are equal because $\Sigma^T=\Sigma$. Subtract to get $(\lambda_+-\lambda_-)\mathbf e_+^T\mathbf e_-=0$. The first factor is nonzero. The dot product must vanish. If the eigenvalues coincide, Section 5.16 forces $a=b,c=0$ and we can use any perpendicular unit directions.

Write $\mathbf h=\mathbf x-\boldsymbol\mu$ and take its projections $s=\mathbf e_+^T\mathbf h$ and $t=\mathbf e_-^T\mathbf h$. Then $\mathbf h=s\mathbf e_++t\mathbf e_-$ because subtracting those terms leaves a vector perpendicular to both directions in the plane, which can only be zero.

From $\Sigma\mathbf e=\lambda\mathbf e$, multiply by $\Sigma^{-1}$ and divide by $\lambda$ to get $\Sigma^{-1}\mathbf e=\mathbf e/\lambda$. With positive definite covariance,

$$
\begin{aligned}
D^2
&=(s\mathbf e_++t\mathbf e_-)^T
  \left(\frac{s}{\lambda_+}\mathbf e_++\frac{t}{\lambda_-}\mathbf e_-\right)\\
&=\frac{s^2}{\lambda_+}(1)
  +st\left(\frac1{\lambda_-}+\frac1{\lambda_+}\right)(0)
  +\frac{t^2}{\lambda_-}(1)\\
&=\frac{s^2}{\lambda_+}+\frac{t^2}{\lambda_-}.
\end{aligned}
$$

Set $D^2=q$ for $q>0$. Dividing by $q$ gives the equation of a circle in the rescaled coordinates $s/\sqrt{q\lambda_+}$ and $t/\sqrt{q\lambda_-}$. Undoing the scaling produces an ellipse with distances from the center to its tips, called **semiaxis lengths**, of $\sqrt{q\lambda_+}$ and $\sqrt{q\lambda_-}$. Equal eigenvalues give a circle on equally scaled axes.

<!-- page -->

### 5.18 Why the principal directions are useful

These perpendicular directions of variation are called **principal axes**. To see why the long axis matters in AI, suppose a system has space to store only one number from a centered pair. It chooses a unit direction $\mathbf w$ and stores the projection along that direction. How much variation can this one number retain?

Write $\mathbf w=p\mathbf e_++r\mathbf e_-$. Perpendicularity gives $\|\mathbf w\|^2=p^2+r^2=1$. As in the distance calculation, the cross terms vanish.

$$
\begin{aligned}
\operatorname{Var}(\mathbf w^T\mathbf X)
&=\mathbf w^T\Sigma\mathbf w\\
&=(p\mathbf e_++r\mathbf e_-)^T
(p\lambda_+\mathbf e_++r\lambda_-\mathbf e_-)\\
&=p^2\lambda_++r^2\lambda_-\\
&=p^2\lambda_++(1-p^2)\lambda_-\\
&=\lambda_-+p^2(\lambda_+-\lambda_-).
\end{aligned}
$$

Since $0\le p^2\le1$ and $\lambda_+\ge\lambda_-$, the largest variance is $\lambda_+$, attained when $p^2=1$. The smallest is $\lambda_-$, attained at $p=0$. The method of finding directions of maximum variance is called **principal component analysis** (PCA). This variance result requires a covariance matrix, even when the data have a different shape from a Gaussian.

### What happens to dependence?

Let $\mathbf H=\mathbf X-\boldsymbol\mu$. The covariance of the two centered projections is

$$
\begin{aligned}
E[(\mathbf e_+^T\mathbf H)(\mathbf e_-^T\mathbf H)]
&=E[\mathbf e_+^T\mathbf H\mathbf H^T\mathbf e_-]\\
&=\mathbf e_+^T\Sigma\mathbf e_-\\
&=\lambda_-\,\mathbf e_+^T\mathbf e_-=0 .
\end{aligned}
$$

In the first step we transposed the second scalar, which leaves it unchanged. The projections are jointly Gaussian when the original pair is, because each is a weighted sum of the same independent normal inputs. Then zero covariance makes them independent. In general PCA guarantees only zero covariance. Its preferred direction also depends on the measurement units and need not predict the outcome we care about.

<!-- page -->

### 5.19 How much probability is inside a contour?

In two dimensions with positive definite covariance, whitening gives $D^2=Z_1^2+Z_2^2$ for a random draw. The event $D^2\le q$ for $q\ge0$ becomes a disk of radius $\sqrt q$ in the independent input plane. At radius $r$ the density is $e^{-r^2/2}/(2\pi)$.

Split the disk into thin circular rings. A ring from $r$ to $r+\delta$ has area

$$
\pi(r+\delta)^2-\pi r^2=2\pi r\delta+\pi\delta^2.
$$

Dividing by $\delta$ gives $2\pi r+\pi\delta$, which tends to $2\pi r$ as the thickness tends to zero. Multiply by the density and add over all radii using the integral from Chapter 9.

$$
P(D^2\le q)=\int_0^{\sqrt q}
\frac{e^{-r^2/2}}{2\pi}\,2\pi r\,dr
=\int_0^{\sqrt q} r e^{-r^2/2}\,dr .
$$

**Calculus recap.** A derivative measures change per unit input. The derivative of $e^u$ with respect to $u$ is $e^u$. The chain rule multiplies this rate by the rate of the inner expression $u=-r^2/2$, which is $-r$. Hence

$$
\frac{d}{dr}[-e^{-r^2/2}]=-e^{-r^2/2}(-r)=r e^{-r^2/2}.
$$

The integral of a derivative from one endpoint to another is the change in the original function. Evaluate at the upper end and subtract its value at zero.

$$
P(D^2\le q)=-e^{-(\sqrt q)^2/2}-(-e^0)=1-e^{-q/2}.
$$

| Squared cutoff $q$ | Distance cutoff $\sqrt q$ | Probability inside |
|---:|---:|---:|
| $1$ | $1$ | $0.39347$ |
| $4$ | $2$ | $0.86466$ |
| $5.99146$ | $2.44775$ | $0.95000$ |

Thus the orange contours in the three panels of Section 3.1 enclose about 86.5% of each model's probability. A finite sample can have a different fraction inside.

<!-- page -->

### 5.20 Choose a cutoff and check the dimension

Suppose a tracker keeps candidates inside a contour containing fraction $p$ of correct matches under its model, with $0<p<1$. In two dimensions we can solve directly for $q$. Recall that the natural logarithm $\ln$ undoes the exponential, so $\ln(e^u)=u$.

$$
\begin{aligned}
1-e^{-q/2}&=p,\\
e^{-q/2}&=1-p,\\
-q/2&=\ln(1-p),\\
q&=-2\ln(1-p).
\end{aligned}
$$

For $p=0.95$, we get $q=-2\ln(0.05)\approx5.99146$. A **probability region** is a set chosen to contain a specified probability under a model. This region describes a future error drawn from the assumed distribution. Its construction treats the mean and covariance as known.

### More coordinates change the reference distribution

The **chi-square distribution with $d$ degrees of freedom**, written $\chi^2_d$, is the distribution of a sum of squares of $d$ independent standard normals. Here the degrees of freedom count the independent squared inputs. By Section 5.10 a draw from a nonsingular $d$-dimensional Gaussian satisfies

$$
D^2(\mathbf X)=\sum_{i=1}^d Z_i^2\sim\chi^2_d,\qquad
E[D^2]=\sum_{i=1}^d E[Z_i^2]=\sum_{i=1}^d1=d .
$$

A **quantile** at probability $p$ for this continuous distribution is the cutoff $q$ with $P(D^2\le q)=p$. Use the chi-square quantile for the appropriate dimension. The disk calculation works specifically for $d=2$.

For example, for one coordinate $D^2=Z^2$. Write $\Phi(z)=P(Z\le z)$ for the standard normal cumulative distribution function (CDF). At $q=1$,

$$
P(Z^2\le1)=P(-1\le Z\le1)
=\Phi(1)-\Phi(-1)\approx0.68269 .
$$

This explains the difference between the familiar 68% interval and the 39% ellipse. A second independent input also has to fit within the same squared-distance limit.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Rebuild a generator from its table

An imaging device reports two numerical readings $X,Y$. Its documentation gives a joint Gaussian model with

$$
\boldsymbol\mu=\begin{pmatrix}3\\5\end{pmatrix},
\qquad
\Sigma=\begin{pmatrix}4&2\\2&10\end{pmatrix}.
$$

Find the marginal laws, construct a simulator and recover the random inputs from the readings $(5,0)$.

**Step 1. Read the parameters.** The diagonal gives $X\sim N(3,4)$ and $Y\sim N(5,10)$. Their SDs are $2$ and $\sqrt{10}$, respectively. The covariance is $2$, so $\rho=2/(2\sqrt{10})=1/\sqrt{10}\approx0.3162$. The determinant is $4(10)-2^2=36>0$. Together with $a=4>0$, this establishes positive definiteness.

**Step 2. Compute the weights.** Use Section 5.3.

$$
\begin{aligned}
\sqrt a&=\sqrt4=2,\\
c/\sqrt a&=2/2=1,\\
\sqrt{b-c^2/a}&=\sqrt{10-2^2/4}=\sqrt{10-1}=3.
\end{aligned}
$$

The simulator is $X=3+2Z_1$ and $Y=5+Z_1+3Z_2$, where $Z_1,Z_2$ are independent standard normals. This recovers the recipe from Section 4.3.

**Step 3. Run the simulator backward.** Given $x=5$ and $y=0$, solve one row at a time.

$$
\begin{aligned}
5=3+2z_1&\quad\Longrightarrow\quad z_1=(5-3)/2=1,\\
0=5+1+3z_2&\quad\Longrightarrow\quad z_2=(0-5-1)/3=-2.
\end{aligned}
$$

The squared distance is $1^2+(-2)^2=5$. Putting these values back into the generator gives $3+2(1)=5$ and $5+1+3(-2)=0$. The observed zero in the second coordinate required an unusually low second input because the first input pushed both readings upward.

<!-- page -->

### Example 2 · Easy · Detect an impossible specification

Two centered readings have proposed variances $4$ and $9$. An engineer proposes covariance $7$. Another proposes $6$. Can either model generate the readings?

**Step 1. Find the limit.** The determinant must be nonnegative.

$$
4(9)-c^2\ge0
\quad\Longrightarrow\quad c^2\le36
\quad\Longrightarrow\quad -6\le c\le6 .
$$

At $c=7$ the determinant is $36-49=-13$. This proposal fails. We can see exactly what goes wrong by considering $3X-2Y$. Under the proposed numbers,

$$
\begin{aligned}
\operatorname{Var}(3X-2Y)
&=3^2(4)+2(3)(-2)(7)+(-2)^2(9)\\
&=36-84+36=-12 .
\end{aligned}
$$

No random variable can have a negative variance.

**Step 2. Try the boundary.** At $c=6$ the determinant is $36-36=0$. Now $\operatorname{Var}(3X-2Y)=36-72+36=0$. Since the means are zero, $3X-2Y=0$ with probability one. Thus $Y=3X/2$.

**Step 3. Construct the possible model.** Take a single $Z\sim N(0,1)$ and set $X=2Z,\ Y=3Z$. The checks are

$$
\begin{aligned}
\operatorname{Var}(X)&=2^2(1)=4,\\
\operatorname{Var}(Y)&=3^2(1)=9,\\
\operatorname{Cov}(X,Y)&=E[(2Z)(3Z)]=6E[Z^2]=6 .
\end{aligned}
$$

Each coordinate has an ordinary bell-shaped density. Every pair lies on the same line, so the two-coordinate density formula would divide by zero.

**Practical decision.** Reject the first specification. For the second, simulate with one input and check whether a perfect relationship is physically plausible. If these numbers came from rounded measurements, look for the original precision before deciding that one channel is redundant.

<!-- page -->

### Example 3 · Medium · Measure the tilt of the tracker

Return to the tracker with zero means and covariance matrix

$$
\Sigma=\begin{pmatrix}4&3\\3&4\end{pmatrix}.
$$

Which direction has the most variation? How much does the other direction contribute?

**Step 1. Find both variances along the principal axes.** Here $a=b=4$ and $c=3$. Substitute into Section 5.16.

$$
\begin{aligned}
\lambda_\pm&=\frac{4+4\pm\sqrt{(4-4)^2+4(3)^2}}2\\
&=\frac{8\pm\sqrt{36}}2=\frac{8\pm6}2,\\
\lambda_+&=14/2=7,\qquad \lambda_-=2/2=1.
\end{aligned}
$$

**Step 2. Find the directions.** Write a vector as $(p,r)^T$. At $\lambda=7$, the first row gives $4p+3r=7p$, hence $3r=3p$ and $r=p$. At $\lambda=1$, the same row gives $4p+3r=p$, hence $3r=-3p$ and $r=-p$. Take $p=1$ and divide each vector by $\sqrt{1^2+1^2}=\sqrt2$.

$$
\mathbf e_+=\frac1{\sqrt2}\begin{pmatrix}1\\1\end{pmatrix},
\qquad
\mathbf e_-=\frac1{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix}.
$$

The other row checks both answers because $3+4=7$ and $3-4=-1$.

**Step 3. Interpret the variances.** The projection $(X+Y)/\sqrt2$ has variance 7 cm². The projection $(X-Y)/\sqrt2$ has variance 1 cm². The total is $7+1=8$ cm², the same as $4+4$ in the original directions. The long direction accounts for $7/8=87.5\%$ of this total.

On $D^2=4$, the two distances to the tips are $\sqrt{4(7)}=2\sqrt7\approx5.292$ cm and $\sqrt{4(1)}=2$ cm. Equal horizontal and vertical SDs do not imply a round cloud. The shared error stretches it along the upward diagonal.

<!-- page -->

### Example 4 · Medium · Choose between spots A and B

Both spots are $\sqrt8$ cm from the origin. Use the axes found in Example 3 to compare the density of a correct match at the two locations.

**Step 1. Project the points.** For A, the diagonal coordinates are $s=(2+2)/\sqrt2=2\sqrt2$ and $t=(2-2)/\sqrt2=0$. For B, $s=(2-2)/\sqrt2=0$ and $t=(2+2)/\sqrt2=2\sqrt2$. Therefore

$$
D_A^2=\frac{(2\sqrt2)^2}{7}+\frac{0^2}1=\frac87,\qquad
D_B^2=\frac{0^2}{7}+\frac{(2\sqrt2)^2}1=8 .
$$

As a check, the determinant is $4(4)-3^2=7$. The numerator $4x^2-6xy+4y^2$ equals $16-24+16=8$ at A and $16+24+16=56$ at B. Dividing each by 7 gives the same distances.

**Step 2. Compare heights.** Both points use the same normalizing factor. Write $f(A)$ and $f(B)$ for their joint densities in inverse square centimeters.

$$
\begin{aligned}
f(A)&=\frac{e^{-4/7}}{2\pi\sqrt7}\approx0.0339706,\\
f(B)&=\frac{e^{-4}}{2\pi\sqrt7}\approx0.0011018,\\
\frac{f(A)}{f(B)}&=\frac{e^{-4/7}}{e^{-4}}
=e^{-4/7+4}=e^{24/7}\approx30.83 .
\end{aligned}
$$

**Step 3. Apply the cutoff.** Since $8/7<5.99146<8$, the model's 95% ellipse includes A and excludes B. Both comparisons favor A under the assumed error model.

### What can we conclude?

For equally sized tiny patches around the spots, the model assigns about 31 times as much probability to the patch around A. Each individual point has probability zero. The density ratio alone gives no probability that A is the robot. We would also need to know how often other objects appear at each location, how often the tracker misses the robot and what the camera sees at each spot.

<!-- page -->

### Example 5 · Hard · Predict the sign and quantify the gain

A faulty camera reports only $X=2$ cm. Under the tracker model, find $P(Y>0\mid X=2)$ and compare two predictions of $Y$ for this same reading.

**Step 1. Recover the first input.** The generator is

$$
X=2Z_1,\qquad
Y=\frac32 Z_1+\frac{\sqrt7}{2}Z_2 .
$$

The observed $X$ gives $Z_1=2/2=1$. Hence $Y\mid X=2$ has mean $3/2$ cm and SD $\sqrt7/2$ cm.

**Step 2. Convert the sign question to a standard normal probability.** Multiply by 2, subtract 3 and divide by the positive number $\sqrt7$.

$$
\begin{aligned}
P(Y>0\mid X=2)
&=P\left(\frac32+\frac{\sqrt7}{2}Z_2>0\right)\\
&=P(3+\sqrt7 Z_2>0)\\
&=P\left(Z_2>-\frac3{\sqrt7}\right)\\
&=1-\Phi(-3/\sqrt7)=\Phi(3/\sqrt7)\\
&\approx\Phi(1.13389)\approx0.87158 .
\end{aligned}
$$

The last equality before rounding uses symmetry of the bell curve. The final value uses a standard normal CDF table or calculator. Without $X$, symmetry about zero would give probability $1/2$.

**Step 3. Compare expected squared errors.** The unconditional mean predicts $0$. The conditional mean predicts $1.5$. At this particular $x$, the formula from Section 5.13 gives the costs in square centimeters.

$$
\begin{aligned}
E[(Y-0)^2\mid X=2]&=\tfrac74+(1.5-0)^2=1.75+2.25=4,\\
E[(Y-1.5)^2\mid X=2]&=\tfrac74+(1.5-1.5)^2=1.75.
\end{aligned}
$$

The expected reduction for this reading is $4-1.75=2.25$ cm². At $X=0$ the predictions would coincide, so the gain would be zero. The uncertainty left after seeing $X$ is constant here, while the benefit over always guessing zero depends on the reading.

<!-- page -->

### Example 6 · Hard · Recover three hidden controls

A three-channel sensor has a joint Gaussian model. Its means and covariances are

$$
\boldsymbol\mu=(1,2,3)^T,\qquad
\Sigma=\begin{pmatrix}4&2&-2\\2&5&1\\-2&1&11\end{pmatrix}.
$$

The first two readings are 5 and 2. Find the distribution of the third. Then score a full reading $(5,2,3)^T$ by squared distance.

**Step 1. Build column 1 of $L$.** Matching the first variance gives $L_{11}=\sqrt4=2$. Divide the covariances below it by 2 to get $L_{21}=2/2=1$ and $L_{31}=-2/2=-1$.

**Step 2. Build columns 2 and 3.** Remove the contributions from earlier columns using Section 5.7.

$$
\begin{aligned}
L_{22}&=\sqrt{5-1^2}=\sqrt4=2,\\
L_{32}&=\frac{1-(-1)(1)}2=\frac22=1,\\
L_{33}&=\sqrt{11-(-1)^2-1^2}=\sqrt9=3.
\end{aligned}
$$

All three diagonal entries are positive. We have

$$
L=\begin{pmatrix}2&0&0\\1&2&0\\-1&1&3\end{pmatrix},
\qquad
\begin{aligned}
X_1&=1+2Z_1,\\
X_2&=2+Z_1+2Z_2,\\
X_3&=3-Z_1+Z_2+3Z_3 .
\end{aligned}
$$

**Step 3. Condition.** The first two rows fix $z_1=(5-1)/2=2$ and $z_2=(2-2-2)/2=-1$. Thus the third reading is $3-2-1+3Z_3=3Z_3$ with $Z_3$ still standard normal. Its conditional distribution is $N(0,9)$, compared with the marginal $N(3,11)$.

**Step 4. Score the full reading.** A third value of 3 requires $z_3=3/3=1$. The squared distance is $2^2+(-1)^2+1^2=6$. Even though the third reading equals its marginal mean, it sits one conditional SD above its predicted value. It contributes one unit to the total squared distance.

<!-- page -->

## 7. Python · Simulate and check the results

### 7.1 Start with uniform random numbers

Run the blocks in order or run `python 12-the-multivariate-gaussian.py` from the chapter directory. Install the packages with `python -m pip install numpy scipy scikit-learn`. I ran the code with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

We will generate independent standard normals with Chapter 9's rejection method, implement the triangular factor and simulate 200,000 tracker errors. Then we will use library routines to check the calculations.

A **seed** fixes the starting state of the random number generator for a repeatable run. For uniform $U$ between 0 and 1, `-np.log1p(-U)` computes $-\ln(1-U)$, an exponential proposal $y$ of rate one. Keep it with probability $e^{-(y-1)^2/2}$.

```python
import numpy as np

rng = np.random.default_rng(1200)
n = 200_000

def standard_draw(size):
    z = np.empty(size)
    filled = 0
    while filled < size:
        count = size - filled
        y = -np.log1p(-rng.random(count))
        chance = np.exp(-0.5 * (y - 1)**2)
        keep = y[rng.random(count) < chance]
        end = filled + len(keep)
        z[filled:end] = keep
        filled = end
    z[rng.random(size) < 0.5] *= -1
    return z

inputs = standard_draw(2 * n).reshape(n, 2)
print("Inputs", inputs.mean(0), inputs.var(0))
```

**Why this works.** For $y\ge0$ the proposal density times the chance of acceptance is $e^{-y}e^{-(y-1)^2/2}=e^{-y^2/2-1/2}$. The constant $e^{-1/2}$ cancels when we divide by the total acceptance probability. Giving each retained value an independent fair sign supplies the other half of the normal curve.

The array `empty` reserves space. The loop fills the next free positions with accepted proposals until no positions remain. The call `reshape(n, 2)` groups consecutive inputs into $n$ rows of two values each. The argument `0` in `mean(0)` and `var(0)` tells NumPy to combine rows separately for each column. The two observed means were $0.00005,0.00288$ and the variances were $0.99646,0.99861$.

<!-- page -->

### 7.2 Implement Cholesky from the row equations

The function below expects a real, finite, symmetric, positive definite table. The shape check requires two dimensions and equal numbers of rows and columns. The array `zeros` starts the unused upper triangle at zero. The indexing starts at 0, so `L[i, :i]` contains everything in row `i` strictly before the diagonal.

```python
def factor(table):
    S = np.asarray(table, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("Expected a square table")
    if not S.size or not np.isfinite(S).all():
        raise ValueError("Need a nonempty finite table")
    if not np.array_equal(S, S.T):
        raise ValueError("Expected symmetry")
    d = len(S)
    L = np.zeros((d, d))
    for i in range(d):
        row = L[i, :i]
        left = S[i, i] - row @ row
        if left <= 0:
            raise ValueError("Need positive definiteness")
        L[i, i] = np.sqrt(left)
        for j in range(i + 1, d):
            shared = L[j, :i] @ row
            L[j, i] = (S[j, i] - shared) / L[i, i]
    return L

mu = np.array([0., 0.])
sigma = np.array([[4., 3.], [3., 4.]])
L = factor(sigma)
print("Factor", L)
assert np.allclose(L @ L.T, sigma)
```

The operator `@` between vectors computes a dot product. For the first column, both slices are empty and the dot product is zero. The loop computes `left`, the part of this row's variance still to be explained. Taking its square root fills the diagonal. The inner loop removes the covariance already explained by earlier columns before dividing by the new diagonal.

The result has rows $(2,0)$ and $(1.5,1.32287566)$. The `assert` asks Python to stop if reconstructing $\Sigma$ fails. The function `allclose` allows tiny rounding differences.

The symmetry test here is exact because we type both copies of each entry. For measured data, inspect asymmetry and rounding before changing a table. If a variance is almost completely explained, subtracting two nearly equal numbers can lose accuracy. Use a tested numerical library for routine work.

<!-- page -->

### 7.3 Generate rows and recover the covariance

In the mathematics, $\mathbf x=\boldsymbol\mu+L\mathbf z$ uses columns. In Python, one observation occupies a row. Transposing gives $\mathbf x^T=\boldsymbol\mu^T+\mathbf z^T L^T$. Hence we multiply the input table on the right by `L.T`. NumPy adds the two mean entries to every row, an operation called **broadcasting**.

```python
def moments(rows):
    mean = rows.mean(axis=0)
    centered = rows - mean
    cov = (centered.T @ centered) / len(rows)
    return mean, cov

pairs = inputs @ L.T + mu
avg, observed = moments(pairs)
print("Tracker", avg, observed)
xpos, ypos = pairs.T
wide = (xpos + ypos) / np.sqrt(2)
narrow = (xpos - ypos) / np.sqrt(2)
print("Axes", wide.var(), narrow.var())

for rho in [-0.75, 0., 0.75]:
    u, v = inputs.T
    y_link = rho * u + np.sqrt(1 - rho**2) * v
    cloud = np.column_stack((u, y_link))
    print("Cloud", rho, moments(cloud)[1])
```

Why does the covariance estimate have the right shape? Let $C$ denote `centered`, an $n\times d$ table. Entry $(i,j)$ of $C^TC$ is $\sum_{k=1}^n C_{ki}C_{kj}$. Division by $n$ averages the paired products over the simulated collection, as in Chapter 11.

The tracker means were $0.00010$ and $0.00388$ cm. Its measured covariance and the target, both in cm², were

$$
\begin{pmatrix}3.98583&2.98980\\2.98980&3.99024\end{pmatrix}
\qquad\text{and}\qquad
\begin{pmatrix}4&3\\3&4\end{pmatrix}.
$$

The diagonal projections had variances $6.97784$ and $0.99823$, close to 7 and 1. The loop repeats the pen experiment with the same input columns each time. The call `column_stack` places the new outputs side by side. Their covariances were $-0.74723,0.00016,0.74745$. The second variances were $0.99724,0.99861,0.99756$. Changing the link moved the covariance while leaving the individual spreads nearly unchanged.

<!-- page -->

### 7.4 Reverse the generator and compute densities

Give `whiten` a table of rows, a matching mean vector and the lower triangular factor. Even a single observation must occupy a row, for example `[[2., 2.]]`. We will solve all rows at once, one coordinate at a time. No inverse matrix needs to be stored.

```python
def whiten(rows, mean, lower):
    delta = np.asarray(rows, dtype=float) - mean
    z = np.empty_like(delta, dtype=float)
    for i in range(len(lower)):
        shared = z[:, :i] @ lower[i, :i]
        z[:, i] = (delta[:, i] - shared) / lower[i, i]
    return z

def squared(rows, mean, lower):
    z = whiten(rows, mean, lower)
    return (z**2).sum(axis=1)

def density(rows, mean, lower):
    d = len(lower)
    d2 = squared(rows, mean, lower)
    scale = (2 * np.pi)**(d / 2) * lower.diagonal().prod()
    return np.exp(-d2 / 2) / scale

spots = np.array([[2., 2.], [2., -2.]])
dist = squared(spots, mu, L)
heights = density(spots, mu, L)
print("Spots", dist, heights, heights[0] / heights[1])
assert np.allclose(whiten(pairs, mu, L), inputs)
```

In `z[:, :i]` the first colon means all observations. The second slice keeps only the recovered columns, so the program never reads an unfilled entry. Multiplication by the earlier coefficients of row `i` gives one shared contribution per observation.

The option `axis=1` adds across the columns within each row. The method `diagonal()` extracts the positive diagonal entries, and `prod()` multiplies them. Section 5.10 showed that this product gives $\sqrt{\det\Sigma}$.

| Spot | Squared distance | Joint density per cm² |
|:---|---:|---:|
| A | $1.142857$ | $0.03397057$ |
| B | $8.000000$ | $0.00110178$ |

The calculated ratio was $30.83256$, agreeing with Example 4. The last check also verified that undoing the transformation recovered every original input pair to numerical precision.

<!-- page -->

### 7.5 Check probability regions and conditional predictions

For the region check, count how many simulated squared distances are below each cutoff. Taking the mean of true and false values treats them as ones and zeros. For the conditional check, draw fresh standard normals and apply the second row with $X$ fixed at 2.

```python
d2 = squared(pairs, mu, L)
cut = -2 * np.log(0.05)
print("Mean square distance", d2.mean())
print("One coordinate", (np.abs(xpos) <= 2).mean())
for q in [1., 4., cut]:
    print(q, (d2 <= q).mean(), 1 - np.exp(-q / 2))

a, c = sigma[0]
b = sigma[1, 1]
center = mu[1] + c / a * (2 - mu[0])
spread = np.sqrt(b - c**2 / a)
at_two = center + spread * standard_draw(n)
print("Conditional", at_two.mean(), at_two.var())
print("Above zero", (at_two > 0).mean())
print("Costs", (at_two**2).mean(),
      ((at_two - center)**2).mean())

band = ypos[np.abs(xpos - 2) < 0.05]
print("Narrow band", len(band), band.mean(), band.var())
```

| Event | Theory | Simulation |
|:---|---:|---:|
| $-2\le X\le2$ | 0.682689 | 0.683995 |
| $D^2\le1$ | 0.393469 | 0.395355 |
| $D^2\le4$ | 0.864665 | 0.864550 |
| $D^2\le5.99146$ (rounded cutoff) | 0.950000 | 0.950060 |
| $Y>0$ given $X=2$ | 0.871580 | 0.871115 |

The mean of $D^2$ was 1.99507. At $X=2$ the simulated mean and variance of $Y$ were 1.49620 and 1.74910. Predicting zero cost 3.98771 cm² per trial on average. Predicting 1.5 cost 1.74911 cm². Compare with 4 and 1.75 from Example 5.

**A second check.** Filtering the original cloud to $1.95<X<2.05$ left 2,383 rows. Their $Y$ mean was 1.46483 and variance 1.77389. This estimates a finite-band conditional law from far fewer observations. Narrowing the band makes the conditioning closer to $X=2$ while leaving fewer rows. An exact equality check would usually find none.

<!-- page -->

### 7.6 Try cases that can expose a mistake

A useful test includes data on which a tempting shortcut would fail. Recreate the random-sign example, try both covariance proposals from Example 2 and undo the three-channel generator from Example 6.

```python
sign = np.where(rng.random(n) < 0.5, -1., 1.)
first = inputs[:, 0]
second = sign * first
cross = np.column_stack((first, second))
print("Cross", moments(cross))
print("Exact cancellation", (first + second == 0).mean())

for off in (7., 6.):
    try:
        factor([[4., off], [off, 9.]])
    except ValueError as error:
        print("Rejected", off, error)
    else:
        raise AssertionError("Expected factor to fail")

mu3 = np.array([1., 2., 3.])
sigma3 = np.array([[4., 2., -2.],
                   [2., 5., 1.],
                   [-2., 1., 11.]])
L3 = factor(sigma3)
z3 = whiten([[5., 2., 3.]], mu3, L3)
print("Three inputs", z3, (z3**2).sum())
```

The function `where` chooses a sign for each input using a separate uniform draw. The two variances were 0.99646 and 0.99645, and the covariance was 0.00212. Yet 49.896% of row sums vanished exactly. This exact equality works because we negate the same stored value. With real measurements we would need to consider rounding.

The `try` block attempts the factorization. The `except` block prints the expected failure. If the code wrongly accepts either proposal, the `else` block stops the test.

Both tables were rejected, for different mathematical reasons. The covariance 7 gives a negative variance in one direction. The covariance 6 describes a valid singular law requiring only one random input. Our function deliberately implements the positive definite case, where all divisions are possible.

For the three-channel example the recovered row was $(2,-1,1)$ and its squared length was 6. This test uses a nonzero mean and a third column, two details missing from the tracker example.

<!-- page -->

### 7.7 Library checks with NumPy and SciPy

The module `np.linalg` provides linear algebra routines. Its `cholesky` function returns the lower triangular factor. For a real symmetric matrix, `eigh` returns eigenvalues in increasing order and a corresponding unit eigenvector in each **column**. The function `solve` solves a system with one or more right-hand sides.

```python
from scipy.stats import chi2, multivariate_normal, norm

ref_L = np.linalg.cholesky(sigma)
values, vectors = np.linalg.eigh(sigma)
print("Eigenvalues", values)
print("Directions in columns", vectors)

model = multivariate_normal(mean=mu, cov=sigma)
ref_dist = np.linalg.solve(ref_L, (spots - mu).T)
ref_d2 = (ref_dist**2).sum(axis=0)
print("SciPy density", model.pdf(spots))
print("SciPy cutoff", chi2.ppf(0.95, df=2))
print("One coordinate", norm.cdf(1) - norm.cdf(-1))
print("Above zero", norm.sf(0, loc=center, scale=spread))

assert np.allclose(L, ref_L)
assert np.allclose(L3, np.linalg.cholesky(sigma3))
assert np.allclose(dist, ref_d2)
assert np.allclose(heights, model.pdf(spots))
assert np.isclose(cut, chi2.ppf(0.95, df=2))
```

The two eigenvalues were 1 and 7. The first column was approximately $(-0.7071,0.7071)^T$. Example 3 gave the opposite sign for the short axis. Both point along the same line. An eigenvector's sign can change without affecting the ellipse.

The right-hand sides passed to `solve` are columns here, so `sum(axis=0)` combines the coordinates of each spot. The density method `pdf` evaluates both rows in `spots`. The method `ppf` gives the quantile at the requested probability, and `df=2` selects two degrees of freedom.

For a normal distribution, `loc` is the mean and `scale` is the **standard deviation**. The method `sf` gives the probability above a threshold. SciPy gave $0.87158037$ for the conditional probability in Example 5. Every numerical comparison in the block passed.

<!-- page -->

### 7.8 Generate the pairs with the library

Use a separate seed for a fresh experiment. A single call to `multivariate_normal` now replaces both our input sampler and the transformation. The covariance function `np.cov` needs `rowvar=False` because our variables occupy columns. With `ddof=0` its divisor is $n$.

```python
other = np.random.default_rng(1201)
library_pairs = other.multivariate_normal(mu, sigma, n)
lib_mean = library_pairs.mean(axis=0)
lib_cov = np.cov(library_pairs, rowvar=False, ddof=0)
print("Library", lib_mean, lib_cov)

ref_z = np.linalg.solve(ref_L, (library_pairs - mu).T)
ref_q = (ref_z**2).sum(axis=0)
print("Library coverage", (ref_q <= cut).mean())

for batch in (pairs, library_pairs):
    mean_check, cov_check = moments(batch)
    assert np.max(np.abs(mean_check - mu)) < 0.04
    assert np.max(np.abs(cov_check - sigma)) < 0.09
    share = (squared(batch, mu, L) <= cut).mean()
    assert abs(share - 0.95) < 0.005
```

| Quantity | Model | From scratch | Library |
|:---|---:|---:|---:|
| Mean of $X$ | 0 | 0.00010 | 0.00263 |
| Mean of $Y$ | 0 | 0.00388 | 0.00553 |
| Variance of $X$ | 4 | 3.98583 | 3.98797 |
| Variance of $Y$ | 4 | 3.99024 | 3.98937 |
| Covariance | 3 | 2.98980 | 2.98826 |
| Fraction inside 95% ellipse | 0.95 | 0.950060 | 0.950515 |

The checks in the loop allow the largest mean error to be 0.04 cm, the largest covariance entry error to be 0.09 cm² and the coverage error to be 0.005. These are deliberately loose checks for this simulation size. They have no special statistical guarantee.

**What passed?** Both programs generated the intended spreads, tilt and enclosed probability within those limits. Different random draws need not match row for row. Agreement with the mathematics checks the code. To assess the model for an actual camera, we would need fresh, correctly matched observations from that camera.

<!-- page -->

## 8. Common mistakes and misinterpretations

### 8.1 Mistakes about the distribution

**“Each column looks normal, so the data are jointly Gaussian.”** The random-sign pair has two standard normal marginals and nearly half the simulated sums equal to zero. Plot the paired values. Also inspect the sums, differences and other projections. Finding a clearly non-Gaussian projection rules out an exact joint Gaussian law. A few normal-looking plots cannot prove it.

**“Zero correlation makes the measurements independent.”** This conclusion holds for jointly Gaussian coordinates with nonzero variances. In the random-sign example, every observation still obeys $|Y|=|X|$. Correlation records only one kind of association.

**“The longer axis is the variable with the largest SD.”** Both tracker coordinates have SD 2 cm. Along the rising diagonal, the SD is $\sqrt7$ cm. The diagonal entries tell you the spread along the measurement axes. To find the widest direction, account for the off-diagonal terms too.

**“I can read probabilities directly from a contour.”** Every point on $D^2=1$ has density about $e^{-1/2}=0.6065$ times the peak. Under a nonsingular bivariate Gaussian, the enclosed probability is about $1-0.6065=0.3935$. In one dimension the interval $D^2\le1$ contains about 0.6827. Distinguish height, distance and probability. Check the number of coordinates.

**“The 95% ellipse says where the mean probably is.”** Here the mean and covariance are treated as known. The ellipse is a region for a new observation. Uncertainty in an estimated mean is a different question, which we will address in Stage 3.

**“A useful prediction reveals a cause.”** In the tracker, $X$ and $Y$ share an input. Observing $X$ tells us something about that input. Nothing in this argument says that forcing $X$ to change would cause $Y$ to change. Likewise, predicting flower width from length cannot tell us what would happen if we physically altered a flower.

> **Diagnostic habit.** Write a sentence naming what varies, what is given and what is being predicted. “I am predicting vertical error on the next frame, given a horizontal error of 2 cm, using fixed model parameters” identifies a conditional distribution for a new reading.

<!-- page -->

### 8.2 Mistakes in the calculation

**Use the factor once.** Multiplying standard normal inputs by $\Sigma$ gives covariance $\Sigma\Sigma^T$. For the tracker that would produce

$$
\begin{pmatrix}4&3\\3&4\end{pmatrix}
\begin{pmatrix}4&3\\3&4\end{pmatrix}
=\begin{pmatrix}16+9&12+12\\12+12&9+16\end{pmatrix}
=\begin{pmatrix}25&24\\24&25\end{pmatrix}.
$$

Instead find $L$ with $LL^T=\Sigma$. Use $L\mathbf z$ for one column, or `inputs @ L.T` for a table of rows. Check the sample covariance and both variances.

**Keep the conditioning direction straight.** If $X$ is given, the denominator of the slope is $a=\operatorname{Var}(X)$. For $a=4,b=10,c=2$, the slopes for predicting $Y$ from $X$ and $X$ from $Y$ are $2/4=0.5$ and $2/10=0.2$. Taking the reciprocal of the first slope would give 2, which is wrong. The two slopes multiply to $c^2/(ab)=\rho^2$.

**Distinguish a singular model from a broken table.** A failed factorization might indicate an exact constraint, a negative variance in some direction or numerical rounding. Inspect the table and the data. Adding a positive number to every diagonal entry increases the assumed variance of every coordinate. It changes the model and calls for a reason, such as genuine independent measurement noise.

**Watch for tiny densities.** A computer can round a very small positive number to zero. For example, a point with $D^2=2000$ has relative height $e^{-1000}$, too small for ordinary 64-bit floating-point numbers. The natural logarithm of that relative height is simply $-1000$. Taking logs of the product in Section 5.9 gives a stable comparison.

$$
\begin{aligned}
\ln f_{\mathbf X}(\mathbf x)
&=\ln(e^{-D^2/2})-\ln((2\pi)^{d/2})-\ln\left(\prod_i L_{ii}\right)\\
&=-\frac{D^2}{2}-\frac d2\ln(2\pi)-\sum_i\ln L_{ii}.
\end{aligned}
$$

This uses $\ln(uv)=\ln u+\ln v$ and $\ln(u^v)=v\ln u$ for positive bases. The logarithm preserves ordering. SciPy's `model.logpdf` evaluates the log density directly. Comparing $D^2$ alone works for a fixed Gaussian, but different covariance matrices can give different peak heights.

<!-- page -->

## 9. Exercises and full solutions

For Exercises 1–6, a stereo amplifier test produces paired voltages $X$ and $Y$ in millivolts (mV). Assume the pair is jointly Gaussian with mean vector $\boldsymbol\mu$ and covariance matrix $\Sigma$ given by

$$
\boldsymbol\mu=\begin{pmatrix}10\\20\end{pmatrix},\qquad
\Sigma=\begin{pmatrix}4&-2\\-2&5\end{pmatrix}.
$$

Use $\Phi(1)\approx0.8413$, where $\Phi$ is the standard normal CDF.

### Easy

**1. Read the channels.** Give both marginal distributions and their standard deviations. Find the correlation. Are the channels independent?

**2. Combine the channels.** A circuit outputs $S=X+2Y$. Find its distribution and standard deviation.

**3. Set a tolerance.** What fraction of tests satisfy $8<X<12$? Does a strict inequality affect the answer?

### Medium

**4. Build a simulator.** Find a lower triangular $L$ with positive diagonal and $LL^T=\Sigma$. Write $X,Y$ using independent standard normal draws $U,V$. Evaluate the formulas at $U=V=1$.

**5. Compare density heights.** Find the squared Mahalanobis distance $D^2$ at $(12,21)$. Calculate the joint density there and its ratio to the density at the mean.

**6. Observe one channel.** Find the conditional distribution of $Y$ given $X=12$. What is the probability that $Y>21$ given this reading?

**7. Check the limit.** A different Gaussian pair has zero means, variances 9 and 4, and covariance $c$. Find all possible values of $c$, including singular cases. What happens at the upper endpoint?

### Hard

**8. Find the axes.** Two image features have a centered Gaussian distribution with $a=b=5$ and $c=-4$. Find the axis directions and distances from the center to the tips of the ellipse $D^2=1$.

**9. Enclose 90%.** For Exercise 8, find the probability inside $D^2\le1$. Choose $q$ so that $D^2\le q$ contains 90% of the probability. Does $(3,-3)$ lie inside?

**10. Isolate a signal.** For independent standard normals $U,V,W$, three sensors report $X=U$, $Y=U+V$ and $Z=2U-V+W$. Find the covariance matrix. Given $X=1$ and $Y=3$, find the distribution of $Z$.

<!-- page -->

### Solutions 1–3

**1. Read the channels.** The first component of $\boldsymbol\mu$ gives the mean of $X$, and the first diagonal entry of $\Sigma$ gives its variance. The second component and second diagonal entry do the same for $Y$. Each coordinate of a Gaussian pair is itself Gaussian. Taking square roots of the variances gives

$$
X\sim N(10,4),\qquad \sigma_X=\sqrt4=2\text{ mV},
$$

$$
Y\sim N(20,5),\qquad \sigma_Y=\sqrt5\text{ mV}\approx2.236\text{ mV}.
$$

The two off-diagonal entries both give the covariance $-2$ in squared millivolts. Divide by the product of the standard deviations to remove the units.

$$
\rho=\frac{-2}{2\sqrt5}=-\frac1{\sqrt5}\approx-0.4472.
$$

Independence would require zero covariance. The nonzero covariance therefore proves dependence.

**2. Combine the channels.** Every weighted sum of a jointly Gaussian pair is Gaussian. Apply the weights 1 and 2 to the means. For the variance, square each weight on its own variance term and include twice their product on the covariance term.

$$
\begin{aligned}
E[S]&=1(10)+2(20)=50,\\
\operatorname{Var}(S)&=1^2(4)+2^2(5)+2(1)(2)(-2)\\
&=4+20-8=16.
\end{aligned}
$$

Thus $S\sim N(50,16)$ with standard deviation $\sqrt{16}=4$ mV. The negative covariance reduces the variance by 8 squared millivolts compared with independent channels having the same marginals.

**3. Set a tolerance.** The rule concerns only $X$. Subtract 10 from each endpoint and divide by the positive standard deviation 2. The lower endpoint becomes $(8-10)/2=-1$ and the upper becomes $(12-10)/2=1$. Symmetry gives $\Phi(-1)=1-\Phi(1)$.

$$
\begin{aligned}
P(8<X<12)&=\Phi(1)-\Phi(-1)\\
&=2\Phi(1)-1\approx2(0.8413)-1=0.6826.
\end{aligned}
$$

About 68.3% of tests satisfy the tolerance. A continuous Gaussian assigns probability zero to each exact endpoint, so including either or both endpoints leaves the probability unchanged.

<!-- page -->

### Solutions 4–5

**4. Build a simulator.** Put unknown entries $d,e,f$ in the lower triangular factor. Form its transpose by exchanging rows and columns. Multiplying rows by columns gives

$$
LL^T=
\begin{pmatrix}d&0\\e&f\end{pmatrix}
\begin{pmatrix}d&e\\0&f\end{pmatrix}
=\begin{pmatrix}d^2&de\\de&e^2+f^2\end{pmatrix}.
$$

Match entries with $\Sigma$. We need $d^2=4$, so the positive diagonal requires $d=2$. Next $de=-2$ gives $e=-2/2=-1$. Finally $e^2+f^2=5$ implies $f^2=5-1=4$, so $f=2$.

$$
L=\begin{pmatrix}2&0\\-1&2\end{pmatrix},\qquad
\begin{pmatrix}X\\Y\end{pmatrix}
=\begin{pmatrix}10\\20\end{pmatrix}
+L\begin{pmatrix}U\\V\end{pmatrix}
=\begin{pmatrix}10+2U\\20-U+2V\end{pmatrix}.
$$

At $U=V=1$, the outputs are $10+2=12$ and $20-1+2=21$. As a check, $X+2Y=10+2U+40-2U+4V=50+4V$. The shared draw $U$ cancels, recovering the standard deviation of 4 in Exercise 2.

**5. Compare density heights.** Reverse the simulator to express the reading in independent standard normal coordinates. The first equation gives $u=(12-10)/2=1$. The second gives $v=(21-20+u)/2=1$. The squared distance is $D^2=u^2+v^2=1+1=2$.

The determinant is $ab-c^2=4(5)-(-2)^2=20-4=16$. Its positive square root is 4. Substitute into the bivariate density.

$$
f_{XY}(12,21)=\frac{e^{-2/2}}{2\pi\sqrt{16}}
=\frac{e^{-1}}{8\pi}\approx0.01464.
$$

At the mean, both standard coordinates are zero, so the height is $1/(8\pi)$. The height ratio is

$$
\frac{e^{-1}/(8\pi)}{1/(8\pi)}=e^{-1}\approx0.3679.
$$

The height is measured per squared millivolt. Its ratio to the peak is unitless. The probability of the exact point is zero.

<!-- page -->

### Solutions 6–7

**6. Observe one channel.** Substitute the reading into the construction from Exercise 4. The equation $12=10+2U$ fixes $U=(12-10)/2=1$. The independent draw $V$ retains its standard normal distribution. The remaining randomness in the second channel is

$$
Y=20-1+2V=19+2V.
$$

The conditional mean is $19+2(0)=19$ and the conditional variance is $2^2(1)=4$. Thus $Y$ given $X=12$ follows $N(19,4)$. For a check, use $a=4$, $b=5$ and $c=-2$ in the conditional Gaussian formulas.

$$
\begin{aligned}
\mu_Y+\frac ca(12-\mu_X)&=20+\frac{-2}{4}(12-10)=19,\\
b-\frac{c^2}a&=5-\frac{(-2)^2}{4}=5-1=4.
\end{aligned}
$$

A reading above 21 now requires $19+2V>21$. Subtracting 19 gives $2V>2$, so $V>1$. The desired probability is

$$
P(Y>21\mid X=12)=1-\Phi(1)\approx1-0.8413=0.1587.
$$

**7. Check the limit.** Both variances are positive. The determinant must be nonnegative, which requires

$$
9(4)-c^2\ge0,\qquad c^2\le36,\qquad -6\le c\le6.
$$

To show that the whole interval works, use fresh independent standard normals $U,V$ and put

$$
X=3U,\qquad Y=\frac c3 U+\sqrt{4-\frac{c^2}{9}}\,V.
$$

The square root is real for every allowed $c$. The first variance is $3^2=9$, the second is $c^2/9+4-c^2/9=4$ and the shared draw gives covariance $3(c/3)=c$.

At $c=6$ the coefficient of $V$ vanishes. We have $X=3U$ and $Y=2U$, so every pair lies on $Y=(2/3)X$. This singular distribution has no ordinary density over the plane. At $c=-6$ the same construction gives the line $Y=-(2/3)X$.

<!-- page -->

### Solution 8 · Turn the ellipse to see its axes

**8. Find the axes.** The distribution is centered, so both means are zero. The covariance matrix is

$$
\Sigma=\begin{pmatrix}5&-4\\-4&5\end{pmatrix}.
$$

**Step 1. Write the distance.** The determinant is $5(5)-(-4)^2=25-16=9$. Substitute the entries into the two-dimensional formula for the squared Mahalanobis distance.

$$
D^2=\frac{bx^2-2cxy+ay^2}{ab-c^2}
=\frac{5x^2+8xy+5y^2}{9}.
$$

**Step 2. Separate the two diagonal directions.** Let $u=(x-y)/\sqrt2$ and $v=(x+y)/\sqrt2$. These are distances with signs along the directions $(1,-1)/\sqrt2$ and $(1,1)/\sqrt2$, respectively. Each direction has length $\sqrt{1^2+1^2}/\sqrt2=1$. Their dot product is $(1-1)/2=0$, so they are perpendicular.

To express the distance using these coordinates, expand the two squares.

$$
\begin{aligned}
u^2+9v^2
&=\frac{(x-y)^2+9(x+y)^2}{2}\\
&=\frac{x^2-2xy+y^2+9x^2+18xy+9y^2}{2}\\
&=5x^2+8xy+5y^2.
\end{aligned}
$$

The numerator is exactly the one in Step 1. Dividing by nine gives the ellipse equation

$$
D^2=\frac{u^2}{9}+v^2=1.
$$

**Step 3. Read the tips.** On the $u$ axis, $v=0$, so $u^2/9=1$ and $u=\pm3$. The long axis follows $y=-x$, with each tip three units from the center. On the $v$ axis, $u=0$, so $v^2=1$ and $v=\pm1$. The short axis follows $y=x$, with each tip one unit from the center.

The negative covariance agrees with the tilt. The greater spread occurs along the direction in which one feature rises as the other falls.

<!-- page -->

### Solution 9 · Choose the probability inside the ellipse

**9. Enclose 90%.** In two dimensions a nonsingular Gaussian gives the enclosed probability $P(D^2\le q)=1-e^{-q/2}$ for $q\ge0$. Exercise 8 has positive variances and determinant 9, so the formula applies.

**Step 1. Test the first ellipse.** Insert $q=1$.

$$
P(D^2\le1)=1-e^{-1/2}\approx1-0.60653=0.39347.
$$

The first ellipse contains about 39.35% of the probability. The roughly 68% result from Exercise 3 concerns a single coordinate within one standard deviation of its mean. Inside this ellipse, both coordinates contribute to the same distance limit.

**Step 2. Solve for a larger cutoff.** We want the probability outside the ellipse to be $1-0.90=0.10$. Use the natural logarithm to recover the exponent.

$$
\begin{aligned}
1-e^{-q/2}&=0.90,\\
e^{-q/2}&=0.10,\\
-q/2&=\ln(0.10)=-\ln10,\\
q&=2\ln10\approx4.60517.
\end{aligned}
$$

This is a cutoff for the squared distance. The distance limit itself is $\sqrt q\approx2.146$. The new boundary is $u^2/9+v^2=q$. Setting $v=0$ gives $u=\pm3\sqrt q$, and setting $u=0$ gives $v=\pm\sqrt q$. The two distances from the center to the tips have both grown by a factor of $\sqrt q$.

**Step 3. Check the point.** At $(x,y)=(3,-3)$, use the coordinates from Exercise 8.

$$
u=\frac{3-(-3)}{\sqrt2}=\frac6{\sqrt2},\qquad
v=\frac{3+(-3)}{\sqrt2}=0.
$$

Consequently,

$$
D^2=\frac{(6/\sqrt2)^2}{9}+0^2=\frac{36}{2(9)}=2.
$$

Since $1<2<4.60517$, this point lies outside the first ellipse and inside the 90% ellipse. The point sits along the long axis, where the distribution has more room to spread.

<!-- page -->

### Solution 10 · Recover the shared inputs

**10. Isolate a signal.** All three inputs have mean zero and variance one. Independence makes each covariance between distinct inputs zero.

**Step 1. Record the coefficients.** Put the coefficients of $U,V,W$ in that order in each row. The rows give the three reported readings.

$$
\begin{pmatrix}X\\Y\\Z\end{pmatrix}
=L\begin{pmatrix}U\\V\\W\end{pmatrix},\qquad
L=\begin{pmatrix}1&0&0\\1&1&0\\2&-1&1\end{pmatrix}.
$$

Every reading has mean zero. To compute the covariance of two readings, multiply their expressions and take expectations. Terms involving different inputs vanish. Each squared input contributes its coefficient because its expectation is one. Thus we multiply matching coefficients and add.

**Step 2. Fill the diagonal and the three distinct off-diagonal entries.**

$$
\begin{aligned}
\operatorname{Var}(X)&=1^2+0^2+0^2=1,\\
\operatorname{Var}(Y)&=1^2+1^2+0^2=2,\\
\operatorname{Var}(Z)&=2^2+(-1)^2+1^2=6,\\
\operatorname{Cov}(X,Y)&=1(1)+0(1)+0(0)=1,\\
\operatorname{Cov}(X,Z)&=1(2)+0(-1)+0(1)=2,\\
\operatorname{Cov}(Y,Z)&=1(2)+1(-1)+0(1)=1.
\end{aligned}
$$

Use symmetry to complete the matrix.

$$
\Sigma=LL^T=\begin{pmatrix}1&1&2\\1&2&1\\2&1&6\end{pmatrix}.
$$

**Step 3. Condition on the first two readings.** The first equation gives $U=X=1$. From $Y=U+V=3$, subtract $U$ to get $V=3-1=2$. The observations involve only $U,V$, so the independent input $W$ retains its $N(0,1)$ distribution.

$$
Z=2U-V+W=2(1)-2+W=W.
$$

Thus the conditional distribution of $Z$ given $X=1,Y=3$ is $N(0,1)$. The first two readings reveal both shared inputs. The variance falls from six to one because the sole remaining uncertainty comes from the third sensor's own input.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Build, measure and predict

A multivariate Gaussian is generated by $\mathbf X=\boldsymbol\mu+A\mathbf Z$, with independent standard normal inputs. Its mean is $\boldsymbol\mu$ and covariance is $\Sigma=AA^T$. Every weighted sum $\mathbf w^T\mathbf X$ is normal with mean $\mathbf w^T\boldsymbol\mu$ and variance $\mathbf w^T\Sigma\mathbf w$. A zero variance means a constant.

**Generate a pair.** Write $a=\operatorname{Var}(X)$, $b=\operatorname{Var}(Y)$, $c=\operatorname{Cov}(X,Y)$ and $\Delta=ab-c^2$. Require $a,b\ge0$ and $\Delta\ge0$. For $a>0$ use

$$
X=\mu_X+\sqrt a\, Z_1,\qquad
Y=\mu_Y+\frac{c}{\sqrt a}Z_1+\sqrt{b-c^2/a}\,Z_2 .
$$

If $a=0$, then $X=\mu_X$, $c=0$ and $Y=\mu_Y+\sqrt b\,Z_2$. If $\Delta=0$ the pair has no ordinary area density.

**Predict the second measurement.** For $a>0$,

$$
Y\mid X=x\sim N\!\left(\mu_Y+\frac ca(x-\mu_X),\,b-\frac{c^2}{a}\right).
$$

The conditional mean minimizes expected squared error. For positive variances the remaining variance equals $b(1-\rho^2)$. Zero covariance implies independence for jointly Gaussian coordinates.

**Score a point.** With positive definite covariance, factor $\Sigma=LL^T$ and solve $L\mathbf z=\mathbf x-\boldsymbol\mu$. Then

$$
D^2=\mathbf z^T\mathbf z,\qquad
f_{\mathbf X}(\mathbf x)=\frac{e^{-D^2/2}}{(2\pi)^{d/2}\prod_i L_{ii}} .
$$

| Question | Answer under the nonsingular model |
|:---|:---|
| How do I generate rows? | Multiply standard normal rows by $L^T$ and add the mean. |
| Where does an ellipse point? | Its axes follow covariance eigenvectors. |
| How far to a tip on $D^2=q$? | $\sqrt{q\lambda}$ for eigenvalue $\lambda$. |
| What fraction lies inside? | $1-e^{-q/2}$ in two dimensions, $q\ge0$. |
| How do I set a cutoff in $d$ dimensions? | Use the desired quantile of $\chi^2_d$. |

**Final check.** A density compares neighborhoods. A probability integrates over a region. A simulation tests your calculations. Fresh observations test how well the model describes the world.

<!-- page -->

### Mini project · Predict a missing measurement

A flower record contains the length of a sepal, one of the outer parts of the flower, but its width is missing. **Can length help us predict width?** Compare a bivariate Gaussian with a simple **baseline**, a prediction that always gives the average width of the flowers used to build the model. Report the error of each method and check how often an interval around the Gaussian prediction covers the true width.

### Step 1. Fit a model using 35 flowers

Use [scikit-learn’s Iris collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). Chapter 11 found different patterns across species. Here we work only with setosa, species code 0. The first two columns are sepal length $X$ and width $Y$ in centimeters.

```python
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
pairs = iris.data[iris.target == 0, :2]
train, test = pairs[:35], pairs[35:]
x = train[:, 0]
y = train[:, 1]
mx, my = x.mean(), y.mean()
dx, dy = x - mx, y - my
a = (dx**2).mean()
b = (dy**2).mean()
c = (dx * dy).mean()
cov = np.array([[a, c], [c, b]])
print(mx, my, cov)
```

Keep the original order. To **fit** the model, estimate its parameters from the first 35 pairs, the training set. Set aside the final 15 pairs as the test set. We will hide their widths until the predictions are ready.

Use the training averages as estimates of $\mu_X$ and $\mu_Y$. The variables `dx` and `dy` hold deviations from these averages. Averaging squared deviations gives the variances $a$ and $b$. Averaging paired products gives the covariance $c$. All three calculations divide by 35.

<!-- page -->

### Step 2. Predict the first missing width by hand

The estimated means are $\mu_X\approx5.045714$ and $\mu_Y\approx3.468571$ cm. The estimated covariance matrix, in square centimeters, is

$$
\begin{pmatrix}a&c\\c&b\end{pmatrix}
\approx
\begin{pmatrix}0.12762449&0.09972245\\
0.09972245&0.13644082\end{pmatrix}.
$$

Let $m(x)$ be the predicted width at length $x$ and $s$ the conditional standard deviation of width. We treat the fitted numbers as fixed. The first test length is $5.0$ cm. Apply the conditional Gaussian formulas, keeping extra digits in the calculations.

$$
\begin{aligned}
c/a&\approx0.09972245/0.12762449\approx0.781374,\\
m(5)&=\mu_Y+(c/a)(5-\mu_X)\\
&\approx3.468571+0.781374(-0.045714)\approx3.43285,\\
s^2&=b-c^2/a\approx0.13644082-0.07792052\\
&\approx0.0585203,\qquad s\approx0.24191.
\end{aligned}
$$

A standard normal variable lies between $-1.96$ and $1.96$ with probability about 0.95. For one new width at the observed length, our **prediction interval** runs from $m(x)-1.96s$ to $m(x)+1.96s$. Its half-width is about $1.96(0.24191)=0.47414$ cm. At $x=5$ the interval is approximately $[2.95871,3.90699]$ cm.

```python
assert a > 0
slope = c / a
variance = b - c**2 / a
assert variance > 0
sd = np.sqrt(variance)

def predict(length):
    return my + slope * (length - mx)

lengths = test[:, 0]
pred = predict(lengths)
lo, hi = pred - 1.96 * sd, pred + 1.96 * sd
print(slope, variance, sd)
print(lengths[0], pred[0], lo[0], hi[0])
```

The function uses the same rule for a single number or a whole array. The two checks ensure that the length variance and the conditional variance are positive.

<!-- page -->

### Step 3. Reveal the widths and score both methods

The **prediction error** is the observed width minus the prediction. Squaring it gives a nonnegative score, with larger misses carrying more weight. The **mean squared error** (MSE) averages these squared errors across the test flowers. Smaller is better.

The first test width is 3.2 cm. It lies inside the interval from Step 2. The squared errors for that flower, in square centimeters, are approximately

$$
\begin{aligned}
\text{Baseline}&\quad(3.2-3.468571)^2\approx0.07213,\\
\text{Gaussian}&\quad(3.2-3.432851)^2\approx0.05422.
\end{aligned}
$$

**Empirical coverage** is the fraction of observed test widths inside their own predicted intervals. Count a width as covered when it is at least its lower bound and at most its upper bound.

```python
widths = test[:, 1]
base_error = widths - my
model_error = widths - pred
base_mse = (base_error**2).mean()
model_mse = (model_error**2).mean()
inside = (lo <= widths) & (widths <= hi)
print(base_mse, model_mse)
print(inside.sum(), len(test), inside.mean())
print(test[~inside])
print(lo[~inside], hi[~inside])
```

The operator `&` tests both conditions for the same flower. The expression `~inside` selects the misses. Summing the true entries counts the hits and taking their mean gives empirical coverage.

| Method | Sum of squared errors | MSE in square centimeters |
|:--|--:|--:|
| Training mean | 2.347673 | $2.347673/15\approx0.15651$ |
| Conditional mean | 1.116806 | $1.116806/15\approx0.07445$ |

The interval includes 14 of the 15 widths. Its empirical coverage on this test set is $14/15\approx0.9333$, or 93.33%.

<!-- page -->

### Step 4. Inspect the missed flower

For each test length, read upward to the solid line to obtain the conditional mean. The shaded band extends by the same distance above and below the line at every length because $s^2=b-c^2/a$ does not depend on $x$.

![Predicted and observed setosa widths for the 15 test flowers. The two larger marks each represent two identical measurement pairs. The dashed line is the constant baseline.](figures/ch12-project.png)

The missed flower has length 4.5 cm and width 2.3 cm. Substitute its length into the prediction rule.

$$
\begin{aligned}
m(4.5)&\approx3.468571+0.781374(4.5-5.045714)\\
&\approx3.04216,\\
m(4.5)-1.96s&\approx3.04216-0.47414=2.56802.
\end{aligned}
$$

The observed width is about $2.56802-2.3=0.26802$ cm below the lower bound. A model assigning 95% probability to an interval still allows values outside it.

**Check the scale of the evidence.** Moving a single flower from outside to inside would change the coverage by $1/15\approx0.0667$, or 6.67 percentage points. Fifteen flowers give a coarse check of the 95% target.

<!-- page -->

### Step 5. Generate new pairs from the fitted Gaussian

Can we recover the estimated means and covariance from synthetic flowers? Let $Z_1$ and $Z_2$ be independent standard normal draws. Form a synthetic length $X^*$ first, then generate a width $Y^*$ around the conditional mean for that length.

$$
X^*=\mu_X+\sqrt a\,Z_1,\qquad Y^*=m(X^*)+sZ_2.
$$

Length has variance $a$. Since $Z_2$ is independent of $X^*$, adding $sZ_2$ leaves the covariance with length unchanged. The linear term in $m(X^*)$ gives covariance $(c/a)a=c$. For width the independent contributions to the variance add.

$$
\operatorname{Var}(Y^*)=(c/a)^2a+s^2
=\frac{c^2}{a}+b-\frac{c^2}{a}=b.
$$

```python
rng = np.random.default_rng(1211)
n_sim = 200_000
z1 = rng.standard_normal(n_sim)
z2 = rng.standard_normal(n_sim)
sim_x = mx + np.sqrt(a) * z1
sim_y = predict(sim_x) + sd * z2

sim_cov = np.cov(sim_x, sim_y, ddof=0)
print(sim_x.mean(), sim_y.mean())
print(sim_cov)
```

The two calls to `standard_normal` supply two independent sets of draws from the same generator. The option `ddof=0` divides by the number of generated pairs. The table compares the fitted parameters with one repeatable simulation.

| Quantity | Fitted model | 200,000 simulated pairs |
|:--|--:|--:|
| Mean length (cm) | 5.045714 | 5.045406 |
| Mean width (cm) | 3.468571 | 3.469118 |
| Length variance | 0.127624 | 0.127212 |
| Width variance | 0.136441 | 0.136426 |
| Covariance | 0.099722 | 0.099393 |

The final three rows use square centimeters. The small differences arise because each simulation uses a finite sample of random draws.

<!-- page -->

### Step 6. Separate the simulation check from the field decision

For a generated width, the difference $Y^*-m(X^*)$ is exactly $sZ_2$. An interval hit means the absolute value of this difference is at most $1.96s$. Divide by the positive number $s$ to obtain $-1.96\le Z_2\le1.96$.

```python
from scipy.stats import norm

covered = np.abs(sim_y - predict(sim_x)) <= 1.96 * sd
target = norm.cdf(1.96) - norm.cdf(-1.96)
print(covered.mean(), target)
print(1 - model_mse / base_mse)
```

The function `np.abs` takes the magnitude of each difference. The function `norm.cdf` gives cumulative standard normal probabilities. Subtracting them gives about 0.950004. The simulated fraction was 0.949365. This agreement checks our implementation under the assumed model.

### Reference decision

**Use the conditional mean for these missing widths.** On the 15 held-out flowers, knowing length reduced MSE by about 52.4% relative to the baseline. To see this, subtract the new MSE from the baseline and divide by the baseline.

$$
\frac{0.15651-0.07445}{0.15651}
=1-\frac{0.07445}{0.15651}\approx0.524.
$$

**Report the limits of the result.** These 15 measurements come from one fixed split of the dataset. The measurements are recorded in tenths of a centimeter. The Gaussian treats them as continuous and assumes a straight conditional mean with the same spread at every length. Its intervals also treat the parameters estimated from just 35 pairs as known.

We generated the synthetic observations using these same assumptions. The simulation cannot establish how often real flowers satisfy them. To check the intervals on new setosa records, keep the fitted model fixed, collect fresh pairs and compare coverage across different ranges of length.

> **Next chapter.** We will study why averages of many random draws can settle near their expected values and how to describe their remaining variation.
