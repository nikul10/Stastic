# Chapter 4 · Conditional probability and independence

## 1. Why it matters in AI

A reviewer at a handwriting recognition project has two lights on her screen. The first turns on when an image contains a lot of ink. The second turns on when a dark patch touches a side of the image. Both lights respond to the same handwriting. Should seeing the first light change her prediction about the second?

### Three fractions, one numerator

We can answer this question with the real [handwritten digits collection in scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) from Chapter 3. Think of a **detector** as a rule that checks each image and raises a flag if its condition holds. We keep the original two rules. The reviewer's screen is an illustration.

- Event $A$ means the heavy-writing detector fires.
- Event $B$ means the edge detector fires.

We select one image from the 1,797 records, giving each record the same chance. The table shows how many images satisfy each pair of conditions. The word *silent* means that a detector did its check and raised no flag.

| | B fires | B silent | Total |
|:--|--:|--:|--:|
| A fires | 6 | 141 | 147 |
| A silent | 99 | 1,551 | 1,650 |
| Total | 105 | 1,692 | 1,797 |

Three people point to the same six images. One writes $6/1{,}797$, another writes $6/147$ and a third writes $6/105$. Match those fractions to these questions before reading on.

1. What is the chance of seeing both lights on a randomly selected image?
2. If the first light is already on, what is the chance the second is on?
3. If the second light is already on, what is the chance the first is on?

A **conditional probability** is the chance of an event given specified information. Two events are **independent** when learning that one occurred leaves the chance of the other unchanged, provided the information we condition on has positive probability. We will give a definition that also covers zero probabilities.

> **Your goal.** Identify which records still qualify after receiving information. Use them to calculate a probability, check whether the information matters and explain why the answer depends on the population being sampled.

<!-- page -->

## 2. Prerequisites and a short recap

### Keep the experiment fixed

Chapter 3 called a single recorded result an **outcome**. The **sample space** $\Omega$ contains all possible outcomes. An **event** is a set of outcomes. Write $P(A)$ for the probability that the outcome belongs to event $A$.

| Notation | Read it as | Which cases qualify? |
|:--|:--|:--|
| $A\cap B$ | A and B | Cases in both groups |
| $A\cup B$ | A or B | Cases in either or both groups |
| $A^c$ | Outside A | Cases where A fails to occur |
| $\lvert A\rvert$ | Size of A | The number of outcomes in A |

A **uniform draw** gives each outcome the same chance. On a finite uniform space, $P(A)=\lvert A\rvert/\lvert\Omega\rvert$. In a weighted space, add the probabilities of the outcomes belonging to $A$. Counting members alone can give the wrong answer.

**Disjoint** events cannot occur together. If they cover the whole sample space, their probabilities sum to 1. In particular, $P(A^c)=1-P(A)$. In the opening table, the row for “A silent” is $A^c$ and its count is $1{,}797-147=1{,}650$.

### Divide one fraction by another

Suppose $x$ is a count inside a group of size $y$, taken from a collection of size $N$, with $0<y\leq N$. To compare the two fractions of the whole, multiply the numerator and denominator by the same positive number $N$.

$$
\frac{x/N}{y/N}
=\frac{(x/N)N}{(y/N)N}
=\frac{x}{y}.
$$

For example, if 3 tickets out of 20 win two prizes and 8 tickets out of 20 win the first prize, then $(3/20)/(8/20)=3/8$. The 20 cancels because both fractions refer to the same collection.

### Compare rates in the same units

Write $0.40$ as $40\%$ by multiplying by 100. A rise from $40\%$ to $45\%$ is a change of $45-40=5$ **percentage points**. A relative increase instead divides the change by the original rate, giving $(0.45-0.40)/0.40=0.125=12.5\%$. We will use percentage points to compare detector rates.

<!-- page -->

## 3. Intuition through pictures

### Put a window over the raffle tickets

Recall the raffle from Chapter 3. One of 20 tickets is drawn uniformly. Tickets 01 through 08 win prize A. Tickets 06 through 12 win prize B. Before anyone speaks, seven of the twenty tickets would give you B.

Now the host whispers, “Your ticket won A.” She makes that announcement to every winner of A. Imagine sliding a paper window over the ticket board so that only the A tickets show.

![The highlighted B tickets go from seven out of twenty to three out of eight when we restrict attention to A.](figures/ch04-filter.svg)

Count what remains. The host's news leaves eight possible tickets. Only 06, 07 and 08 still give you B. The chance of winning B goes from $7/20=0.35$ to $3/8=0.375$. The increase is $37.5-35=2.5$ percentage points.

### How can the chance rise when four winning tickets disappear?

The window also hides losing tickets. Originally B winners occupied 7 of 20 positions. Among A winners they occupy 3 of 8. The fraction has grown even though the number of visible winners has fallen.

**Reverse the information.** If the host instead tells every B winner about B and you hear that announcement, seven tickets remain. Three of those win A. The chance of A is now $3/7\approx0.4286$. Both questions use the same three double winners. Different tickets remain eligible.

> **Name the denominator aloud.** Finish the sentence “Among all the cases where ...” before you count successes. This habit separates the information you have from the outcome you want to predict.

<!-- page -->

### Follow a path through two draws

A bag holds three red cards and two blue cards. Draw a card uniformly, keep it out of the bag and draw again uniformly from the four remaining cards. A **probability tree** displays possible histories. Each branch label gives the chance of taking that branch once you have reached its starting point.

![Read the first color and then the second. The last column gives the probability of the complete path.](figures/ch04-tree.svg)

**First draw.** Three of five cards are red. Two of five are blue. Their chances sum to $3/5+2/5=1$.

**After red.** Two red and two blue cards remain. The second draw is red with chance $2/4$.

**After blue.** All three red cards remain, along with one blue card. The second draw is red with chance $3/4$.

The label “second red” has different chances on the two branches because the available cards differ. The last column concerns the entire path. For example, there are $5\cdot4=20$ equally likely ordered pairs of distinct physical cards. Red followed by red accounts for $3\cdot2=6$ of them.

**Try returning the first card.** If you return it and mix thoroughly, the second draw again has three red options among five after either first color. The news about the first card then gives no advantage in predicting the second. Section 5 explains both situations with one rule.

<!-- page -->

## 4. Formal definitions

### 4.1 The condition sits to the right of the bar

Let $A$ and $B$ be two events in the same finite probability space. We call $A$ the **conditioning event**, or given information, and $B$ the **target event**. For $P(A)>0$, define

$$
\boxed{P(B\mid A)=\frac{P(A\cap B)}{P(A)}}.
$$

Read the vertical bar as “given.” Read the full expression as “the probability of B given A.” The numerator counts probability belonging to both events. The denominator is all the probability left after we restrict attention to A.

The expression $P(A\cap B)$ is the **joint probability**, the chance of both events in the original experiment. A probability like $P(B)$, taken over the full space without restricting to A, is a **marginal probability**. In a two-way table its count appears in a margin, the total at the end of a row or column.

| Question | Expression | Raffle answer |
|:--|:--|--:|
| Does B occur? | $P(B)$ | $7/20$ |
| Do both occur? | $P(A\cap B)$ | $3/20$ |
| Does B occur among A winners? | $P(B\mid A)$ | $3/8$ |
| Does A occur among B winners? | $P(A\mid B)$ | $3/7$ |

The intersection stays the same when we interchange A and B. In general the denominators change. The last two lines therefore need separate calculations.

### What if the given information has zero probability?

Suppose the host says that the selected number exceeds 20. Call this event $Z$. Our raffle model has $P(Z)=0$. Since $B\cap Z$ lies inside $Z$, it also has probability zero. The formula would require $0/0$, which has no defined value.

Contrast that with a valid condition, “the ticket is 01.” It has probability $1/20$. Ticket 01 cannot win B, so the conditional probability is $0/(1/20)=0$.

> **Two different reports.** “None of the qualifying cases succeeded” gives a rate of zero if qualifying cases exist. “No cases qualified” leaves that rate undefined. Preserve that distinction in a report and in code.

<!-- page -->

### 4.2 Independence and dependence

Events $A$ and $B$ are **independent** under a specified probability model when

$$
\boxed{P(A\cap B)=P(A)P(B)}.
$$

The two probabilities on the right are multiplied. If the equality fails, the events are **dependent**. Both terms refer to a relationship between events under the chosen model. Neither term assigns a cause.

The definition treats the two events symmetrically and still works if one has probability zero. When $P(A)>0$, Section 5 will show this is equivalent to $P(B\mid A)=P(B)$.

### 4.3 Independence for three events

Events $A,B,C$ are **pairwise independent** if every pair is independent. This requires three checks.

$$
\begin{aligned}
P(A\cap B)&=P(A)P(B),\\
P(A\cap C)&=P(A)P(C),\\
P(B\cap C)&=P(B)P(C).
\end{aligned}
$$

They are **mutually independent** if all three pair checks hold and the following additional check holds too.

$$
P(A\cap B\cap C)=P(A)P(B)P(C).
$$

For a longer finite list, mutual independence requires the product rule for the intersection of **every** selection of two or more events. Checking pairs alone can miss a relationship involving the whole group.

### 4.4 Conditional independence

Suppose we know another event $C$ has occurred, with $P(C)>0$. Events A and B are **conditionally independent given the event C** if they are independent in the restricted space. That means

$$
P(A\cap B\mid C)=P(A\mid C)P(B\mid C).
$$

A **partition** is a collection of nonoverlapping groups covering the whole space. When we say “independent within each workload group,” we must check this equation for every group with positive probability. One successful group alone cannot establish the claim.

Learning the group can remove a relationship, or it can create one. We will build both examples from small tables you can inspect by hand.

<!-- page -->

## 5. Derivations, step by step

### 5.1 Why divide by the probability of the condition?

Assume $P(A)>0$. The only information we receive is whether A occurred. We want to keep the relative weights of all outcomes still possible once we learn A. This means multiplying every surviving weight by the same number.

Write $p_\omega$ for the original probability of outcome $\omega$. Give outcomes outside A weight zero. Give each outcome inside A a new weight $c p_\omega$, where $c$ is a common scale factor we must determine.

**Step 1. Make the remaining weights sum to one.** The notation $\sum_{\omega\in A}$ means to add one term for every outcome inside A. A fixed multiplier can be pulled in front of a sum by ordinary algebra.

$$
\begin{aligned}
1&=\sum_{\omega\in A}c p_\omega\\
 &=c\sum_{\omega\in A}p_\omega\\
 &=cP(A),\\
c&=\frac{1}{P(A)}.
\end{aligned}
$$

**Step 2. Add the surviving weights that satisfy B.** The surviving B outcomes are precisely those in $A\cap B$.

$$
\begin{aligned}
P(B\mid A)&=\sum_{\omega\in A\cap B}c p_\omega\\
&=\frac{1}{P(A)}\sum_{\omega\in A\cap B}p_\omega\\
&=\frac{P(A\cap B)}{P(A)}.
\end{aligned}
$$

**Step 3. Specialize to equally likely outcomes.** If each of $N$ outcomes has weight $1/N$, then

$$
P(B\mid A)
=\frac{\lvert A\cap B\rvert/N}{\lvert A\rvert/N}
=\frac{\lvert A\cap B\rvert}{\lvert A\rvert}.
$$

That last line explains why filtering a uniform table and counting rows works. In a nonuniform table we must instead keep the original weights and divide by the total weight that survives.

> **Check the information source.** If the raffle host announces A only for some A winners, hearing the announcement may tell you more than membership in A. The condition must describe the message you actually received.

<!-- page -->

### 5.2 Why the ordinary probability rules still work

Keep $P(A)>0$ fixed. Let $Q(B)$ be shorthand for $P(B\mid A)$. Verify the three axioms from Chapter 3.

**Nonnegativity.** The numerator $P(A\cap B)$ is nonnegative and the denominator $P(A)$ is positive, so the quotient $Q(B)$ is nonnegative.

**Normalization.** Since $A\cap\Omega=A$,

$$
Q(\Omega)=\frac{P(A\cap\Omega)}{P(A)}
=\frac{P(A)}{P(A)}=1.
$$

The same argument gives $Q(A)=P(A\cap A)/P(A)=1$. The information we have learned is now certain in this model.

**Addition for disjoint events.** Suppose $B$ and $C$ cannot occur together. Restricting each to A cannot create an overlap. An outcome in A that satisfies B or C belongs to exactly one of $A\cap B$ and $A\cap C$. Thus

$$
\begin{aligned}
Q(B\cup C)
&=\frac{P(A\cap(B\cup C))}{P(A)}\\
&=\frac{P((A\cap B)\cup(A\cap C))}{P(A)}\\
&=\frac{P(A\cap B)+P(A\cap C)}{P(A)}\\
&=\frac{P(A\cap B)}{P(A)}+\frac{P(A\cap C)}{P(A)}\\
&=Q(B)+Q(C).
\end{aligned}
$$

We have a probability model, so the complement and union rules apply inside it. In particular, B and its complement split the restricted space into two pieces.

$$
\begin{aligned}
1&=P(B\mid A)+P(B^c\mid A),\\
P(B^c\mid A)&=1-P(B\mid A).
\end{aligned}
$$

**Which side changes?** In the raffle, $P(B^c\mid A)=1-3/8=5/8$. This counts tickets 01 through 05 among the eight A winners. In contrast, $P(B\mid A^c)=4/12$ counts tickets 09 through 12 among the twelve tickets outside A. Changing the condition changes the group you start from.

<!-- page -->

### 5.3 The multiplication rule and the chain rule

Start with $P(A)>0$. Multiply both sides of the conditional probability formula by $P(A)$. The factor cancels on the right.

$$
\begin{aligned}
P(B\mid A)&=\frac{P(A\cap B)}{P(A)},\\
P(A)P(B\mid A)&=P(A)\frac{P(A\cap B)}{P(A)}\\
&=P(A\cap B).
\end{aligned}
$$

This is the **multiplication rule**. The chance of following a path equals the chance of getting to its first branch times the chance of continuing from there. No independence assumption was used. If $P(A)=0$, the intersection has probability zero directly because it lies inside A. We do not multiply zero by an undefined conditional.

For the raffle we can compute the same intersection in either direction because both prize events have positive probability.

$$
\begin{aligned}
P(A)P(B\mid A)&=\frac8{20}\cdot\frac38=\frac3{20},\\
P(B)P(A\mid B)&=\frac7{20}\cdot\frac37=\frac3{20}.
\end{aligned}
$$

### Extend a path by one more step

Suppose $P(A\cap B)>0$. This also guarantees $P(A)>0$, since $A\cap B$ lies inside A. Treat the first two events together as one event $D=A\cap B$. Apply the multiplication rule to D and C, then expand D.

$$
\begin{aligned}
P(A\cap B\cap C)
&=P(D\cap C)\\
&=P(D)P(C\mid D)\\
&=P(A\cap B)P(C\mid A\cap B)\\
&=P(A)P(B\mid A)P(C\mid A\cap B).
\end{aligned}
$$

This is the **chain rule**. To continue to a fourth event, multiply by the chance of the fourth given all three earlier events, provided that history has positive probability. If a history has probability zero, any path extending it also has probability zero.

**Why keep the whole history?** A text generator might see “river bank” or “savings bank.” The most recent word is the same. The earlier word can change the chance of the next word. Replacing $P(C\mid A\cap B)$ by $P(C\mid B)$ requires a reason to ignore A.

<!-- page -->

### 5.4 Recover an overall probability from its branches

Suppose $0<P(A)<1$. This guarantees that both $A$ and $A^c$ have positive probability. An outcome satisfying B either belongs to A or lies outside A. These cases cannot overlap.

$$
\begin{aligned}
B&=(A\cap B)\cup(A^c\cap B),\\
P(B)&=P(A\cap B)+P(A^c\cap B)\\
&=P(A)P(B\mid A)+P(A^c)P(B\mid A^c)\\
&=P(A)P(B\mid A)+[1-P(A)]P(B\mid A^c).
\end{aligned}
$$

This is the **law of total probability**. The last expression is a **weighted average**, a sum of group rates multiplied by their shares of the whole. These shares add to 1. Giving both rates weight $1/2$ is appropriate for two equally likely groups but can distort the result when the groups differ in size.

### Check the second draw from the bag

Let $R_1$ and $R_2$ mean that the first and second cards are red, respectively. There was no replacement. Use the first draw to split the second-red event into its two paths.

$$
\begin{aligned}
P(R_2)
&=P(R_1)P(R_2\mid R_1)+P(R_1^c)P(R_2\mid R_1^c)\\
&=\frac35\cdot\frac24+\frac25\cdot\frac34\\
&=\frac6{20}+\frac6{20}=\frac{12}{20}=\frac35.
\end{aligned}
$$

The first and second cards have the same overall red probability, $3/5$. They are still dependent because $P(R_2\mid R_1)=2/4$ differs from $3/5$. Equality of the two marginal probabilities says nothing by itself about independence.

### More than two groups

Let $G_1,\ldots,G_m$ be a partition into $m$ groups of positive probability. Every B outcome belongs to one and only one $G_i$. Sum those disjoint contributions, then apply the multiplication rule to each term.

$$
P(B)=\sum_{i=1}^{m}P(G_i\cap B)
=\sum_{i=1}^{m}P(G_i)P(B\mid G_i).
$$

A group with probability zero contributes zero to the joint sum. Omit it before forming conditional rates.

<!-- page -->

### 5.5 Equivalent ways to check independence

Assume $P(A)>0$. If A and B satisfy the product definition of independence, substitution yields

$$
P(B\mid A)=\frac{P(A\cap B)}{P(A)}
=\frac{P(A)P(B)}{P(A)}=P(B).
$$

**Check the reverse direction.** Start instead from $P(B\mid A)=P(B)$. Multiply by $P(A)$ and apply Section 5.3.

$$
P(A\cap B)=P(A)P(B\mid A)=P(A)P(B).
$$

Thus either test implies the other when the condition has positive probability. If $P(B)>0$ too, interchange the names A and B to obtain $P(A\mid B)=P(A)$. This symmetry concerns whether there is a change. It does not make the two conditional probabilities equal.

**What about a zero-probability event?** If $P(A)=0$, then $0\leq P(A\cap B)\leq P(A)=0$. Consequently $P(A\cap B)=0=P(A)P(B)$ for every B. The product definition still works even though the conditional given A is undefined.

### A test using only integer counts

For a uniform draw from $N>0$ records, let $n_A$ count A records, $n_B$ count B records and $n_{AB}$ count records satisfying both. Substitute these counts into the product definition and multiply both sides by $N^2$.

$$
\begin{aligned}
\frac{n_{AB}}{N}&=\frac{n_A}{N}\frac{n_B}{N},\\
N^2\frac{n_{AB}}N&=N^2\frac{n_A n_B}{N^2},\\
N n_{AB}&=n_A n_B.
\end{aligned}
$$

Every step is reversible because $N$ is positive. The events are independent exactly when this last equality holds. This avoids rounding rates before comparing them.

**Apply it to the raffle.** The two sides are $20\cdot3=60$ and $8\cdot7=56$. They differ, so the events are dependent. If both rates had been rounded to one decimal place, $0.375$ and $0.35$ might both have been reported as $0.4$.

> **Scope matters.** This is an exact check for a uniform draw from the given list. If the list is a sample used to learn about a larger population, its counts will fluctuate. Testing a claim about that larger population needs the inference tools of Chapter 18.

<!-- page -->

### 5.6 What happens when we learn a third fact?

Suppose $P(C)>0$ and $P(A\cap C)>0$. Inside the group C, compare the probability of B before and after learning A. We can write the new conditional using probabilities already restricted to C.

$$
\begin{aligned}
\frac{P(A\cap B\mid C)}{P(A\mid C)}
&=\frac{P(A\cap B\cap C)/P(C)}{P(A\cap C)/P(C)}\\
&=\frac{P(A\cap B\cap C)}{P(A\cap C)}\\
&=P(B\mid A\cap C).
\end{aligned}
$$

The first line expands both definitions. In the second line the common divisor $P(C)$ cancels. The third line is the definition with $A\cap C$ as the condition.

If A and B are conditionally independent given C, replace the numerator on the left with the product $P(A\mid C)P(B\mid C)$. The result is

$$
P(B\mid A\cap C)=\frac{P(A\mid C)P(B\mid C)}{P(A\mid C)}
=P(B\mid C).
$$

Conversely, multiply this equality by $P(A\mid C)$ and use the preceding ratio to recover the product definition of conditional independence. The central question is now “Within C, does A still matter for predicting B?”

### Why combining groups can change the answer

Suppose $G_1,\ldots,G_m$ are disjoint positive-probability groups covering the whole space. Set $w_i=P(G_i)$, $a_i=P(A\mid G_i)$ and $b_i=P(B\mid G_i)$. If the events are independent within every group, total probability gives

$$
\begin{aligned}
P(A\cap B)&=\sum_{i=1}^{m} w_i P(A\cap B\mid G_i)
=\sum_{i=1}^{m} w_i a_i b_i,\\
P(A)P(B)&=\left(\sum_{i=1}^{m} w_i a_i\right)
           \left(\sum_{i=1}^{m} w_i b_i\right).
\end{aligned}
$$

The first expression averages the within-group products. The second multiplies the two averages. With two groups the second expression includes a term $w_1a_1w_2b_2$ that combines an A rate from one group with a B rate from another. There is no general rule making the two expressions equal. Example 3 puts numbers to the difference.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · A weighted recommendation

A **recommender** chooses one item to suggest to a user. In this toy system there are four lessons. A weight of 4 means four times the chance of a lesson with weight 1. We learn that the suggested lesson is short. What is the chance it is a video?

| Lesson | Length | Format | Relative weight |
|:--|:--|:--|--:|
| 1 | Short | Video | 4 |
| 2 | Short | Text | 2 |
| 3 | Long | Video | 3 |
| 4 | Long | Text | 1 |

**Step 1. Identify the events.** Let $S$ be “short” and $V$ be “video.” Then $S=\{1,2\}$, $V=\{1,3\}$ and $S\cap V=\{1\}$. The total weight is $4+2+3+1=10$. Each lesson's probability is its weight divided by 10.

**Step 2. Calculate the two parts of the conditional.** The short lessons carry $4+2=6$ units. The short video carries 4 units.

$$
P(S)=6/10,\qquad P(S\cap V)=4/10.
$$

**Step 3. Restrict to short lessons.**

$$
P(V\mid S)=\frac{P(S\cap V)}{P(S)}
=\frac{4/10}{6/10}=\frac46=\frac23.
$$

There are two eligible lessons, but the video has twice the chance of the text. Dividing one row by two rows would give the wrong answer.

**Step 4. Reverse the question.** The videos have total weight $4+3=7$. Among videos the chance of a short lesson is

$$
P(S\mid V)=\frac{4/10}{7/10}=\frac47.
$$

**Step 5. Test independence.** The overall video probability is $7/10$. Compare the fractions by giving them the same denominator, $2/3=20/30$ and $7/10=21/30$. They differ by $1/30$, so length and video status are dependent in this model.

As a check, the product of the marginals is $(6/10)(7/10)=42/100$. The actual overlap $4/10=40/100$ is smaller.

<!-- page -->

### Example 2 · Intermediate · Predict a three-word command

A toy language model produces a command one word at a time. For this example, the probability of a particular next word can depend on every preceding word. We are given the following entries from its rules. Other words are possible.

| Information available | Word to predict | Probability |
|:--|:--|--:|
| No words yet | open | 0.40 |
| The command starts with “open” | the | 0.75 |
| The command starts with “open the” | door | 0.60 |
| The command starts with “open the” | window | 0.25 |

What is the probability that the command begins with “open the door” or “open the window”?

**Step 1. Name the positions.** Let $O$ mean word 1 is “open,” $T$ mean word 2 is “the,” $D$ mean word 3 is “door” and $W$ mean word 3 is “window.” Other positions are unrestricted.

**Step 2. Find the chance of the shared beginning.**

$$
P(O\cap T)=P(O)P(T\mid O)=0.40\cdot0.75=0.30.
$$

**Step 3. Follow each path.**

$$
\begin{aligned}
P(O\cap T\cap D)&=P(O\cap T)P(D\mid O\cap T)\\
&=0.30\cdot0.60=0.18,\\
P(O\cap T\cap W)&=P(O\cap T)P(W\mid O\cap T)\\
&=0.30\cdot0.25=0.075.
\end{aligned}
$$

**Step 4. Add disjoint endings.** A single third word cannot be both “door” and “window.” Therefore $0.18+0.075=0.255$. Exactly $25.5\%$ of the model's probability belongs to these two beginnings.

**Step 5. Check the remaining branch.** Once “open the” is given, the chance of any other third word is $1-0.60-0.25=0.15$. The probability of starting with “open the” and continuing with another word is $0.30\cdot0.15=0.045$. We recover $0.255+0.045=0.30$, the full probability of the shared beginning.

The value 0.60 answers a question after the first two words are given. Using it as the probability of the entire three-word beginning would skip two decisions.

<!-- page -->

### Example 3 · Hard · Independent in each workload group

A service checks each AI request for a slow response (A) and a retry (B). A **retry** means the program sends a request again. These invented counts describe 150 requests. Select one request uniformly. Compare independence within each workload group with independence over all requests.

| Workload | Both | A only | B only | Neither | Total |
|:--|--:|--:|--:|--:|--:|
| Light | 2 | 8 | 18 | 72 | 100 |
| Busy | 15 | 15 | 10 | 10 | 50 |
| All | 17 | 23 | 28 | 82 | 150 |

**Step 1. Check light workload, event $L$.** There are $2+8=10$ slow responses and $2+18=20$ retries.

$$
\begin{aligned}
P(A\mid L)P(B\mid L)&=(10/100)(20/100)=0.02,\\
P(A\cap B\mid L)&=2/100=0.02.
\end{aligned}
$$

**Step 2. Check busy workload, event $H$.** We have $15+15=30$ slow responses and $15+10=25$ retries.

$$
\begin{aligned}
P(A\mid H)P(B\mid H)&=(30/50)(25/50)=0.30,\\
P(A\cap B\mid H)&=15/50=0.30.
\end{aligned}
$$

Both groups pass the conditional independence check.

**Step 3. Pool the requests.** Pooling means combining the rows without retaining the workload distinction. There are $10+30=40$ slow responses, $20+25=45$ retries and $2+15=17$ requests with both.

$$
\begin{aligned}
P(A)P(B)&=(40/150)(45/150)=1{,}800/22{,}500=0.08,\\
P(A\cap B)&=17/150\approx0.1133.
\end{aligned}
$$

The events are dependent in the combined collection. The retry rate among slow responses is $17/40=42.5\%$, compared with $45/150=30\%$ overall.

**Step 4. Explain the change.** Only $50/150=1/3$ of all requests are in the busy group. Among slow responses that fraction is $30/40=3/4$. Learning A puts more weight on the group with a higher retry rate. The table alone cannot tell us whether a slow response causes a retry.

<!-- page -->

### Example 4 · Hard · A review queue creates dependence

Two checks A and B can each be on or off. Write 1 for a flag and 0 for silence. Suppose the four records 00, 01, 10 and 11 are equally likely in the full stream. The first bit, a single binary digit, represents A. Only cases with at least one flag enter a review queue. Call entry to the queue event $Q=A\cup B$.

![The full stream has four equally likely states. The queue discards 00 and keeps three equally likely states.](figures/ch04-selection.svg)

**Step 1. Check the full stream.** Each check fires in two of four records. Both fire in one. Thus $P(A)P(B)=(2/4)(2/4)=1/4=P(A\cap B)$. The two events are independent.

**Step 2. Condition on being reviewed.** In the queue the remaining records are 01, 10 and 11. A fires in 10 and 11. B fires in 01 and 11. Both occur in 11 alone.

$$
\begin{aligned}
P(A\mid Q)P(B\mid Q)&=(2/3)(2/3)=4/9,\\
P(A\cap B\mid Q)&=1/3=3/9.
\end{aligned}
$$

The two values differ. Independence fails inside the queue.

**Step 3. See why.** A reviewed case with A silent must be 01, so B is certain. With A firing, the reviewed case can be 10 or 11. Only one of those two has B. Therefore

$$
P(B\mid A^c\cap Q)=1,\qquad P(B\mid A\cap Q)=1/2.
$$

**Selection bias** occurs when the way cases enter an analysis distorts a conclusion about the group of interest. The queue is the right population for a question about reviewed cases. Using its rates to describe all incoming cases would give a misleading answer.

<!-- page -->

### Example 5 · Hard · Every pair passes, yet the triple fails

Toss two coins. Record heads as H and tails as T. Suppose the ordered results HH, HT, TH and TT are equally likely. Define three events.

- A means the first coin shows heads.
- B means the second coin shows heads.
- C means the two coins agree.

Write 1 for an event that occurs and 0 otherwise.

| Outcome | A | B | C |
|:--|--:|--:|--:|
| HH | 1 | 1 | 1 |
| HT | 1 | 0 | 0 |
| TH | 0 | 1 | 0 |
| TT | 0 | 0 | 1 |

**Step 1. Read the single columns.** Each contains two ones, so $P(A)=P(B)=P(C)=2/4=1/2$.

**Step 2. Check every pair.** HH is the only outcome shared by A and B. It is also the only outcome shared by A and C and the only one shared by B and C.

$$
\begin{aligned}
P(A\cap B)&=1/4=(1/2)(1/2)=P(A)P(B),\\
P(A\cap C)&=1/4=(1/2)(1/2)=P(A)P(C),\\
P(B\cap C)&=1/4=(1/2)(1/2)=P(B)P(C).
\end{aligned}
$$

**Step 3. Check the triple.** HH makes all three true, so

$$
P(A\cap B\cap C)=1/4,\qquad
P(A)P(B)P(C)=(1/2)^3=1/8.
$$

Since $1/4\ne1/8$, we have pairwise independence without mutual independence.

**Step 4. Predict C.** Learning that the first coin shows heads leaves HH and HT. One of the two agrees, so $P(C\mid A)=1/2$. Learning that both coins show heads leaves only HH. Thus $P(C\mid A\cap B)=1$.

> **Why this matters for AI.** If A and B are input features and C is the answer to predict, looking at each feature alone can make both appear useless. Reading the pair tells you the answer exactly. The table gives a small case where a combination carries information that each input alone misses.

<!-- page -->

## 7. Python lab

### 7.1 Calculate a conditional probability from scratch

Run the blocks in order. The companion script contains them all. The examples use Python 3.12, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. You can install the libraries with `python -m pip install numpy pandas scikit-learn`.

A **Boolean mask** is an array of true or false values, one per record. To find $P(B\mid A)$, call the function below with B first and A second. The expression `target & given` keeps records that satisfy both. We first implement the formula with NumPy operations.

```python
import numpy as np

def conditional(target, given, weights=None):
    target = np.asarray(target)
    given = np.asarray(given)
    if target.ndim != 1 or target.shape != given.shape:
        raise ValueError("Use two matching lists of cases.")
    if target.dtype != bool or given.dtype != bool:
        raise ValueError("Use Boolean masks.")
    if weights is None:
        w = np.ones(target.size)
    else:
        w = np.asarray(weights, dtype=float)
    if w.shape != given.shape or not np.isfinite(w).all():
        raise ValueError("Use one finite weight per case.")
    if (w < 0).any():
        raise ValueError("Weights cannot be negative.")
    denominator = w[given].sum()
    if denominator == 0:
        raise ValueError("Condition has zero weight.")
    return w[target & given].sum() / denominator
```

With no supplied weights, `np.ones` assigns one unit to each row. With relative weights, there is no need to convert the entire list to probabilities first. The common total cancels in the ratio. Here we assume the sums are small enough to represent as ordinary computer numbers.

```python
short = [True, True, False, False]
video = [True, False, True, False]
w = [4, 2, 3, 1]
print(conditional(video, short, w), conditional(short, video, w))
```

The outputs are approximately 0.6667 and 0.5714, the $2/3$ and $4/7$ of Example 1. Removing `w` would make each lesson equally likely and give 0.5 in both directions.

<!-- page -->

### 7.2 Simulate both card procedures in NumPy

Number the red cards 0, 1 and 2 and the blue cards 3 and 4. In each trial, select a first card uniformly. For the second draw with replacement we can use any of the five numbers. Without replacement we need to skip the first number while leaving four equally likely options.

**The skip rule.** Suppose we draw card 2 first. Generate a temporary number from 0 through 3. Increase it by one if it is at least 2.

| Temporary number | 0 | 1 | 2 | 3 |
|:--|--:|--:|--:|--:|
| Final second card | 0 | 1 | 3 | 4 |

Every remaining card appears once in the final row. In general, the temporary numbers below the first card stay unchanged and all the others move up by one. The result skips precisely the first card, even if it is 0 or 4.

```python
def draw_cards(replace, trials=100_000, seed=2026):
    rng = np.random.default_rng(seed)
    first = rng.integers(0, 5, size=trials)
    if replace:
        second = rng.integers(0, 5, size=trials)
    else:
        slot = rng.integers(0, 4, size=trials)
        second = slot + (slot >= first)
        assert (second != first).all()
    return first < 3, second < 3

kept_out = draw_cards(False)
put_back = draw_cards(True)
for r1, r2 in (kept_out, put_back):
    print(int(r1.sum()), int(r2.sum()), int((r1 & r2).sum()))
    print(r2.mean(), conditional(r2, r1), conditional(r2, ~r1))
```

A **seed** initializes a random number generator so we can repeat a run. The upper endpoint of `integers` is excluded. NumPy adds 1 for a true comparison and 0 for a false one. The two returned arrays record whether the first and second cards were red on each trial. The tilde in `~r1` reverses the first mask, selecting trials that began with blue.

The seed is the same in both calls so that both runs start with the same first cards. Compare each second-draw rule with its own prediction.

<!-- page -->

### 7.3 Compare predictions, simulations and a library table

Without replacement, the theoretical overall chance of red on the second draw is $3/5$. After red it is $2/4$, and after blue it is $3/4$. With replacement, the second draw always has three red cards among five. Here are the results rounded to five decimal places.

| Quantity | Kept out, exact | Simulated | Put back, exact | Simulated |
|:--|--:|--:|--:|--:|
| $P(R_2)$ | 0.60 | 0.60072 | 0.60 | 0.60123 |
| $P(R_2\mid R_1)$ | 0.50 | 0.50082 | 0.60 | 0.60077 |
| $P(R_2\mid R_1^c)$ | 0.75 | 0.75128 | 0.60 | 0.60193 |
| $P(R_1\cap R_2)$ | 0.30 | 0.30107 | 0.36 | 0.36115 |

For the first run, 60,115 trials started red and 30,107 were red twice. The conditional fraction is $30{,}107/60{,}115\approx0.50082$. The joint fraction uses all trials, giving $30{,}107/100{,}000=0.30107$.

A **cross-tabulation** is a table of counts for pairs of categories. The pandas function `crosstab` can also divide by each row's total. Put the given information in the rows and the target in the columns.

```python
import pandas as pd

for r1, r2 in (kept_out, put_back):
    first = np.where(r1, "red", "blue")
    second = np.where(r2, "red", "blue")
    table = pd.crosstab(first, second, normalize="index")
    print(table.round(5))
    np.testing.assert_allclose(table.loc["red", "red"],
                               conditional(r2, r1))
    np.testing.assert_allclose(table.loc["blue", "red"],
                               conditional(r2, ~r1))
    np.testing.assert_allclose(table.sum(axis=1), 1.0)
```

`np.where` replaces each truth value with a color name. With `normalize="index"` each nonempty row sums to 1. The lookup `.loc["blue", "red"]` reads the second-red fraction among first-blue draws.

Both methods use the same trials, so their numerical answers should agree up to computer rounding. The simulated values can differ slightly from the theoretical ones. An assertion checks the former agreement without demanding the latter be exact.

<!-- page -->

### 7.4 Check independence with exact counts

For uniform draws from a complete table, use $N n_{AB}=n_A n_B$. A **contingency table** is another name for a cross-tabulation. Our function reads four counts in the fixed order “both, A only, B only, neither.” Its inputs must be nonnegative whole numbers.

```python
def independent_counts(both, only_a, only_b, neither):
    cells = (both, only_a, only_b, neither)
    if any(type(c) is not int or c < 0 for c in cells):
        raise ValueError("Use nonnegative Python integer counts.")
    n = sum(cells)
    if n == 0:
        raise ValueError("No population to sample.")
    return n * both == (both + only_a) * (both + only_b)

light = (2, 8, 18, 72)
busy = (15, 15, 10, 10)
pooled = tuple(x + y for x, y in zip(light, busy))
assert independent_counts(*light)
assert independent_counts(*busy)
assert not independent_counts(*pooled)

# Full stream, then review queue with the 00 case removed.
assert independent_counts(1, 1, 1, 1)
assert not independent_counts(1, 1, 1, 0)
```

The function `zip` pairs counts in corresponding positions. The star in `*light` passes the four entries as four separate arguments. The checks reproduce Examples 3 and 4 exactly. The product definition can even handle an event with no members.

```python
assert independent_counts(0, 0, 3, 7)
assert conditional([False, True], [True, False]) == 0
try:
    conditional([False, True], [False, False])
except ValueError as error:
    print(error)
else:
    raise AssertionError("Missing condition was accepted.")
```

The first line describes a population of ten in which A never occurs. The next line has a valid condition but no successful record in that group. The last call has an empty conditioning group and prints `Condition has zero weight.` Treating these last two cases identically would turn missing evidence into a claim of zero chance.

<!-- page -->

### 7.5 Verify the chain rule and the three-event counterexample

We can simulate Example 2 without building an entire language model. At each step, generate a number uniformly from 0 up to, but excluding, 1. Comparing the number with a threshold gives an event whose probability is the length of the accepted interval. For instance, the interval from 0 to 0.40 occupies 40% of the unit range.

```python
rng = np.random.default_rng(41)
u, v, t = rng.random((3, 100_000))
opening = u < 0.40
prefix = opening & (v < 0.75)
door = prefix & (t < 0.60)
window = prefix & (t >= 0.60) & (t < 0.85)
assert not (door & window).any()
print(prefix.mean(), door.mean(), window.mean(),
      (door | window).mean())
```

The three arrays supply separate random draws for the successive choices. We use the same final array for the two alternative endings. The window interval runs from 0.60 up to 0.85 and has length $0.85-0.60=0.25$. The observed rates for the shared beginning, door, window and either ending were 0.29946, 0.17957, 0.07402 and 0.25359. Compare with 0.30, 0.18, 0.075 and 0.255.

For Example 5, list every equally likely coin outcome. The helper below checks equality of integer products by counting the four regions of each pair.

```python
from itertools import combinations

a = np.array([True, True, False, False])
b = np.array([True, False, True, False])
c = a == b
for x, y in combinations([a, b, c], 2):
    cells = [x & y, x & ~y, ~x & y, ~x & ~y]
    assert independent_counts(*(int(m.sum()) for m in cells))

assert (a & b & c).mean() == 1 / 4
assert a.mean() * b.mean() * c.mean() == 1 / 8
assert conditional(c, a & b) == 1
```

The expression `a == b` checks agreement on each row. The loop visits all three distinct pairs. Each passes. The last three assertions check the triple and confirm that knowing both heads makes agreement certain.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Getting the denominator wrong

**“The chance of both is the chance of B given A.”** One statement starts with every record. The other starts with the records satisfying A. For the raffle the answers are $3/20$ and $3/8$. Write the condition to the right of the bar, then circle the records it keeps.

**“Reversing the bar leaves the answer unchanged.”** Consider 100 documents. Eight contain a diagram, twenty contain a table, and four contain both. The chance of a diagram among documents with tables is $4/20=20\%$. The chance of a table among documents with diagrams is $4/8=50\%$. A shared numerator does not guarantee a shared denominator.

**“If there is no data, enter zero.”** Suppose a model served no requests in a language. Its error fraction for that language would require dividing by zero. Report an undefined rate and the count of eligible requests. A 0% error rate would suggest successful processing of observed cases.

### Assuming independence

**“Disjoint events are independent.”** If A and B are disjoint and both have positive probability, then $P(A\cap B)=0$ while $P(A)P(B)>0$. Knowing A occurred rules out B. An event of probability zero is a special case where disjointness and independence can coexist.

**“Different pieces of code must produce independent flags.”** Two programs may respond to the same difficult inputs. Check their joint results under a named sampling rule. Separate implementations alone do not establish a probability identity.

**“The conditional rates look close, so independence holds.”** Rounding can hide a real difference in a finite table. Conversely, two simulated rates can differ slightly even when the simulation implements independent draws. Identify whether you are checking an exact model, a complete finite collection or a sample of a larger population.

### Reading more into a result than the data allow

**“Learning A changes the probability of B, so A causes B.”** A pattern of association means the probabilities differ across groups. It does not tell us what would happen if we changed A ourselves. In the workload example, slow requests were more often busy requests. A difference in group composition was enough to explain the pooled rates.

**“The review queue represents all requests.”** The queue omits 00 by design. Even enormous amounts of queue data will not reveal how often unreviewed cases occur unless you have more information about the full stream.

<!-- page -->

## 9. Exercises and full solutions

For counts, choose one item uniformly from the stated collection. Identify the group behind each denominator.

### Easy

**1. Reverse the question.** Of 80 songs, 30 have piano ($K$), 20 have drums ($D$) and 12 have both. Find $P(D\mid K)$ and $P(K\mid D)$.

**2. Follow a ferry.** A ferry docks at East, West or North with probabilities $0.50,0.30,0.20$. Given that it misses East, how likely is West?

**3. Find the empty group.** Every lamp in a shipment is white. Let $B$ mean blue and $W$ white. Compare $P(B\mid W)$ and $P(W\mid B)$.

### Medium

**4. Compare seats.** A passenger receives exactly one seat. Window and aisle seats are disjoint categories with probabilities $0.40$ and $0.35$. Are these events independent?

**5. Complete a mission.** A rover launches with probability $0.90$, lands given launch with probability $0.80$ and transmits given launch and landing with probability $0.75$. Find the probability of all three.

**6. Mix routes.** A courier cycles on 60% of trips and walks otherwise. On-time rates are 90% by bike and 70% on foot. Find the overall on-time rate.

**7. Recover a branch.** One quarter of orders arrive by phone, the rest online. Of phone orders, 20% include dessert. Overall, 35% include dessert. Find the online dessert rate.

### Hard

**8. Flip the events.** Suppose $A$ and $B$ are independent. Prove $A^c$ and $B^c$ are independent, even if one original event is certain.

**9. Separate galleries.** Each of two galleries has 60 paintings, including 30 landscapes and 30 oils. The first has 12 oil landscapes, the second 18. Test independence of landscape and oil within each gallery and across both together.

**10. Edit a collection.** Among 30 recordings, six contain both laughter and applause, four only laughter, nine only applause and eleven neither. How many recordings with neither must you remove to make laughter and applause independent under uniform selection from the remainder?

<!-- page -->

### Solutions 1–4

**1. Reverse the question.** The event after the bar tells us which songs to keep. For drums given piano, keep the 30 songs with piano. Among them, 12 have drums. For piano given drums, keep the 20 songs with drums. The same 12 songs qualify.

$$
\begin{aligned}
P(D\mid K)&=\frac{12/80}{30/80}=\frac{12}{30}=\frac25,\\
P(K\mid D)&=\frac{12/80}{20/80}=\frac{12}{20}=\frac35.
\end{aligned}
$$

The overlap is the same in both directions, but the second group is smaller. The same 12 songs therefore represent a larger share of it. In words, 40% of songs with piano have drums, while 60% of songs with drums have piano.

**2. Follow a ferry.** Write $E$ for East and $W$ for West. Missing East leaves West and North. Their combined probability is $0.30+0.20=0.50$. Every West arrival misses East, so $W\cap E^c=W$. Thus

$$
P(W\mid E^c)=\frac{P(W\cap E^c)}{P(E^c)}
=\frac{0.30}{0.50}=\frac35.
$$

Two possible docks remain, but their unequal original weights still matter. West accounts for three of every five units of the remaining probability.

**3. Find the empty group.** Every lamp is white, so $P(W)=1$ and $P(B)=0$. No lamp is both colors, giving $P(B\cap W)=0$. Within the white group the blue fraction is $P(B\mid W)=0/1=0$. Reversing the condition would require $0/0$. The blue group is empty, so $P(W\mid B)$ is undefined.

**4. Compare seats.** Let $W$ mean window and $A$ aisle. Disjointness gives $P(W\cap A)=0$. Independence would require this to equal $P(W)P(A)=0.40\times0.35=0.14$. Since $0\neq0.14$, the events are dependent. Learning that the passenger has a window seat drops the chance of an aisle seat from $0.35$ to zero.

<!-- page -->

### Solutions 5–7

**5. Complete a mission.** Let $L$ denote launch, $D$ landing and $T$ transmission. Start with all missions. The fraction that launch is $0.90$. Of those, the fraction that land is $0.80$, so

$$
P(L\cap D)=P(L)P(D\mid L)=0.90\times0.80=0.72.
$$

The last rate applies to the group that passed both stages. Multiply by the probability of reaching that group.

$$
P(L\cap D\cap T)=P(L\cap D)P(T\mid L\cap D)
=0.72\times0.75=0.54.
$$

This multiplication uses the chain rule. Each rate already accounts for the preceding steps, so we never need to assume independence.

**6. Mix routes.** Let $C$ mean cycling and $T$ arriving on time. The walking share is $P(C^c)=1-0.60=0.40$. Find each branch's contribution to the fraction of all trips that finish on time.

$$
\begin{aligned}
P(C\cap T)&=0.60\times0.90=0.54,\\
P(C^c\cap T)&=0.40\times0.70=0.28.
\end{aligned}
$$

The branches cover all trips and cannot overlap. Thus $P(T)=0.54+0.28=0.82$, or 82%. Cycling accounts for more trips, so the overall rate lies closer to the cycling rate.

**7. Recover a branch.** The online share is $1-0.25=0.75$. Let $x$ denote the probability of dessert given an online order. Phone orders with dessert account for $0.25\times0.20=0.05$ of all orders. Online orders with dessert account for $0.75x$. Add these two contributions and solve.

$$
\begin{aligned}
0.35&=0.05+0.75x,\\
0.35-0.05&=0.75x,\\
0.30&=0.75x,\\
x&=0.30/0.75=0.40.
\end{aligned}
$$

The answer is 40%. The intermediate value $0.30$ uses all orders as the denominator. Dividing by $0.75$ changes the denominator to online orders only. As a check, imagine 100 orders with these proportions. Of the 35 orders with dessert, five came by phone. That leaves 30 among 75 online orders.

<!-- page -->

### Solutions 8–10

**8. Flip the events.** Both complements occur exactly when neither original event occurs. Subtract the union from one, expand it, then use the given independence.

$$
\begin{aligned}
P(A^c\cap B^c)&=1-P(A\cup B)\\
&=1-P(A)-P(B)+P(A\cap B)\\
&=1-P(A)-P(B)+P(A)P(B)\\
&=(1-P(A))(1-P(B))\\
&=P(A^c)P(B^c).
\end{aligned}
$$

This is the independence test. No division was needed. If $A$ is certain, for instance, both sides equal zero because $P(A^c)=0$.

**9. Separate galleries.** Write $L$ for landscape and $O$ for oil. For either gallery $G$, both $P(L\mid G)$ and $P(O\mid G)$ equal $30/60=1/2$. Their product is $1/4$. Compare this with the actual overlap in each gallery.

- First gallery. The overlap is $12/60=1/5$, below $1/4$.
- Second gallery. The overlap is $18/60=3/10$, above $1/4$.

Both groups fail the conditional independence test. Together there are 120 paintings, 60 landscapes, 60 oils and $12+18=30$ oil landscapes. Now $P(L\cap O)=30/120=1/4$ equals $(60/120)(60/120)$. The events are independent in the combined collection. Each gallery would need 15 oil landscapes for independence within that gallery. The first falls three short and the second has three extra, so the two deviations cancel in the combined count.

**10. Edit a collection.** Write $n$ for the number of recordings left. Removing recordings with neither sound leaves $6+4=10$ with laughter, $6+9=15$ with applause and six with both. Independence requires

$$
\frac6n=\frac{10}{n}\cdot\frac{15}{n}=\frac{150}{n^2}.
$$

Multiply by $n^2$ to get $6n=150$, so $n=150/6=25$. Remove $30-25=5$ recordings. Eleven are eligible, so this is feasible. Check the new probabilities. The product $(10/25)(15/25)=0.40\times0.60=0.24$ matches the overlap $6/25=0.24$.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Which cases still qualify?

For $P(A)>0$, restrict attention to A and rescale its probability to 1. The **target** is on the left of the bar and the **given information** is on the right.

$$
P(B\mid A)=\frac{P(A\cap B)}{P(A)}.
$$

For a uniform draw from $N$ records, let $n_A$ count A, $n_B$ count B and $n_{AB}$ count both. For nonuniform outcomes, use the corresponding sums of weights instead of counts.

| Question | Answer under uniform sampling |
|:--|:--|
| How often does B happen overall? | $P(B)=n_B/N$ |
| How often do both happen? | $P(A\cap B)=n_{AB}/N$ |
| Among A cases, how often does B happen? | $P(B\mid A)=n_{AB}/n_A$ |
| Among B cases, how often does A happen? | $P(A\mid B)=n_{AB}/n_B$ |

**Check every denominator.** A conditional probability is undefined when its denominator is zero. A zero numerator over a positive denominator gives a valid probability of zero.

### Rules for paths and groups

- **Complement.** $P(B^c\mid A)=1-P(B\mid A)$. Keep the condition fixed.
- **Multiply along a path.** $P(A\cap B)=P(A)P(B\mid A)$.
- **Chain rule.** $P(A\cap B\cap C)=P(A)P(B\mid A)P(C\mid A\cap B)$.
- **Total probability.** For a partition into positive-probability groups $G_i$, add the path probabilities $P(G_i)P(B\mid G_i)$ over all groups to get $P(B)$.

### Independence checklist

1. Test $P(A\cap B)=P(A)P(B)$. For a uniform file this is equivalent to $N n_{AB}=n_A n_B$.
2. When $P(A)>0$, equivalently test $P(B\mid A)=P(B)$.
3. Inside group C with $P(C)>0$, test $P(A\cap B\mid C)=P(A\mid C)P(B\mid C)$.
4. For mutual independence of three events, check all three pairs **and** the triple.

> **Before reporting.** Name the population, sampling rule, condition and eligible count. Distinguish an exact result for this file from a claim about future cases.

<!-- page -->

### Mini project · Does a heavy image predict an edge alert?

Use the same file and detector rules as Chapter 3. The experiment is a uniform draw from the 1,797 images in scikit-learn's bundled [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each image has eight rows and eight columns of values from 0 to 16. A larger value means more ink in that cell.

- A fires if the sum of the 64 values is at least 360.
- B fires if any value in the first or last column is at least 5.

**Deliverable.** Write a short report comparing $P(B)$, $P(B\mid A)$ and $P(B\mid A^c)$. Calculate $P(A\mid B)$ as a check on the direction of conditioning. Decide whether A and B are independent for this draw. Then investigate what happens when we restrict attention to one handwritten digit at a time.

### Step 1. Recreate the two flags

Use the functions from Section 7. The array `images` is indexed by image number, row and column. The array `digit` gives the correct label, 0 through 9, for each image. Summing over axes 1 and 2 leaves one total per image. The two edge columns have Python indices 0 and 7.

```python
from sklearn.datasets import load_digits

data = load_digits()
images, digit = data.images, data.target
heavy = images.sum(axis=(1, 2)) >= 360
edge = images[:, :, [0, 7]].max(axis=(1, 2)) >= 5

def four_counts(a, b):
    masks = [a & b, a & ~b, ~a & b, ~a & ~b]
    return tuple(int(mask.sum()) for mask in masks)

cells = four_counts(heavy, edge)
assert cells == (6, 141, 99, 1551)
print(pd.crosstab(heavy, edge, margins=True))
```

The four counts are in the order both, heavy only, edge only and neither. The option `margins=True` adds totals. The table labels are truth values, so use the labels to locate the right row and column. Before running the next block, use those totals to predict each fraction.

<!-- page -->

### Step 2. Measure the change and test independence

```python
overall = edge.mean()
among_heavy = conditional(edge, heavy)
among_light = conditional(edge, ~heavy)
reverse = conditional(heavy, edge)
print(overall, among_heavy, among_light, reverse)
print("Percentage point change:", 100 * (among_heavy - overall))
print("Independent in this file?", independent_counts(*cells))

reconstructed = (heavy.mean() * among_heavy
                 + (~heavy).mean() * among_light)
np.testing.assert_allclose(reconstructed, overall)
```

The last three lines reconstruct the overall edge rate from the two conditional rates. This is a second way to check the denominators. Here `among_light` means all images below the heavy-writing threshold.

### Step 3. Repeat within each digit label

Let $D_j$ mean that the image shows digit $j$. To calculate $P(B\mid A\cap D_j)$, the denominator must count images that are both heavy and labeled $j$. Print this count next to the number that also trigger B.

```python
for j in range(10):
    eligible = heavy & (digit == j)
    n = int(eligible.sum())
    hits = int((eligible & edge).sum())
    if n == 0:
        print(j, hits, n, "undefined")
    else:
        rate = conditional(edge, eligible)
        print(j, hits, n, f"{rate:.2%}")
```

The formatting instruction `.2%` multiplies the fraction by 100, prints two decimal places and appends a percent sign. Avoid using the rounded output for any further calculations.

### Questions for your report

1. Does knowing that A fired increase or decrease the chance of B in the full file? By how many percentage points?
2. For which digit is the conditional rate undefined? Give an example of a digit with a defined rate of zero.
3. Which digit has the highest observed rate among heavy images? How many qualifying images support it? How far would that rate move if one of those edge flags changed?
4. What extra information would you need to make a claim about a new collection of handwriting?

<!-- page -->

### Mini project · Reference analysis

**Resolve the opening questions.** Both detectors fire on six images. The joint probability is $6/1{,}797\approx0.33\%$. Among heavy images the edge rate is $6/147\approx4.08\%$. Among edge images the heavy rate is $6/105\approx5.71\%$.

The overall edge rate is $105/1{,}797\approx5.84\%$. After learning A, the change in percentage points is $100(6/147-105/1{,}797)\approx-1.76$. Among the images outside A the edge rate is $99/1{,}650=6\%$. Total probability recovers the original rate.

$$
\frac{147}{1{,}797}\cdot\frac6{147}
+\frac{1{,}650}{1{,}797}\cdot\frac{99}{1{,}650}
=\frac{6+99}{1{,}797}=\frac{105}{1{,}797}.
$$

**Check independence.** The integer products are $1{,}797\cdot6=10{,}782$ and $147\cdot105=15{,}435$. They differ. For a uniform draw from this file, A and B are dependent.

![Edge flags among heavy images by digit. The fractions show the number with both flags over the number with A.](figures/ch04-project.png)

**Read the denominators.** No image of a four meets the heavy threshold, so its rate is undefined. Among the 31 heavy zeros there are no edge flags, a defined $0/31=0\%$. Sevens have the highest observed rate, $2/3\approx66.67\%$. Changing one flag moves the rate by $100/3\approx33.33$ percentage points.

**Report the limit.** These are exact facts about the file. To generalize, specify the writers and devices of interest, collect representative examples and assess sampling uncertainty. The comparison does not show that adding ink would change the edge flag. Chapter 5 will show how to reverse the direction of a conditional probability when we have rates instead of the full count table.
