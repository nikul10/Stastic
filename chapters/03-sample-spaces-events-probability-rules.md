# Chapter 3 · Sample spaces, events and probability rules

## 1. Why it matters in AI

A team is checking images before using them to teach a computer to recognize handwritten digits. A **detector** is a rule or program that raises an alert when a condition is met. Here one detector looks for unusually heavy writing. A second looks for writing close to an image edge. When a detector raises an alert, we say it **fires**.

The team has time to review **250 images**. It runs both checks and receives this report.

| Detector | What it checks | Alerts |
|:--|:--|--:|
| A | Large total amount of ink | 147 |
| B | A dark patch at the left or right edge | 105 |
| Total | Across the two checks | 252 |

One engineer wants to postpone the last two reviews. Another wants to see the image identifiers first. Can either decide from this report alone?

### Where the numbers come from

These counts come from the [handwritten digits collection bundled with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). It contains 1,797 images. Each records a handwritten digit from 0 through 9. The review budget is fictional and the two simple rules were designed for this chapter. The results come from running those rules on the real images.

A reviewer opens each flagged image only once, even if it has two alerts. We need to know the **overlap**, the images that appear on both lists. The totals alone leave that number hidden.

### Turn a workload question into a probability question

Imagine writing every image identifier on one ticket, mixing all 1,797 tickets thoroughly and drawing one so each has the same chance. A **probability** is a number from 0 to 1 that expresses the chance of an event under a stated model. Here the **event** we care about is “the selected image needs review.”

If we can calculate the fraction of tickets that send us to review, we have both a probability for this draw and a workload for the entire collection. The mini project will recover the missing overlap, count the reviews and check the answer on actual images.

> **Your goal.** Specify what is being selected, list its possible outcomes and calculate the chance that at least one of two detectors fires. Explain what you can still conclude when the overlap is unknown.

<!-- page -->

## 2. Prerequisites and a short recap

### From counts to fractions

In Chapter 1, a **frequency** was a count. A **relative frequency** is that count divided by the total number of observations. If 8 of 20 images trigger a check, their fraction is $8/20=4/10=0.4$. Multiply by 100 to express it as a percentage, $40\%$.

Always name the **denominator**, the quantity below the fraction bar. Eight flagged images among 20 images give $8/20$. Eight alerts among 30 alerts give $8/30$. Those fractions answer different questions.

A **binary indicator** takes value 1 when the condition holds and 0 otherwise. For five results $1,0,1,1,0$, adding gives 3 and taking the mean gives $3/5=0.6$. We will exploit that identity in Python.

### From lists to sets

A **set** records which different items are present. Write $A=\{1,2,3\}$ and $B=\{3,4\}$. The symbol $\in$ means “belongs to,” so $3\in A$. The symbol $\notin$ means “does not belong to,” so $4\notin A$. The size $\lvert A\rvert$ is the number of members, here 3.

| Operation | What to keep | Result |
|:--|:--|:--|
| Union $A\cup B$ | Items in either set, including both | $\{1,2,3,4\}$ |
| Intersection $A\cap B$ | Items in both sets | $\{3\}$ |
| Difference $A\setminus B$ | Items in $A$ but outside $B$ | $\{1,2\}$ |

In Chapter 2 we counted **combinations**, groups of distinct items where order is ignored. We write $\binom nk$ for the number of groups of size $k$ chosen from $n$ items. For example, $\binom42=4\cdot3/2=6$.

### The step counting cannot supply

Two card designs, A and B, can make three different two-card envelopes when copies are available. They are AA, AB and BB. Does each envelope have chance $1/3$?

That depends on the procedure. Pick one of the three finished envelopes with equal chances and the answer is yes. Give the four ordered histories AA, AB, BA, BB equal chances and then forget order, and the mixed envelope claims two of the four histories. Its chance is $2/4=1/2$. The list of possible results stayed the same. The procedure changed.

<!-- page -->

## 3. Intuition through pictures

### A raffle with overlapping prize lists

Imagine a raffle with 20 numbered tickets. We draw just one, and each ticket has the same chance. Prize A goes to a ticket numbered 01 through 08. Prize B goes to a ticket numbered 06 through 12. The two prize lists can overlap even though the raffle produces only one winning ticket.

![The 20 tickets fall into four separate groups. Read the numbers to check each prize list.](figures/ch03-tickets.svg)

Try covering up the tickets that win nothing. How many tickets remain visible?

- Tickets 01 through 05 win A alone. There are 5.
- Tickets 06 through 08 win both prizes. There are 3.
- Tickets 09 through 12 win B alone. There are 4.
- Tickets 13 through 20 win neither prize. There are 8.

These counts give $5+3+4+8=20$. Every ticket is accounted for exactly once. A winning ticket belongs to one of the first three groups. There are $5+3+4=12$ such tickets. The chance of at least one prize is $12/20=0.60$.

### What does the sum 15 count?

A appears on $5+3=8$ tickets. B appears on $3+4=7$ tickets. Together there are $8+7=15$ prize marks on the tickets. Each double winner contributes two marks to this total.

> **One draw can make two statements true.** Drawing ticket 07 makes both “I won A” and “I won B” true. It still takes only one draw to produce that ticket. If you count winners, count ticket 07 once.

<!-- page -->

### Translate a sentence into a region

In a **Venn diagram**, the surrounding rectangle stands for every possible outcome. Each circle contains the outcomes satisfying one condition. A point in the overlap satisfies both. In each panel below, the shaded region is the event named by the heading.

![Four questions about the same pair of events. The shapes show membership. Their areas have no numerical meaning here.](figures/ch03-events.svg)

Use the raffle to give the pictures numbers. In probability, “A or B” usually means **inclusive or**. It includes the possibility that both occur. The phrase **exactly one** rules that overlap out.

| Question | Group sizes to add | Probability |
|:--|:--|--:|
| At least one prize? | $5+3+4=12$ | $12/20=0.60$ |
| Both prizes? | $3$ | $3/20=0.15$ |
| Exactly one prize? | $5+4=9$ | $9/20=0.45$ |
| Neither prize? | $8$ | $8/20=0.40$ |

### A language check

**“At most one”** allows zero or one. It excludes only the three double winners. The count is $8+5+4=17$ and the chance is $17/20=0.85$.

**“Neither”** requires both prizes to be absent. Only 8 tickets qualify. Ticket 01 is a counterexample to treating the phrases as identical. It wins only A, so it satisfies “at most one” and fails “neither.”

Before calculating, try a ticket from each of the four regions. If the sentence and the picture disagree on even one ticket, the event needs another look.

<!-- page -->

## 4. Formal definitions

### 4.1 An experiment, an outcome and an event

A **random experiment** is a specified procedure whose result is uncertain before it is performed. A **trial** is one performance. An **outcome** is the single complete result recorded on a trial. We use the Greek lowercase letter $\omega$ (omega) for one outcome.

The **sample space** $\Omega$ (capital omega) is the set of all possible outcomes at our chosen level of detail. The outcomes must be **mutually exclusive**, meaning that a trial records only one of them, and **exhaustive**, meaning that every trial has a recorded result. In this chapter $\Omega$ is finite and nonempty.

For the raffle, $\Omega=\{1,2,\ldots,20\}$. Here the dots mean every integer between 2 and 20. We write ticket 07 as the number 7. The outcome $\omega=7$ identifies one ticket.

An **event** is a subset of the sample space. A **subset** contains only members of the larger set. Write $A\subseteq\Omega$ to say that every outcome in $A$ lies in $\Omega$. An event $A$ occurs when the recorded outcome satisfies $\omega\in A$.

$$
A=\{1,2,3,4,5,6,7,8\},\qquad B=\{6,7,8,9,10,11,12\}.
$$

Here $7$ is an outcome, $\{7\}$ is an event containing one outcome, and $A$ is an event containing eight. One outcome can belong to several events.

### 4.2 Events that fit together

The **empty set** $\varnothing$ contains no outcomes. It represents the impossible event. The event $\Omega$ always occurs. The **complement** $A^c$ contains all outcomes in $\Omega$ outside $A$. Changing the sample space can change the complement.

Two events are **disjoint** if $A\cap B=\varnothing$. A **partition** divides $\Omega$ into nonempty groups with no shared members and no omissions. Every outcome belongs to exactly one group.

For our raffle, a partition consists of A only, both, B only and neither. The two original prize lists fail to be disjoint and fail to cover the space. They share tickets 6 through 8 and leave out tickets 13 through 20.

> **Specify the recording rule.** If a detector can time out, record that possibility or explain how the system handles it. A sample space of just “fires” and “silent” assumes that every trial produces one of those two recorded states.

<!-- page -->

### 4.3 A probability model on a finite space

A **probability model** gives a sample space and a rule $P$ that assigns each event $A$ a number $P(A)$, read “the probability of A.” Here $P$ has a single event as input. Chapter 2 used $P(n,k)$ with two integer inputs to count rankings.

An **axiom** is a starting rule we accept when defining a mathematical system. For a finite space we need three.

| Axiom | Mathematical rule | Meaning |
|:--|:--|:--|
| Nonnegativity | $P(A)\geq0$ | No event has negative probability. |
| Normalization | $P(\Omega)=1$ | The whole space receives one unit of probability. |
| Additivity for disjoint events | $P(A\cup B)=P(A)+P(B)$ when $A\cap B=\varnothing$ | Add probabilities directly when there is no overlap. |

Repeated application of the third rule handles any finite list of mutually disjoint events. Models with infinitely many outcomes require additional care. In the general probability axioms, additivity also applies to a countably infinite sequence of disjoint events, meaning one that can be listed in order starting at 1. All derivations here use finite sums.

### 4.4 Assigning weights to outcomes

Write $p_\omega=P(\{\omega\})$ for the probability of that single outcome. Call this its **weight**. A valid finite table has nonnegative entries summing to 1. A **uniform** model assigns identical weights to all outcomes. A **nonuniform** model allows different weights.

Suppose we record only the prize category in the raffle. Grouping the original tickets gives the following table.

| Recorded outcome | Tickets | Weight |
|:--|--:|--:|
| A only | 5 | $5/20=0.25$ |
| Both | 3 | $3/20=0.15$ |
| B only | 4 | $4/20=0.20$ |
| Neither | 8 | $8/20=0.40$ |

The sum $0.25+0.15+0.20+0.40=1$ checks normalization. All 20 original tickets had equal weights. The four new outcomes have different weights because the groups have different sizes. The next section derives the precise rule for adding those weights.

<!-- page -->

## 5. Derivations, step by step

### 5.1 From individual outcomes to event probabilities

**First, give the impossible event its probability.** Adding no outcomes to the whole space changes nothing, so $\Omega\cup\varnothing=\Omega$. The two sets are disjoint. Apply additivity, then normalization.

$$
\begin{aligned}
P(\Omega)&=P(\Omega\cup\varnothing)\\
&=P(\Omega)+P(\varnothing),\\
1&=1+P(\varnothing),\\
1-1&=P(\varnothing),\qquad P(\varnothing)=0.
\end{aligned}
$$

**Next, split an event into individual outcomes.** Suppose $A$ has three distinct outcomes $\omega_1,\omega_2,\omega_3$. The small numbers label the outcomes. A set containing just one outcome is called a **singleton**. Different singletons have no members in common.

$$
\begin{aligned}
P(A)&=P\big((\{\omega_1\}\cup\{\omega_2\})\cup\{\omega_3\}\big)\\
&=P(\{\omega_1\}\cup\{\omega_2\})+P(\{\omega_3\})\\
&=P(\{\omega_1\})+P(\{\omega_2\})+P(\{\omega_3\})\\
&=p_{\omega_1}+p_{\omega_2}+p_{\omega_3}.
\end{aligned}
$$

Each extra distinct outcome contributes its own weight by the same rule. Write $\sum_{\omega\in A}$ to mean “add once for each outcome belonging to $A$.” Thus

$$
P(A)=\sum_{\omega\in A}p_\omega.
$$

For the empty event the sum has no terms, so its value is zero. Conversely, adding nonnegative weights totaling 1 in this way satisfies all three axioms. In particular, disjoint events contain separate lists of terms, so joining those lists adds their sums.

**Finally, suppose the model is uniform.** Let $N=\lvert\Omega\rvert$ and let $q$ be the common weight. The total of the $N$ weights is $Nq=1$. Since $N>0$, dividing by $N$ gives $q=1/N$. If $m=\lvert A\rvert$, then

$$
P(A)=m q=m\frac1N=\frac{m}{N}
=\frac{\lvert A\rvert}{\lvert\Omega\rvert}.
$$

This last shortcut needs equal weights. The sum of the appropriate weights works in every finite model.

<!-- page -->

### 5.2 Complements, differences and bounds

Every outcome either belongs to $A$ or lies outside it. The two possibilities cannot occur together. Therefore $A\cup A^c=\Omega$ and $A\cap A^c=\varnothing$. By normalization and additivity,

$$
\begin{aligned}
1&=P(\Omega)=P(A\cup A^c)\\
 &=P(A)+P(A^c),\\
1-P(A)&=P(A^c).
\end{aligned}
$$

This is the **complement rule**. Since $P(A^c)\geq0$, we have $1-P(A)\geq0$. Adding $P(A)$ to both sides gives $1\geq P(A)$. Together with nonnegativity this proves $0\leq P(A)\leq1$.

### When one event includes another

Suppose $E\subseteq F$. Mark every outcome of $F$ that belongs to $E$. The remaining outcomes lie in $F\setminus E$. The marked and unmarked groups are disjoint and together make $F$. Thus

$$
\begin{aligned}
P(F)&=P(E)+P(F\setminus E),\\
P(F)-P(E)&=P(F\setminus E)\geq0,\\
P(E)&\leq P(F).
\end{aligned}
$$

The last property is called **monotonicity**. Making a requirement stricter cannot increase its probability. In particular, winning both prizes implies winning A, so $P(A\cap B)\leq P(A)$.

### What if the two events only partly overlap?

Removing $B$ from $A$ removes exactly their intersection. Inside $A$, the events $A\setminus B$ and $A\cap B$ divide the possibilities into two disjoint parts. Hence

$$
\begin{aligned}
P(A)&=P(A\setminus B)+P(A\cap B),\\
P(A\setminus B)&=P(A)-P(A\cap B).
\end{aligned}
$$

For the raffle, subtracting $P(B)=7/20$ from $P(A)=8/20$ gives $1/20$. That cannot be the chance of A alone. Four of the seven B tickets lie outside A to begin with. Subtract only the shared tickets to get $8/20-3/20=5/20$.

> **A check before subtracting.** Point to the smaller event inside the larger one. If part of what you want to remove lies outside, use the intersection to isolate the part that belongs.

<!-- page -->

### 5.3 At least one, both, exactly one and neither

Start with every outcome in $A$. To build the union, add only the outcomes of $B$ that were missing. The two parts $A$ and $B\setminus A$ are disjoint. Use Section 5.2 to calculate the second part.

$$
\begin{aligned}
P(A\cup B)&=P(A)+P(B\setminus A)\\
&=P(A)+[P(B)-P(B\cap A)]\\
&=P(A)+P(B)-P(A\cap B).
\end{aligned}
$$

We used $B\cap A=A\cap B$ because requiring both conditions gives the same event in either order. This is **inclusion–exclusion** for two events. The overlap is counted twice in the sum and should remain once, so we subtract one copy.

**Exactly one.** The events $A\setminus B$ and $B\setminus A$ cannot both occur. Add their probabilities, taking the shared part out of each.

$$
\begin{aligned}
P(\text{exactly one})
&=P(A\setminus B)+P(B\setminus A)\\
&=[P(A)-P(A\cap B)]+[P(B)-P(A\cap B)]\\
&=P(A)+P(B)-2P(A\cap B).
\end{aligned}
$$

**Neither.** An outcome lies outside $A\cup B$ precisely when it lies outside A and outside B. Therefore $(A\cup B)^c=A^c\cap B^c$.

**At most one.** An outcome fails to lie in $A\cap B$ when at least one requirement fails. Hence $(A\cap B)^c=A^c\cup B^c$. These two complement identities are called **De Morgan's laws**. Applying the complement rule gives

$$
\begin{aligned}
P(\text{neither})&=1-P(A\cup B)\\
 &=1-P(A)-P(B)+P(A\cap B),\\
P(\text{at most one})&=1-P(A\cap B).
\end{aligned}
$$

### Check all four answers against the raffle

| Event | Calculation | Result |
|:--|:--|--:|
| At least one | $(8+7-3)/20$ | $12/20$ |
| Exactly one | $(8+7-2\cdot3)/20$ | $9/20$ |
| Neither | $(20-8-7+3)/20$ | $8/20$ |
| At most one | $(20-3)/20$ | $17/20$ |

The probabilities of neither, exactly one and both sum to $(8+9+3)/20=1$. This check works because those three cases partition the ticket space.

<!-- page -->

### 5.4 What if the overlap is unknown?

Write $a=P(A)$, $b=P(B)$ and $x=P(A\cap B)$. Let $\min(a,b)$ mean the smaller of two numbers and $\max(a,b)$ the larger. A **bound** is a limit a quantity cannot cross. We can find the full range of possible overlaps using four ordinary probabilities.

| Region | Probability | Condition for a nonnegative value |
|:--|:--|:--|
| A only | $a-x$ | $x\leq a$ |
| Both | $x$ | $x\geq0$ |
| B only | $b-x$ | $x\leq b$ |
| Neither | $1-a-b+x$ | $x\geq a+b-1$ |

The last row follows by adding $a+b-1$ to both sides of $1-a-b+x\geq0$. To satisfy both lower bounds, take the larger. To satisfy both upper bounds, take the smaller.

$$
\max(0,a+b-1)\leq x\leq \min(a,b).
$$

Can every number between those limits really occur? For any such $x$, the four entries in the table are nonnegative, and

$$
(a-x)+x+(b-x)+(1-a-b+x)=1.
$$

They define a valid model on the four possible records. Thus the limits are **sharp**, meaning no tighter limits follow from $a$ and $b$ alone. For a fixed number of equally likely tickets, the probabilities must also correspond to whole ticket counts.

### Translate the limits to the union

The union has probability $a+b-x$. To get the smallest union, subtract the largest overlap, $\min(a,b)$. If $a\leq b$, this gives $a+b-a=b$. If $b\leq a$, it gives $a+b-b=a$. Either way we get $\max(a,b)$.

To get the largest union, subtract the smallest overlap. When $a+b\leq1$ we subtract zero, giving $a+b$. When $a+b>1$ we subtract $a+b-1$, giving $a+b-(a+b-1)=1$. Together,

$$
\max(a,b)\leq P(A\cup B)\leq\min(1,a+b).
$$

**Back to the 250-image budget.** The number of distinct flagged images is $147+105-\text{overlap}=252-\text{overlap}$. The lower and upper possibilities are 147 and 252. To fit the budget, $252-\text{overlap}\leq250$, which requires at least two shared images. We now know exactly what to check.

<!-- page -->

### 5.5 Three detectors and a bound for many

Suppose a third detector raises event $C$. Treat $A\cup B$ as one event and combine it with $C$ using the two-event rule.

$$
P(A\cup B\cup C)=P(A\cup B)+P(C)-P((A\cup B)\cap C).
$$

The last event means “C occurs and at least one of A or B occurs.” Group its outcomes into those with A and C and those with B and C. An outcome in both groups satisfies all three conditions. Therefore

$$
\begin{aligned}
(A\cup B)\cap C&=(A\cap C)\cup(B\cap C),\\
(A\cap C)\cap(B\cap C)&=A\cap B\cap C,\\
P((A\cup B)\cap C)&=P(A\cap C)+P(B\cap C)\\
&\quad-P(A\cap B\cap C).
\end{aligned}
$$

Substitute this expression and the formula for $P(A\cup B)$ into the first line. The minus sign in front of the final bracket reverses every sign inside it.

$$
\begin{aligned}
P(A\cup B\cup C)
&=[P(A)+P(B)-P(A\cap B)]+P(C)\\
&\quad-[P(A\cap C)+P(B\cap C)-P(A\cap B\cap C)]\\
&=P(A)+P(B)+P(C)\\
&\quad-P(A\cap B)-P(A\cap C)-P(B\cap C)\\
&\quad+P(A\cap B\cap C).
\end{aligned}
$$

A triple match enters the first sum three times and leaves through three pair terms. Adding it back once gives $3-3+1=1$ copy. Each pair probability here **includes** any triple matches.

### A useful upper limit without overlap data

Drop the nonnegative overlap from the subtraction in the two-event formula. This gives $P(A\cup B)\leq P(A)+P(B)$. Apply it again.

$$
\begin{aligned}
P(A\cup B\cup C)&\leq P(A\cup B)+P(C)\\
&\leq P(A)+P(B)+P(C).
\end{aligned}
$$

Every new event can increase the union by at most its own probability. This is the **union bound**. A **false alert** flags a problem that is absent. If each of ten checks has a false alert probability of at most 0.003 on the same population, the chance of any false alert is at most $10\cdot0.003=0.03$. No assumption about their overlap is needed.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · One word from a small model

A language model suggests the next word after “Turn.” For this example the program must select exactly one of four words. Its designer supplies **relative weights**, numbers that express how many equal shares each option receives. The weights below are invented. A word with weight 5 has five times the chance of a word with weight 1.

| Outcome | Relative weight | Probability |
|:--|--:|--:|
| left | 5 | $5/10$ |
| right | 3 | $3/10$ |
| around | 1 | $1/10$ |
| back | 1 | $1/10$ |

**Step 1. Define the sample space.** The recorded outcome is one word, so $\Omega=\{\text{left},\text{right},\text{around},\text{back}\}$. These are the only allowed words in this model.

**Step 2. Convert shares to probabilities.** Call the probability of one share $s$. The total probability must be 1. Thus

$$
\begin{aligned}
5s+3s+s+s&=1,\\
(5+3+1+1)s&=1,\\
10s&=1,\qquad s=1/10.
\end{aligned}
$$

Multiplying each weight by $s$ gives the final column. This operation is called **normalizing the weights**. It works for any nonnegative relative weights with a positive total. Relative weights can exceed 1 because the conversion to probabilities has yet to happen.

**Step 3. Ask about an event.** The interface has arrow buttons for “left” and “right.” Let $D$ be the event that a button can display the suggestion. A single suggestion cannot equal both words, so the singleton events are disjoint.

$$
P(D)=P(\{\text{left}\})+P(\{\text{right}\})=5/10+3/10=8/10=0.8.
$$

**Step 4. Check the complement.** The remaining words are “around” and “back.” Their total probability is $1/10+1/10=0.2$, matching $1-0.8=0.2$.

The shortcut $2/4=0.5$ would describe a different program that assigns equal chances to four words. The word list does not specify how a model chooses among them.

<!-- page -->

### Example 2 · Intermediate · Two dice and eleven totals

Roll one blue die and one white die. Each die shows a whole number from 1 to 6. Assume all $6\cdot6=36$ ordered pairs are equally likely. Record the blue value first. What is the chance that the sum is 7 or 2?

![Each cell is one ordered pair. The number inside is its sum. Six cells give 7 and just one gives 2.](figures/ch03-dice.svg)

**Step 1. Read the outcomes.** The pair $(1,6)$ differs from $(6,1)$ because the blue die has a different value. Each cell carries probability $1/36$.

**Step 2. Find the two events.** Let $S_7$ mean “the sum is 7” and $S_2$ mean “the sum is 2.” For each first value subtract it from the desired sum and check that the second value is between 1 and 6.

$$
\begin{aligned}
S_7&=\{(1,6),(2,5),(3,4),(4,3),(5,2),(6,1)\},\\
S_2&=\{(1,1)\}.
\end{aligned}
$$

**Step 3. Add disjoint probabilities.** A single pair has only one sum. Hence

$$
P(S_7\cup S_2)=P(S_7)+P(S_2)=6/36+1/36=7/36\approx0.1944.
$$

**Why not $2/11$?** The eleven possible sums run from 2 through 12. If we record only the sum, the weight of each sum must come from the cells producing it. The sum 7 receives six times the weight of the sum 2. Using eleven equal weights would amount to drawing a numbered slip from a different experiment.

<!-- page -->

### Example 3 · Intermediate · Could an audit miss both errors?

Ten distinct translations are waiting for review. For this calculation suppose exactly two have errors, though the reviewer does not know which. A program selects three different translations. Every unordered group of three is equally likely. What is the chance the reviewer sees at least one error?

**Step 1. Name one outcome.** Number the translations 1 through 10. A trial gives a three-member set such as $\{1,4,9\}$. The sample space consists of all such sets. Order plays no role.

$$
\lvert\Omega\rvert=\binom{10}3
=\frac{10\cdot9\cdot8}{3\cdot2\cdot1}=\frac{720}{6}=120.
$$

**Step 2. Count the complement.** Let $E$ mean that the chosen group contains at least one error. A group in $E^c$ contains only correct translations. There are $10-2=8$ correct translations, so

$$
\lvert E^c\rvert=\binom83=\frac{8\cdot7\cdot6}{3\cdot2\cdot1}
=\frac{336}{6}=56.
$$

**Step 3. Apply the uniform and complement rules.**

$$
\begin{aligned}
P(E^c)&=\frac{56}{120}=\frac7{15},\\
P(E)&=1-P(E^c)=\frac{15}{15}-\frac7{15}=\frac8{15}\approx0.5333.
\end{aligned}
$$

**Step 4. Cross-check by splitting the event.** There are exactly two errors available, so the group can contain one or two errors when $E$ occurs.

| Case | Error choices | Correct choices | Groups |
|:--|:--|:--|--:|
| One error | $\binom21=2$ | $\binom82=8\cdot7/2=28$ | 56 |
| Two errors | $\binom22=1$ | $\binom81=8$ | 8 |

These disjoint cases give $(56+8)/120=64/120=8/15$. The probability of finding both is only $8/120=1/15$. The audit can reveal a problem without revealing its full extent.

> **Which assumption matters?** If the program deliberately favors the longest translations, some groups may have higher chances. The same 120 groups could still be possible, but their counts alone would no longer determine the answer.

<!-- page -->

### Example 4 · Hard · Reconstruct a three-detector report

A collection has 1,000 audio clips. Choose one uniformly. Three checks flag clipping (A), background noise (B) and long silence (C). **Clipping** happens when a signal exceeds a recording limit and parts of the sound wave flatten. The following counts are illustrative. Each pair includes all clips flagged by all three.

| A | B | C | A and B | A and C | B and C | All three |
|--:|--:|--:|--:|--:|--:|--:|
| 180 | 140 | 100 | 50 | 30 | 25 | 10 |

What is the chance that at least one check fires? How often do at least two fire?

**Step 1. Count the union.** Add the individual counts, subtract pair counts and restore the triple count. The uniform model gives the same denominator for every term, so we can combine the numerators first.

$$
\begin{aligned}
P(A\cup B\cup C)
&=\frac{180+140+100-50-30-25+10}{1{,}000}\\
&=\frac{420-105+10}{1{,}000}=\frac{325}{1{,}000}=0.325.
\end{aligned}
$$

**Step 2. Separate two flags from three.** Remove the ten triple matches from each pair. The remaining pair-only counts are $50-10=40$, $30-10=20$ and $25-10=15$. Exactly two checks fire on $40+20+15=75$ clips. At least two fire on $75+10=85$, giving probability $85/1{,}000=0.085$.

**Step 3. Recover the single-flag regions.** Use the pair-only counts. Each subtraction below removes a disjoint part of one list.

$$
\begin{aligned}
\text{A only}&=180-40-20-10=110,\\
\text{B only}&=140-40-15-10=75,\\
\text{C only}&=100-20-15-10=55.
\end{aligned}
$$

Exactly one check fires on $110+75+55=240$ clips. No checks fire on $1{,}000-325=675$ clips.

**Step 4. Verify both totals.** Counting clips gives $675+240+75+10=1{,}000$. Counting alerts gives $0\cdot675+1\cdot240+2\cdot75+3\cdot10=420$. That equals the sum of the three original list sizes. A reviewer who handles a clip once sees 325 clips from 420 alerts.

<!-- page -->

## 7. Python lab

### 7.1 Build a finite probability table from scratch

Run the Python blocks in order. The companion file contains them all. The examples were tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. You can install the libraries with `python -m pip install numpy scipy scikit-learn`.

A **NumPy array** stores numbers in positions. In this lab one position stands for one possible outcome. We will convert relative weights into probabilities and add the entries for an event. We need no built-in probability distribution for this calculation.

```python
import numpy as np

def normalize(shares):
    w = np.asarray(shares, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("Supply a single nonempty list.")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Use finite, nonnegative shares.")
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The total must be finite and positive.")
    return w / total

def event_probability(p, mask):
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != p.shape:
        raise ValueError("Use one True or False per outcome.")
    return float(p[mask].sum())

words = np.array(["left", "right", "around", "back"])
p = normalize([5, 3, 1, 1])
buttons = (words == "left") | (words == "right")
print(p, event_probability(p, buttons))
```

The result is `[0.5 0.3 0.1 0.1] 0.8`. A **Boolean mask** is a list of truth values. Here `buttons` is true at the first two positions. The vertical bar combines the two tests with inclusive “or.” Indexing with `p[buttons]` keeps the two weights 0.5 and 0.3. Adding them implements the event formula directly.

The function `event_probability` expects `p` from `normalize`. A raw list of shares must pass through that first step. Zero shares for some outcomes are allowed. All zero shares together would make division by the total impossible.

<!-- page -->

### 7.2 Simulate the raffle in NumPy

A **simulation** imitates a procedure by generating outcomes in code. A **seed** gives a random number generator a repeatable starting point. Here each trial draws a ticket uniformly and returns it before the next trial. The same number can win again.

```python
rng = np.random.default_rng(2026)
draws = rng.integers(1, 21, size=100_000)
a = draws <= 8
b = (draws >= 6) & (draws <= 12)

events = {
    "A": a, "B": b, "at least one": a | b,
    "both": a & b, "exactly one": a ^ b,
    "neither": ~(a | b),
}
for name, mask in events.items():
    print(name, int(mask.sum()), round(float(mask.mean()), 5))
```

The upper limit 21 is excluded, so the possible numbers are 1 through 20. For Boolean arrays, `&` means both tests hold, `|` means at least one holds, `^` means exactly one holds and `~` reverses each truth value. Put parentheses around individual comparisons before combining them.

Each mask now has one entry per **trial**. Its sum counts occurrences. Its mean divides by 100,000, giving the observed fraction. Compare with the exact probabilities.

| Event | Exact | Observed count | Observed fraction |
|:--|--:|--:|--:|
| A | 0.40 | 40,002 | 0.40002 |
| B | 0.35 | 35,006 | 0.35006 |
| At least one | 0.60 | 60,115 | 0.60115 |
| Both | 0.15 | 14,893 | 0.14893 |
| Exactly one | 0.45 | 45,222 | 0.45222 |
| Neither | 0.40 | 39,885 | 0.39885 |

**Two different checks.** The simulated union fraction differs from 0.60 by $0.60115-0.60=0.00115$. Such fluctuations are normal in a random run. By contrast, $40{,}002+35{,}006-14{,}893=60{,}115$ must hold exactly on these trials. It is an identity for the recorded sets.

```python
assert (a | b).sum() == a.sum() + b.sum() - (a & b).sum()
assert (a | b).sum() + (~(a | b)).sum() == len(draws)
```

<!-- page -->

### 7.3 Compare with a library probability model

Return to the four words. First simulate their relative weights directly. Imagine ten equally likely tickets numbered 0 through 9. Give tickets 0 through 4 to “left,” 5 through 7 to “right,” 8 to “around” and 9 to “back.” A ticket below 8 selects a button.

```python
word_rng = np.random.default_rng(17)
tickets = word_rng.integers(0, 10, size=100_000)
print((tickets < 8).mean())
```

For a library implementation, SciPy's `rv_discrete` represents a collection of separate numerical outcomes and their probabilities. We give the words codes 0, 1, 2 and 3 in the same order as before. These codes are identifiers. The code 0 means “left,” whose weight is 0.5.

The method `pmf` returns the probability assigned to each requested outcome. Its name stands for **probability mass function**, a table of individual outcome probabilities that Chapter 6 will study in detail. The method `rvs` generates random draws from that table.

```python
from scipy.stats import rv_discrete

codes = np.arange(4)
model = rv_discrete(values=(codes, p))
library_p = model.pmf(codes)
np.testing.assert_allclose(library_p, p)
np.testing.assert_allclose(model.pmf([0, 1]).sum(), 0.8)

sample = model.rvs(size=100_000,
                   random_state=np.random.default_rng(42))
print((sample < 2).mean())
```

The check `assert_allclose` raises an error if two numerical answers differ beyond small rounding tolerances. The exact button probability is 0.8 in both implementations. The ticket simulation returned 0.80153 and the SciPy simulation returned 0.80081.

**Why are the cutoffs different?** The ticket version accepts eight of ten equiprobable tickets. The library version accepts two of four word codes with weights $0.5+0.3=0.8$. The masks select the same event using two different descriptions of an outcome.

> **Try a change.** Change the random seeds and rerun the two simulations. The observed fractions may change. The sum of the two stored probabilities stays 0.8.

<!-- page -->

### 7.4 Verify the remaining examples by enumeration

For the dice we can generate all 36 ordered pairs. For the audit we can list all 120 groups. Computing a mean over each complete list gives an exact fraction up to computer rounding because every listed outcome has the same probability.

```python
from itertools import product, combinations

pairs = list(product(range(1, 7), repeat=2))
hit = [x + y in (2, 7) for x, y in pairs]
assert len(pairs) == 36 and sum(hit) == 7
np.testing.assert_allclose(np.mean(hit), 7 / 36)

# For the audit, assign the errors to items 0 and 1.
groups = list(combinations(range(10), 3))
found = [0 in group or 1 in group for group in groups]
assert len(groups) == 120 and sum(found) == 64
np.testing.assert_allclose(np.mean(found), 8 / 15)
```

In the audio example, check that the eight separate regions reproduce the original report. A row labeled `101` means A and C fire while B stays silent. In the table below the three digits occupy separate columns, followed by the number of clips in that region.

```python
regions = np.array([
    [0, 0, 0, 675], [1, 0, 0, 110], [0, 1, 0, 75],
    [0, 0, 1, 55],  [1, 1, 0, 40],  [1, 0, 1, 20],
    [0, 1, 1, 15],  [1, 1, 1, 10],
])
counts = regions[:, 3]
flags = regions[:, :3].astype(bool)
x, y, z = flags.T
totals = [counts[m].sum() for m in
          (x, y, z, x & y, x & z, y & z, x & y & z)]
assert totals == [180, 140, 100, 50, 30, 25, 10]
number = flags.sum(axis=1)
assert counts.sum() == 1000
assert counts[number >= 1].sum() == 325
assert counts[number >= 2].sum() == 85
```

The first colon selects all rows. The slice `:3` selects the first three columns and `.T` turns those columns into three rows for unpacking. Summing across columns with `axis=1` counts the flags in each region. Adding the clip counts gives each region its proper weight.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Choosing a sample space

**“I can name three outcomes, so each has probability one third.”** Three words can have probabilities $0.7,0.2,0.1$. Counting outcomes is enough only after you justify equal weights. Ask how the program actually chooses.

**“The sample space is A fires, B fires, neither.”** This list does not specify a unique result when both detectors fire. A complete record can instead use the two yes/no answers in order. Then $(1,0)$, $(0,1)$, $(1,1)$ and $(0,0)$ identify four distinct states.

**“The probability is the percentage I saw in the log.”** For a uniformly selected row in that exact log, the fraction is an exact probability. For a future case it may be an estimate. A system tested only in daylight might behave differently at night. State which population and selection process you mean.

### Combining events

**“An alert rate of 40% and another of 35% means 75% need review.”** This is the sum of two rates. For a review triggered by at least one detector, subtract the overlap. If it is unknown, the possible review rate runs from $\max(0.40,0.35)=0.40$ to $\min(1,0.40+0.35)=0.75$.

**“To find both, always multiply the two probabilities.”** Try the same event twice. If $P(A)=0.4$, then $A\cap A=A$, so $P(A\cap A)=0.4$. The product gives $0.4\cdot0.4=0.16$. Chapter 4 derives the condition under which multiplying individual probabilities works.

**“One minus both gives neither.”** One minus both includes the A-only and B-only regions too. In the raffle $1-0.15=0.85$ is the probability of at most one prize. The chance of neither is $1-0.60=0.40$.

### Reading code and simulations

**“I can add the two Boolean means to get a union.”** Adding the two means counts a double hit twice. Use `(a | b).mean()` on matching rows. Equal array lengths alone are insufficient. Row 5 in both arrays must refer to the same case.

**“The simulated fraction missed the answer, so the derivation is wrong.”** Different seeds can give different counts. First check exact identities on the same draws, such as union count plus neither count equaling the number of trials. Then compare the sampled fractions with the model.

<!-- page -->

## 9. Exercises and full solutions

Name the outcomes or events you use. Give a reason before adding or subtracting probabilities.

### Easy

**1. Read a weather log.** A station records wet (W) or dry (D) at dawn and dusk. All records are possible. List $\Omega$, the event $A$ of exactly one wet reading and $A^c$.

**2. Spin a pointer.** A spinner lands on red, blue or gold with relative weights $5,3,2$, respectively. Find each probability and the chance of any color except red.

**3. Check a backup.** A backup finishes on time with probability $0.94$. What is the probability it fails to finish on time? Include a backup that never finishes.

### Medium

**4. Schedule maintenance.** Choose a day uniformly from one week. Let $A$ mean Tuesday through Friday and $B$ mean Friday through Sunday, inclusive. Find $P(A\cup B)$ and $P(A\cap B^c)$.

**5. Sort deliveries.** Early, on time and late deliveries have probabilities $0.18,0.75$ and $p$. Each delivery falls into exactly one group. Find $p$ and the probability of arriving no later than promised.

**6. Audit a report.** A recording contains speech with probability $0.70$, music with probability $0.60$ and both with probability $0.20$. Can all three claims hold?

**7. Inspect a camera grid.** Pick two different squares uniformly as an unordered pair from a $3\times3$ grid. What is the chance they share a side?

### Hard

**8. Recover the overlap.** A visitor opens the map with probability $0.55$, the guide with probability $0.45$ and exactly one with probability $0.40$. Find the probabilities of both and neither.

**9. Bound the overlap.** A message contains a link with probability $0.80$ and an image with probability $0.65$. Find the smallest and largest possible probabilities of both. Show each is attainable.

**10. Search a photo archive.** Among 100 photos, 50 show trees, 40 water and 30 hills. The counts for trees with water, trees with hills and water with hills are 18, 12 and 10, each including five photos showing all three. For a uniformly chosen photo, find the probabilities of none and exactly two.

<!-- page -->

### Solutions 1–4

**1. Read a weather log.** Write dawn first and dusk second. A wet dawn can lead to WW or WD. A dry dawn can lead to DW or DD. Thus

$$
\Omega=\{\mathrm{WW},\mathrm{WD},\mathrm{DW},\mathrm{DD}\}.
$$

Exactly one wet reading means the two letters differ. Hence $A=\{\mathrm{WD},\mathrm{DW}\}$. The complement contains every record left over, so $A^c=\{\mathrm{WW},\mathrm{DD}\}$. The question gives no reason to assign all four records the same probability.

**2. Spin a pointer.** Each color’s relative weight counts equal shares of the total probability. There are $5+3+2=10$ shares, so one share is $1/10$. Multiply by the respective weights.

$$
P(\text{red})=\frac5{10},\qquad
P(\text{blue})=\frac3{10},\qquad
P(\text{gold})=\frac2{10}.
$$

Blue and gold cannot occur together on one spin. Add their probabilities to get $(3+2)/10=5/10=1/2$. Counting two favorable colors out of three ignores their different weights. Here the single red outcome carries just as much probability as blue and gold together.

**3. Check a backup.** Write $F$ for finishing on time. Its complement includes finishing late and never finishing. Every attempt belongs to exactly one of $F$ and $F^c$, so $P(F)+P(F^c)=1$. Subtracting $0.94$ gives $P(F^c)=1-0.94=0.06$. We cannot tell how much of this $0.06$ belongs to each kind of failure.

**4. Schedule maintenance.** Each day has probability $1/7$. Event $A$ contains four days and $B$ contains three. Friday alone lies in both, so

$$
P(A\cup B)=\frac47+\frac37-\frac17=\frac67.
$$

The event $A\cap B^c$ keeps days in $A$ that lie outside $B$. Remove Friday from $A$ to leave Tuesday, Wednesday and Thursday. Their combined probability is $3/7$.

<!-- page -->

### Solutions 5–7

**5. Sort deliveries.** The three groups form a partition. Together they cover all deliveries, and no two groups share a delivery. Their probabilities therefore add to one. Solve for the missing probability.

$$
\begin{aligned}
0.18+0.75+p&=1,\\
0.93+p&=1,\\
p&=1-0.93=0.07.
\end{aligned}
$$

“No later than promised” includes both early and on-time arrivals. Adding those disjoint groups gives $0.18+0.75=0.93$. As a check, the only excluded group is late deliveries, giving $1-0.07=0.93$.

**6. Audit a report.** Let $S$ mean speech is present and $M$ mean music is present. Adding the two probabilities counts recordings with both twice. Subtract the reported overlap once.

$$
P(S\cup M)=0.70+0.60-0.20=1.10.
$$

A probability cannot exceed one, so these claims are inconsistent. Another way to see the problem is to consider recordings with neither sound. Their reported probability would be $1-1.10=-0.10$, which is impossible. To keep the union at most one, the overlap must be at least $0.70+0.60-1=0.30$.

**7. Inspect a camera grid.** The grid has $3\times3=9$ squares. Choosing two in order gives $9\times8=72$ choices. Each unordered pair appears twice, once in each order. Thus there are $\binom92=72/2=36$ equally likely outcomes.

Within one row, the left and middle squares share a side, as do the middle and right squares. Three rows give $3\times2=6$ horizontal pairs. Three columns similarly give $3\times2=6$ vertical pairs. These cases cannot overlap, and squares meeting at just a corner do not qualify. Therefore

$$
P(\text{shared side})=\frac{6+6}{36}=\frac{12}{36}=\frac13.
$$

Counting shared sides counts each qualifying pair once because two distinct squares share at most one side.

<!-- page -->

### Solutions 8–10

**8. Recover the overlap.** Let $M$ mean opening the map, $G$ opening the guide and $x=P(M\cap G)$. The sum $P(M)+P(G)$ counts visitors opening exactly one resource once and visitors opening both twice. Hence

$$
0.55+0.45=0.40+2x,\qquad 2x=1-0.40=0.60,\qquad x=0.30.
$$

Opening at least one means opening exactly one or both. These disjoint cases total $0.40+0.30=0.70$. The remaining probability, $1-0.70=0.30$, belongs to neither.

**9. Bound the overlap.** Write $L$ for a link and $I$ for an image. If $x=P(L\cap I)$, then $P(L\cup I)=0.80+0.65-x=1.45-x$. At most one unit of probability is available, so $1.45-x\leq1$ gives $x\geq0.45$. Every message with both has an image, so $x\leq0.65$.

Subtract $x$ from each individual probability to obtain the two exclusive parts. Subtract the union from one to obtain neither.

| Both ($x$) | Link only | Image only | Neither |
|---:|---:|---:|---:|
| 0.45 | 0.35 | 0.20 | 0.00 |
| 0.65 | 0.15 | 0.00 | 0.20 |

Each row gives four nonnegative probabilities totaling one and reproduces both reported probabilities. Thus both bounds are possible.

**10. Search a photo archive.** Adding the individual counts gives $50+40+30=120$. Subtracting the pair counts removes $18+12+10=40$. Each photo showing all three was added three times and removed three times. Restore it once. The count showing at least one feature is $120-40+5=85$. Thus $P(\text{none})=(100-85)/100=0.15$.

For exactly two, remove the five triple matches from each pair. The three remaining groups are disjoint. Their total is $(18-5)+(12-5)+(10-5)=13+7+5=25$, giving $P(\text{exactly two})=25/100=0.25$.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Finite probability

**Describe the experiment.** A trial yields one outcome $\omega$ from the sample space $\Omega$. An event $A$ is a subset of $\Omega$. It occurs when $\omega\in A$. The outcomes must be distinct, mutually exclusive and exhaustive. Events may overlap.

**Choose the weights.** Every event has nonnegative probability, the full space has probability 1 and disjoint event probabilities add. Let $p_\omega$ be the probability of outcome $\omega$. Sum the weights belonging to the event. Only use the counting shortcut under equal weights.

$$
P(A)=\sum_{\omega\in A}p_\omega,\qquad
\text{uniform case: }\ P(A)=\frac{\lvert A\rvert}{\lvert\Omega\rvert}.
$$

### Two-event translation table

Let $a=P(A)$, $b=P(B)$ and $x=P(A\cap B)$. The masks below are Boolean arrays `u` and `v` evaluated on the same trials in the same order.

| Words | Event | Probability | NumPy mask |
|:--|:--|:--|:--|
| Outside A | $A^c$ | $1-a$ | `~u` |
| Both | $A\cap B$ | $x$ | `u & v` |
| A only | $A\setminus B$ | $a-x$ | `u & ~v` |
| At least one | $A\cup B$ | $a+b-x$ | `np.logical_or(u,v)` |
| Exactly one | $(A\cup B)\setminus(A\cap B)$ | $a+b-2x$ | `u ^ v` |
| Neither | $A^c\cap B^c$ | $1-a-b+x$ | `~u & ~v` |
| At most one | $(A\cap B)^c$ | $1-x$ | `~(u & v)` |

### When the overlap is missing

$$
\begin{aligned}
\max(0,a+b-1)&\leq P(A\cap B)\leq\min(a,b),\\
\max(a,b)&\leq P(A\cup B)\leq\min(1,a+b).
\end{aligned}
$$

For three events add individual probabilities, subtract all three pair intersections and restore the triple intersection once. For any finite list the union is at most the sum of the individual probabilities and at most 1.

> **Final check.** A only, B only, both and neither must have nonnegative probabilities totaling 1. The mean of a Boolean mask gives the observed fraction. Explain why that fraction answers your particular question.

<!-- page -->

### Mini project · Can the review team finish today?

The team can inspect 250 different images. Every image flagged by at least one rule must be reviewed once. Produce a four-region count table, an exact probability for a uniformly selected image and a staffing recommendation.

### Understand the measurements

A **pixel** is a small cell in a digital image. The [UCI Optical Recognition of Handwritten Digits collection](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) starts from images with 32 rows and 32 columns. Each $4\times4$ block contains 16 original pixels. Count the marked pixels in each block. This leaves $32/4=8$ rows and 8 columns of counts from 0 through 16. We call these counts **ink units**.

Scikit-learn includes 1,797 such images from the collection's test set. Use the row number as the image identifier, starting at zero. No trained model or external download is needed.

- **A, heavy writing.** Add all 64 cell values. Flag the image if the total is at least 360.
- **B, dark edge.** Look in the leftmost and rightmost columns. Flag the image if any of these 16 cells has value at least 5.

![Four images from the dataset. Darker cells contain more ink. The outlines mark the two columns checked by B.](figures/ch03-project.png)

**Predict before coding.** For each image, compare the printed ink total and largest edge value with the thresholds. Classify it as A only, both, B only or neither. Pay particular attention to image 430.

**Plan your check.** The report gives 147 A alerts and 105 B alerts. Calculate how many alerts one shared image removes from the workload. Decide the minimum overlap needed to finish today, then measure it. Finally, change only A to “strictly greater than 360” and explain any change in workload.

*Data credit.* The figure plots four records from E. Alpaydin and C. Kaynak's Optical Recognition of Handwritten Digits dataset, UCI Machine Learning Repository, via scikit-learn. The dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

<!-- page -->

### Mini project · Implement and test the rules

The array `images` has three directions, called **axes**. Axis 0 indexes images. Axes 1 and 2 index the rows and columns inside each image. Summing across axes 1 and 2 leaves one value per image. A colon in a position keeps every entry along that axis.

```python
from sklearn.datasets import load_digits

images = load_digits().images
assert images.shape == (1797, 8, 8)
ink = images.sum(axis=(1, 2))
edges = images[:, :, [0, 7]]
edge_max = edges.max(axis=(1, 2))
heavy = ink >= 360
edge = edge_max >= 5

for i in [0, 26, 263, 430]:
    print(i, ink[i], edge_max[i], heavy[i], edge[i])
```

The list `[0, 7]` keeps the leftmost and rightmost columns, since the columns are numbered 0 through 7. Build masks for the four regions. In a valid partition, every image belongs to exactly one.

```python
regions = [heavy & ~edge, heavy & edge,
           ~heavy & edge, ~heavy & ~edge]
assert (np.sum(regions, axis=0) == 1).all()
print([int(mask.sum()) for mask in regions])

review = heavy | edge
alerts = int(heavy.sum()) + int(edge.sum())
shared = int((heavy & edge).sum())
needed = int(review.sum())
assert needed == alerts - shared
print(needed, review.mean(), 250 - needed)
```

**Test a boundary.** A strict test uses `>`. Compare it with the original `>=` using the same data. A dropped A flag only removes a review if B also stays silent.

```python
strict = (ink > 360) | edge
dropped = (ink == 360) & ~edge
assert np.array_equal(review & ~strict, dropped)
print(int((ink == 360).sum()), int(dropped.sum()), int(strict.sum()))
```

The last assertion checks the actual image identifiers through their masks. Checking just the number removed could miss a bug that changed which images were selected.

<!-- page -->

### Mini project · Reference analysis

**Four individual checks.** Compare each measurement with its own threshold. Values equal to a threshold qualify under the original rule.

| Image | Total ink | Largest edge value | Result |
|--:|--:|--:|:--|
| 0 | 294 | 0 | Neither |
| 26 | 378 | 0 | A only |
| 263 | 349 | 10 | B only |
| 430 | 360 | 6 | Both |

**Recover the overlap.** The program finds six shared images. Separate each list into the part inside the other list and the part outside it.

| Region | Calculation | Images |
|:--|:--|--:|
| A only | $147-6$ | 141 |
| Both | Direct mask count | 6 |
| B only | $105-6$ | 99 |
| Neither | $1{,}797-(141+6+99)$ | 1,551 |

The four counts sum to $141+6+99+1{,}551=1{,}797$. The review count is $141+6+99=246$. Counting alerts first gives the same result, $147+105-6=246$.

**Answer the probability question.** Each image identifier has probability $1/1{,}797$ under the specified draw. The selected image needs review with probability

$$
\begin{aligned}
P(A\cup B)&=P(A)+P(B)-P(A\cap B)\\
&=\frac{147}{1{,}797}+\frac{105}{1{,}797}-\frac{6}{1{,}797}\\
&=\frac{246}{1{,}797}\approx0.136895\approx13.69\%.
\end{aligned}
$$

**Test the alternative.** Nine images have exactly 360 ink units. All nine lose their A flag under the strict comparison. One, image 430, still meets the edge rule. The workload falls by $9-1=8$ to $246-8=238$ reviews.

> **Recommendation.** Keep the original rule and schedule 246 reviews. That leaves $250-246=4$ slots free. The stricter rule would save eight reviews, but the counts cannot tell us whether those eight images needed attention.

This is an exact calculation for a uniform draw from the specified collection. It gives no guarantee about a future batch from different writers. To ask how the chance of an edge alert changes once we know that A fired, we need a new denominator. That is the starting point of Chapter 4.
