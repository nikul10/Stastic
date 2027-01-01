# Chapter 5 · Bayes’ theorem

## 1. Why it matters in AI

A camera inspects parts coming off a production line. A computer program raises a **flag**, a request for a human to check a part. The inspector sees a red light. How likely is it that the part in front of her is actually defective?

Imagine the engineer who built the system gives her three facts.

| Question | Answer |
|:--|--:|
| What fraction of all parts are defective? | 1% |
| Among defective parts, how often does the camera flag one? | 90% |
| Among good parts, how often does the camera flag one? | 5% |

The inspector writes down 90%. Her colleague thinks the answer is below 20%. Before you calculate anything, **write down your own estimate** and the group of parts you think belongs in the denominator.

The figures are invented for teaching. The question comes up whenever a system screens many ordinary cases for something rare. The engineer started with parts of known quality and measured the camera's behavior. The inspector starts with the camera's output and needs to reason back to the unknown quality.

**Bayes’ theorem** connects these directions. It tells us how to update the probability of a proposed explanation after observing evidence. Here the explanation is a defect and the evidence is the flag.

### A real example from handwriting recognition

In Chapter 4 we examined [scikit-learn's handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). We checked whether an image had a dark patch at its left or right edge. Of 177 images labeled 2, exactly 35 passed that check. If we now see an edge alert without seeing the label, what is the chance the image is a 2?

The fraction $35/177$ tells us how often a 2 triggers this alert. To identify an unknown digit we also need to know how common each digit is and how often the other digits trigger it. In the mini project, you will combine all ten possibilities, check the calculation against the original images and update again when a second clue arrives.

> **Your goal.** Given a starting rate and a detector's behavior under each possible condition, calculate the probability of the condition after seeing the result. Explain when a second result supplies new information.

<!-- page -->

## 2. Prerequisites and a short recap

### Label the event on each side of the bar

An **event** is a set of possible outcomes. Write $P(A)$ for the chance that event $A$ occurs. The **complement** $A^c$ contains the outcomes outside A. Its probability is $1-P(A)$. The **intersection** $A\cap B$ contains outcomes satisfying both A and B.

For $P(A)>0$, a **conditional probability** restricts attention to A and asks how often B occurs in that group. Chapter 4 gave us

$$
P(B\mid A)=\frac{P(A\cap B)}{P(A)}.
$$

The event to the right of the vertical bar names the information we have. The event to the left names what we want to predict. For a uniform draw from a finite collection, we can count the cases in each group.

| If we know ... | And want to predict ... | Write |
|:--|:--|:--|
| The part is defective | Whether it gets flagged | $P(\text{flag}\mid\text{defect})$ |
| The part is flagged | Whether it is defective | $P(\text{defect}\mid\text{flag})$ |

### Multiply along a path, then add separate paths

Multiplying both sides of the conditional formula by $P(A)$ gives the **multiplication rule**, $P(A\cap B)=P(A)P(B\mid A)$.

If both A and its complement have positive probability, an outcome in B arrives by exactly one of two routes. It belongs to A or to $A^c$. The **law of total probability** adds the two contributions.

$$
\begin{aligned}
P(B)&=P(A\cap B)+P(A^c\cap B)\\
&=P(A)P(B\mid A)+P(A^c)P(B\mid A^c).
\end{aligned}
$$

### Work with percentages and ratios

One percent means one per hundred, so $1\%=1/100=0.01$. To find 5% of 9,900, calculate $9{,}900\cdot5/100=99\cdot5=495$.

A **ratio** compares two quantities by division. Writing $2:11$ means two of the first kind for every eleven of the second. The first kind accounts for $2/(2+11)=2/13$ of the total. Keep this distinction between a ratio of two groups and a fraction of the whole in mind.

<!-- page -->

## 3. Intuition through pictures

### Follow the parts into two bins

Imagine a conveyor belt carrying 10,000 parts. A hidden mark on the underside of each part tells us whether it is defective. The camera cannot see that mark. It sends each part to the review bin or the tray for parts with no flag. After sorting, we turn the parts over.

We choose counts that reproduce the opening percentages exactly. This way of presenting probabilities as counts in a common group is called **natural frequencies**.

![Read from left to right to sort by quality and camera result. To answer the inspector, collect the two flagged groups.](figures/ch05-inspection.svg)

**Sort by quality.** One percent of 10,000 gives $10{,}000\cdot0.01=100$ defective parts. The remaining $10{,}000-100=9{,}900$ are good.

**Follow the defective parts.** The camera flags $100\cdot0.90=90$ of them. It misses $100-90=10$.

**Follow the good parts.** The camera flags $9{,}900\cdot0.05=495$ of them. The remaining $9{,}900-495=9{,}405$ get no flag.

**Stand at the review bin.** It holds $90+495=585$ parts. Of those, 90 carry the defect mark. For a part selected uniformly from this bin, the answer is

$$
\frac{90}{585}=\frac{90/45}{585/45}=\frac{2}{13}\approx0.1538=15.38\%.
$$

The colleague's estimate was closer. The inspector's 90% describes the camera's performance among defective parts. Her new question concerns everyone in the review bin.

<!-- page -->

### Move the same camera to another line

The **base rate** is the fraction of cases with the condition of interest before we see the detector result. Imagine a second line with a 10% defect rate. For this comparison we assume the camera still flags 90% of defective parts and 5% of good parts on both lines.

Out of 10,000 parts on the second line, $10{,}000\cdot0.10=1{,}000$ are defective and $10{,}000-1{,}000=9{,}000$ are good. The camera flags $1{,}000\cdot0.90=900$ defective parts and $9{,}000\cdot0.05=450$ good parts.

![Each bar represents all flagged parts on one line. The two bins contain different totals, so the bar segments show fractions of each bin.](figures/ch05-baserate.svg)

On the second line, the fraction of flagged parts that are defective becomes

$$
\frac{900}{900+450}=\frac{900}{1{,}350}=\frac{2}{3}\approx66.67\%.
$$

The number of flagged defects rose tenfold, from 90 to 900. The number of good parts flagged fell slightly, from 495 to 450. The mix inside the bin changed enough to reverse which group is the majority.

### Is the first camera result useful?

On the first line the flag raised the chance of a defect from 1% to about 15.38%. A flagged part is over fifteen times as likely to be defective as a uniformly chosen part from that line. Yet most flagged parts are good. Both statements are true.

> **A practical distinction.** A flag can help a team decide which parts to inspect first. Throwing away every flagged part is a different decision. To evaluate it, we would need the cost of discarding a good part and the cost of letting a defect through.

<!-- page -->

## 4. Formal definitions

### 4.1 What changes when evidence arrives?

A **hypothesis** is a proposed explanation or state of the world. In this chapter it is an event $H$, such as “the selected part is defective.” Its alternative $H^c$ means the part is good. An **evidence event** $E$ is the observation we learn about, here “the camera flagged the part.”

All probabilities must refer to the same experiment and background information. For the two-class calculation assume $0<P(H)<1$, so the two class-conditional rates below are defined, and $P(E)>0$, so we can condition on E.

| Name | Symbol | Meaning for the inspection line |
|:--|:--|:--|
| Prior probability | $P(H)$ | Chance of a defect before seeing the flag |
| Likelihood under H | $P(E\mid H)$ | Chance of a flag if defective |
| Likelihood under the alternative | $P(E\mid H^c)$ | Chance of a flag if good |
| Evidence probability | $P(E)$ | Chance of a flag across the whole line |
| Posterior probability | $P(H\mid E)$ | Chance of a defect after learning about the flag |

The **prior** records what we know before this particular observation. It can be a measured base rate in the population of interest. The **posterior** is the revised probability after observing E.

A **likelihood** asks how well a proposed hypothesis predicts the observed evidence. Hold E fixed and compare different hypotheses. Here the two likelihood values are 0.90 and 0.05. Each is a probability of E within a different group. They need not add to 1.

**Bayes’ theorem** for these events states

$$
\boxed{P(H\mid E)=\frac{P(E\mid H)P(H)}{P(E)}}.
$$

The numerator is the **joint probability** of the hypothesis and the evidence occurring together. The denominator, sometimes called the **marginal likelihood**, includes every route to the evidence. We will derive both parts in Section 5.

**An impossible observation.** If $P(E)=0$ in our finite model, the formula would divide by zero. Check the model and the way E was recorded. The formula supplies no posterior for that observation.

<!-- page -->

### 4.2 Four outcomes of a binary detector

A **binary detector** has two possible outputs. A positive result means it raised the flag. A negative result means it did not. An independently verified label tells us whether the part really is defective. Cross the verified state with the detector output.

| Verified state | Positive result $E$ | Negative result $E^c$ |
|:--|:--|:--|
| Defective $H$ | True positive, 90 | False negative, 10 |
| Good $H^c$ | False positive, 495 | True negative, 9,405 |

A **true** result agrees with the verified state. A **false** result disagrees. The second word always names the detector's output. The table is called a **confusion matrix**. Check the headings because some authors put the output on the rows.

Write $\pi$ (pi) for the prior $P(H)$. Here $\pi$ is a variable for a proportion. Let $s$ denote the hit rate and $f$ the false alarm rate.

| Rate | Probability | Calculation |
|:--|:--|:--|
| Sensitivity, or hit rate | $s=P(E\mid H)$ | $90/100=0.90$ |
| Miss rate | $P(E^c\mid H)=1-s$ | $10/100=0.10$ |
| False positive rate | $f=P(E\mid H^c)$ | $495/9{,}900=0.05$ |
| Specificity, or correct rejection rate | $P(E^c\mid H^c)=1-f$ | $9{,}405/9{,}900=0.95$ |

These rates use the rows as denominators. The conditional complement rule explains why each pair within a row sums to 1.

### 4.3 What a result means to the user

The **positive predictive value**, also called **precision** for the positive class, is $P(H\mid E)$. The **negative predictive value** is $P(H^c\mid E^c)$. They use different columns as denominators, so there is no rule requiring them to add to 1.

In the flagged column the complement of precision is the fraction of flags that are false, $P(H^c\mid E)=495/585\approx84.62\%$. Compare this with the false positive rate of 5%. The numerator is 495 in both calculations. One denominator counts all flags and the other counts all good parts.

> **A reading habit.** Replace a rate's name with an “among” sentence. “Among good parts, how many get a flag?” and “Among flagged parts, how many are good?” point to different columns or rows even though they use the same words.

<!-- page -->

## 5. Derivations, step by step

### 5.1 Reverse a conditional probability

Assume $P(H)>0$ and $P(E)>0$. We want $P(H\mid E)$, but the easier quantity to measure is $P(E\mid H)$. The bridge is an event that appears in both definitions.

**Step 1. Start with the question.** Among all the outcomes in E, keep the ones that also satisfy H.

$$
P(H\mid E)=\frac{P(H\cap E)}{P(E)}.
$$

**Step 2. Use the rate we have.** Start in H and ask for E. Multiply both sides by $P(H)$ to recover the joint probability.

$$
\begin{aligned}
P(E\mid H)&=\frac{P(E\cap H)}{P(H)},\\
P(H)P(E\mid H)&=P(H)\frac{P(E\cap H)}{P(H)}\\
&=P(E\cap H).
\end{aligned}
$$

**Step 3. Substitute.** The events $H\cap E$ and $E\cap H$ contain the same outcomes. Substitute the expression from Step 2 into Step 1.

$$
P(H\mid E)=\frac{P(H)P(E\mid H)}{P(E)}.
$$

**Step 4. Check by reconstructing the overlap.** Multiply the result by $P(E)$ to obtain the same joint probability from either direction.

$$
P(E)P(H\mid E)=P(H)P(E\mid H)=P(H\cap E).
$$

For the inspection line, the right side is $(100/10{,}000)(90/100)=90/10{,}000$. Starting from the flag instead gives $(585/10{,}000)(90/585)=90/10{,}000$. The verified number of defective parts in the bin is the same either way.

> **What did we assume?** We used the definition of conditional probability twice. We did not need independence. If the flag and the defect were independent, the flag would leave the probability of a defect unchanged.

<!-- page -->

### 5.2 Find the missing denominator

The opening report gave no overall flag probability. To find it, split the evidence E into the flagged defective parts and the flagged good parts. Assume $0<\pi<1$, where $\pi=P(H)$. Recall that $s=P(E\mid H)$ and $f=P(E\mid H^c)$.

**Step 1. Add the disjoint routes to a flag.**

$$
\begin{aligned}
P(E)&=P(E\cap H)+P(E\cap H^c)\\
&=P(H)P(E\mid H)+P(H^c)P(E\mid H^c)\\
&=\pi s+(1-\pi)f.
\end{aligned}
$$

**Step 2. Use that total to normalize.** To **normalize** a set of positive or zero weights is to divide each by their positive sum so that the new values add to 1. Here the two weights are the joint probabilities $\pi s$ and $(1-\pi)f$.

$$
\begin{aligned}
P(H\mid E)&=\frac{\pi s}{\pi s+(1-\pi)f},\\[3pt]
P(H^c\mid E)&=\frac{(1-\pi)f}{\pi s+(1-\pi)f}.
\end{aligned}
$$

The two numerators add to the common denominator, so the two posteriors sum to 1. The picture of the review bin and this algebra describe the same operation.

**Step 3. Check the first production line without choosing a batch size.**

$$
\begin{aligned}
P(E\cap H)&=0.01\cdot0.90=0.009,\\
P(E\cap H^c)&=(1-0.01)\cdot0.05=0.99\cdot0.05=0.0495,\\
P(E)&=0.009+0.0495=0.0585,\\
P(H\mid E)&=\frac{0.009}{0.0585}=\frac{90}{585}=\frac2{13}.
\end{aligned}
$$

Multiplying the top and bottom by 10,000 converts the probabilities back into the counts from Section 3.

**Sanity check.** The overall flag probability is a weighted average of the two within-group rates. It must lie between 0.05 and 0.90. Since good items account for 99% of the line, a result close to 0.05 makes sense.

<!-- page -->

### 5.3 What does the absence of a flag tell us?

Change the evidence from $E$ to $E^c$ while keeping the hypothesis H fixed. Within each quality group, a part either gets a flag or does not. Therefore

$$
\begin{aligned}
P(E^c\mid H)&=1-P(E\mid H)=1-s,\\
P(E^c\mid H^c)&=1-P(E\mid H^c)=1-f.
\end{aligned}
$$

The probability of no flag is the sum of the two routes to that result.

$$
\begin{aligned}
P(E^c)&=P(H)P(E^c\mid H)+P(H^c)P(E^c\mid H^c)\\
&=\pi(1-s)+(1-\pi)(1-f)\\
&=\pi-\pi s+1-\pi-(1-\pi)f\\
&=1-[\pi s+(1-\pi)f]\\
&=1-P(E).
\end{aligned}
$$

When this is positive, the updated chance of a defect is

$$
P(H\mid E^c)
=\frac{\pi(1-s)}{\pi(1-s)+(1-\pi)(1-f)}.
$$

This is the chance of finding a missed defect **among unflagged parts**. In contrast, $1-P(H\mid E)$ gives the chance of a good part **among flagged parts**. The complement operation acts on the event to the left of the bar when the condition stays fixed.

### A check using both possible observations

Imagine learning whether there was a flag, calculating the appropriate posterior, then averaging those posteriors using the actual frequencies of the two results. Suppose both results are possible.

$$
\begin{aligned}
&P(E)P(H\mid E)+P(E^c)P(H\mid E^c)\\
&\quad=P(E\cap H)+P(E^c\cap H)\\
&\quad=P(H)=\pi.
\end{aligned}
$$

On the opening line this is $(585/10{,}000)(90/585)+(9{,}415/10{,}000)(10/9{,}415)$. Cancel the two matching denominators to obtain $(90+10)/10{,}000=0.01$. A positive observation and a negative one can pull in opposite directions. Averaged over possible observations, the probabilities recover the prior.

<!-- page -->

### 5.4 More than two explanations

Suppose the possible classes are $H_1,\ldots,H_m$. The whole number $m$ is the number of classes. The classes form a **partition** if each case belongs to exactly one of them. For an image labeled with one digit, the ten labels form such a partition.

Let $i$ range from 1 to $m$. For clarity assume every class has positive prior probability. Give each class a prior $\pi_i=P(H_i)$ and a likelihood $L_i=P(E\mid H_i)$. Let $w_i$ be the joint probability of class $i$ and evidence E.

**Step 1. Multiply separately within each class.**

$$
w_i=P(H_i\cap E)=P(H_i)P(E\mid H_i)=\pi_i L_i.
$$

**Step 2. Add the routes to E.** The notation $\sum_{j=1}^m$ means to add the expression once per class. We use the letter $j$ for the class being visited in the sum, leaving $i$ free for the class we want to ask about.

$$
\begin{aligned}
P(E)&=P(H_1\cap E)+\cdots+P(H_m\cap E)\\
&=w_1+\cdots+w_m=\sum_{j=1}^m\pi_j L_j.
\end{aligned}
$$

**Step 3. Divide each weight by the same total.** Assume $P(E)>0$ and call this total $Z$. It is sometimes called the **normalizing constant**.

$$
P(H_i\mid E)=\frac{w_i}{Z}
=\frac{\pi_i L_i}{\sum_{j=1}^m\pi_j L_j}.
$$

**Step 4. Check the resulting probabilities.** Every term is nonnegative. Since the denominator stays fixed as we move between classes, it can be pulled outside the sum.

$$
\sum_{i=1}^m P(H_i\mid E)=\sum_{i=1}^m\frac{w_i}{Z}
=\frac{\sum_{i=1}^m w_i}{Z}=\frac{Z}{Z}=1.
$$

When comparing two classes, dividing both weights by the same positive number preserves their order. The class with largest $\pi_iL_i$ has the largest posterior. A class that predicts the evidence very well can still have a small posterior if it was rare to begin with.

<!-- page -->

### 5.5 Odds and the strength of evidence

For a probability $0<p<1$, define the **odds in favor** as the ratio of the probability that the event occurs to the probability that it does not. Write $o$ for these odds. Then $o=p/(1-p)$. To recover $p$, multiply by $1-p$ and solve.

$$
\begin{aligned}
o(1-p)&=p,\\
o-op&=p,\\
o&=p+op=p(1+o),\\
p&=\frac{o}{1+o}.
\end{aligned}
$$

For example, odds of $2:11$ mean $o=2/11$. Thus $p=(2/11)/(1+2/11)=(2/11)/(13/11)=2/13$.

### Turn Bayes’ theorem into multiplication

Assume $0<\pi<1$ and $s,f>0$. The **likelihood ratio** for the observed flag is the ratio of its probabilities under the two hypotheses, $s/f$. Divide the two posterior probabilities from Section 5.2. The common evidence probability cancels.

$$
\begin{aligned}
\frac{P(H\mid E)}{P(H^c\mid E)}
&=\frac{\pi s/P(E)}{(1-\pi)f/P(E)}\\
&=\frac{\pi s}{(1-\pi)f}\\
&=\frac{\pi}{1-\pi}\cdot\frac{s}{f}.
\end{aligned}
$$

The posterior odds equal the prior odds multiplied by the likelihood ratio. On the first line, the prior odds are $0.01/0.99=1/99$. The flag is $0.90/0.05=18$ times as likely for a defective item. Thus

$$
o_{\text{after}}=\frac1{99}\cdot18=\frac{18}{99}=\frac2{11}.
$$

A ratio above 1 raises the odds, a ratio below 1 lowers them and a ratio of 1 leaves them unchanged. Multiplying the prior **probability** 0.01 by 18 instead gives 0.18, which differs from the correct posterior $2/13\approx0.1538$.

**Boundary check.** If $f=0$ but $\pi s>0$, no good item can produce a flag in the model. The direct formula gives $\pi s/(\pi s+0)=1$. It avoids dividing by a zero false alarm rate.

<!-- page -->

### 5.6 Update again when another clue arrives

Call the first evidence E and the next evidence F. Assume $P(E)>0$ and both hypotheses remain possible after E. We need $P(E\cap F)>0$ for the final update. Let $q=P(H\mid E)$ be the first posterior.

**Step 1. Take E as given.** The two remaining class probabilities are $q$ and $1-q$. Define the new likelihoods **among cases already showing E**.

$$
u=P(F\mid H\cap E),\qquad v=P(F\mid H^c\cap E).
$$

**Step 2. Compute both joint paths.** Apply the chain rule from Chapter 4, visiting E first and the class second.

$$
\begin{aligned}
P(E\cap H\cap F)&=P(E)P(H\mid E)P(F\mid E\cap H)\\
&=P(E)q u,\\
P(E\cap H^c\cap F)&=P(E)P(H^c\mid E)P(F\mid E\cap H^c)\\
&=P(E)(1-q)v.
\end{aligned}
$$

**Step 3. Divide by the total for both clues.** The two paths are disjoint and together cover $E\cap F$.

$$
\begin{aligned}
P(H\mid E\cap F)
&=\frac{P(E)q u}{P(E)q u+P(E)(1-q)v}\\
&=\frac{P(E)q u}{P(E)[q u+(1-q)v]}\\
&=\frac{q u}{q u+(1-q)v}.
\end{aligned}
$$

This is exactly the binary rule with the first posterior as the next prior. The second likelihoods must account for the information already used.

### When can we ignore E in the second likelihoods?

**Conditional independence within a class** means that once the class is known, learning E does not change the probability of F. If this holds in both classes, we can use $u=P(F\mid H)$ and $v=P(F\mid H^c)$. Separate instruments alone do not guarantee this. Both may react to the same surface scratch.

If F simply repeats E, then $u=v=1$ among already flagged cases. The formula becomes $q/[q+(1-q)]=q$. A second copy of the same information changes nothing.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · A word in an email

A mail system receives unwanted bulk messages, called **spam**, as well as ordinary messages. In a simplified model, 20% of messages are spam. The word “prize” appears in 30% of spam and 5% of ordinary messages. A new message contains “prize.” What is the probability it is spam?

**Step 1. Set the direction.** Let $H$ mean “spam” and $E$ mean “contains the word prize.” We want $P(H\mid E)$. The 30% in the statement is $P(E\mid H)$, which goes in the opposite direction.

**Step 2. Complete the prior.** The prior spam probability is $P(H)=0.20$. Ordinary messages account for $P(H^c)=1-0.20=0.80$.

**Step 3. Calculate the two joint probabilities.** Keep the probability of the message type and the chance of the word within that type on the same line.

$$
\begin{aligned}
P(H\cap E)&=0.20\cdot0.30=0.06,\\
P(H^c\cap E)&=0.80\cdot0.05=0.04,\\
P(E)&=0.06+0.04=0.10.
\end{aligned}
$$

**Step 4. Normalize.** Among all messages with “prize,” the spam fraction is

$$
P(H\mid E)=\frac{0.06}{0.10}=\frac6{10}=0.60.
$$

**Step 5. Check by counting.** Imagine 100 messages in the stated proportions.

| Message type | All messages | With “prize” | Without “prize” |
|:--|--:|--:|--:|
| Spam | 20 | $20\cdot0.30=6$ | $20-6=14$ |
| Ordinary | 80 | $80\cdot0.05=4$ | $80-4=76$ |
| Total | 100 | 10 | 90 |

Six of the ten messages with “prize” are spam. That gives the same 60%. Four ordinary messages also contain the word. A rule that automatically deletes every message with this clue would lose those four messages in this example.

<!-- page -->

### Example 2 · Intermediate · The camera stays silent

Use the first production line. The inspector sets aside a part that received no flag. What is the probability that it is defective? Among 10,000 parts in the opening proportions, how many defective parts escape inspection?

**Step 1. Translate the observation.** The hypothesis H remains “defective.” The observation is $E^c$, meaning “no flag.” Use the miss rate among defective parts and the correct rejection rate among good parts.

$$
\begin{aligned}
P(E^c\mid H)&=1-0.90=0.10,\\
P(E^c\mid H^c)&=1-0.05=0.95.
\end{aligned}
$$

**Step 2. Multiply by the prior shares.**

$$
\begin{aligned}
P(H\cap E^c)&=0.01\cdot0.10=0.001,\\
P(H^c\cap E^c)&=0.99\cdot0.95=0.9405.
\end{aligned}
$$

**Step 3. Find the probability of no flag.** Add the two disjoint routes. This gives $P(E^c)=0.001+0.9405=0.9415$. We can check that against $1-P(E)=1-0.0585=0.9415$.

**Step 4. Find the probability of a defect among unflagged parts.**

$$
\begin{aligned}
P(H\mid E^c)&=\frac{0.001}{0.9415}
=\frac{10}{9{,}415}
=\frac2{1{,}883}\\
&\approx0.001062=0.1062\%.
\end{aligned}
$$

The chance of a good part given no flag is the remaining fraction, $1-10/9{,}415=9{,}405/9{,}415\approx99.8938\%$.

**Step 5. Answer the workload question.** Among all 10,000 parts, $10{,}000\cdot0.001=10$ are missed defects. Among the 9,415 unflagged parts, $9{,}415\cdot(10/9{,}415)=10$ are missed defects. Either calculation works when the denominator matches the population.

> **Check the unit.** A miss rate of 10% refers to the 100 defective parts. A defect rate of about 0.1062% after no flag refers to 9,415 unflagged parts. Both describe the same ten missed defects.

<!-- page -->

### Example 3 · Intermediate · Which language produced the text?

A toy language identification system handles English, French and Spanish messages. Its only clue is whether a message contains the standalone word “la.” The numbers below are made up to illustrate the calculation. They are not estimates of real language use.

| Language | Prior share | Chance of “la” given language |
|:--|--:|--:|
| English | 0.60 | 0.02 |
| French | 0.30 | 0.40 |
| Spanish | 0.10 | 0.60 |

**Step 1. Define the possibilities.** Each message belongs to exactly one of the three languages in this model. Write $H_1,H_2,H_3$ for English, French and Spanish, respectively. Let E denote the presence of “la.” The priors sum to $0.60+0.30+0.10=1$.

**Step 2. Compute the contributions to E.** A likelihood of 0.60 makes Spanish the language most likely to produce the clue. First include how common each language is.

$$
\begin{aligned}
w_1&=0.60\cdot0.02=0.012,\\
w_2&=0.30\cdot0.40=0.120,\\
w_3&=0.10\cdot0.60=0.060,\\
Z&=0.012+0.120+0.060=0.192.
\end{aligned}
$$

**Step 3. Divide all three weights by $Z$.**

| Language | Calculation | Posterior |
|:--|:--|--:|
| English | $0.012/0.192=12/192=1/16$ | 6.25% |
| French | $0.120/0.192=120/192=10/16$ | 62.50% |
| Spanish | $0.060/0.192=60/192=5/16$ | 31.25% |

**Step 4. Interpret and check.** The fractions total $(1+10+5)/16=1$. For every 1,000 messages in the stated proportions, 192 contain the clue. Of those, 120 are French and 60 are Spanish.

The starting French-to-Spanish ratio is $0.30/0.10=3$. The clue multiplies it by $0.40/0.60=2/3$. The final ratio is $3\cdot(2/3)=2$, matching $120/60$. Spanish gained ground relative to French, but French remains the most probable language.

<!-- page -->

### Example 4 · Hard · Two flags on one part

Suppose a second camera examines the same part. Both cameras have sensitivity 0.90 and false positive rate 0.05. First assume their results are independent within defective parts and also within good parts. On the line with a 1% defect rate, what do two flags mean?

**Step 1. Update the odds twice.** The prior odds of a defect are $1:99$. Each flag multiplies the odds by $0.90/0.05=18$ under our assumption. After one flag the odds are $18:99=2:11$. After two, they are $(2\cdot18):11=36:11$.

![Each new flag supplies the same likelihood ratio under the stated within-class independence assumption.](figures/ch05-odds.svg)

**Step 2. Convert the odds.** The posterior probability is $36/(36+11)=36/47\approx76.60\%$.

**Step 3. Confirm by counting joint paths.** Write E and F for flags from the first and second cameras. Conditional independence allows us to multiply the two rates in each class.

$$
\begin{aligned}
P(H\cap E\cap F)&=0.01\cdot0.90\cdot0.90=0.0081,\\
P(H^c\cap E\cap F)&=0.99\cdot0.05\cdot0.05=0.002475,\\
P(H\mid E\cap F)&=\frac{0.0081}{0.0081+0.002475}\\
&=\frac{8{,}100}{10{,}575}=\frac{36}{47}.
\end{aligned}
$$

**Step 4. Change one assumption.** Suppose the second screen simply mirrors the first camera's output. It still has the same individual sensitivity and false positive rate. But among items already flagged, it always displays a flag in either class. Its new likelihood ratio is $1/1=1$. The posterior stays at $2/13\approx15.38\%$.

The two setups have identical individual camera rates. Their agreement has very different meanings. You need to know how the second result behaves among cases that already received the first.

<!-- page -->

### Example 5 · Hard · Design for a target precision

An engineer wants at least three quarters of flags to correspond to actual defects. Suppose the defect rate remains 1% and sensitivity remains 90%. How small must the false positive rate be?

**Step 1. Make the unknown explicit.** Write $f$ for the new false positive rate. The true positive share of the full line is fixed at $0.01\cdot0.90=0.009$. The false positive share is $0.99 f$. The requirement is

$$
\frac{0.009}{0.009+0.99 f}\geq0.75.
$$

**Step 2. Solve the inequality.** A probability $f$ cannot be negative, so the denominator is positive. Multiplying by a positive number preserves the direction of the inequality.

$$
\begin{aligned}
0.009&\geq0.75(0.009+0.99 f),\\
0.009&\geq0.00675+0.7425 f,\\
0.009-0.00675&\geq0.7425 f,\\
0.00225&\geq0.7425 f,\\
\frac{0.00225}{0.7425}&\geq f,\\
f&\leq\frac{225}{74{,}250}=\frac1{330}\approx0.0030303.
\end{aligned}
$$

The maximum false positive rate is about $0.3030\%$ of good parts.

**Step 3. Check the boundary with whole parts.** In the opening batch, 90 defective parts are flagged. For those 90 to make up three quarters of the review bin, its size must be $90/(3/4)=90\cdot4/3=120$. That leaves $120-90=30$ false positives among 9,900 good parts. Their rate is $30/9{,}900=1/330$. The precision check gives $90/120=75\%$.

**Step 4. Check which side is acceptable.** One more false positive gives $90/121\approx74.38\%$, missing the target. One fewer gives $90/119\approx75.63\%$, meeting it.

The calculation is a design requirement. In a real system, changing how much evidence triggers a flag may also change sensitivity. The engineer would have to measure both rates under the revised rule before claiming the target is met.

<!-- page -->

## 7. Python lab

### 7.1 Implement a finite Bayes update from scratch

Run the Python blocks in order. The companion file contains the same code. The examples were tested with Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. You can install the libraries with `python -m pip install numpy scikit-learn`.

Use a **one-dimensional array**, a list of numbers indexed by position. Put the classes in the same order in both input arrays. In position $i$, store $P(H_i)$ in the first array and $P(E\mid H_i)$ in the second. We will return both the posterior probabilities and the probability of E.

```python
import numpy as np

def update(prior, likelihood):
    p = np.asarray(prior, dtype=float)
    lhood = np.asarray(likelihood, dtype=float)
    if p.ndim != 1 or p.size == 0 or p.shape != lhood.shape:
        raise ValueError("Use two matching nonempty lists.")
    for values in (p, lhood):
        if not np.isfinite(values).all():
            raise ValueError("All entries must be finite.")
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Use probabilities from 0 to 1.")
    if not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Prior probabilities must sum to 1.")
    joint = p * lhood
    evidence = joint.sum()
    if evidence == 0:
        raise ValueError("Evidence has zero computed weight.")
    return joint / evidence, evidence

after, flag_rate = update([0.01, 0.99], [0.90, 0.05])
print(after, flag_rate)
```

In NumPy, `p * lhood` multiplies corresponding entries. The sum supplies the common denominator. Dividing by that number acts on every entry. The output, rounded, is `[0.15384615 0.84615385]` and `0.0585`. Here the first entry means defective.

The prior sum check allows an absolute rounding difference of $10^{-12}$, written `1e-12`. The likelihoods are probabilities of an event within each class. We check each value individually without requiring their sum to equal 1.

<!-- page -->

### 7.2 Simulate the factory before applying the formula

A **simulation** imitates how records arise. First decide the quality of each part. Then generate the flag using that quality. Finally hide the quality labels until we count the results among the flags. This produces a check that does not rely on the code in `update`.

A **seed** starts the random generator at a reproducible point. The call `rng.random(n)` generates $n$ numbers uniformly spread over the interval from 0 up to, but excluding, 1. A number falls below 0.01 with probability 0.01.

```python
rng = np.random.default_rng(2026)
n = 1_000_000
defect = rng.random(n) < 0.01
rate = np.where(defect, 0.90, 0.05)
flag = rng.random(n) < rate

def fraction_defective(mask):
    if not mask.any():
        raise ValueError("No matching parts.")
    return defect[mask].mean()

print(int(defect.sum()), int(flag.sum()))
print(int((defect & flag).sum()), fraction_defective(flag))
print(int((defect & ~flag).sum()), fraction_defective(~flag))
```

A **mask** is a list of true or false values. The call to `np.where` assigns probability 0.90 to defective rows and 0.05 to all others. The operator `&` means “both” and `~` reverses a mask. Selecting `defect[flag]` keeps the quality labels of flagged rows only. Their mean is the fraction that are true.

| Observation | Parts | Defective | Simulated fraction | Formula |
|:--|--:|--:|--:|--:|
| All | 1,000,000 | 9,972 | 0.009972 | 0.010000 |
| Flag | 58,613 | 9,005 | 0.153635 | 0.153846 |
| No flag | 941,387 | 967 | 0.001027 | 0.001062 |

The 9,005 flagged defects and 967 missed defects add to all 9,972 defects. That identity must hold on this run. The simulated fraction $9{,}005/58{,}613$ need only be close to the theoretical value $2/13$. Random draws with a different seed usually give different counts.

**Try it.** Change only the defect rate in the simulation to 0.10. Predict the new precision from Section 3 first. Restore the original run before continuing to Section 7.3.

<!-- page -->

### 7.3 Test whether a second flag is new information

Keep the same million parts and generate a second flag using a fresh random draw for each one. Within each quality group, the new draw uses the same rate regardless of the first flag. We will compare that experiment with a duplicate of the first flag.

```python
second = rng.random(n) < rate
duplicate = flag.copy()
two = flag & second
copied = flag & duplicate
print(int(two.sum()), int((two & defect).sum()))
print(fraction_defective(two), fraction_defective(copied))
assert np.array_equal(copied, flag)
```

The fresh second camera leaves 10,662 double flags, of which 8,100 correspond to actual defects. The observed fraction is $8{,}100/10{,}662\approx75.97\%$. The copied result leaves the same 58,613 flags and the same 15.36% simulated precision as before.

### Check the exact calculations

An **assertion** is a claim the program checks. The function `np.testing.assert_allclose` tests numerical agreement while allowing small rounding errors. Here we check exact mathematical predictions against our earlier hand calculations.

```python
twice, next_rate = update(after, [0.90, 0.05])
same, copy_rate = update(after, [1.0, 1.0])
negative, no_flag_rate = update([0.01, 0.99], [0.10, 0.95])

np.testing.assert_allclose(after[0], 2 / 13)
np.testing.assert_allclose(twice[0], 36 / 47)
np.testing.assert_allclose(same, after)
np.testing.assert_allclose(copy_rate, 1.0)
np.testing.assert_allclose(negative[0], 10 / 9415)
np.testing.assert_allclose(flag_rate + no_flag_rate, 1.0)
np.testing.assert_allclose(flag_rate * next_rate, 0.010575)
```

The first update's evidence probability is $P(E)$. The second update gives `next_rate`, which is $P(F\mid E)$ because the class weights already reflect the first flag. Multiplication recovers $P(E\cap F)=0.010575$. Simply squaring $P(E)$ would assume that the flags were independent across the entire population. They share the same underlying part, and that assumption fails here.

<!-- page -->

### 7.4 Check three classes and a design constraint

Apply exactly the same function to Example 3. The class order is English, French, Spanish. The assertion checks all three posterior probabilities simultaneously.

```python
prior = np.array([0.60, 0.30, 0.10])
clue = np.array([0.02, 0.40, 0.60])
language, z = update(prior, clue)
np.testing.assert_allclose(language, [1/16, 10/16, 5/16])
np.testing.assert_allclose(z, 0.192)
print(language)
```

Now simulate 100,000 messages. The method `choice` draws a class code 0, 1 or 2 according to the stated probabilities. The expression `clue[labels]` looks up a different probability for each message using its actual class. After selecting the messages with “la,” `np.bincount` counts how often each code appears.

```python
text_rng = np.random.default_rng(88)
labels = text_rng.choice(3, size=100_000, p=prior)
seen = text_rng.random(labels.size) < clue[labels]
counts = np.bincount(labels[seen], minlength=3)
print(counts, counts / counts.sum())
```

Among 19,204 messages containing the clue, there were 1,204 English, 12,051 French and 5,949 Spanish messages. The corresponding percentages were about 6.27%, 62.75% and 30.98%. They are close to the theoretical 6.25%, 62.50% and 31.25%.

### Check Examples 1 and 5

For spam we want the first class after seeing “prize.” For the factory design, evaluate the rate at the proposed limit and then allow one extra false positive per 9,900 good parts.

```python
spam, word_rate = update([0.20, 0.80], [0.30, 0.05])
limit, _ = update([0.01, 0.99], [0.90, 30 / 9900])
above, _ = update([0.01, 0.99], [0.90, 31 / 9900])
np.testing.assert_allclose([spam[0], word_rate], [0.60, 0.10])
np.testing.assert_allclose(limit[0], 0.75)
assert above[0] < 0.75
```

The placeholder `_` receives an output we will not use. The result confirms that 30 false positives meet the target and 31 exceed the allowed number.

<!-- page -->

### 7.5 Compare with a machine learning library

Scikit-learn's [BernoulliNB classifier](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.BernoulliNB.html) predicts a class from binary inputs. **Bernoulli** here means a feature with two possible values, 0 and 1. The letters NB refer to Naive Bayes, which Chapter 22 will develop. With one input there are no pairs of features whose independence we need to assume.

We give it the exact 10,000-row teaching population from Section 3. Use 1 for defective in the class labels and 1 for flagged in the input column. The function `np.repeat` repeats each value the specified number of times. Creating both arrays with the same four block sizes keeps the rows aligned.

```python
from sklearn.naive_bayes import BernoulliNB

sizes = [90, 10, 495, 9405]
y = np.repeat([1, 1, 0, 0], sizes)
X = np.repeat([1, 0, 1, 0], sizes).reshape(-1, 1)

model = BernoulliNB(alpha=0.0, force_alpha=True)
model.fit(X, y)
result = model.predict_proba([[1], [0]])
print(model.classes_)
print(result)

np.testing.assert_array_equal(model.classes_, [0, 1])
np.testing.assert_allclose(result[:, 1], [2/13, 10/9415])
```

The method `reshape(-1, 1)` makes a table with one column and as many rows as needed. The method `fit` learns the class frequencies and the flag rates. **Smoothing** adds small artificial counts to stabilize estimates from limited data. We set `alpha=0.0` and `force_alpha=True` to preserve the exact classroom counts. All four cells here are positive.

The two rows returned by `predict_proba` correspond to a flag and no flag, in that order. The class labels `[0, 1]` tell us the second column is the defect probability.

| Input | Good | Defective |
|:--|--:|--:|
| 1, flag | 0.846154 | 0.153846 |
| 0, no flag | 0.998938 | 0.001062 |

The hand calculation, NumPy function and library agree. This experiment checks arithmetic on a known table. It does not measure how well a camera performs on future parts.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Reading a detector report

**“A 90% detection rate means a flagged part is 90% likely to be defective.”** The detection rate uses defective parts as its denominator. Precision uses flagged parts. In the opening batch the first rate is $90/100$ and the second is $90/585$. Write the word “among” and complete the sentence before selecting the denominator.

**“The false positive rate is one minus precision.”** One minus precision gives the share of flagged parts that are good. The false positive rate gives the share of good parts that are flagged. In the first factory these are about 84.62% and exactly 5%, respectively.

**“The detector has the same precision everywhere.”** Moving from a 1% defect rate to 10% changed precision from about 15.38% to 66.67% while holding sensitivity and the false positive rate fixed. In practice those rates may change too. Measure them on examples that reflect the new operating conditions.

### Setting up the update

**“I should divide the likelihoods by their sum.”** This silently gives the classes equal prior weight. In the language example, $0.60/(0.02+0.40+0.60)\approx58.82\%$ would be the Spanish posterior under equal priors. The actual example gave Spanish only 10% of the prior weight, leading to 31.25% after the update.

**“Any new alert deserves another multiplication.”** A second copy of the same email, image or warning tells us nothing extra about its original contents. For related observations, measure the second clue's rates within the groups already showing the first clue.

**“A zero in my file proves the event can never happen.”** Zero observed examples may reflect a small sample. If a model assigns an exact prior of zero to a class, multiplying by any finite likelihood leaves its weight at zero. Check whether you intended to exclude the class entirely. If every joint weight is zero, the update has no defined answer.

### Acting on a posterior

**“A high posterior tells me what to do.”** Imagine two teams both see a 20% chance of a defect. One can inspect the part in ten seconds. The other must destroy it to check it. The same probability can lead to different decisions because the consequences differ. Report the probability and the assumptions separately from the proposed action.

<!-- page -->

## 9. Exercises and full solutions

Check that the observed evidence has positive probability before dividing.

### Easy

**1. Find a mural.** Of 40 city postcards, 12 show murals. Of 60 village postcards, eight show murals. Choose one postcard uniformly. Given a mural, how likely is a city scene?

**2. Trace a parcel.** A quarter of parcels travel by rail. Half of rail parcels and a sixth of all others carry a blue seal. Given blue, find the rail probability.

**3. Spot a stripe.** A kitten has a 30% chance of being male. Exactly 40% of each sex have stripes. Update the male probability given stripes.

### Medium

**4. Question a record.** A kiosk stocks only tea and coffee. A log records cocoa. Can Bayes’ theorem determine the probability the kiosk served tea if the log is assumed accurate?

**5. Miss a clue.** Rain falls on 20% of mornings. A gardener carries an umbrella on 90% of rainy mornings and 25% of dry mornings. Given no umbrella, how likely is rain?

**6. Identify an orchard.** Orchards A, B and C supply 50%, 30% and 20% of apples. Their green shares are 10%, 20% and 40%, respectively. Given green, find all three source probabilities.

**7. Follow tracks.** Prior odds favor deer over elk by $3:2$. A hoofprint pattern is six times as likely under elk as deer. These are the only candidates. Find the posterior deer probability.

### Hard

**8. Date a vase.** One vase in five is antique. The rest are modern. A stamp and a crack occur independently within each group. Their rates are 80% and 60% among antiques, 20% and 30% among modern pieces. Given both, find the antique probability.

**9. Revisit the vase.** Drop independence. Among stamped pieces, 75% of antiques and 60% of modern pieces have cracks. Keep the original prior and stamp rates. Recalculate.

**10. Recover the prior.** Half of guided visitors and 10% of solo visitors buy maps. Of map buyers, 75% are guided. Everyone belongs to exactly one group. What fraction of all visitors are guided?

<!-- page -->

### Solutions 1–4

**1. Find a mural.** Let $H$ mean city and $E$ mean mural. There are $40+60=100$ postcards, so $P(H)=40/100$. Within the city group, $P(E\mid H)=12/40$. Across both groups, $12+8=20$ postcards show murals, so $P(E)=20/100$. Substitution gives

$$
P(H\mid E)=\frac{(40/100)(12/40)}{20/100}
=\frac{12}{20}=\frac35.
$$

Check directly. Keeping only the mural postcards leaves 12 city scenes among 20 cards. The answer is 60%, whereas the fraction showing murals among city postcards is $12/40=30\%$.

**2. Trace a parcel.** Write $H$ for rail and $E$ for blue. The share traveling by other means is $1-1/4=3/4$. Multiply each transport share by its blue fraction.

$$
P(H\cap E)=\frac14\cdot\frac12=\frac18,\qquad
P(H^c\cap E)=\frac34\cdot\frac16=\frac18.
$$

Blue seals thus account for $1/8+1/8=1/4$ of parcels. The rail fraction among blue seals is $(1/8)/(1/4)=1/2$. Rail starts with fewer parcels, but its higher seal rate exactly balances the difference.

**3. Spot a stripe.** The male share with stripes is $0.30\times0.40=0.12$ of all kittens. The remaining group contributes $(1-0.30)\times0.40=0.28$. Thus the stripe probability is $0.12+0.28=0.40$. Among striped kittens, the male share is $0.12/0.40=0.30$. Equal positive stripe rates leave the prior unchanged.

**4. Question a record.** Under the stated assumptions neither drink can produce a cocoa entry. The probability of that evidence is zero, as is the probability of tea together with a cocoa entry. The proposed update would divide zero by zero. It is undefined. Check the inventory and the logging process before assigning a probability. An accurate cocoa entry contradicts the assumed menu.

<!-- page -->

### Solutions 5–7

**5. Miss a clue.** Let $H$ mean rain and $E$ mean carrying an umbrella. We observed $E^c$. Within rainy mornings, $P(E^c\mid H)=1-0.90=0.10$. Within dry mornings, $P(E^c\mid H^c)=1-0.25=0.75$. The dry share is $1-0.20=0.80$. Add the two paths to no umbrella.

$$
\begin{aligned}
P(E^c)&=0.20\times0.10+0.80\times0.75\\
&=0.02+0.60=0.62,\\
P(H\mid E^c)&=\frac{0.02}{0.62}=\frac{2}{62}=\frac1{31}\approx0.0323.
\end{aligned}
$$

The chance falls from 20% to about 3.23%. In 100 mornings with the listed proportions, there would be 62 without an umbrella, only two of them rainy. Going without an umbrella is much more common on dry mornings.

**6. Identify an orchard.** Imagine 100 apples in the stated proportions. Orchard A contributes 50 apples, B contributes 30 and C contributes 20. Within those groups, the green counts are

$$
50\times0.10=5,\qquad 30\times0.20=6,\qquad 20\times0.40=8.
$$

There are $5+6+8=19$ green apples. Restricting attention to these gives posterior probabilities $5/19$ for A, $6/19$ for B and $8/19$ for C. Their sum is $(5+6+8)/19=1$. The largest supplier overall is A, but C supplies the most green apples because its green share is four times A's.

**7. Follow tracks.** Keep deer first in both ratios. The prior deer-to-elk odds are $3/2$. The print is six times as likely under elk, so the deer-to-elk likelihood ratio is $1/6$. Multiply in this order.

$$
\text{Posterior deer-to-elk odds}=\frac32\cdot\frac16=\frac3{12}=\frac14.
$$

One unit of support for deer now goes with four for elk. The total is $1+4=5$ units. Deer therefore has posterior probability $1/5=0.20$. Reporting $1/4$ as the probability would leave the deer unit out of the denominator.

<!-- page -->

### Solutions 8–10

**8. Date a vase.** Let $H$ mean antique, $S$ stamped and $C$ cracked. The prior probabilities are $1/5=0.20$ for antiques and $1-0.20=0.80$ for modern pieces. Independence within each group means seeing the stamp leaves the chance of a crack unchanged once we know the age group. That lets us multiply each group’s stamp and crack rates.

$$
\begin{aligned}
P(S\cap C\mid H)&=0.80\times0.60=0.48,\\
P(S\cap C\mid H^c)&=0.20\times0.30=0.06.
\end{aligned}
$$

Weight these by the group shares. The antique path contributes $0.20\times0.48=0.096$ and the modern path contributes $0.80\times0.06=0.048$. The total is $0.096+0.048=0.144$. Thus $P(H\mid S\cap C)=0.096/0.144=2/3$.

**9. Revisit the vase.** Start with the stamp. The antique and modern paths each contribute $0.16$, since $0.20\times0.80=0.80\times0.20=0.16$. Now apply the crack rates specifically among stamped pieces.

$$
\begin{aligned}
P(H\cap S\cap C)&=0.16\times0.75=0.120,\\
P(H^c\cap S\cap C)&=0.16\times0.60=0.096.
\end{aligned}
$$

Adding the two paths gives $P(S\cap C)=0.120+0.096=0.216$. The revised posterior is $0.120/(0.120+0.096)=120/216=5/9$. Among stamped vases, cracks favor antiques by a factor of $0.75/0.60=1.25$, down from $0.60/0.30=2$ in Exercise 8.

**10. Recover the prior.** Write $p$ for the guided share. Guided map buyers make up $0.50p$ of all visitors. Solo map buyers make up $0.10(1-p)$. The guided share among map buyers is therefore

$$
\frac{0.50p}{0.50p+0.10(1-p)}=0.75.
$$

Expand the denominator to $0.50p+0.10-0.10p=0.40p+0.10$. Multiply both sides by it.

$$
\begin{aligned}
0.50p&=0.75(0.40p+0.10)=0.30p+0.075,\\
0.20p&=0.075,\\
p&=0.075/0.20=0.375.
\end{aligned}
$$

So 37.5% of visitors are guided. Check with 80 visitors. Of 30 guided visitors, 15 buy maps. Of 50 solo visitors, five do. The guided share among buyers is $15/(15+5)=0.75$.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · Reverse the question

Let $H$ be a hypothesis, $H^c$ its alternative and E the observed evidence. The prior $P(H)$ is the probability before seeing E. The likelihood $P(E\mid H)$ asks how readily H produces E. The posterior $P(H\mid E)$ answers the question after seeing E.

$$
P(H\mid E)=\frac{P(H)P(E\mid H)}{P(E)},\qquad P(E)>0.
$$

### Binary detector

Write $\pi=P(H)$ for the base rate, $s=P(E\mid H)$ for sensitivity and $f=P(E\mid H^c)$ for the false positive rate. Assume $0<\pi<1$ and a positive denominator for the result observed.

| Observation | Defective and observed result | Good and observed result |
|:--|:--|:--|
| Flag | $\pi s$ | $(1-\pi)f$ |
| No flag | $\pi(1-s)$ | $(1-\pi)(1-f)$ |

Each cell is a **joint probability** using the whole population. For the observed row divide the first cell by the sum of the two cells to get the defect probability.

$$
\begin{aligned}
P(H\mid E)&=\frac{\pi s}{\pi s+(1-\pi)f},\\
P(H\mid E^c)&=\frac{\pi(1-s)}{\pi(1-s)+(1-\pi)(1-f)}.
\end{aligned}
$$

### Other useful forms

- **Several classes.** For mutually exclusive and exhaustive classes $H_i$ with positive priors, calculate $w_i=P(H_i)P(E\mid H_i)$. Divide each $w_i$ by the positive sum of all weights.
- **Odds.** For positive terms, multiply prior odds $\pi/(1-\pi)$ by $s/f$ to get posterior odds $o$. Convert back using $o/(1+o)$.
- **Another clue F.** Use the first posterior as the next prior. Use likelihoods $P(F\mid H\cap E)$ and $P(F\mid H^c\cap E)$ when both groups remain possible. Drop E from them only with appropriate conditional independence.

> **Final check.** Sketch a batch of parts. Count every path into the observed bin. Posterior probabilities should sum to 1 over the hypotheses. A second copy of an observation should leave the first update unchanged.

<!-- page -->

### Mini project · Guess the digit from two clues

Select one of the 1,797 images in scikit-learn's [digits collection](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) uniformly. Hide the digit label. Reveal only whether the following two clues are present. The images are $8\times8$ tables of ink values between 0 and 16.

- **E, edge.** At least one value in the leftmost or rightmost column is 5 or higher.
- **F, heavy.** The sum of all 64 entries is at least 360.

We use the same checks as Chapters 3 and 4. Now the unknown is the digit label. Calculate the probabilities for all ten digits after seeing E, then the chance of digit 2 after learning that F also occurred.

### Step 1. Build the ten-class table

Let $H_j$ mean that the label is digit $j$, where $j$ runs from 0 through 9. The following code counts all labels, then counts labels in the edge group. Each position in an array belongs to the matching digit.

```python
from sklearn.datasets import load_digits

data = load_digits()
images = data.images
digit = data.target
edge = images[:, :, [0, 7]].max(axis=(1, 2)) >= 5
heavy = images.sum(axis=(1, 2)) >= 360

all_counts = np.bincount(digit, minlength=10)
edge_counts = np.bincount(digit[edge], minlength=10)
class_prior = all_counts / len(digit)
edge_likelihood = edge_counts / all_counts
posterior, p_edge = update(class_prior, edge_likelihood)
print(all_counts, edge_counts)
print(posterior.round(4))
np.testing.assert_allclose(posterior, edge_counts / edge.sum())
np.testing.assert_allclose(p_edge, edge.mean())
```

The two colons in the indexing expression keep all images and all rows. The list `[0, 7]` selects the two outer columns. Taking the maximum over the last two axes finds the largest edge value per image. The final assertions compare Bayes’ theorem with direct counts.

**Report.** Which digit is most probable before seeing E? Which is most probable afterward? Explain how the same 35 images can give rise to $35/177$ and $35/105$.

<!-- page -->

### Step 2. Update again inside the edge group

For the next question use two classes, $H=$ “digit 2” and $H^c=$ “any other digit.” The first probability in this two-class calculation is `posterior[2]`. Keep only images with edge alerts when measuring the likelihood of F for this second update.

```python
two = digit == 2
other = ~two
q = posterior[2]
first_update = [q, 1 - q]

u = heavy[two & edge].mean()
v = heavy[other & edge].mean()
both_result, p_heavy_given_edge = update(first_update, [u, v])
print(u, v, both_result)
print(int((edge & heavy).sum()))

np.testing.assert_allclose(both_result[0],
                           two[edge & heavy].mean())
np.testing.assert_allclose(p_edge * p_heavy_given_edge,
                           (edge & heavy).mean())
```

The brackets in `heavy[two & edge]` keep only twos that already have the edge clue. The mean asks what fraction of those images are heavy. Both groups are nonempty in this file. Check this before applying such a calculation to another collection.

### Step 3. Test a tempting shortcut

Suppose we ignored the edge information when estimating the heavy-ink likelihoods. We would replace $P(F\mid H\cap E)$ with $P(F\mid H)$, and make the corresponding replacement for the other class. Try that calculation explicitly.

```python
unrestricted = [heavy[two].mean(), heavy[other].mean()]
shortcut, _ = update(first_update, unrestricted)
print("Using both clues correctly:", both_result[0])
print("Assuming independence in each group:", shortcut[0])
```

**Questions for your report**

1. What is the exact probability of digit 2 among the images with both clues? How many images support that answer?
2. Compare the two likelihoods for the heavy clue inside the edge group. Does that clue favor digit 2? Does the shortcut give the same direction?
3. Why does using the same file for both the calculation and the check limit what we can say about new handwriting?

<!-- page -->

### Mini project · Reference analysis

**First clue.** Digit 3 has the largest prior, $183/1{,}797\approx10.18\%$. The edge check fires on 105 images. Digit 2 supplies 35 of them. The likelihood is $35/177$ because we start among twos. To reverse it, combine that likelihood with the prior and divide by the overall edge probability.

$$
P(H\mid E)=\frac{(177/1{,}797)(35/177)}{105/1{,}797}
=\frac{35/1{,}797}{105/1{,}797}
=\frac{35}{105}=\frac13.
$$

![The prior uses all 1,797 images. The posterior uses only the 105 images with an edge alert. Digit 2 has the largest posterior.](figures/ch05-project.png)

**Both clues.** Of the 35 edge images showing a 2, three are heavy. Of the $105-35=70$ other edge images, three are heavy. Thus $u=3/35$ and $v=3/70$. Since $u/v=2$, the second clue doubles the odds in favor of digit 2.

$$
\begin{aligned}
P(H\mid E\cap F)
&=\frac{(1/3)(3/35)}{(1/3)(3/35)+(2/3)(3/70)}\\
&=\frac{1/35}{1/35+1/35}=\frac12.
\end{aligned}
$$

**Shortcut check.** Across the whole file, 6 of 177 twos and 141 of the 1,620 other digits are heavy. Using those rates gives

$$
\frac{(1/3)(6/177)}{(1/3)(6/177)+(2/3)(141/1{,}620)}
=\frac{540}{3{,}313}\approx16.30\%.
$$

The shortcut pushes the chance down from one third, reversing the direction of the correct update. The exact answer of 50% describes **three out of just six images** in this collection. To evaluate predictions on new handwriting, we would need additional images kept separate from those used to estimate the rates.
