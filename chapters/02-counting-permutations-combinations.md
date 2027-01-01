# Chapter 2 · Counting, permutations and combinations

## 1. Why it matters in AI

A search engine has eight **candidates**, the documents it might show in response to a question. It has space for three different documents. A reviewer and a designer are planning the same test.

- The reviewer reads three documents together and checks whether they contain the answer. Moving a document to the top changes nothing.
- The designer checks the **ranking**, the order in which the documents appear. Putting the best answer first could save a reader two clicks.

Someone estimates that the team must review 336 screens. Someone else budgets for just 56 groups of documents. **Can both counts be right?** Try explaining the factor of six before you reach for a formula.

The numbers describe an invented search task. The distinction is real whenever a system selects items and then puts them in order. By the end of this chapter you will also know how to revise the counts when the first position has a special rule.

### A real example from scikit-learn

A **configuration** specifies the settings for one run of a program. In machine learning, settings chosen before training are often called **hyperparameters**. A **grid** lists options for those settings. Scikit-learn's [ParameterGrid example](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.ParameterGrid.html#examples) shows why counting the useful configurations takes care.

One setting chooses a **kernel**, a rule for measuring similarity between inputs. The example offers two rules, called linear and radial basis function (RBF). For the RBF rule only, a number called **gamma** controls how rapidly similarity falls as two inputs get farther apart.

| Kernel | Gamma choices in this example |
|:--|:--|
| Linear | Gamma has no role here. |
| RBF | 1 or 10 |

Pairing each kernel with each number schedules four runs. Which two would do the same work? We will count the distinct runs by hand and check the actual software.

> **Your goal.** Describe one finished result, decide which differences matter, and count each valid result exactly once. Learn to check the count even when listing every result would take years.

<!-- page -->

## 2. Prerequisites and a short recap

### Read a record before counting it

Chapter 1 introduced an **observation**, one recorded case, and an **identifier**, a name that distinguishes cases. Here three documents have identifiers A, B and C. A **frequency** counts how often a particular value occurs. The record AAB contains two occurrences of A and one of B.

An **outcome** is one finished result at the level of detail we agree to keep. A **sequence** keeps positions. A **set** keeps membership, ignoring order and duplicate entries. A **multiset** keeps the frequency of every item while ignoring order.

| Record we keep | Starting from AAB | Starting from ABA | Starting from AB |
|:--|:--|:--|:--|
| Sequence | AAB | ABA | AB |
| Set | $\{A,B\}$ | $\{A,B\}$ | $\{A,B\}$ |
| Counts in A, B, C order | $(2,1,0)$ | $(2,1,0)$ | $(1,1,0)$ |

Curly braces enclose a set. Parentheses here mark an ordered list. In the last row the positions always refer to A, B and C in that order. The counts represent a multiset. That last row remembers how many times A occurred even though it forgets where.

### Three algebra tools

**Repeated addition.** Three groups with four items apiece contain $4+4+4=3\times4=12$ items in total. We also write $3\cdot4$ for multiplication and $ab$ for the product of numbers $a$ and $b$.

**Powers.** For a positive whole number $k$, the power $n^k$ multiplies $k$ copies of $n$. Thus $3^2=3\times3=9$ and $3^3=3\times3\times3=27$. A power with exponent zero counts one empty sequence in our setting. Section 5 explains why.

**Cancellation.** A factor is a number in a product. When the same nonzero factor multiplies the top and bottom of a fraction, divide both by it. For example,

$$
\frac{5\cdot4\cdot3\cdot2}{3\cdot2}
=\frac{(5\cdot4)\cdot6}{1\cdot6}
=\frac{5\cdot4}{1}=20.
$$

No calculus or linear algebra is needed. In Python, `**` raises to a power, `*` multiplies, and `//` divides and rounds down. We will use `//` only when we know the division is exact.

<!-- page -->

## 3. Intuition through pictures

### Walk a path to build a result

Imagine three labeled postcards, A, B and C, and two empty slots on a display. The left slot is the headline. The right slot is the follow-up. Once you place a card, you cannot place that same card again.

A **choice tree** is a drawing that starts at one point and branches for each available choice. A **path** follows one branch at each step. The endpoint of a complete path is called a **leaf**. Read AB as “A first, B second.”

![Each first card leaves two choices. Follow one path from the start to read one ordered display.](figures/ch02-tree.svg)

Pick A first. You can finish with B or C. Pick B first and the remaining names change, but you still have two choices. The same holds for C. The three branches contribute

$$
\underbrace{2}_{\text{A first}}+
\underbrace{2}_{\text{B first}}+
\underbrace{2}_{\text{C first}}
=3\times2=6.
$$

**Why does multiplication work?** Each branch has the same number of endings. The endings themselves can differ. This matters whenever an earlier choice removes an option.

**Try one change.** Imagine the follow-up can never be C. Under A only B remains. Under B only A remains. Under C either A or B remains. The count is now $1+1+2=4$. Multiplying every branch by two would quietly bring back the forbidden displays AC and BC.

<!-- page -->

### Put the postcards in an envelope

Now send two different postcards to a friend in a single envelope. The recipient records which cards arrived and ignores which one went in first. AB and BA leave exactly the same evidence. The six paths are still useful if we group paths that produce the same final record.

![Two histories lead to each pair of cards. Keeping one record per pair turns six histories into three outcomes.](figures/ch02-groups.svg)

There are exactly two histories per envelope. If the number of different envelopes is $g$, then $2g=6$. Dividing both sides by 2 gives $g=6/2=3$.

### A trap when copies are available

Suppose the shop can print a second copy of a card. The sender may now choose the same design twice. Count the different two-card envelopes, keeping both copies when a design repeats.

| Contents | Ordered histories | Histories per envelope |
|:--|:--|--:|
| Two of the same design | AA, BB, CC | 1 |
| Two different designs | AB and BA, AC and CA, BC and CB | 2 |

There are nine histories but only $3+3=6$ envelopes. Dividing nine by two gives 4.5, a useful warning. A count of whole envelopes cannot be fractional. Even when a division gives an integer, you still owe an explanation of why every group has the same size.

> **The question to ask before dividing.** Pick any one finished result. How many times did your counting method produce it? If that answer varies, count the different kinds of results separately or use a new representation.

<!-- page -->

## 4. Formal definitions

### 4.1 Names for the four counting problems

Let $n$ be the number of distinct available items or types and $k$ the number of selections. Both are nonnegative integers, meaning whole numbers starting at zero. A **position** is a particular slot such as “first result.” Two items are **distinct** if their identities can be told apart for this question.

**Without replacement** means that a selected item becomes unavailable. **With replacement** means it is available again at the next step. In a problem about symbols, “with replacement” simply means a symbol may repeat. We first assume all choices satisfying these rules are allowed. Extra requirements need separate treatment.

| Does order matter? | Can a choice repeat? | Mathematical object | Example |
|:--|:--|:--|:--|
| Yes | No | A $k$-permutation | Three different ranked results |
| No | No | A $k$-combination | Three different documents to review |
| Yes | Yes | A length-$k$ sequence | A four-letter string |
| No | Yes | A multiset of size $k$ | Counts of four letters by type |

A **permutation** of all $n$ distinct items places each in exactly one position. A **$k$-permutation** uses just $k$ different items in order. Write $P(n,k)$ for the number of such ordered selections.

A **subset** of a set is a selection whose members all belong to that set. A **$k$-combination** is a subset containing exactly $k$ distinct members. Its count is written $C(n,k)$ or $\binom{n}{k}$, pronounced “$n$ choose $k$.” Read the stacked numbers inside round brackets as a single counting symbol.

A **combination with repetition** is a multiset of size $k$ chosen from $n$ types with enough copies of each. For example, choosing two A cards and one B card has size three. There are only two distinct types in that particular outcome.

**Two quick tests.** Swap two different selected items. Does the recorded result change? If it does, order matters. Next, try filling two positions with the same item. Is that legal? If so, repetition is allowed.

<!-- page -->

### 4.2 Factorial and boundary cases

The **factorial** of a positive integer $n$, written $n!$, is the product of the whole numbers from $n$ down to 1. The dots below mean to continue downward by one. Define $0!=1$.

$$
n!=n(n-1)(n-2)\cdots 2\cdot1,\qquad
4!=4\cdot3\cdot2\cdot1=24.
$$

For small $n$, stop when you reach 1. Thus $1!=1$ and $2!=2\cdot1=2$. For $n\geq1$, factoring out the first term gives $n!=n(n-1)!$. For example, $5!=5\cdot4!=5\cdot24=120$.

A **product with no factors** is the empty product. Its value is 1 because attaching no new factors leaves a product unchanged. Multiplying by 1 does precisely that. The counting meaning is equally useful. There is one way to fill zero slots, namely to leave them all empty.

| Request | Count | Reason |
|:--|--:|:--|
| Choose zero of five documents. | 1 | The only choice is the empty set $\{\}$. |
| Arrange zero documents. | 1 | The empty list is the only arrangement. |
| Take three distinct items from two. | 0 | The third item cannot be supplied. |
| Fill one slot from zero types. | 0 | There is no first choice. |
| Fill zero slots from zero types. | 1 | The empty list is still valid. |

In formulas below, $k\leq n$ means “$k$ is at most $n$.” For $k>n$, both $P(n,k)$ and $C(n,k)$ are zero. Our factorial formulas for them apply only for $0\leq k\leq n$. We never evaluate the factorial of a negative integer.

### 4.3 Counts of outcomes and counts of paths

Two groups of outcomes are **disjoint** when no outcome belongs to both. A list of cases is **exhaustive** when it accounts for every allowed outcome. A **one-to-one correspondence** between two collections pairs every member of either collection with exactly one member of the other. Paired collections have equal counts. Section 5 uses these ideas to prove each rule.

> **Scope.** Counting asks how many outcomes are possible. Whether those outcomes occur equally often is a separate question about the process that produces them.

<!-- page -->

## 5. Derivations, step by step

### 5.1 Add cases, subtract overlap

Imagine tagging images for a training collection. Let $A$ be the set tagged “cat” and $B$ the set tagged “dog.” Each image has a unique identifier. A single image can carry both tags.

The **size** of a finite set is its number of elements. We write $\lvert A\rvert$ for the size of $A$. The **union** $A\cup B$ contains every image in at least one set. The **intersection** $A\cap B$ contains exactly the images in both. Here “or” includes the possibility of both.

Split the union into three disjoint groups. Write $a$ for the number tagged only cat, $b$ for the number tagged only dog and $h$ for the number tagged both. Listing the three groups one after another lists every relevant image exactly once.

$$
\begin{aligned}
\lvert A\cup B\rvert&=a+b+h,\\
\lvert A\rvert&=a+h,\qquad \lvert B\rvert=b+h,\\
\lvert A\rvert+\lvert B\rvert&=(a+h)+(b+h)\\
&=a+b+2h\\
&=(a+b+h)+h\\
&=\lvert A\cup B\rvert+\lvert A\cap B\rvert.
\end{aligned}
$$

Subtract the shared count from both sides. This is the two-set **inclusion–exclusion rule**, so named because we include both groups and then remove the extra copy of their overlap.

$$
\lvert A\cup B\rvert=\lvert A\rvert+\lvert B\rvert-\lvert A\cap B\rvert.
$$

Suppose 12 images have cats, 9 have dogs and 4 show both. Then $12+9-4=17$ distinct images qualify. A check by separate cases gives $(12-4)+(9-4)+4=8+5+4=17$.

**Addition rule.** For disjoint groups the overlap is zero, so simply add. The same reasoning works for any number of disjoint cases.

**Complement rule.** The **complement** of a group consists of all outcomes in the specified collection outside that group. A group and its complement are disjoint and exhaustive. If there are $T$ outcomes in total and $u$ unwanted ones, then $T=\text{wanted}+u$. Subtract $u$ to get $\text{wanted}=T-u$. In a collection of 30 images, $30-17=13$ have neither tag.

<!-- page -->

### 5.2 Multiply successive choices

Say a first decision has $a$ choices. Each leads to exactly $b$ possible second decisions. If a finished outcome records both decisions, grouping by the first gives $a$ disjoint groups of size $b$. For positive $a$ the total is

$$
\underbrace{b+b+\cdots+b}_{a\text{ copies}}=a b.
$$

If $a=0$, no path starts and the same product is zero. If every two-step path has $c$ possible endings, the count becomes $(ab)c=abc$. Continue one step at a time. This is the **multiplication rule**. If the number of endings varies, add the branch counts instead. If several paths leave the same record, account for those duplicates.

### Ordered selections with repetition

Suppose $k$ positions each accept any of $n$ symbols, including previously used ones. Every partial sequence has exactly $n$ extensions at the next position. Multiplication gives

$$
\underbrace{n\cdot n\cdots n}_{k\text{ factors}}=n^k.
$$

Four positions with three symbols give $3^4=3\cdot3\cdot3\cdot3=81$ strings. For $k=0$ count the one empty string, even for an empty alphabet. We use $0^0=1$ only in this counting convention.

### Ordered selections without repetition

Start with $1\leq k\leq n$. The first slot accepts $n$ choices. One is then used, so the next accepts $n-1$. Before slot $k$, exactly $k-1$ items have been used. The last factor is therefore $n-(k-1)=n-k+1$.

$$
P(n,k)=n(n-1)\cdots(n-k+1).
$$

Split $n!$ after its first $k$ factors. The remaining factors form $(n-k)!$. When $k=n$ the remaining product is empty and equals $0!=1$.

$$
\begin{aligned}
n!&=\underbrace{n(n-1)\cdots(n-k+1)}_{P(n,k)}\,(n-k)!,\\
\frac{n!}{(n-k)!}&=\frac{P(n,k)(n-k)!}{(n-k)!}=P(n,k).
\end{aligned}
$$

For $k=0$ the ratio is $n!/n!=1$. For $k=n$ it is $n!/0!=n!$. The full permutation count explains why factorials appear whenever we arrange every item.

<!-- page -->

### 5.3 From rankings to combinations

Imagine fixing three different documents A, B and C. We can display them in any of these orders.

| First document | Possible displays |
|:--|:--|
| A | ABC, ACB |
| B | BAC, BCA |
| C | CAB, CBA |

All six displays use the same group. Choosing any other three distinct documents gives six displays again. The names do not affect the number of ways to order them.

**Step 1. Count by constructing a ranking directly.** The number of rankings of $k$ distinct items from $n$ is $P(n,k)$, assuming $0\leq k\leq n$.

**Step 2. Count the same rankings in two stages.** Choose the set of members in $C(n,k)$ ways, then arrange its $k$ members in $k!$ ways. Each ranking reveals exactly which set was chosen and exactly which order was used. No ranking is missing or counted twice.

**Step 3. Set the two counts equal.** This technique is called **double counting**. We count one collection correctly in two different ways.

$$
\begin{aligned}
P(n,k)&=C(n,k)\,k!,\\
\frac{P(n,k)}{k!}&=\frac{C(n,k)\,k!}{k!}=C(n,k),\\
C(n,k)&=\frac{n!/(n-k)!}{k!}\\
&=\frac{n!}{k!(n-k)!}=\binom{n}{k}.
\end{aligned}
$$

The second line divides both sides by $k!$, always positive here. The last line uses the fact that dividing by two numbers successively divides by their product.

### Resolve the opening puzzle

The designer has 8 choices for the first document, 7 for the second and 6 for the third. The reviewer ignores order. Thus

$$
\begin{aligned}
P(8,3)&=8\cdot7\cdot6=56\cdot6=336,\\
C(8,3)&=\frac{336}{3!}=\frac{336}{3\cdot2\cdot1}=\frac{336}{6}=56.
\end{aligned}
$$

Both estimates were correct. An order-sensitive evaluation has six screens per review group. Reusing the same review six times is justified only if the reviewer's judgment really is unchanged by the order.

<!-- page -->

### 5.4 Three ways to check a combination count

**Check 1. Choose who stays out.** Mark $k$ items as selected. The remaining $n-k$ items are excluded. Conversely, marking exactly $n-k$ items as excluded tells you which $k$ to keep. These instructions reverse each other. Hence

$$
\binom nk=\binom n{n-k}.
$$

Choosing 98 of 100 records is as easy to count as excluding two. There are $100\cdot99/2=4{,}950$ pairs to exclude.

**Check 2. Split on a named item.** Suppose $1\leq k<n$. Take one named item out of the $n$ and put it on the desk. A group of size $k$ either contains this item or leaves it out.

- Include it and fill $k-1$ places from the $n-1$ remaining items.
- Exclude it and fill all $k$ places from the same $n-1$ items.

These cases are disjoint and exhaustive. Adding them gives **Pascal's identity**.

$$
\binom nk=\binom{n-1}{k-1}+\binom{n-1}k.
$$

Begin each row with $C(n,0)=1$ and end it with $C(n,n)=1$. Fill the interior by adding the two entries in the preceding row at columns $k-1$ and $k$. The result is called **Pascal's triangle**. A dash indicates $k>n$.

| $n$ | $k=0$ | $k=1$ | $k=2$ | $k=3$ | $k=4$ | Row total |
|--:|--:|--:|--:|--:|--:|--:|
| 0 | 1 | — | — | — | — | 1 |
| 1 | 1 | 1 | — | — | — | 2 |
| 2 | 1 | 2 | 1 | — | — | 4 |
| 3 | 1 | 3 | 3 | 1 | — | 8 |
| 4 | 1 | 4 | 6 | 4 | 1 | 16 |

For example, $C(4,2)=C(3,1)+C(3,2)=3+3=6$.

**Check 3. Allow every size.** For each item record “in” or “out.” There are $n$ positions with two choices each, giving $2^n$ records. Each describes one subset. Alternatively, sort all subsets by size and add those disjoint counts. With $\sum$ meaning “add for each whole number $k$ from 0 to $n$,” we obtain

$$
\sum_{k=0}^{n}\binom nk=\binom n0+\binom n1+\cdots+\binom nn=2^n.
$$

For four items the check is $1+4+6+4+1=16=2^4$.

<!-- page -->

### 5.5 Unordered selections with repetition

Choose four items from three types A, B and C, allowing repeats. Only the totals for each type matter. Let $x_1,x_2,x_3$ denote the respective counts. Each is a nonnegative integer and $x_1+x_2+x_3=4$. How many such lists exist?

Draw a dot for each item. Draw one vertical bar between the A and B regions and another between the B and C regions. This method is called **stars and bars**. A dot plays the role of a star.

![An empty region means zero copies. The regions read A, B, C from left to right.](figures/ch02-bars.svg)

**Step 1. Encode.** Given counts, write $x_1$ dots, a bar, $x_2$ dots, a bar, then $x_3$ dots. The first row uses two dots on either side of two adjacent bars.

**Step 2. Decode.** Read the number of dots before, between and after the bars. This recovers the counts uniquely. Every arrangement of four dots and two bars has a valid decoding, including a bar at either end.

**Step 3. Count positions.** The six positions contain two bars. Choosing which two fixes every dot. Thus there are $C(6,2)=6\cdot5/2=15$ outcomes.

**Step 4. Generalize.** With $n\geq1$ labeled types and $k\geq0$ items, we need $n-1$ separators because the first region starts at the left edge. Together these give $k+n-1$ positions. Choose either the bar positions or the complementary dot positions.

$$
\binom{k+n-1}{n-1}=\binom{k+n-1}{k}.
$$

For three types and two items we get $C(4,2)=6$, matching the envelopes. The formula assumes that each type can supply up to $k$ items. If a store has only one A, for instance, the formula also counts impossible orders.

<!-- page -->

### 5.6 When the frequencies are fixed and order matters

Turn the last question around. The counts are supplied, and we want all the sequences that produce them. For instance, AAB, ABA and BAA have exactly two As and one B. Why only three orders when $3!=6$?

**Step 1. Temporarily distinguish the copies.** Write $A_1,A_2,B$ on three separate cards. The subscripts are temporary names. With these names, all three cards are distinct and there are $3!=6$ orders.

| Visible after erasing names | Arrangements before erasing |
|:--|:--|
| AAB | $A_1 A_2 B$, $A_2 A_1 B$ |
| ABA | $A_1 B A_2$, $A_2 B A_1$ |
| BAA | $B A_1 A_2$, $B A_2 A_1$ |

**Step 2. Restore the actual record.** For each visible string, there are exactly two ways to assign the A names to its two A positions and one way to assign B. Thus every group has $2!\,1!=2$ members. Division gives $6/2=3$ visible strings.

**Step 3. Generalize.** Suppose there are $n$ types with fixed nonnegative counts $x_1,\ldots,x_n$ adding to $k$. Label the copies within each type. There are $k!$ ways to arrange the labeled items. Fix one visible string. For type 1 its $x_1$ labels can be assigned to the type 1 positions in $x_1!$ ways. Each such choice leaves $x_2!$ possibilities for type 2. Continue through type $n$.

Write $M$ for the number of visible strings. All groups have the same number of labeled histories because every string has the same frequencies. Therefore

$$
\begin{aligned}
k!&=M\,(x_1!\,x_2!\cdots x_n!),\\
M&=\frac{k!}{x_1!\,x_2!\cdots x_n!}.
\end{aligned}
$$

This ratio is called a **multinomial coefficient**. A type that is absent contributes $0!=1$. With two types, one occurring $r$ times and the other $k-r$ times, the count reduces to $k!/[r!(k-r)!]=C(k,r)$. Choosing the $r$ positions for the first type forces all the others.

> **Check your direction.** Stars and bars counts possible frequency lists. The multinomial coefficient counts orders for one specified frequency list. They solve different questions about the same data.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy · Budget a model search

Return to the two kernels in Section 1. A run is identified by its kernel and every setting that actually affects that kernel. We want each distinct configuration once.

**Step 1. List the cases.** A run uses either the linear kernel or the RBF kernel. It cannot use both at once. The two cases are disjoint.

**Step 2. Count within each case.** The linear case has one kernel choice and no further decisions. This yields one completed configuration. For RBF we have one kernel choice and two gamma choices, giving $1\times2=2$ configurations.

**Step 3. Add.** The total is $1+2=3$. Check against the list below.

| Run | Kernel | Gamma | What changes? |
|--:|:--|:--|:--|
| 1 | Linear | Unused | Baseline similarity rule |
| 2 | RBF | 1 | Different similarity rule |
| 3 | RBF | 10 | Similarity drops faster with distance |

The four raw settings from $2\times2$ include both linear with gamma 1 and linear with gamma 10. Those two records describe the same effective choice. If each run costs 15 minutes on one machine and runs are sequential, the useful work takes $3\times15=45$ minutes. The redundant schedule takes $4\times15=60$ minutes.

**Step 4. Add another decision.** Suppose we also try two training dataset sizes, small and large, with every useful configuration. If a result records both the configuration and dataset size, there are

$$
\begin{aligned}
\text{linear runs}&=1\cdot2=2,\\
\text{RBF runs}&=1\cdot2\cdot2=4,\\
\text{all runs}&=2+4=6.
\end{aligned}
$$

A second route gives $(1+2)\cdot2=3\cdot2=6$. Both work because the dataset-size choice is available for every configuration.

> **Software detail.** A grid tool follows the options you supply. It may generate settings a model ignores. Section 7 uses separate dictionaries for the two cases so that the linear kernel appears only once.

<!-- page -->

### Example 2 · Intermediate · Arrange the letters of LEVEL

A text generator uses exactly five letters. It must use the letters of LEVEL with all their original counts. How many different strings can it output if the strings need not be English words?

**Step 1. Audit the inventory.** There are two Ls, two Es and one V. They fill $2+2+1=5$ positions. Each outcome is a sequence, so LEVEL and LEELV count separately.

**Step 2. Assign temporary names.** The cards $L_1,L_2,E_1,E_2,V$ can be placed in $5!=5\cdot4\cdot3\cdot2\cdot1=120$ orders. For each visible output, the Ls can swap and the Es can swap. Either choice for the Ls allows both choices for the Es.

$$
\begin{aligned}
\text{orders per visible string}&=2!\,2!\,1!=2\cdot2\cdot1=4,\\
\text{visible strings}&=120/4=30.
\end{aligned}
$$

**Step 3. Verify by choosing slots.** Choose two of the five positions for the Ls, then two of the remaining three for the Es. The last one takes the V.

$$
\begin{aligned}
C(5,2)&=\frac{5\cdot4}{2\cdot1}=10,\\
C(3,2)&=\frac{3\cdot2}{2\cdot1}=3,\\
C(1,1)&=1,\qquad 10\cdot3\cdot1=30.
\end{aligned}
$$

### What changes if we relax the rule?

Suppose we allow any five letters drawn from the three types L, E and V, with unlimited copies. We can ask three questions.

| What do we keep? | Calculation | Count |
|:--|:--|--:|
| Every sequence | $3^5=3\cdot3\cdot3\cdot3\cdot3$ | 243 |
| Only its three letter counts | $C(3+5-1,5)=C(7,2)=7\cdot6/2$ | 21 |
| Sequences with the original counts | $5!/(2!\,2!\,1!)$ | 30 |

There is no conflict between 21 and 30. The inventory $(2,2,1)$ is one of the 21 possible inventories. It alone produces 30 strings. In contrast, $(5,0,0)$ produces only LLLLL. This also explains why dividing 243 by $5!$ would fail.

<!-- page -->

### Example 3 · Intermediate · Choose a test set

A team has ten distinct images. Three show a rare defect and seven show normal parts. Reserve exactly four images as a **test set**, the examples held back for evaluation. Use the remaining six for training. How many splits put at least one defective image in the test set?

**Step 1. Count unrestricted splits.** Order within either group does not matter. Once you name the test images, the training images are determined. All ten images have separate identities, even those with the same label.

$$
C(10,4)=\frac{10\cdot9\cdot8\cdot7}{4\cdot3\cdot2\cdot1}
=\frac{5{,}040}{24}=210.
$$

**Step 2. Subtract the unwanted splits.** Zero defective test images means all four are chosen from the seven normal images. There are

$$
C(7,4)=C(7,3)=\frac{7\cdot6\cdot5}{3\cdot2\cdot1}
=\frac{210}{6}=35
$$

such splits. The desired count is $210-35=175$.

**Step 3. Verify by cases.** Let $r$ be the number of defective test images. Choose $r$ of the three defective images and $4-r$ of the seven normal ones. For each first choice, every second choice remains available because the two pools are separate.

| $r$ | Defective choices | Normal choices | Splits |
|--:|:--|:--|--:|
| 1 | $C(3,1)=3$ | $C(7,3)=35$ | $3\cdot35=105$ |
| 2 | $C(3,2)=3$ | $C(7,2)=7\cdot6/2=21$ | $3\cdot21=63$ |
| 3 | $C(3,3)=1$ | $C(7,1)=7$ | $1\cdot7=7$ |

The cases cannot overlap because one test set has only one value of $r$. The sum is $105+63+7=175$.

**Step 4. Check a stronger requirement.** Suppose training must also see at least one defective image. Exclude the seven splits where all three are in the test set. This leaves $175-7=168$ splits. The arithmetic exposes a design issue. Checking only the test set would allow some models to train without ever seeing a defective part.

<!-- page -->

### Example 4 · Hard · Count constrained prompts

A **prompt** is the input supplied to a language model. A researcher builds one by placing three different worked demonstrations in order before a new question. The pool has four short demonstrations and two long ones, all distinct. At least one must be long, and two long demonstrations cannot be adjacent. How many prompts are possible if the final question stays fixed?

**Step 1. Identify disjoint cases.** We can include one or two long demonstrations. Zero would violate the first rule. Three are unavailable.

**Step 2. Exactly one long demonstration.** Pick its position in three ways. Choose which long demonstration fills it in two ways. Fill the two remaining positions from left to right with different short demonstrations. Four choices remain for the earlier slot and three for the later one.

$$
3\cdot2\cdot P(4,2)=3\cdot2\cdot4\cdot3=72.
$$

**Step 3. Exactly two long demonstrations.** To avoid adjacency, the only format is long, short, long. The two long demonstrations have $2!=2$ orders and the middle position can be any of the four short ones. There are $2\cdot4=8$ valid prompts here. The total is $72+8=80$.

**Step 4. Check by subtraction.** Unrestricted prompts number $P(6,3)=6\cdot5\cdot4=120$. Count two ways to fail.

- With no long demonstrations, the count is $P(4,3)=4\cdot3\cdot2=24$.
- With adjacent long demonstrations, the two long positions are either 1 and 2 or 2 and 3. For either position pair there are two orders for the long demonstrations and four choices for the remaining short one. This gives $2\cdot2\cdot4=16$.

No prompt can have both zero long demonstrations and an adjacent long pair. The failures are disjoint, so $120-24-16=80$.

### Why dividing by six now fails

A selected group with one long demonstration allows all six orders. A group with two long demonstrations allows only two orders. Counting the allowed groups directly gives

$$
C(2,1)C(4,2)+C(2,2)C(4,1)=2\cdot6+1\cdot4=16.
$$

Those 16 groups produce $12\cdot6+4\cdot2=80$ prompts. No single common number of valid orders per group exists.

<!-- page -->

## 7. Python lab

### 7.1 Write exact counting functions from scratch

Run the blocks in order or use the companion Python file. The examples were tested with Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. A package installation command is `python -m pip install numpy scikit-learn`.

Use Python integers for exact counts. They grow as needed, subject to available memory. A fixed-size integer in a NumPy array can run out of digits and give the wrong answer for a large factorial. We will use NumPy arrays for the small simulated draws.

```python
def check_count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Use a nonnegative Python integer.")

def perm(n, k):
    check_count(n)
    check_count(k)
    if k > n:
        return 0
    total = 1
    for used in range(k):
        total *= n - used
    return total

def factorial(n):
    return perm(n, n)

def choose(n, k):
    check_count(n)
    check_count(k)
    if k > n:
        return 0
    k = min(k, n - k)
    return perm(n, k) // factorial(k)

print(perm(8, 3), choose(8, 3), factorial(0))
```

The output is `336 56 1`. Trace `perm(8, 3)`. The loop variable `used` visits 0, 1 and 2. Each `*=` multiplies the running value by the next factor. The value goes from 1 to 8, then 56, then 336. For `perm(0, 0)` the loop has no steps and returns 1.

In `choose`, symmetry lets us use the smaller of $k$ and $n-k$. The proof in Section 5.3 guarantees a whole-number quotient, so integer division loses nothing. These functions deliberately accept plain Python integers only.

<!-- page -->

### 7.2 Check every small outcome

For repetition we can implement stars and bars and the fixed-count formula directly. In `fixed_orders`, `counts` contains the number of occurrences of each type. The function multiplies their factorials in the denominator.

```python
def multiset_count(n, k):
    check_count(n)
    check_count(k)
    if n == 0:
        return 1 if k == 0 else 0
    return choose(n + k - 1, k)

def fixed_orders(counts):
    denominator = 1
    for count in counts:
        denominator *= factorial(count)
    return factorial(sum(counts)) // denominator

print(multiset_count(3, 2), fixed_orders([2, 2, 1]))
```

The output is `6 30`. Now verify the postcard answers using **enumeration**, the process of generating every possible result. A Python `set` keeps one copy of each value. A **tuple** is an ordered collection written with parentheses. Sorting two entries before making a tuple gives the same record for BA and AB. Repeated entries such as AA survive the sorting.

```python
ordered = set()
envelopes = set()
for first in "ABC":
    for second in "ABC":
        ordered.add((first, second))
        envelopes.add(tuple(sorted((first, second))))

rankings = {pair for pair in ordered if pair[0] != pair[1]}
groups = {tuple(sorted(pair)) for pair in rankings}

assert len(ordered) == 3**2 == 9
assert len(envelopes) == multiset_count(3, 2) == 6
assert len(rankings) == perm(3, 2) == 6
assert len(groups) == choose(3, 2) == 3
```

An `assert` statement stops the program if its condition is false. The lines with braces build sets by visiting each pair and optionally filtering it. Here the test `!=` keeps pairs with different entries. The counts 9, 6, 6 and 3 answer four different questions, even though the two middle numbers happen to match.

<!-- page -->

### 7.3 Simulate envelopes in NumPy

A **simulation** uses code to imitate repeated experiments. Choose each card independently, so the first choice leaves the options and chances on the second draw unchanged. Give A, B and C equal chances on both draws. The nine ordered paths then have equal chances. We will study this reasoning formally in Chapters 3 and 4.

Imagine 90,000 draws of pairs. Evenly spreading these trials across the nine paths gives $90{,}000/9=10{,}000$ per path as a prediction. AA has one path. AB, after we ignore order, has two paths, AB and BA. Its predicted count is $2\cdot10{,}000=20{,}000$.

```python
import numpy as np

rng = np.random.default_rng(2026)
draws = rng.integers(0, 3, size=(90_000, 2))
counts = np.zeros((3, 3), dtype=int)
for i, j in draws:
    counts[min(i, j), max(i, j)] += 1
assert counts.sum() == 90_000
print(counts)
```

A **seed**, here 2026, starts the random number generator reproducibly. The upper limit 3 is excluded, so the codes are 0, 1 and 2 for A, B and C. Each row contains two draws. The smaller code chooses a row of the count table, and the larger chooses a column. Adding one to that cell combines the two orders automatically.

| Envelope | Ordered paths | Predicted count | Observed count |
|:--|:--|--:|--:|
| AA | AA | 10,000 | 10,118 |
| AB | AB, BA | 20,000 | 19,968 |
| AC | AC, CA | 20,000 | 20,003 |
| BB | BB | 10,000 | 10,079 |
| BC | BC, CB | 20,000 | 19,853 |
| CC | CC | 10,000 | 9,979 |

These observed counts come from NumPy 2.3.5. Changing the seed may change the observations. The three mixed rows total $19{,}968+20{,}003+19{,}853=59{,}824$, close to the predicted 60,000.

> **Interpretation.** Picking an envelope directly from six equally likely designs would instead predict $90{,}000/6=15{,}000$ each. The two procedures have the same possible outcomes but give them different chances.

<!-- page -->

### 7.4 Compare with Python's standard library

The `math` module supplies exact integer functions. Its `perm` and `comb` correspond to $P(n,k)$ and $C(n,k)$. We will check every $n$ from 0 through 8 and every $k$ from 0 through $n+1$. That last value tests impossible selections.

```python
import math
import itertools as it

for n in range(9):
    assert factorial(n) == math.factorial(n)
    for k in range(n + 2):
        assert perm(n, k) == math.perm(n, k)
        assert choose(n, k) == math.comb(n, k)

print(math.comb(100, 50))
```

The last line prints $100891344545564193334812497256$. At a billion selections per second, even one year would cover only about $10^9\cdot 31{,}536{,}000$ selections. An exact count can be practical when a complete list is far too large.

For small cases, `itertools` produces the actual results one at a time. The name `it` is short for that module. The expression `sum(1 for ... )` counts one for each generated result without saving them all.

```python
def how_many(results):
    return sum(1 for result in results)

for n in range(5):
    pool = range(n)
    for k in range(5):
        assert how_many(it.product(pool, repeat=k)) == n**k
        assert how_many(it.permutations(pool, k)) == perm(n, k)
        assert how_many(it.combinations(pool, k)) == choose(n, k)
        bags = it.combinations_with_replacement(pool, k)
        assert how_many(bags) == multiset_count(n, k)
```

Read the four checks in order. The first generates every sequence with reuse. The second keeps ordered selections without reuse. The third generates subsets of the given size. The final check permits repeats while keeping a single sorted representative for each multiset.

**Cost check.** The loops test $5\cdot5=25$ pairs of sizes, with four counts per pair. They enumerate at most $4^4=256$ sequences in any one call. A counting loop still visits every result, even when it saves none of them. For large inputs, use the formula directly.

<!-- page -->

### 7.5 Verify all four worked examples

Scikit-learn's `ParameterGrid` accepts a list of **dictionaries**, Python records that associate a name with a value. Inside a grid dictionary, each value is a list of available options. The tool combines the options within a dictionary, then visits the next dictionary.

```python
from sklearn.model_selection import ParameterGrid

grid = [{"kernel": ["linear"]},
        {"kernel": ["rbf"], "gamma": [1, 10]}]
runs = list(ParameterGrid(grid))
assert len(runs) == 3
print(runs)
```

With scikit-learn 1.8.0 the result contains the linear record and the two RBF records from Example 1. The tool lists settings without training any model. Now check the other examples by enumeration.

```python
strings = set(it.permutations("LEVEL"))
assert len(strings) == fixed_orders([2, 2, 1]) == 30

# Images numbered 0, 1, 2 show the defect.
tests = list(it.combinations(range(10), 4))
defects = [sum(i < 3 for i in group) for group in tests]
assert len(tests) == 210
assert sum(r >= 1 for r in defects) == 175
assert sum(1 <= r <= 2 for r in defects) == 168

# Demonstrations 0 and 1 are long.
def valid_prompt(row):
    long = [i < 2 for i in row]
    adjacent = (long[0] and long[1]) or (long[1] and long[2])
    return any(long) and not adjacent

prompts = [p for p in it.permutations(range(6), 3)
           if valid_prompt(p)]
assert len(prompts) == 80
assert len({tuple(sorted(p)) for p in prompts}) == 16
print("All four worked examples agree.")
```

A comparison produces `True` or `False`. Summing these values counts true cases, just as Chapter 1 counted correct predictions. The function `any` asks whether at least one condition is true. For a three-position prompt, the only adjacent pairs to examine are positions 0 and 1, and positions 1 and 2 in Python.

<!-- page -->

## 8. Common mistakes and misinterpretations

### Counting a different object

**“I chose the items one by one, so order matters.”** Every shopping trip has a sequence of actions. The receipt might keep only quantities. Decide what someone could reconstruct from the final record. A training dataset stored as a group and a training schedule specifying the order of examples are different records.

**“All items with the same label are identical.”** A photo collection has three cat photos and two dog photos. Choosing one cat photo and one dog photo gives $3\cdot2=6$ pairs of files. All six have the same label counts. Decide whether the model sees actual images or just names of categories.

**“With replacement means something must repeat.”** With two slots and the letters A and B, the four allowed strings are AA, AB, BA and BB. If a repeat is required, only AA and BB qualify. With repetition allowed, strings with no repeat are still included.

### Taking a shortcut without checking it

**“The word ‘and’ always means multiply.”** The first item can be A or B and the second can be A, B or C, but suppose that AB is forbidden. The legal possibilities are AA, AC, BA, BB and BC. Add branch sizes $2+3=5$. The calculation $2\cdot3=6$ assumes all three endings work on both branches.

**“Dividing by $k!$ is safe if the answer is an integer.”** With two letters and two positions allowing repeats, $2^2/2!=2$ is an integer. The actual multisets are AA, AB and BB, giving three. The histories of AB come in two orders while AA and BB each have one.

**“Count all ways to satisfy each rule and add them.”** If an image can contain both a cat and a dog, adding the two tag counts counts a shared image twice. Subtract the overlap once or split the problem into disjoint cases.

### Trusting a program too quickly

**“The permutations tool recognizes identical copies.”** Python's `itertools.permutations` distinguishes input positions. On AAB it yields $3!=6$ rows, including repeated strings. A set leaves three distinct strings. For large inputs use the fixed-frequency formula to avoid generating duplicates.

**“Six possible outputs means each will occur one time in six.”** Inspect the generating process. Choosing two independent cards and sorting them produced twice as many paths for AB as for AA. Counting outcomes alone cannot tell us how frequently they will appear.

<!-- page -->

## 9. Exercises and full solutions

Before calculating, describe one outcome. Decide which swaps would change it.

### Easy

**1. Route a robot.** A robot enters a hall through one of three doors, then exits through one of five gates. Every gate is reachable from every door. Count the door–gate pairs.

**2. Light a badge.** Four lights run left to right. Each shows one of four colors. How many patterns allow repetition? How many use each color once?

**3. Skip the filters.** An editor offers five filters, each selectable once. Order is irrelevant. How many selections contain zero filters? How many contain six? Explain the difference.

### Medium

**4. Staff a booth.** Choose two of six volunteers. Count the possible teams. Count again if one person demonstrates a robot and the other answers questions.

**5. Shuffle a sign.** A camera reads the six letters of BANANA in a row. Count the distinct strings it could see after shuffling the letters.

**6. Cut a trailer.** An editor strings together either two or three of five distinct clips, with no repeats. Count the possible trailers, keeping track of playback order.

**7. Share computing time.** Divide six identical one-hour credits among four named labs. Each lab needs at least one credit. How many allocations are possible?

### Hard

**8. Pack a shelf.** Line up four distinct drones and three identical batteries. No two batteries may touch. Count the possible arrangements.

**9. Use exactly two colors.** Revisit the badge in Exercise 2. Count the patterns showing exactly two colors. Why would choosing two colors and allowing every pattern made from them overcount?

**10. Pair the reviewers.** Six distinct reviewers must form three pairs. Neither the order within a pair nor the order of the pairs matters. Ada and Ben cannot work together. Count the valid pairings and check your result a second way.

<!-- page -->

### Solutions 1–4

**1. Route a robot.** One outcome records the entrance door and the exit gate. Starting at door 1 gives five possible pairs. Doors 2 and 3 each give five more. Pairs from different doors are distinct even when they share a gate. Thus the total is

$$
5+5+5=3\times5=15.
$$

We count only the endpoints. Two paths inside the hall with the same door and gate give the same recorded outcome.

**2. Light a badge.** The four positions are distinct. Moving a red light from the left end to the right end can change the pattern. With repetition, a color remains available after every use. Each light has four options, giving

$$
4^4=4\times4\times4\times4=256.
$$

If each color appears once, the first light has four choices. The second has three unused colors, the third has two, and the last is forced. This gives $P(4,4)=4\times3\times2\times1=24$ patterns.

**3. Skip the filters.** The editor can leave all five filters off. This is one complete selection, the empty set. The formula agrees because $0!=1$.

$$
C(5,0)=\frac{5!}{0!\,5!}=\frac{5!}{1\cdot5!}=1.
$$

Selecting six distinct filters would require a sixth option. There is none, so the count is zero. The factorial formula requires $0\leq k\leq n$. Trying to insert $k=6$ and $n=5$ would produce the undefined factorial $(-1)!$.

**4. Staff a booth.** First imagine assigning the roles. Choose any of six demonstrators, then any of the remaining five volunteers to answer questions. This gives $P(6,2)=6\times5=30$ assignments. For a team without roles, each pair appears twice in that count because its members can swap jobs. Thus there are $C(6,2)=30/2=15$ teams and $30$ assignments with roles.

<!-- page -->

### Solutions 5–7

**5. Shuffle a sign.** BANANA has one B, three As and two Ns. Imagine numbering the copies of each letter in invisible ink. All six tiles can now be distinguished, so there are $6!=6\times5\times4\times3\times2\times1=720$ arrangements with numbers.

For any one visible string, the three A tiles can trade places in $3!=6$ ways. For each of those choices, the N tiles can trade places in $2!=2$ ways. The B has just one placement in that string. Each visible string therefore accounts for $6\times2\times1=12$ numbered arrangements. Divide to get

$$
\frac{6!}{3!\,2!\,1!}=\frac{720}{12}=60.
$$

**6. Cut a trailer.** A two-clip trailer has five choices for its opening and four for its ending. A three-clip trailer has the same first two choices and three unused clips for its final slot. Thus

$$
\begin{aligned}
P(5,2)&=5\times4=20,\\
P(5,3)&=5\times4\times3=60.
\end{aligned}
$$

No trailer can have both lengths. Add the counts for these disjoint cases to get $20+60=80$ trailers.

**7. Share computing time.** Give one credit to each lab first. That spends four credits and leaves $6-4=2$. Every valid allocation can be recovered by distributing these extras, since removing one credit per lab exactly reverses the first step.

We choose two recipient lab names from four, allowing repeats. The order of recipients makes no difference because the credits are identical. The combination count with repetition is

$$
\binom{4+2-1}{2}=\binom{5}{2}=\frac{5\times4}{2\times1}=10.
$$

Check by cases. Both extras can go to one lab in four ways. Otherwise two different labs each receive one, giving $C(4,2)=4\times3/2=6$ ways. The total is $4+6=10$.

<!-- page -->

### Solutions 8–10

**8. Pack a shelf.** Place the drones first in $4!=24$ possible orders. Each order has five gaps, including both ends. For drones named $D_1$ through $D_4$, the boxes show the gaps in one order.

$$
\Box\ D_1\ \Box\ D_2\ \Box\ D_3\ \Box\ D_4\ \Box
$$

Each gap holds at most one battery. Choose three gaps. Equivalently, choose which two stay empty. That gives $C(5,3)=C(5,2)=5\times4/2=10$ choices. The batteries are identical, so this finishes the arrangement. Removing the batteries recovers the drone order, and their former positions tell us exactly which gaps we used. The count is $24\times10=240$.

**9. Use exactly two colors.** Choose an unordered pair of colors in $C(4,2)=4\times3/2=6$ ways. For each pair, the four lights give $2^4=16$ patterns. Two use only one color. For example, all red appears with each of the three pairs containing red. Such patterns are invalid and appear repeatedly. Remove both single-color patterns from each pair's count.

$$
6(16-2)=6\times14=84.
$$

Every remaining pattern reveals its unique pair of colors, so none appears twice.

**10. Pair the reviewers.** Arrange six people in a line in $6!=720$ ways and pair neighbors in positions 1–2, 3–4 and 5–6. Each pairing appears $2^3=8$ ways from swapping partners and $3!=6$ ways from ordering the pairs, giving $720/(8\times6)=15$ pairings.

If Ada pairs with Ben, four people remain. For example, call the remaining people C, D, E and F. C can work with D, E or F. In each case the last two must pair. This gives three pairings, with no duplicates because C has a different partner each time. Subtract these three forbidden pairings to get $15-3=12$.

**Direct check.** Ada has four allowed partners. For each choice, Ben has three remaining partners. The last two pair automatically. Each pairing determines both choices, so the count is $4\times3=12$. We do not divide again because choosing Ada’s partner first and Ben’s second fixes the order of our decisions.

<!-- page -->

## 10. One-page summary and mini project

### Quick reference · What counts as one result?

State what is recorded. Swap two different items and ask whether the result changes. Then ask whether the same item can be used twice. Let $n$ be the number of available types or distinct items and $k$ the number of slots or selections.

| Order matters? | Reuse allowed? | Count | Example |
|:--|:--|:--|:--|
| Yes | Yes | $n^k$ | Sequence of symbols |
| Yes | No | $P(n,k)=n!/(n-k)!$ | Ranked documents |
| No | No | $C(n,k)=\binom nk=P(n,k)/k!$ | Test set |
| No | Yes | $\binom{n+k-1}{k}$ | Counts by type |

These formulas assume no other restrictions. The two no-reuse formulas require $0\leq k\leq n$. When $k>n$ and reuse is forbidden, the count is zero. The last row assumes $n\geq1$ and enough copies of each type.

### Build or simplify a count

- **Add** disjoint cases that together cover every valid result. For two overlapping lists, add their sizes and subtract their shared count once.
- **Multiply** when every branch gives the stated number of next choices. Check that a completed path identifies a unique recorded outcome.
- **Divide** by the number of histories per outcome only when that number is constant.
- **Subtract** unwanted results from the unrestricted total. Count each unwanted result once.

### Keep these identities close

For $n\geq1$, $n!=n(n-1)\cdots1$. There is one empty arrangement, so $0!=1$. Choosing zero items gives one result. Choosing from no items gives zero results whenever a positive number is requested.

$$
\binom nk=\binom n{n-k},\qquad
\sum_{k=0}^n\binom nk=2^n.
$$

If $x_1,\ldots,x_n$ are **fixed** counts adding to $k$, the number of visible sequences is $k!/(x_1!\cdots x_n!)$. Stars and bars instead counts all possible lists of nonnegative counts with that total.

> **Quick check.** Two slots, three items. With reuse there are 9 ordered results and 6 multisets. Without reuse there are 6 rankings and 3 groups. Write them out if a formula feels uncertain.

<!-- page -->

### Mini project · Audit a search ranking rule

The search engine has eight distinct documents. Three are official guides and five are community articles. Display three different documents. The team is comparing two policies.

- **Policy A.** At least one displayed document must be an official guide.
- **Policy B.** The first displayed document must be an official guide. Either type may occupy the other two positions.

The designer checks every legal **ranking**. The reviewer checks every distinct **group** that can appear in at least one legal order. Both need to know how much work to schedule.

**1. Predict the workload.** Start from 336 unrestricted screens and 56 unrestricted groups. For A, subtract screens and groups made entirely of community articles. For B, start by picking an eligible first document. Decide whether changing from A to B changes which groups need review.

**2. Verify with enumeration.** Use the `itertools` import from Section 7. Here `G1` to `G3` name the guides, and `C1` to `C5` name community articles. The test `item in guides` checks membership.

```python
guides = ("G1", "G2", "G3")
community = ("C1", "C2", "C3", "C4", "C5")
screens = list(it.permutations(guides + community, 3))
policy_a = [s for s in screens if any(d in guides for d in s)]
policy_b = [s for s in screens if s[0] in guides]

def review_groups(rows):
    return {tuple(sorted(s)) for s in rows}

for name, rows in [("All", screens), ("A", policy_a),
                   ("B", policy_b)]:
    print(name, len(rows), len(review_groups(rows)))
```

**3. Explain the difference.** For a fixed group containing one, two or three guides, count the valid orders under B. Explain why a reviewer cannot safely estimate the number of groups by dividing the screen count by six.

**4. Recommend a schedule.** A screen check takes 30 seconds. A group check takes 2 minutes. Assume no setup cost. One person-minute is one minute of one person’s work. Add the two people’s working time. Compute the total person-minutes for each policy. Report the saving and one aspect of search quality that these counts leave unanswered.

<!-- page -->

### Mini project · Reference analysis

**Policy A.** Exclude the $P(5,3)=5\cdot4\cdot3=60$ all-community rankings. That leaves $336-60=276$ screens. Exclude the $C(5,3)=60/6=10$ all-community groups. That leaves $56-10=46$ groups.

**Policy B.** Choose one of three guides first. Seven documents remain for the second position and six for the third, giving $3\cdot7\cdot6=126$ screens. Any group with a guide can put a guide first. Both policies therefore allow the same 46 groups.

![For each guide count, the bars compare legal rankings. Requiring a guide first removes many orders but preserves every group allowed by A.](figures/ch02-project.png)

**Why the division fails.** For a group with $r$ guides, B gives $r$ choices for the top position and $2!=2$ ways to fill the rest. The group contributes $2r$ screens.

| Guides $r$ | Groups | A screens | B screens |
|--:|:--|--:|--:|
| 1 | $C(3,1)C(5,2)=3\cdot10=30$ | $30\cdot6=180$ | $30\cdot2=60$ |
| 2 | $C(3,2)C(5,1)=3\cdot5=15$ | $15\cdot6=90$ | $15\cdot4=60$ |
| 3 | $C(3,3)C(5,0)=1\cdot1=1$ | $1\cdot6=6$ | $1\cdot6=6$ |
| Total | 46 | 276 | 126 |

**Check the schedule in Python.** Equality of the two sets below verifies the actual membership of the groups as well as their count.

```python
def minutes(rows):
    return 0.5 * len(rows) + 2 * len(review_groups(rows))

assert review_groups(policy_a) == review_groups(policy_b)
assert (len(policy_a), len(policy_b)) == (276, 126)
assert len(review_groups(policy_a)) == 46
assert minutes(policy_a) - minutes(policy_b) == 75
```

**Recommendation.** At $30/60=0.5$ minutes per screen, A needs $276\cdot0.5+46\cdot2=138+92=230$ person-minutes. B needs $126\cdot0.5+46\cdot2=63+92=155$. Budget 75 fewer person-minutes for B and keep the same reviewer schedule. Whether users find a helpful answer faster still needs a separate test.
