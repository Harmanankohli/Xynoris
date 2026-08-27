---
title: "Probability Puzzles"
tags:
  - math-foundations
  - probability
  - interview-puzzles
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Probability Puzzles

Classic probability puzzles show up in ML interviews because they test whether you genuinely understand probability or just memorized formulas. Each solution below walks through the reasoning step by step — understanding the *why* matters more than the answer.

---

## Easy

### 1. Birthday Problem

**Problem:** In a room of 23 people, what is the probability that at least two people share a birthday?

??? note "Solution"
    Compute the complement — the probability of no shared birthdays. Start with person 1 (any birthday works), then each subsequent person must avoid all previously taken dates:

    $$P(\text{no match}) = \frac{365}{365} \cdot \frac{364}{365} \cdot \frac{363}{365} \cdots \frac{343}{365} = \frac{365!}{343! \cdot 365^{23}} \approx 0.4927$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the birthday problem, multiply the chance that each new person avoids all earlier birthdays. The product shrinks quickly, so a shared birthday becomes likely with a surprisingly small group.


    The complement gives the probability of at least one match:

    $$P(\text{at least one match}) = 1 - 0.4927 \approx 0.5073$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the birthday problem, multiply the chance that each new person avoids all earlier birthdays. The product shrinks quickly, so a shared birthday becomes likely with a surprisingly small group.


    The probability exceeds 50% with just 23 people — surprisingly low because we are counting *any* pair, not a specific birthday. With 70 people, the probability is 99.9%.

    **Generalization:** For $n$ people and $d$ possible birthdays:

    $$P(\text{no match}) = \prod_{i=0}^{n-1} \frac{d - i}{d} = \frac{d!}{(d-n)! \cdot d^n}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the birthday problem, multiply the chance that each new person avoids all earlier birthdays. The product shrinks quickly, so a shared birthday becomes likely with a surprisingly small group.


    For $n \approx 1.2\sqrt{d}$, the probability of a match is roughly 50%.

---

### 2. Monty Hall Problem

**Problem:** You are on a game show. There are 3 doors. Behind one door is a car; behind the other two are goats. You pick door 1. The host, who knows what is behind each door, opens door 3 to reveal a goat. Should you switch to door 2?

??? note "Solution"
    **Yes, you should switch.** Switching gives you a 2/3 chance of winning.

    **Intuition:** When you first picked door 1, you had a 1/3 chance of being right. The host's action does not change your initial probability — it is still 1/3. Since the car must be behind one of the three doors, and door 3 is now revealed to have a goat, the remaining 2/3 probability concentrates on door 2.

    **Formal analysis using Bayes' theorem:**

    Let $C_i$ = car is behind door $i$, $H_3$ = host opens door 3. The prior probabilities are equal for each door:

    $$P(C_1) = P(C_2) = P(C_3) = \frac{1}{3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Monty Hall, the host opening a goat door is new information, but your first pick still only had a one-in-three chance. Bayes' theorem shows the leftover chance moves to the unopened door you did not choose.


    If you picked door 1 and the car is behind door 1 ($C_1$), the host can open either door 2 or 3: $P(H_3 \mid C_1) = 1/2$.

    If the car is behind door 2 ($C_2$), the host *must* open door 3: $P(H_3 \mid C_2) = 1$.

    If the car is behind door 3 ($C_3$), the host *cannot* open door 3: $P(H_3 \mid C_3) = 0$.

    Applying Bayes' theorem: the posterior probability that your initial pick was right stays at 1/3:

    $$P(C_1 \mid H_3) = \frac{P(H_3 \mid C_1) P(C_1)}{P(H_3)} = \frac{\frac{1}{2} \cdot \frac{1}{3}}{\frac{1}{2}} = \frac{1}{3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Monty Hall, the host opening a goat door is new information, but your first pick still only had a one-in-three chance. Bayes' theorem shows the leftover chance moves to the unopened door you did not choose.


    The posterior probability that the car is behind door 2 is 2/3:

    $$P(C_2 \mid H_3) = \frac{P(H_3 \mid C_2) P(C_2)}{P(H_3)} = \frac{1 \cdot \frac{1}{3}}{\frac{1}{2}} = \frac{2}{3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Monty Hall, the host opening a goat door is new information, but your first pick still only had a one-in-three chance. Bayes' theorem shows the leftover chance moves to the unopened door you did not choose.


    Switching doubles your probability of winning.

---

### 3. Two Children Problem

**Problem:** A family has two children. You know at least one is a boy. What is the probability that both are boys?

??? note "Solution"
    The sample space for two children is: {BB, BG, GB, GG}, each with probability 1/4.

    Given that at least one is a boy, we eliminate GG. The remaining outcomes are {BB, BG, GB}. Only one of the three equally likely cases has both boys:

    $$P(\text{both boys} \mid \text{at least one boy}) = \frac{P(\text{BB})}{P(\text{BB or BG or GB})} = \frac{1/4}{3/4} = \frac{1}{3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the two children problem, the condition removes only the no-boy case from the four possible families. That leaves three equally likely cases, and only one has two boys.


    **Common mistake:** People intuitively say 1/2, reasoning "the other child is either a boy or a girl." This is wrong because it ignores the ordering. The three equally likely outcomes (BB, BG, GB) are not "one is a boy and the other is X" — they are ordered pairs.

    **Variation:** If you know the *older* child is a boy, the answer is 1/2. The sample space reduces to {BB, BG} (the older child is fixed as B, and the younger can be B or G).

---

### 4. Fair Coin from Biased Coin

**Problem:** You have a biased coin that lands heads with probability $p$ (unknown). How can you simulate a fair coin flip?

??? note "Solution"
    Flip the coin twice. Define the outcomes:

    - HT → call it "heads" (probability: $p(1-p)$)
    - TH → call it "tails" (probability: $(1-p)p$)
    - HH → discard and repeat (probability: $p^2$)
    - TT → discard and repeat (probability: $(1-p)^2$)

    Since $P(\text{HT}) = p(1-p) = P(\text{TH})$, the two retained outcomes are equally likely, regardless of $p$.

    The expected number of flips is:

    $$E[\text{flips}] = \frac{2}{1 - p^2 - (1-p)^2} = \frac{2}{2p(1-p)} = \frac{1}{p(1-p)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the biased coin trick, only mixed pairs count because heads-then-tails and tails-then-heads have the same chance. The formula divides two flips by the chance that a pair is usable, giving the average number of flips needed.


    This is maximized when $p$ is close to 0 or 1 (worst case: $p = 0.99$ gives ~101 flips on average). For $p = 0.5$, it takes 4 flips on average.

    **This is the von Neumann trick.** It works because pairs of flips with different outcomes are equally likely, even for biased coins.

---

### 5. Expected Dice Rolls Until 6

**Problem:** You roll a fair six-sided die repeatedly until you get a 6. What is the expected number of rolls?

??? note "Solution"
    Let $E$ be the expected number of rolls. On each roll:

    - With probability 1/6, you roll a 6 and stop (1 roll).
    - With probability 5/6, you do not roll a 6, and you are back to the same situation (1 roll + $E$ more).

    $$E = \frac{1}{6}(1) + \frac{5}{6}(1 + E)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For rolling until a six, each roll either finishes the game or sends you back to the same situation after spending one roll. Solving that self-reference shows the average wait is six rolls.


    Expand and simplify:

    $$E = \frac{1}{6} + \frac{5}{6} + \frac{5}{6}E$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For rolling until a six, each roll either finishes the game or sends you back to the same situation after spending one roll. Solving that self-reference shows the average wait is six rolls.


    Consolidate the $E$ terms:

    $$E - \frac{5}{6}E = 1$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For rolling until a six, each roll either finishes the game or sends you back to the same situation after spending one roll. Solving that self-reference shows the average wait is six rolls.


    Solve for $E$:

    $$\frac{1}{6}E = 1 \implies E = 6$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For rolling until a six, each roll either finishes the game or sends you back to the same situation after spending one roll. Solving that self-reference shows the average wait is six rolls.


    **Generalization:** For a Bernoulli trial with success probability $p$, the expected number of trials until the first success is $E = 1/p$. This is the geometric distribution.

---

### 6. Expected Dice Rolls Until Two 6s in a Row

**Problem:** You roll a fair six-sided die repeatedly. What is the expected number of rolls until you get two 6s in a row?

??? note "Solution"
    Let $E_0$ = expected rolls from the start (no recent 6), $E_1$ = expected rolls given the last roll was a 6.

    From state 0 (no recent 6):
    - Roll a 6 (prob 1/6): move to state 1, cost = 1
    - Roll non-6 (prob 5/6): stay in state 0, cost = 1

    $$E_0 = \frac{1}{6}(1 + E_1) + \frac{5}{6}(1 + E_0)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For two sixes in a row, the formula tracks whether you currently have no progress or one recent six. A failed second roll wipes out that progress, which is why the expected wait is much longer than six rolls.


    From state 1 (last roll was 6):
    - Roll a 6 (prob 1/6): done, cost = 1
    - Roll non-6 (prob 5/6): back to state 0, cost = 1

    $$E_1 = \frac{1}{6}(1) + \frac{5}{6}(1 + E_0)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For two sixes in a row, the formula tracks whether you currently have no progress or one recent six. A failed second roll wipes out that progress, which is why the expected wait is much longer than six rolls.


    Solving: $E_1 = 1 + \frac{5}{6}E_0$ and $E_0 = 1 + \frac{1}{6}E_1 + \frac{5}{6}E_0$.

    Substitute $E_1$ into $E_0$:

    $$\frac{1}{6}E_0 = 1 + \frac{1}{6}E_1 \implies E_0 = 6 + E_1 = 6 + 1 + \frac{5}{6}E_0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For two sixes in a row, the formula tracks whether you currently have no progress or one recent six. A failed second roll wipes out that progress, which is why the expected wait is much longer than six rolls.


    Isolate $E_0$:

    $$\frac{1}{6}E_0 = 7 \implies E_0 = 42$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For two sixes in a row, the formula tracks whether you currently have no progress or one recent six. A failed second roll wipes out that progress, which is why the expected wait is much longer than six rolls.


    The expected number of rolls is **42**.

---

## Medium

### 7. Expected Coin Flips: HH vs HT

**Problem:** You flip a fair coin repeatedly. What is the expected number of flips to get HH? What about HT? Are they the same?

??? note "Solution"
    **HT: Expected flips = 4**

    Let $E_0$ = expected flips from start, $E_H$ = expected flips given last flip was H.

    From start: $E_0 = 1 + \frac{1}{2}E_H + \frac{1}{2}E_0 \implies \frac{1}{2}E_0 = 1 + \frac{1}{2}E_H$

    From H: $E_H = \frac{1}{2}(1) + \frac{1}{2}(1 + E_H) = 1 + \frac{1}{2}E_H \implies \frac{1}{2}E_H = 1 \implies E_H = 2$

    $$E_0 = 2 + E_H = 2 + 2 = 4$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For coin-flip patterns, the formula tracks how much useful progress the last flip gives you. A failed attempt at HH loses the saved H, while a failed attempt at HT can still leave a helpful H behind.


    **HH: Expected flips = 6**

    From start: $E_0 = 1 + \frac{1}{2}E_H + \frac{1}{2}E_0$

    From H: $E_H = \frac{1}{2}(1) + \frac{1}{2}(1 + E_0) = 1 + \frac{1}{2}E_0$

    (If we get H, we are done. If we get T, we go back to start — not back to state H!)

    $$\frac{1}{2}E_0 = 1 + \frac{1}{2}(1 + \frac{1}{2}E_0) = 1 + \frac{1}{2} + \frac{1}{4}E_0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For coin-flip patterns, the formula tracks how much useful progress the last flip gives you. A failed attempt at HH loses the saved H, while a failed attempt at HT can still leave a helpful H behind.


    Simplify to isolate $E_0$:

    $$\frac{1}{4}E_0 = \frac{3}{2} \implies E_0 = 6$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For coin-flip patterns, the formula tracks how much useful progress the last flip gives you. A failed attempt at HH loses the saved H, while a failed attempt at HT can still leave a helpful H behind.


    **They are NOT the same.** HH takes 6 flips on average; HT takes 4. The intuition: when searching for HH and you fail (get HT), you lose your progress and start over. When searching for HT and you fail (get HH), the last H is still useful — you only need one more flip.

---

### 8. Stick-Breaking Triangle

**Problem:** You break a stick of length 1 at two random points (uniformly chosen). What is the probability that the three pieces can form a triangle?

??? note "Solution"
    Let the two break points be $x$ and $y$ where $0 < x < y < 1$. The three pieces have lengths $x$, $y - x$, and $1 - y$.

    For a triangle, all three sides must satisfy the triangle inequality: each side must be less than the sum of the other two. This is equivalent to requiring that no single piece is longer than 1/2.

    - $x < 1/2$
    - $y - x < 1/2 \implies y < x + 1/2$
    - $1 - y < 1/2 \implies y > 1/2$

    The sample space is the triangle $\{(x, y) : 0 < x < y < 1\}$ with area 1/2.

    The favorable region is bounded by: $x < 1/2$, $y > 1/2$, $y < x + 1/2$.

    This is a triangle with vertices at $(0, 1/2)$, $(1/2, 1/2)$, $(1/2, 1)$, with area $1/8$.

    $$P(\text{triangle}) = \frac{1/8}{1/2} = \frac{1}{4}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the broken stick, every pair of cut points is a point in a triangle-shaped sample space. The probability is just the area where no piece is longer than half the stick divided by the total area.


    The probability is **1/4**.

---

### 9. German Tank Problem

**Problem:** During WWII, the Allies wanted to estimate the total number of German tanks $N$ from captured serial numbers. If you capture $k$ tanks with maximum serial number $m$, what is the best estimate of $N$?

??? note "Solution"
    **Maximum likelihood estimate (MLE):** $\hat{N}_{MLE} = m$. This is biased low — the maximum observed serial number is always $\leq N$.

    **Unbiased estimate:** Using the German tank formula:

    $$\hat{N} = m + \frac{m - k}{k} = m\left(1 + \frac{1}{k}\right) - 1$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the German tank problem, the largest captured serial number is probably below the real total. The formula adds a correction for the expected unseen gap above the largest sample.


    **Derivation:** The expected value of the maximum of $k$ samples from $\{1, 2, \ldots, N\}$ is:

    $$E[M] = \frac{k(N+1)}{k+1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the German tank problem, the largest captured serial number is probably below the real total. The formula adds a correction for the expected unseen gap above the largest sample.


    Solving for $N$ gives an unbiased estimator — it corrects for the gap between the observed maximum and the true total:

    $$\hat{N} = \frac{m(k+1)}{k} - 1 = m + \frac{m}{k} - 1$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the German tank problem, the largest captured serial number is probably below the real total. The formula adds a correction for the expected unseen gap above the largest sample.


    **Example:** You capture 5 tanks with serial numbers {3, 14, 42, 57, 98}. The maximum $m = 98$, $k = 5$.

    - MLE: $\hat{N} = 98$
    - Unbiased: $\hat{N} = 98 + \frac{98 - 5}{5} = 98 + 18.6 = 116.6 \approx 117$

    The unbiased estimate was remarkably accurate — post-war records showed the Germans produced about 1,250 tanks per month, and the statistical estimates from captured serial numbers were far more accurate than the intelligence-based estimates (which were 2–3x too high).

---

### 10. Bayes' Medical Test

**Problem:** A disease affects 1% of the population. A test for the disease has 95% sensitivity (true positive rate) and 95% specificity (true negative rate). You test positive. What is the probability you actually have the disease?

??? note "Solution"
    Let $D$ = has disease, $T^+$ = tests positive.

    - $P(D) = 0.01$ (prevalence)
    - $P(T^+ \mid D) = 0.95$ (sensitivity)
    - $P(T^- \mid \neg D) = 0.95$ (specificity), so $P(T^+ \mid \neg D) = 0.05$

    By Bayes' theorem:

    $$P(D \mid T^+) = \frac{P(T^+ \mid D) P(D)}{P(T^+)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the medical test, Bayes' theorem compares true positives against false positives. Even an accurate test can produce many false alarms when the disease is rare.


    Compute the denominator — the total probability of a positive test — by considering both disease and healthy cases:

    $$P(T^+) = P(T^+ \mid D)P(D) + P(T^+ \mid \neg D)P(\neg D) = 0.95 \times 0.01 + 0.05 \times 0.99 = 0.0095 + 0.0495 = 0.059$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the medical test, Bayes' theorem compares true positives against false positives. Even an accurate test can produce many false alarms when the disease is rare.


    Now compute the posterior:

    $$P(D \mid T^+) = \frac{0.0095}{0.059} \approx 0.161$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the medical test, Bayes' theorem compares true positives against false positives. Even an accurate test can produce many false alarms when the disease is rare.


    **The probability of having the disease given a positive test is only ~16%.** This is counterintuitive but correct — the low prevalence means most positive results are false positives.

    **Intuition:** Out of 10,000 people: 100 have the disease (95 test positive, 5 miss). 9,900 do not have the disease (495 test positive falsely, 9,405 correctly negative). Of the 590 positive tests, only 95 actually have the disease: $95/590 \approx 16\%$.

---

### 11. Coin Flip Game

**Problem:** Alice and Bob take turns flipping a fair coin. Alice goes first. The first person to flip heads wins. What is the probability Alice wins?

??? note "Solution"
    Let $p$ = probability Alice wins.

    Alice wins if:
    - She flips H on her first turn (prob 1/2), OR
    - She flips T and Bob flips T (prob 1/4), and then the game restarts with Alice's turn.

    $$p = \frac{1}{2} + \frac{1}{4}p$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the coin-flip game, Alice can win right away or both players can miss and restart the same game. That restart is why the equation includes Alice's winning chance on both sides.


    Solving for $p$:

    $$\frac{3}{4}p = \frac{1}{2} \implies p = \frac{2}{3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the coin-flip game, Alice can win right away or both players can miss and restart the same game. That restart is why the equation includes Alice's winning chance on both sides.


    Alice wins with probability **2/3**. Bob wins with probability 1/3.

    **Alternative approach:** The probability Alice wins on her $k$-th turn is $(1/2)^{2k-1}$ (both miss $k-1$ times, then Alice gets heads). Summing the infinite series:

    $$p = \sum_{k=1}^{\infty} \left(\frac{1}{2}\right)^{2k-1} = \frac{1/2}{1 - 1/4} = \frac{2}{3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the coin-flip game, Alice can win right away or both players can miss and restart the same game. That restart is why the equation includes Alice's winning chance on both sides.


---

### 12. Card Expected Value

**Problem:** You draw cards from a standard 52-card deck without replacement. You win $1 for each card drawn. You stop when you draw a red card (hearts or diamonds). What is your expected winnings?

??? note "Solution"
    Let $X$ be the number of black cards drawn before the first red card.

    The deck has 26 red and 26 black cards.

    $$E[X] = \frac{26 \cdot 26}{52} = \frac{26}{2} = 13$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the card game, the expected value comes from how soon the first red card appears in a shuffled deck. Because many red cards are available, the first red usually arrives early, so the expected winnings stay under one dollar.


    Wait — this is the expected number of black cards in a sample drawn until the first red card. More precisely:

    $$E[X] = \sum_{k=0}^{26} k \cdot P(X = k) = \frac{n_B}{n_R + 1} = \frac{26}{27}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the card game, the expected value comes from how soon the first red card appears in a shuffled deck. Because many red cards are available, the first red usually arrives early, so the expected winnings stay under one dollar.


    Actually, by symmetry: the expected position of the first red card in a shuffled deck is $\frac{53}{27} \approx 1.96$ (the expected minimum of 26 uniform draws from 52 positions). Before it, we have $\frac{53}{27} - 1 = \frac{26}{27}$ black cards.

    Expected winnings = $E[X] = \frac{26}{27} \approx 0.96$.

---

## Hard

### 13. Reservoir Sampling

**Problem:** You see a stream of $n$ items (you do not know $n$ in advance). How do you sample one item uniformly at random, using $O(1)$ memory?

??? note "Solution"
    **Algorithm:**

    1. Initialize: keep the first item with probability 1.
    2. For the $k$-th item ($k = 2, 3, \ldots$): replace the kept item with probability $1/k$.

    ```python
    import random

    def reservoir_sample(stream):
        """Sample one item uniformly from a stream of unknown length."""
        selected = None
        for k, item in enumerate(stream, 1):
            if random.random() < 1 / k:
                selected = item
        return selected
    ```

    **Proof of correctness by induction:**

    After seeing $k$ items, the probability that any specific item $i$ (where $i \leq k$) is currently selected is $1/k$.

    Base case: After 1 item, $P(\text{item 1 selected}) = 1 = 1/1$. ✓

    Inductive step: Assume after $k-1$ items, each has probability $1/(k-1)$ of being selected. For item $k$:

    $$P(\text{item } k \text{ selected}) = \frac{1}{k}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For reservoir sampling, the new item gets a fair one-in-k chance, and older items survive with exactly the remaining chance. That balance keeps every item equally likely after each step.


    For item $i < k$, it remains selected only if the new item doesn't replace it.

    $$P(\text{item } i \text{ selected after } k) = P(\text{not replaced by } k) \cdot P(\text{was selected before})$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For reservoir sampling, the new item gets a fair one-in-k chance, and older items survive with exactly the remaining chance. That balance keeps every item equally likely after each step.


    Simplifying the probability gives the inductive result.

    $$= \left(1 - \frac{1}{k}\right) \cdot \frac{1}{k-1} = \frac{k-1}{k} \cdot \frac{1}{k-1} = \frac{1}{k}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For reservoir sampling, the new item gets a fair one-in-k chance, and older items survive with exactly the remaining chance. That balance keeps every item equally likely after each step.


    Every item has equal probability $1/k$ of being selected. ✓

---

### 14. Random Permutation Proof

**Problem:** Prove that the Fisher-Yates shuffle produces a uniformly random permutation.

??? note "Solution"
    **Algorithm (Fisher-Yates):** For $i = n-1, n-2, \ldots, 1$: swap element $i$ with a random element at index $j \in \{0, 1, \ldots, i\}$.

    **Proof:** There are $n!$ possible permutations. We need to show each has probability $1/n!$.

    Consider any specific permutation $\pi = (\pi_1, \pi_2, \ldots, \pi_n)$. The probability that the algorithm produces $\pi$ is:

    - Element at position $n-1$ is swapped with any of $n$ positions: probability $1/n$ that it ends up at the correct position.
    - Given the above, element at position $n-2$ is swapped with any of $n-1$ remaining positions: probability $1/(n-1)$.
    - ...
    - Element at position 0 has probability 1 (it is whatever remains).

    The total probability for any specific permutation multiplies across all positions:

    $$P(\pi) = \frac{1}{n} \cdot \frac{1}{n-1} \cdot \frac{1}{n-2} \cdots \frac{1}{1} = \frac{1}{n!}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Fisher-Yates, each position chooses uniformly from the items that remain. Multiplying those choices gives the same chance for every possible ordering.


    Every permutation has equal probability. ✓

---

### 15. Expected Max of Uniform Variables

**Problem:** What is the expected value of the maximum of $n$ independent $\text{Uniform}(0, 1)$ random variables?

??? note "Solution"
    Let $X_1, \ldots, X_n \sim \text{Uniform}(0, 1)$ and $M = \max(X_1, \ldots, X_n)$.

    The CDF of $M$ is simply the probability that all $n$ variables fall below a threshold:

    $$P(M \leq x) = P(X_1 \leq x, \ldots, X_n \leq x) = x^n \quad \text{for } x \in [0, 1]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the maximum of uniform samples, all values must fall below x for the maximum to be below x. More samples make that harder for small x, so the maximum gets pushed closer to one.


    The PDF is $f_M(x) = nx^{n-1}$. The expected value integrates the PDF weighted by $x$:

    $$E[M] = \int_0^1 x \cdot nx^{n-1} \, dx = n \int_0^1 x^n \, dx = \frac{n}{n+1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the maximum of uniform samples, all values must fall below x for the maximum to be below x. More samples make that harder for small x, so the maximum gets pushed closer to one.


    For $n = 2$: $E[M] = 2/3$. For $n = 10$: $E[M] = 10/11 \approx 0.909$. With more samples, the maximum creeps closer to 1.

    **Generalization:** The $k$-th order statistic of $n$ uniform variables has expected value $k/(n+1)$.

---

### 16. Coupon Collector Problem

**Problem:** There are $n$ distinct coupons. Each time you collect a coupon, it is equally likely to be any of the $n$ types. How many coupons must you collect in expectation to get all $n$ types?

??? note "Solution"
    Let $T$ = total coupons needed, $T_k$ = coupons needed to go from $k-1$ distinct types to $k$ distinct types.

    When you have $k-1$ types, the probability of getting a new type is $\frac{n - (k-1)}{n} = \frac{n-k+1}{n}$.

    $T_k$ follows a geometric distribution with success probability $p_k = \frac{n-k+1}{n}$.

    $$E[T_k] = \frac{1}{p_k} = \frac{n}{n-k+1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For coupon collection, each missing coupon becomes harder to find as your collection fills up. The formula adds the average wait for each new coupon type.


    The total expected coupons sums over all stages from 0 to $n$ types:

    $$E[T] = \sum_{k=1}^{n} E[T_k] = \sum_{k=1}^{n} \frac{n}{n-k+1} = n \sum_{j=1}^{n} \frac{1}{j} = n H_n$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For coupon collection, each missing coupon becomes harder to find as your collection fills up. The formula adds the average wait for each new coupon type.


    where $H_n = \sum_{j=1}^n 1/j$ is the $n$-th harmonic number, $H_n \approx \ln n + \gamma$ ($\gamma \approx 0.5772$).

    For $n = 10$: $E[T] = 10 \times H_{10} = 10 \times 2.929 = 29.29$ coupons.

    For $n = 365$ (collecting all birthdays): $E[T] = 365 \times H_{365} \approx 2365$ coupons.

---

### 17. Variance of Geometric Distribution

**Problem:** Find the variance of the geometric distribution (number of trials until first success, with success probability $p$).

??? note "Solution"
    Let $X$ be the number of trials until the first success.

    We know $E[X] = 1/p$. To find $\text{Var}(X) = E[X^2] - (E[X])^2$, we compute $E[X^2]$.

    Using the identity $E[X^2] = E[X(X-1)] + E[X]$:

    $$E[X(X-1)] = \sum_{k=1}^{\infty} k(k-1) p(1-p)^{k-1}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the geometric distribution, the variance measures how spread out the waiting time is before the first success. Rare successes create both a larger average wait and a much wider range of possible waits.


    Let $q = 1-p$. The sum $\sum_{k=2}^{\infty} k(k-1) q^{k-1}$ is the second derivative of $\sum_{k=0}^{\infty} q^k = 1/(1-q)$:

    $$\frac{d^2}{dq^2} \frac{1}{1-q} = \frac{2}{(1-q)^3}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the geometric distribution, the variance measures how spread out the waiting time is before the first success. Rare successes create both a larger average wait and a much wider range of possible waits.


    So $\sum_{k=2}^{\infty} k(k-1) q^{k-1} = \frac{2}{(1-q)^3} = \frac{2}{p^3}$.

    $$E[X(X-1)] = p \cdot \frac{2}{p^3} = \frac{2}{p^2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the geometric distribution, the variance measures how spread out the waiting time is before the first success. Rare successes create both a larger average wait and a much wider range of possible waits.


    Now recover $E[X^2]$ and compute the variance:

    $$E[X^2] = \frac{2}{p^2} + \frac{1}{p}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the geometric distribution, the variance measures how spread out the waiting time is before the first success. Rare successes create both a larger average wait and a much wider range of possible waits.


    Subtract the squared mean:

    $$\text{Var}(X) = \frac{2}{p^2} + \frac{1}{p} - \frac{1}{p^2} = \frac{1-p}{p^2} = \frac{q}{p^2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the geometric distribution, the variance measures how spread out the waiting time is before the first success. Rare successes create both a larger average wait and a much wider range of possible waits.


    For a fair coin ($p = 1/2$): $\text{Var}(X) = 2$, $E[X] = 2$.

---

### 18. Secret Santa Collision

**Problem:** In a Secret Santa with $n$ people, each person is randomly assigned another person to give a gift to. What is the expected number of people who are assigned to themselves?

??? note "Solution"
    This is a random permutation of $n$ elements. A person assigned to themselves is a **fixed point** of the permutation.

    Let $X_i = 1$ if person $i$ is assigned to themselves, $0$ otherwise. The probability that any specific person is self-assigned is:

    $$P(X_i = 1) = \frac{1}{n}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Secret Santa, any one person has one chance out of n to draw themselves. Adding that same tiny chance across n people gives one expected self-match.


    (Person $i$ is equally likely to be assigned to any of the $n$ people.)

    The expected total number of fixed points sums the individual expectations:

    $$E\left[\sum_{i=1}^n X_i\right] = \sum_{i=1}^n E[X_i] = \sum_{i=1}^n \frac{1}{n} = 1$$


    The expected number of fixed points is **1**, regardless of $n$. This holds for any random permutation.

    **Deeper result:** The distribution of the number of fixed points converges to Poisson(1) as $n \to \infty$. The probability of exactly 0 fixed points (a derangement) approaches $1/e \approx 0.368$.

---

### 19. Random Walk Return

**Problem:** A symmetric random walk on the integers starts at 0. At each step, you move +1 or -1 with equal probability. What is the probability you ever return to 0?

??? note "Solution"
    **The probability is 1** — the symmetric random walk on $\mathbb{Z}$ is recurrent.

    **Proof sketch:** Let $p$ be the probability of ever returning to 0. After the first step, you are at +1 or -1 (by symmetry, consider +1). From +1, you need to reach 0 before wandering off forever.

    For a symmetric random walk starting at 1, the probability of reaching 0 is 1 (this is a standard result from the optional stopping theorem or direct computation).

    So $p = 1 \cdot 1 = 1$. You return to 0 with probability 1.

    **However**, the expected time to return is infinite: $E[\text{return time}] = \infty$. This is because while you are guaranteed to return, the expected waiting time diverges.

    **In 2D:** Also recurrent (Polya's theorem). In 3D: transient — there is a positive probability of never returning.

---

### 20. Ballot Problem

**Problem:** In an election, candidate A gets $a$ votes and candidate B gets $b$ votes ($a > b$). The votes are counted in random order. What is the probability that A is strictly ahead of B throughout the count?

??? note "Solution"
    The total number of vote orderings is $\binom{a+b}{a}$.

    By the **Ballot theorem** (Bertrand, 1887), the number of orderings where A is always strictly ahead is:

    $$\frac{a - b}{a + b} \binom{a + b}{a}$$


    So the probability is:

    $$P(\text{A always ahead}) = \frac{a - b}{a + b}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the ballot problem, the lead only stays positive when the vote order avoids an early tie or reversal. The final margin divided by the total votes gives the fraction of orders where that happens.


    **Derivation using the reflection principle:**

    Consider a path from $(0, 0)$ to $(a+b, a-b)$ where each A vote moves up-right and each B vote moves down-right. The total paths are $\binom{a+b}{a}$.

    A "bad" path (one that touches or crosses the line $y = 0$) can be reflected at the first crossing point. The reflection maps $(0, 0) \to (0, 0)$ and the endpoint $(a+b, a-b) \to (a+b, -(a-b)) = (a+b, b-a)$. The number of reflected paths is $\binom{a+b}{b-1}$.

    $$\text{Good paths} = \binom{a+b}{a} - \binom{a+b}{b-1} = \frac{a-b}{a+b}\binom{a+b}{a}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For the ballot problem, the lead only stays positive when the vote order avoids an early tie or reversal. The final margin divided by the total votes gives the fraction of orders where that happens.


    **Example:** A gets 3 votes, B gets 2. $P = (3-2)/(3+2) = 1/5$.

---

## Connections

- **[Probability Fundamentals](probability-fundamentals.md)**: The mathematical foundations underlying these puzzles.
- **[Distributions](distributions.md)**: Many puzzles involve specific distributions (geometric, hypergeometric, uniform).
- **[Bayesian Inference](bayesian-inference.md)**: Bayes' theorem puzzles are foundational to Bayesian thinking.
- **[Estimation Theory](estimation-theory.md)**: The German tank problem connects to MLE and unbiased estimation.

## Where to go next

- Continue your journey with [Probability Fundamentals](probability-fundamentals.md)
- Explore [Distributions](distributions.md)
- See [Hypothesis Testing](hypothesis-testing.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are probability puzzles a common interview topic, especially at quant firms and top tech companies?", "options": ["They are easy to grade", "Probability puzzles test fundamental reasoning, the ability to decompose complex problems, and Bayesian thinking - all critical for ML work - while being language-agnostic and revealing problem-solving approach", "Puzzles are not relevant to ML", "They are only asked by finance companies"], "correct": 1, "explanation": "Probability puzzles are popular because they test: (1) fundamental reasoning - can you think clearly about conditional probability, expected value, and independence without formulas to lean on, (2) problem decomposition - breaking complex scenarios into solvable sub-problems, (3) Bayesian thinking - updating beliefs given new information, which is core to ML, and (4) problem-solving approach - how you structure your thinking under pressure. They are language-agnostic (no coding) and reveal your raw analytical ability. Companies like Jane Street, Two Sigma, Citadel, Google Brain, and Meta Research use them heavily."}, {"question": "What is the best strategy for approaching probability puzzles during interviews?", "options": ["Immediately start calculating", "Start by clarifying assumptions, work through simple cases or examples to build intuition, explicitly state your reasoning at each step, and verify your answer makes intuitive sense", "Memorize solutions to common puzzles", "Guess the answer quickly"], "correct": 1, "explanation": "Effective puzzle-solving follows a structured approach: (1) clarify assumptions (are dice fair? are events independent? what does the question mean exactly?), (2) work through simple cases or examples (if the problem has N people, try N=2 first to build intuition), (3) state your reasoning explicitly (I am using conditional probability here because...) so the interviewer can follow and correct you if you go astray, and (4) verify your answer (does this make intuitive sense? check edge cases). Interviewers care more about your problem-solving process than the final number - a wrong answer with clear reasoning beats a right answer with no explanation."}]'></div>

<div class="flashcard-deck" data-deck-id="probability-puzzles" data-cards='[
  {"front": "Why are probability puzzles common in ML interviews?", "back": "They test fundamental reasoning, problem decomposition, Bayesian thinking, and reveal your structured problem-solving approach under pressure."},
  {"front": "What is the best approach for solving probability puzzles in interviews?", "back": "Clarify assumptions, work through simple cases first, state your reasoning explicitly, and verify the answer makes intuitive sense."},
  {"front": "What is the Boy or Girl paradox about?", "back": "The probability of a family with two children having two boys depends on how the information is obtained. P(two boys | at least one boy) = 1/3, but P(two boys | one is a boy born on Tuesday) changes."},
  {"front": "What is the expected number of draws to get all N coupons in the coupon collector problem?", "back": "E[T] = N * (1 + 1/2 + 1/3 + ... + 1/N) = N * H_N, which scales as N log N. This appears in ML data diversity problems."},
  {"front": "What is the German tank problem in estimation theory?", "back": "Estimating the total number of items (tanks) from serial numbers of observed samples. The MLE is max(observed) and the unbiased estimator accounts for the gap."},
  {"front": "What is Bertrand box paradox and what lesson does it teach?", "back": "Given three boxes (GG, GS, SS), after drawing a gold coin, the probability the other coin is gold is 2/3, not 1/2. It highlights the importance of conditioning on the observation correctly."}
]'></div>
