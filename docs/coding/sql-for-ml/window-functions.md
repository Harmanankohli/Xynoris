---
title: Window Functions
tags:
  - coding
  - sql
  - window-functions
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Window Functions

Interviewers frequently test window functions in ML and data science interviews. Unlike aggregate functions that collapse rows, window functions compute a value for each row based on a "window" of related rows while preserving the full result set.

???+ eli5 "🧸 Explain Like I'm 5"
    Regular `GROUP BY` collapses many rows into one summary row. Window functions do the calculation but keep every original row intact. Imagine a class of students — instead of collapsing all grades into one average, a window function adds a new column to each student's row showing their rank in the class. Every student row stays; each row just gets an extra "context" number derived from nearby rows.

## Core Syntax

```sql
function_name(args) OVER (
  [PARTITION BY partition_expression]
  [ORDER BY sort_expression [ASC | DESC]]
  [ROWS | RANGE frame_clause]
)
```

- **PARTITION BY** splits rows into groups (like GROUP BY, but without collapsing).
- **ORDER BY** defines the ordering within each partition for ranking and running calculations.
- **Frame clause** narrows the window to a subset of rows (e.g., the last 3 rows).

## Ranking Functions

Ranking is the most common window function pattern in interviews.

### ROW_NUMBER, RANK, DENSE_RANK

```sql
SELECT
  user_id,
  session_date,
  duration_seconds,
  ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY duration_seconds DESC) AS rn,
  RANK()       OVER (PARTITION BY user_id ORDER BY duration_seconds DESC) AS rnk,
  DENSE_RANK() OVER (PARTITION BY user_id ORDER BY duration_seconds DESC) AS dense_rnk
FROM user_sessions;
```

| Function | Ties | Gaps |
|---|---|---|
| ROW_NUMBER | Unique number per row (arbitrary tiebreak) | No gaps |
| RANK | Same rank for ties | Skips ranks after ties |
| DENSE_RANK | Same rank for ties | No gaps |

**Interview question:** Find the top 3 longest sessions per user.

```sql
SELECT *
FROM (
  SELECT
    user_id,
    session_date,
    duration_seconds,
    ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY duration_seconds DESC) AS rn
  FROM user_sessions
) ranked
WHERE rn <= 3;
```

Use ROW_NUMBER when you want exactly 3 rows per user even if there are ties. Use DENSE_RANK if you want all sessions tied at the top 3 durations.

### NTILE

Divides rows into a specified number of roughly equal buckets. Useful for creating quantile features.

```sql
SELECT
  user_id,
  total_spend,
  NTILE(4) OVER (ORDER BY total_spend) AS spend_quartile
FROM user_profiles;
```

This assigns each user to quartile 1 (lowest spend) through 4 (highest spend). In ML feature engineering, you often bin continuous variables this way.

## Aggregate Window Functions

You can use standard aggregates (SUM, AVG, COUNT, MIN, MAX) as window functions to compute running or grouped statistics without collapsing rows.

### Running Totals and Moving Averages

```sql
SELECT
  event_date,
  daily_revenue,
  SUM(daily_revenue) OVER (ORDER BY event_date) AS cumulative_revenue,
  AVG(daily_revenue) OVER (
    ORDER BY event_date
    ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
  ) AS rolling_7d_avg
FROM daily_metrics;
```

The frame clause `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` defines a 7-row window (current day plus the 6 days before). This is the standard pattern for moving averages, which are common features in time-series ML models.

**Interview question:** Compute a 30-day rolling average of user engagement, partitioned by platform.

```sql
SELECT
  user_id,
  platform,
  event_date,
  engagement_score,
  AVG(engagement_score) OVER (
    PARTITION BY platform
    ORDER BY event_date
    ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
  ) AS rolling_30d_engagement
FROM daily_engagement;
```

### Grouped Aggregates Without Collapsing

```sql
SELECT
  product_id,
  category,
  price,
  AVG(price) OVER (PARTITION BY category) AS category_avg_price,
  price - AVG(price) OVER (PARTITION BY category) AS price_vs_category_avg
FROM products;
```

This keeps every product row intact while adding the category-level average as a new column. Common in feature engineering when you want both row-level detail and group-level context.

## LAG and LEAD

LAG accesses a previous row's value; LEAD accesses the next row's value. Essential for computing deltas and detecting changes over time.

```sql
SELECT
  user_id,
  login_date,
  LAG(login_date) OVER (PARTITION BY user_id ORDER BY login_date) AS prev_login,
  DATEDIFF(
    day,
    LAG(login_date) OVER (PARTITION BY user_id ORDER BY login_date),
    login_date
  ) AS days_since_last_login
FROM user_logins;
```

**Interview question:** Find users whose session duration decreased compared to their previous session.

```sql
WITH session_deltas AS (
  SELECT
    user_id,
    session_date,
    duration_seconds,
    LAG(duration_seconds) OVER (PARTITION BY user_id ORDER BY session_date) AS prev_duration
  FROM user_sessions
)
SELECT *
FROM session_deltas
WHERE duration_seconds < prev_duration;
```

The second argument to LAG/LEAD sets the default for missing rows:

```sql
LAG(duration_seconds, 1, 0) OVER (...)  -- default to 0 when no previous row exists
```

## FIRST_VALUE and LAST_VALUE

Access the first or last value in the window frame.

```sql
SELECT
  user_id,
  subscription_date,
  plan_name,
  FIRST_VALUE(plan_name) OVER (
    PARTITION BY user_id ORDER BY subscription_date
  ) AS initial_plan,
  LAST_VALUE(plan_name) OVER (
    PARTITION BY user_id
    ORDER BY subscription_date
    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
  ) AS current_plan
FROM subscription_history;
```

**Warning:** LAST_VALUE with the default frame (`RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`) returns the current row, not the actual last value. You must explicitly specify `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`.

## Percentiles and Distribution Functions

### PERCENT_RANK and CUME_DIST

```sql
SELECT
  model_name,
  accuracy,
  PERCENT_RANK() OVER (ORDER BY accuracy) AS pct_rank,
  CUME_DIST() OVER (ORDER BY accuracy) AS cum_dist
FROM model_benchmarks;
```

- PERCENT_RANK: `(rank - 1) / (total_rows - 1)`. Returns 0 for the lowest, 1 for the highest.
- CUME_DIST: fraction of rows with values less than or equal to the current row.

### PERCENTILE_CONT (Ordered-Set Aggregate)

Not a window function syntactically, but often tested alongside them:

```sql
SELECT
  category,
  PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price) AS median_price
FROM products
GROUP BY category;
```

## Common Interview Pitfalls

1. **Forgetting PARTITION BY.** Without it, the window spans the entire result set. Verify whether the metric should reset per group.

2. **Frame defaults.** `ORDER BY` without a frame clause implies `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, which includes all peers of the current row. Use `ROWS` for precise row-count-based windows.

3. **Using window functions in WHERE.** You cannot filter on a window function directly. Wrap the query in a subquery or CTE and filter in the outer query.

   ```sql
   -- Wrong
   SELECT * FROM t WHERE ROW_NUMBER() OVER (...) = 1;

   -- Right
   SELECT * FROM (
     SELECT *, ROW_NUMBER() OVER (...) AS rn FROM t
   ) sub WHERE rn = 1;
   ```

4. **Performance.** Window functions scan the table once per OVER clause. Reuse the same OVER clause with named windows (if supported) or keep partitions consistent to help the optimizer.

   ```sql
   -- Named window (PostgreSQL, BigQuery)
   SELECT
     ROW_NUMBER() OVER w AS rn,
     RANK() OVER w AS rnk,
     SUM(x) OVER w AS running_sum
   FROM t
   WINDOW w AS (PARTITION BY grp ORDER BY ts);
   ```

## Practice Problems

1. For each product, compute the running total of units sold by date and the 7-day rolling average.
2. Find the second most recent purchase per customer using ROW_NUMBER.
3. Calculate the month-over-month percentage change in revenue per department using LAG.
4. Assign each model to a performance decile (NTILE) based on its F1 score.
5. Identify sessions where idle time exceeded twice the user's average idle time using AVG as a window function.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Three users have scores of 90, 90, and 80. What values do ROW_NUMBER, RANK, and DENSE_RANK assign to these rows (ordered by score DESC)?", "options": ["All three functions assign 1, 1, 3", "ROW_NUMBER gives 1,2,3; RANK gives 1,1,3; DENSE_RANK gives 1,1,2", "ROW_NUMBER gives 1,1,2; RANK gives 1,1,3; DENSE_RANK gives 1,1,2", "All three functions assign 1, 1, 2"], "correct": 1, "explanation": "ROW_NUMBER assigns unique sequential numbers (1,2,3) regardless of ties. RANK gives tied rows the same rank then skips (1,1,3). DENSE_RANK gives tied rows the same rank without skipping (1,1,2). This distinction is critical for interview ranking questions."}, {"question": "Why does the following query fail: SELECT * FROM t WHERE ROW_NUMBER() OVER (ORDER BY col) = 1?", "options": ["ROW_NUMBER requires a PARTITION BY clause", "Window functions cannot be used in WHERE—they must be computed in a subquery or CTE first", "ROW_NUMBER only works with numeric columns", "The OVER clause syntax is incorrect"], "correct": 1, "explanation": "Window functions are evaluated after WHERE in the SQL execution order. To filter on a window function result, you must wrap the query in a subquery or CTE that computes the window function as a column, then filter in the outer WHERE clause."}, {"question": "Why must LAST_VALUE explicitly include ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING to work correctly?", "options": ["LAST_VALUE does not support the default frame clause", "The default frame (RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) only reaches the current row, not the actual last value in the partition", "LAST_VALUE requires a PARTITION BY clause to identify boundaries", "The ROWS keyword is required for all window functions to be accurate"], "correct": 1, "explanation": "With ORDER BY present, the default frame is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, which means the window ends at the current row. LAST_VALUE then returns the current row&#39;s value instead of the true last value. You must extend the frame to UNBOUNDED FOLLOWING."}, {"question": "What is the difference between LAG(column, 1, 0) and LAG(column) when there is no previous row in the partition?", "options": ["They behave identically—both return NULL", "LAG(column, 1, 0) returns 0 while LAG(column) returns NULL", "LAG(column, 1, 0) returns an error while LAG(column) returns NULL", "LAG(column, 1, 0) returns the first row&#39;s value while LAG(column) returns NULL"], "correct": 1, "explanation": "The second argument to LAG is the offset (default 1), and the third argument is the default value for missing rows. LAG(column) uses the default of NULL for missing rows, while LAG(column, 1, 0) explicitly specifies 0 as the default when no prior row exists."}, {"question": "You want to compute a 7-day rolling average partitioned by platform. Which frame clause is correct?", "options": ["ROWS BETWEEN 7 PRECEDING AND CURRENT ROW", "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW", "RANGE BETWEEN 7 PRECEDING AND CURRENT ROW", "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"], "correct": 1, "explanation": "A 7-day rolling window includes the current day plus the 6 preceding days, totaling 7 rows. ROWS BETWEEN 6 PRECEDING AND CURRENT ROW achieves this. Using 7 PRECEDING would give an 8-day window, and RANGE could include multiple rows with the same date value."}]'></div>

<div class="flashcard-deck" data-deck-id="window-functions" data-cards='[{"front": "For three users with scores 90, 90, 80 ordered DESC, what values do ROW_NUMBER, RANK, and DENSE_RANK assign?", "back": "ROW_NUMBER: 1,2,3 (unique sequential). RANK: 1,1,3 (ties same, skips). DENSE_RANK: 1,1,2 (ties same, no skip)."}, {"front": "Why does SELECT * FROM t WHERE ROW_NUMBER() OVER (ORDER BY col) = 1 fail?", "back": "Window functions are evaluated after WHERE in SQL execution order. Compute them in a subquery or CTE first, then filter in the outer WHERE."}, {"front": "Why must LAST_VALUE include ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING?", "back": "The default frame (RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) ends at the current row. LAST_VALUE returns the current row instead of the true last value."}, {"front": "What is the difference between LAG(column, 1, 0) and LAG(column) when no prior row exists?", "back": "LAG(column) returns NULL (default default). LAG(column, 1, 0) explicitly specifies 0 as the default for missing rows."}, {"front": "Which frame clause computes a correct 7-day rolling average?", "back": "ROWS BETWEEN 6 PRECEDING AND CURRENT ROW (current day plus 6 prior days = 7 rows)."}, {"front": "What is a common mistake when using window functions with ORDER BY?", "back": "Forgetting that ORDER BY changes the default frame from the whole partition to RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, affecting functions like LAST_VALUE."}]'></div>
