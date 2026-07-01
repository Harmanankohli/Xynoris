# Window Functions

Window functions are among the most frequently tested SQL concepts in ML and data science interviews. Unlike aggregate functions that collapse rows, window functions compute a value for each row based on a "window" of related rows while preserving the full result set.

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
