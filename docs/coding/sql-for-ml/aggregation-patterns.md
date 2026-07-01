# Aggregation Patterns

Aggregation is the bread and butter of SQL for ML pipelines. Interviews test whether you can write clean, correct GROUP BY queries, use HAVING to filter aggregated results, handle NULLs properly, and combine multiple aggregate functions in a single pass.

## GROUP BY Fundamentals

Every non-aggregated column in SELECT must appear in GROUP BY. This is the most common source of errors.

```sql
-- Count of users per platform and country
SELECT
  platform,
  country,
  COUNT(DISTINCT user_id) AS unique_users,
  COUNT(*) AS total_events
FROM events
GROUP BY platform, country;
```

**Interview question:** Find the average session duration per user, then identify users whose average is above the global average.

```sql
WITH user_avgs AS (
  SELECT
    user_id,
    AVG(duration_seconds) AS avg_duration
  FROM sessions
  GROUP BY user_id
)
SELECT *
FROM user_avgs
WHERE avg_duration > (SELECT AVG(duration_seconds) FROM sessions);
```

This two-step pattern (aggregate first, filter second) is extremely common. The inner CTE computes per-user stats; the outer query filters against a global benchmark.

## Conditional Aggregation

Use CASE inside aggregate functions to compute multiple metrics in one pass. This is the most important aggregation pattern for ML interviews.

### Pivot-Style Counts

```sql
SELECT
  user_id,
  COUNT(CASE WHEN event_type = 'click' THEN 1 END)     AS click_count,
  COUNT(CASE WHEN event_type = 'purchase' THEN 1 END)   AS purchase_count,
  COUNT(CASE WHEN event_type = 'page_view' THEN 1 END)  AS page_view_count
FROM events
GROUP BY user_id;
```

CASE without an ELSE returns NULL, and COUNT ignores NULLs, so this counts only matching rows. For SUM-based metrics, use:

```sql
SUM(CASE WHEN event_type = 'purchase' THEN amount ELSE 0 END) AS total_purchase_amount
```

### Conditional Aggregates with FILTER (PostgreSQL)

```sql
SELECT
  user_id,
  COUNT(*) FILTER (WHERE event_type = 'click')    AS click_count,
  COUNT(*) FILTER (WHERE event_type = 'purchase')  AS purchase_count
FROM events
GROUP BY user_id;
```

The FILTER clause is cleaner than CASE but only supported in PostgreSQL, DuckDB, and some other engines. In interviews, default to the CASE pattern unless told otherwise.

### Multi-Condition Buckets

```sql
SELECT
  user_id,
  SUM(CASE WHEN activity_date >= CURRENT_DATE - 7  THEN 1 ELSE 0 END) AS active_last_7d,
  SUM(CASE WHEN activity_date >= CURRENT_DATE - 30 THEN 1 ELSE 0 END) AS active_last_30d,
  SUM(CASE WHEN activity_date <  CURRENT_DATE - 30 THEN 1 ELSE 0 END) AS inactive_events
FROM user_activity
GROUP BY user_id;
```

This builds a user-level feature table in a single scan. ML engineers use this pattern constantly to construct behavioral features from event logs.

## HAVING vs WHERE

- **WHERE** filters rows before aggregation.
- **HAVING** filters groups after aggregation.

```sql
-- Users with more than 100 events
SELECT user_id, COUNT(*) AS event_count
FROM events
WHERE event_date >= '2024-01-01'   -- filter rows first
GROUP BY user_id
HAVING COUNT(*) > 100;             -- filter groups second
```

**Interview mistake:** Filtering aggregated values in WHERE instead of HAVING.

```sql
-- Wrong: COUNT(*) is not available before GROUP BY
SELECT user_id, COUNT(*) FROM events WHERE COUNT(*) > 100 GROUP BY user_id;
```

## NULL Handling in Aggregates

NULL behavior is a frequent interview gotcha.

- **COUNT(column)** ignores NULLs. **COUNT(\*)** counts all rows.
- **SUM, AVG, MIN, MAX** ignore NULLs.
- **GROUP BY** puts all NULLs in one group.

```sql
SELECT
  department,
  COUNT(salary) AS non_null_salaries,
  COUNT(*) AS total_employees,
  AVG(salary) AS avg_salary,          -- NULLs excluded from average
  AVG(COALESCE(salary, 0)) AS avg_salary_with_zero  -- NULLs treated as 0
FROM employees
GROUP BY department;
```

The choice between ignoring NULLs and treating them as zero depends on context. In churn prediction, a user with no login events is meaningfully different from a user with 0 logins recorded—the former may be new, while the latter is confirmed inactive.

## COUNT(DISTINCT) Pitfalls

COUNT(DISTINCT) is expensive and behaves differently across databases when combined with other aggregates.

```sql
-- Correct: one scan, two metrics
SELECT
  COUNT(DISTINCT user_id) AS unique_users,
  COUNT(*) AS total_events
FROM events;
```

When you need COUNT(DISTINCT) across multiple columns, some databases reject it. Use a subquery:

```sql
SELECT
  platform,
  (SELECT COUNT(DISTINCT user_id)
   FROM events e2
   WHERE e2.platform = e1.platform) AS unique_users
FROM (SELECT DISTINCT platform FROM events) e1;
```

Or use a CTE with GROUP BY:

```sql
WITH user_platform AS (
  SELECT DISTINCT user_id, platform FROM events
)
SELECT platform, COUNT(*) AS unique_users
FROM user_platform
GROUP BY platform;
```

## Multi-Level Aggregation (GROUPING SETS, ROLLUP, CUBE)

### ROLLUP

Produces subtotals from the most granular level up to a grand total.

```sql
SELECT
  COALESCE(platform, 'ALL') AS platform,
  COALESCE(country, 'ALL') AS country,
  SUM(revenue) AS total_revenue
FROM sales
GROUP BY ROLLUP(platform, country);
```

This produces rows for each (platform, country) pair, then subtotals per platform, then a grand total row where both columns are NULL.

### CUBE

Produces subtotals for every combination of the grouped columns, including combinations that ROLLUP misses.

```sql
SELECT platform, device_type, COUNT(*) AS event_count
FROM events
GROUP BY CUBE(platform, device_type);
```

This gives counts per (platform, device), per platform, per device, and a grand total.

### GROUPING SETS

Explicit control over which rollup combinations to compute.

```sql
SELECT platform, country, SUM(revenue) AS total_revenue
FROM sales
GROUP BY GROUPING SETS (
  (platform, country),
  (platform),
  (country),
  ()
);
```

Use GROUPING() to distinguish NULL from a real NULL in the data:

```sql
SELECT
  CASE WHEN GROUPING(platform) = 1 THEN 'ALL' ELSE platform END AS platform,
  SUM(revenue)
FROM sales
GROUP BY ROLLUP(platform);
```

## String Aggregation

### GROUP_CONCAT / STRING_AGG

Useful for generating labels, debug strings, or comma-separated feature lists.

```sql
-- MySQL
SELECT user_id, GROUP_CONCAT(event_type ORDER BY event_date) AS event_sequence
FROM events
GROUP BY user_id;

-- PostgreSQL
SELECT user_id, STRING_AGG(event_type, ',' ORDER BY event_date) AS event_sequence
FROM events
GROUP BY user_id;
```

In ML contexts, event sequences are inputs to sequence models or Markov chains. Building them in SQL avoids pulling raw data into Python.

## Aggregate Filters for Data Quality

Use aggregation to surface data quality issues before training.

```sql
SELECT
  'missing_label' AS issue,
  COUNT(*) AS row_count
FROM training_data
WHERE label IS NULL

UNION ALL

SELECT
  'duplicate_features',
  COUNT(*) - COUNT(DISTINCT feature_hash)
FROM training_data

UNION ALL

SELECT
  'out_of_range_age',
  COUNT(*)
FROM training_data
WHERE age < 0 OR age > 150;
```

This pattern produces a data quality summary in a single query. Extend it with additional UNION ALL branches for each check.

## GROUP BY with Expressions

GROUP BY can use column aliases (in most databases) and expressions.

```sql
-- Group by truncated date
SELECT
  DATE_TRUNC('month', event_date) AS month,
  COUNT(*) AS events,
  COUNT(DISTINCT user_id) AS mau
FROM events
GROUP BY DATE_TRUNC('month', event_date);

-- Group by alias (PostgreSQL, MySQL 8+)
SELECT
  DATE_TRUNC('month', event_date) AS month,
  COUNT(*) AS events
FROM events
GROUP BY month;
```

Binning continuous variables into categories before grouping:

```sql
SELECT
  CASE
    WHEN age < 18 THEN 'under_18'
    WHEN age < 35 THEN '18_34'
    WHEN age < 55 THEN '35_54'
    ELSE '55_plus'
  END AS age_group,
  AVG(conversion_rate) AS avg_conversion
FROM users
GROUP BY age_group;
```

## Practice Problems

1. Build a user feature table with columns: user_id, total_events, distinct_event_types, first_event_date, last_event_date, and days_active (from a raw events table).
2. Find departments where the median salary exceeds the company-wide median using only aggregation (no window functions).
3. Compute a weekly cohort retention table: for each signup week, show the fraction of users active in weeks 1, 2, 3, and 4 after signup.
4. Given a table of model predictions (model_id, sample_id, predicted_label, actual_label), compute precision and recall per model using conditional aggregation.
5. Identify the top 5 product categories by revenue in each region using GROUP BY with a subsequent ranking step.
