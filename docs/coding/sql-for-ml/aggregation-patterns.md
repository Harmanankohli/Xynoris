---
title: Aggregation Patterns
tags:
  - coding
  - sql
  - aggregation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Aggregation Patterns

Aggregation is the bread and butter of SQL for ML pipelines. Interviews test whether you can write clean, correct GROUP BY queries, use HAVING to filter aggregated results, handle NULLs properly, and combine multiple aggregate functions in a single pass.

???+ eli5 "🧸 Explain Like I'm 5"
    Aggregation SQL is like sorting a pile of receipts into folders and then counting each folder. `GROUP BY city` puts all receipts from the same city together. `COUNT(*)` counts how many are in each folder. `HAVING COUNT(*) > 100` throws away any folder with fewer than 100 receipts. The result is one summary row per city — not every receipt, just the total.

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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between COUNT(*) and COUNT(column) when the column contains NULL values?", "options": ["COUNT(*) ignores NULLs but COUNT(column) counts them", "COUNT(column) ignores NULLs but COUNT(*) counts all rows", "Both ignore NULLs", "Both count all rows including NULLs"], "correct": 1, "explanation": "COUNT(column) only counts non-NULL values in that column, while COUNT(*) counts every row regardless of NULLs. This is a frequent interview gotcha—knowing which to use depends on whether NULL rows should be included in the count."}, {"question": "You want to filter groups where the average salary exceeds 50,000. Which clause should you use?", "options": ["WHERE AVG(salary) > 50000", "HAVING AVG(salary) > 50000", "FILTER AVG(salary) > 50000", "GROUP BY AVG(salary) > 50000"], "correct": 1, "explanation": "HAVING filters groups after aggregation, while WHERE filters rows before aggregation. You cannot use aggregate functions in WHERE because they have not been computed yet at that stage."}, {"question": "In the pattern SUM(CASE WHEN event_type = &#39;purchase&#39; THEN amount ELSE 0 END), what happens to rows where event_type is not &#39;purchase&#39;?", "options": ["They are excluded from the sum", "They contribute 0 to the sum", "They cause an error", "They contribute NULL to the sum"], "correct": 1, "explanation": "The ELSE 0 clause ensures non-matching rows contribute zero to the sum. Without ELSE, CASE returns NULL, and SUM ignores NULLs—both approaches exclude non-matching rows from the total, but using ELSE 0 makes the intent explicit."}, {"question": "What does GROUP BY CUBE(platform, device_type) produce that GROUP BY ROLLUP(platform, device_type) does not?", "options": ["A grand total row", "Subtotals per platform", "Subtotals per device_type independently of platform", "Individual (platform, device_type) pairs"], "correct": 2, "explanation": "CUBE produces subtotals for every combination of grouped columns, including device_type alone. ROLLUP only produces subtotals from the most granular level upward—so it gives (platform, device_type), platform-level, and grand total, but misses device_type-level subtotals."}, {"question": "What does the GROUPING() function help you determine in a ROLLUP or CUBE query?", "options": ["The number of rows in each group", "Whether a NULL in the result came from the data or from the rollup operation", "The percentage of NULL values in a column", "The sort order of the grouped columns"], "correct": 1, "explanation": "GROUPING() returns 1 when a column&#39;s NULL represents a rollup subtotal and 0 when the NULL came from actual data. This lets you use CASE to display meaningful labels like &#39;ALL&#39; instead of ambiguous NULL values."}]'></div>

<div class="flashcard-deck" data-deck-id="aggregation-patterns" data-cards='[{"front": "What is the difference between COUNT(*) and COUNT(column) when the column contains NULLs?", "back": "COUNT(column) ignores NULLs (counts non-NULL only). COUNT(*) counts every row regardless of NULLs."}, {"front": "Which clause filters groups by aggregate conditions: WHERE or HAVING?", "back": "HAVING filters groups after aggregation. WHERE filters rows before aggregation and cannot use aggregate functions."}, {"front": "In a conditional SUM with ELSE 0, what do non-matching rows contribute?", "back": "They contribute 0. The ELSE 0 clause ensures non-matching rows add zero to the sum. Without ELSE, CASE returns NULL and SUM ignores NULLs."}, {"front": "What does GROUP BY CUBE produce that ROLLUP does not?", "back": "CUBE produces subtotals for every combination of grouped columns (including device_type alone). ROLLUP only goes from most granular upward."}, {"front": "What does GROUPING() help determine in ROLLUP or CUBE queries?", "back": "Whether a NULL in the result came from actual data or from the rollup operation. Returns 1 for rollup NULLs, 0 for data NULLs."}, {"front": "What is a common mistake with aggregation in SQL?", "back": "Using aggregate functions in WHERE instead of HAVING. WHERE is evaluated before aggregation so aggregates are not yet available."}]'></div>
