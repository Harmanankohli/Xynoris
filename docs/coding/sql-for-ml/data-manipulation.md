---
title: Data Manipulation
tags:
  - coding
  - sql
  - data-manipulation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Data Manipulation

ML interviews test data manipulation SQL to verify you can prepare, clean, and transform data for model training. This covers INSERT, UPDATE, DELETE, MERGE/UPSERT, Common Table Expressions (CTEs), subqueries, and data cleaning patterns.

???+ eli5 "🧸 Explain Like I'm 5"
    Data manipulation SQL is like editing a notebook. `INSERT` adds new lines, `UPDATE` erases and rewrites a line, `DELETE` crosses it out. CTEs are like naming a scratch pad — you write a mini-query, give it a name, and then use that name later as if it were a real table. This makes complicated multi-step transformations readable, instead of one giant unreadable query.

## Common Table Expressions (CTEs)

CTEs (the WITH clause) break complex queries into readable, named steps. They are the primary tool for composing multi-step transformations.

### Basic CTE

```sql
WITH active_users AS (
  SELECT user_id
  FROM user_events
  WHERE event_date >= CURRENT_DATE - 30
  GROUP BY user_id
  HAVING COUNT(*) >= 5
)
SELECT
  u.user_id,
  u.signup_date,
  u.plan_type
FROM users u
JOIN active_users a ON u.user_id = a.user_id;
```

CTEs do not materialize by default in most databases—the optimizer inlines them into the main query. They exist for readability and logical structure, not performance.

### Multiple CTEs in Sequence

```sql
WITH
user_events AS (
  SELECT user_id, COUNT(*) AS event_count, MAX(event_date) AS last_event
  FROM events
  GROUP BY user_id
),
user_purchases AS (
  SELECT user_id, SUM(amount) AS total_spend
  FROM purchases
  GROUP BY user_id
),
combined AS (
  SELECT
    u.user_id,
    u.plan_type,
    COALESCE(e.event_count, 0) AS events,
    COALESCE(p.total_spend, 0) AS spend,
    e.last_event
  FROM users u
  LEFT JOIN user_events e ON u.user_id = e.user_id
  LEFT JOIN user_purchases p ON u.user_id = p.user_id
)
SELECT *
FROM combined
WHERE events > 0 OR spend > 0;
```

Each CTE is a named transformation step. Later CTEs can reference earlier ones. This reads top-to-bottom like a pipeline and is easy to debug—comment out a CTE to isolate issues.

### Recursive CTEs

Used for hierarchical data (org charts, category trees) and sequence generation.

```sql
WITH RECURSIVE category_tree AS (
  -- Base case: top-level categories
  SELECT category_id, parent_id, name, 0 AS depth
  FROM categories
  WHERE parent_id IS NULL

  UNION ALL

  -- Recursive step: children
  SELECT c.category_id, c.parent_id, c.name, ct.depth + 1
  FROM categories c
  JOIN category_tree ct ON c.parent_id = ct.category_id
)
SELECT * FROM category_tree;
```

Recursive CTEs are less common in ML interviews but do appear when the schema involves hierarchical relationships (product taxonomies, organizational structures).

## Subqueries

### Scalar Subqueries

Return a single value, usable anywhere a column or expression is expected.

```sql
SELECT
  user_id,
  total_spend,
  total_spend - (SELECT AVG(total_spend) FROM user_totals) AS spend_vs_avg
FROM user_totals;
```

### Correlated Subqueries

Reference columns from the outer query. Execute once per outer row—often slow, but sometimes necessary.

```sql
SELECT
  u.user_id,
  u.signup_date,
  (SELECT COUNT(*)
   FROM events e
   WHERE e.user_id = u.user_id
     AND e.event_date BETWEEN u.signup_date AND u.signup_date + 7
  ) AS first_week_events
FROM users u;
```

Prefer JOINs or window functions over correlated subqueries when possible—they typically perform better because the optimizer can batch the work.

### EXISTS and NOT EXISTS

More efficient than IN for large datasets because EXISTS short-circuits.

```sql
-- Users who have never made a purchase
SELECT u.user_id, u.signup_date
FROM users u
WHERE NOT EXISTS (
  SELECT 1 FROM purchases p WHERE p.user_id = u.user_id
);
```

EXISTS checks for the presence of any matching row without scanning the entire subquery result. With an index on purchases.user_id, this is fast.

## INSERT Patterns

### INSERT with SELECT

The standard pattern for populating feature tables or staging data.

```sql
INSERT INTO user_features (user_id, event_count, total_spend, last_active)
SELECT
  u.user_id,
  COALESCE(e.cnt, 0),
  COALESCE(p.spend, 0),
  e.last_event
FROM users u
LEFT JOIN (
  SELECT user_id, COUNT(*) AS cnt, MAX(event_date) AS last_event
  FROM events GROUP BY user_id
) e ON u.user_id = e.user_id
LEFT JOIN (
  SELECT user_id, SUM(amount) AS spend
  FROM purchases GROUP BY user_id
) p ON u.user_id = p.user_id;
```

### INSERT with RETURNING

PostgreSQL returns the inserted rows—useful for getting auto-generated IDs.

```sql
INSERT INTO experiments (model_name, hyperparams, created_at)
VALUES ('xgboost_v2', '{"lr": 0.1, "depth": 6}', NOW())
RETURNING experiment_id;
```

## UPDATE Patterns

### UPDATE with JOIN (Correlated Update)

```sql
-- PostgreSQL
UPDATE users u
SET plan_type = p.new_plan
FROM plan_changes p
WHERE u.user_id = p.user_id
  AND p.effective_date <= CURRENT_DATE;

-- MySQL
UPDATE users u
JOIN plan_changes p ON u.user_id = p.user_id
SET u.plan_type = p.new_plan
WHERE p.effective_date <= CURRENT_DATE;
```

### UPDATE with CASE

Apply different updates based on conditions in one statement.

```sql
UPDATE users
SET segment = CASE
  WHEN total_spend > 1000 THEN 'high_value'
  WHEN total_spend > 100  THEN 'medium_value'
  WHEN total_spend > 0    THEN 'low_value'
  ELSE 'no_purchase'
END;
```

### UPDATE with Subquery

```sql
UPDATE model_scores ms
SET percentile_rank = (
  SELECT PERCENT_RANK() OVER (ORDER BY score)
  FROM model_scores ms2
  WHERE ms2.model_id = ms.model_id
    AND ms2.score = ms.score
);
```

## DELETE Patterns

### DELETE with Subquery

```sql
-- Remove events from users who signed up in the last 24 hours (test accounts)
DELETE FROM events
WHERE user_id IN (
  SELECT user_id FROM users
  WHERE signup_date >= CURRENT_DATE - 1
    AND is_test_account = TRUE
);
```

### Soft Delete

In ML pipelines, you often mark rows as deleted rather than physically removing them to preserve training data lineage.

```sql
UPDATE training_examples
SET deleted_at = NOW(), delete_reason = 'duplicate'
WHERE example_id IN (
  SELECT example_id
  FROM (
    SELECT example_id,
           ROW_NUMBER() OVER (
             PARTITION BY feature_hash, label
             ORDER BY created_at
           ) AS rn
    FROM training_examples
  ) ranked
  WHERE rn > 1
);
```

This finds and soft-deletes duplicate training examples, keeping only the earliest per group.

## MERGE / UPSERT

MERGE (or INSERT ... ON CONFLICT in PostgreSQL) is the standard pattern for idempotent data loading—critical for ML pipelines that reprocess data.

### PostgreSQL INSERT ... ON CONFLICT

```sql
INSERT INTO user_features (user_id, event_count, total_spend, updated_at)
SELECT user_id, event_count, total_spend, NOW()
FROM staging_features
ON CONFLICT (user_id) DO UPDATE SET
  event_count = EXCLUDED.event_count,
  total_spend = EXCLUDED.total_spend,
  updated_at = NOW();
```

EXCLUDED refers to the row that was proposed for insertion. The UPDATE applies only to conflicting rows.

### MERGE (SQL Server, BigQuery, Snowflake)

```sql
MERGE INTO user_features AS target
USING staging_features AS source
ON target.user_id = source.user_id
WHEN MATCHED THEN
  UPDATE SET
    event_count = source.event_count,
    total_spend = source.total_spend,
    updated_at = CURRENT_TIMESTAMP
WHEN NOT MATCHED THEN
  INSERT (user_id, event_count, total_spend, updated_at)
  VALUES (source.user_id, source.event_count, source.total_spend, CURRENT_TIMESTAMP);
```

MERGE handles insert-or-update in a single atomic statement, avoiding race conditions that separate INSERT and UPDATE statements would have.

## Data Cleaning Patterns

### Deduplication

```sql
-- Keep the most recent row per key
DELETE FROM raw_events
WHERE event_id NOT IN (
  SELECT event_id
  FROM (
    SELECT event_id,
           ROW_NUMBER() OVER (PARTITION BY user_id, event_type, event_ts ORDER BY loaded_at DESC) AS rn
    FROM raw_events
  ) ranked
  WHERE rn = 1
);
```

### Handling Missing Values

```sql
SELECT
  user_id,
  COALESCE(age, (SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY age) FROM users)) AS imputed_age,
  COALESCE(country, 'unknown') AS imputed_country,
  CASE WHEN income IS NULL THEN 1 ELSE 0 END AS income_missing_flag
FROM users;
```

In ML, you often impute and simultaneously create a missingness indicator feature. NULLs carry information—a user who didn't fill in their income is different from one who reported $0.

### Type Casting and Standardization

```sql
SELECT
  user_id,
  CAST(age AS FLOAT) / 100.0 AS age_normalized,
  LOWER(TRIM(email)) AS clean_email,
  CASE
    WHEN gender IN ('M', 'Male', 'male') THEN 'male'
    WHEN gender IN ('F', 'Female', 'female') THEN 'female'
    ELSE 'other'
  END AS gender_standardized
FROM raw_users;
```

### Detecting Outliers

```sql
WITH stats AS (
  SELECT
    AVG(value) AS mu,
    STDDEV(value) AS sigma
  FROM sensor_readings
)
SELECT *
FROM sensor_readings, stats
WHERE ABS(value - mu) > 3 * sigma;
```

## Temporary Tables and Staging

For complex transformations, break the pipeline into temporary staging tables.

```sql
CREATE TEMP TABLE staging_features AS
SELECT
  user_id,
  COUNT(*) AS event_count,
  SUM(amount) AS total_spend,
  MAX(event_date) AS last_active
FROM events
GROUP BY user_id;

-- Index for the join
CREATE INDEX ON staging_features (user_id);

-- Final feature table
INSERT INTO ml_features
SELECT
  u.user_id,
  u.age,
  u.country,
  COALESCE(s.event_count, 0) AS event_count,
  COALESCE(s.total_spend, 0) AS total_spend
FROM users u
LEFT JOIN staging_features s ON u.user_id = s.user_id;
```

Temporary tables materialize intermediate results, which helps when the same intermediate data is referenced multiple times. Trade-off: they consume storage and require cleanup.

## DELETE vs TRUNCATE vs DROP

| Operation | Scope | Rollback | Speed |
|---|---|---|---|
| DELETE | Specific rows | Yes (logged) | Slow for large tables |
| TRUNCATE | All rows | No (in most DBs) | Fast |
| DROP | Entire table + structure | No | Instant |

In ML pipelines, TRUNCATE is common before reprocessing a feature table. Use DELETE when you need to remove specific rows (e.g., a corrupted date partition).

## Practice Problems

1. Write a CTE-based query that builds a user segmentation table combining login frequency, purchase recency, and average order value into RFM (Recency, Frequency, Monetary) segments.
2. Create a MERGE/UPSERT statement that loads daily feature snapshots into a cumulative feature store table, updating existing rows and inserting new ones.
3. Write a deduplication query that keeps the row with the highest confidence score when multiple rows share the same (user_id, prediction_date) key.
4. Build a data cleaning pipeline using CTEs that: removes NULL labels, standardizes categorical values, imputes missing numeric features with medians, and creates missingness indicator flags.
5. Use a correlated subquery to compute, for each user, the average time gap between consecutive events—and rewrite it using LAG for comparison.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What happens to a CTE in most databases when it is defined with the WITH clause?", "options": ["It is materialized as a temporary table automatically", "It is inlined by the optimizer into the main query", "It is stored on disk for the session duration", "It creates a permanent view in the database"], "correct": 1, "explanation": "CTEs do not materialize by default in most databases—the optimizer inlines them into the main query. They exist for readability and logical structure, not performance. Some databases like PostgreSQL support MATERIALIZED hints to force materialization."}, {"question": "Why is EXISTS generally preferred over IN for large datasets when checking for matching rows?", "options": ["EXISTS supports more data types than IN", "EXISTS short-circuits after finding the first match, while IN scans the entire subquery", "IN cannot use indexes but EXISTS always can", "EXISTS returns the matching rows while IN returns only booleans"], "correct": 1, "explanation": "EXISTS stops evaluating as soon as it finds one matching row, making it more efficient for large datasets. IN must collect and compare all values from the subquery result set before returning."}, {"question": "In PostgreSQL&#39;s INSERT ... ON CONFLICT syntax, what does the EXCLUDED keyword refer to?", "options": ["Rows that failed the conflict check", "The row that was proposed for insertion but caused the conflict", "The primary key of the conflicting row", "A system-generated conflict resolution table"], "correct": 1, "explanation": "EXCLUDED refers to the row that was proposed for insertion. In the ON CONFLICT DO UPDATE SET clause, you use EXCLUDED.column_name to access values from the rejected row and apply them as updates to the existing row."}, {"question": "In ML pipelines, why is soft delete (setting deleted_at) often preferred over physical DELETE?", "options": ["Soft delete is faster than DELETE", "Soft delete preserves training data lineage for reproducibility", "DELETE is not supported in most databases", "Soft delete automatically creates backups"], "correct": 1, "explanation": "Physical DELETE removes rows permanently, making it impossible to reproduce past training runs. Soft delete marks rows as removed while keeping the data intact, preserving lineage and enabling audit trails for model training."}, {"question": "What does the pattern COALESCE(age, median_value) combined with CASE WHEN age IS NULL THEN 1 ELSE 0 END accomplish in feature engineering?", "options": ["It removes all rows with missing ages from the dataset", "It imputes missing values and simultaneously creates a missingness indicator feature", "It converts NULL values to zero permanently", "It flags imputed values for deletion before training"], "correct": 1, "explanation": "This is a common ML pattern: COALESCE fills in missing values with a sensible default (median), while the CASE expression creates a binary flag indicating which rows had missing data. The flag captures information loss from imputation and can itself be a useful feature."}]'></div>

<div class="flashcard-deck" data-deck-id="data-manipulation" data-cards='[{"front": "What happens to a CTE in most databases when defined with the WITH clause?", "back": "It is inlined by the optimizer into the main query. CTEs exist for readability, not performance. Some databases support MATERIALIZED hints to force materialization."}, {"front": "Why is EXISTS generally preferred over IN for large datasets?", "back": "EXISTS short-circuits after finding the first match, while IN must collect and compare all values from the subquery result set."}, {"front": "In PostgreSQL INSERT ... ON CONFLICT, what does the EXCLUDED keyword refer to?", "back": "The row that was proposed for insertion but caused the conflict. Use EXCLUDED.column_name to access its values for UPDATE."}, {"front": "Why is soft delete (setting deleted_at) preferred over physical DELETE in ML pipelines?", "back": "Physical DELETE removes rows permanently, making it impossible to reproduce past training runs. Soft delete preserves data lineage for reproducibility."}, {"front": "What does the pattern COALESCE(age, median) + CASE WHEN age IS NULL THEN 1 ELSE 0 END accomplish?", "back": "It imputes missing values with a sensible default and simultaneously creates a missingness indicator feature to capture information loss."}, {"front": "What is a common misconception about CTEs?", "back": "That they are a performance optimization. CTEs are inlined by the optimizer and do not materialize by default. They improve readability, not performance."}]'></div>
