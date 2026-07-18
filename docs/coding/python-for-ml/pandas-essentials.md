---
title: Pandas Essentials
tags:
  - coding
  - python
  - pandas
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Pandas Essentials

Cheat-sheet for ML interviews: DataFrames, indexing, groupby, merging, and data cleaning patterns.

???+ eli5 "🧸 Explain Like I'm 5"
    Pandas turns a CSV file into an interactive table you can slice, filter, and reshape with one line of code. Think of it as Excel inside Python — you can say "give me all rows where age > 30" or "add up sales grouped by city" without manually scanning every row. That's why almost every ML pipeline starts by loading data into a Pandas DataFrame to clean and explore it.

## Data Transformation Pipeline

```mermaid
graph LR
    CSV["CSV / Sources"] --> DF["DataFrame"]
    DF --> Clean["Clean & Impute"]
    Clean --> Transform["GroupBy / Agg"]
    Transform --> Widen["Pivot / Reshape"]
    Widen --> ML["ML Pipeline"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Creating DataFrames

```python
import pandas as pd
import numpy as np

# From dict of columns
df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie'],
    'age': [25, 30, 35],
    'score': [88.5, 92.0, 76.3]
})

# From CSV
df = pd.read_csv('data.csv', index_col=0, parse_dates=['date'])
df.to_csv('out.csv', index=False)

# From NumPy array
df = pd.DataFrame(np.random.randn(5, 3), columns=['a', 'b', 'c'])

# Inspect
df.shape          # (rows, cols)
df.dtypes         # column types
df.info()         # dtypes + non-null counts
df.describe()     # summary statistics
df.head(3)        # first 3 rows
df.isnull().sum() # null count per column
```

## Indexing: loc vs iloc vs at vs iat

```python
df = pd.DataFrame({'a': [10, 20, 30], 'b': [40, 50, 60]}, index=['x', 'y', 'z'])

# loc — label-based (inclusive on both ends)
df.loc['y']               # Series for row 'y'
df.loc['y', 'b']          # scalar: 50
df.loc['x':'y', 'a']      # slice by label (inclusive!)
df.loc[df['a'] > 10]      # boolean mask

# iloc — integer position-based (exclusive end)
df.iloc[1]                # row at position 1
df.iloc[1, 1]             # scalar: 50
df.iloc[0:2, 0]           # rows 0-1, col 0

# at / iat — single scalar access (faster than loc/iloc for one cell)
df.at['y', 'b']           # 50
df.iat[1, 1]              # 50
```

**Interview gotcha:** `loc` slicing is *inclusive* on both ends. `iloc` slicing follows Python convention (exclusive end). `df[0:2]` uses integer slicing on rows, but `df['a']` selects a column — prefer `loc`/`iloc` to avoid this inconsistency.

## Selection Patterns

```python
# Column selection
df['a']              # Series
df[['a', 'b']]       # DataFrame (note double brackets)

# Row filtering (Boolean indexing — same as NumPy)
df[df['a'] > 15]
df[(df['a'] > 15) & (df['b'] < 60)]    # & for AND, | for OR
df[df['name'].isin(['Alice', 'Bob'])]
df[df['name'].str.startswith('A')]

# query() — cleaner syntax for complex filters
df.query('a > 15 and b < 60')

# nlargest / nsmallest — faster than sort + head
df.nlargest(5, 'score')
df.nsmallest(3, 'age')

# drop_duplicates
df.drop_duplicates(subset=['name'], keep='first')
```

## Adding and Modifying Columns

```python
# New column from expression
df['age_sq'] = df['age'] ** 2

# Conditional column
df['grade'] = np.where(df['score'] >= 90, 'A', 'B')

# Multiple conditions
df['grade'] = np.select(
    [df['score'] >= 90, df['score'] >= 80, df['score'] >= 70],
    ['A', 'B', 'C'],
    default='F'
)

# assign() — returns new DataFrame (method chaining friendly)
df = df.assign(age_squared=lambda x: x['age'] ** 2)

# Rename columns
df.rename(columns={'age': 'age_years'}, inplace=True)

# Drop columns
df.drop(columns=['age_sq', 'grade'], inplace=True)
```

## Handling Missing Data

```python
df.isnull().sum()                    # count nulls per column
df.dropna()                          # drop rows with ANY null
df.dropna(subset=['col1', 'col2'])   # only check these columns
df.dropna(thresh=3)                  # keep rows with >= 3 non-null

df.fillna(0)                         # fill with scalar
df.fillna({'col1': 0, 'col2': -1})  # fill per column
df['col'].fillna(df['col'].median()) # fill with median

df['col'].interpolate()              # linear interpolation
df.ffill()                           # forward fill
df.bfill()                           # backward fill
```

**Interview gotcha:** `None` in a Python object column stays `None`. In a numeric column, `None` becomes `np.nan`. `pd.isnull(None)` and `pd.isnull(np.nan)` both return `True`.

## groupby and Aggregation

```python
# Basic groupby
df.groupby('category')['score'].mean()
df.groupby('category')['score'].agg(['mean', 'std', 'count'])

# Multiple aggregations, named
df.groupby('category').agg(
    avg_score=('score', 'mean'),
    max_score=('score', 'max'),
    n=('score', 'count')
).reset_index()

# Multiple groupby keys
df.groupby(['year', 'month'])['revenue'].sum()

# Transform — same shape as input (broadcasts group result back)
df['score_z'] = df.groupby('category')['score'].transform(
    lambda x: (x - x.mean()) / x.std()
)

# Filter — keep groups meeting a condition
df.groupby('category').filter(lambda g: len(g) >= 5)

# Apply — arbitrary function per group
df.groupby('category').apply(lambda g: g.nlargest(2, 'score'))
```

**Interview gotcha:** `transform` returns a Series with the same index as the original. `agg` returns one row per group. `apply` is the most flexible but slowest.

## Merging and Joining

```python
# SQL-style joins
pd.merge(df1, df2, on='user_id')                        # inner join
pd.merge(df1, df2, on='user_id', how='left')             # left join
pd.merge(df1, df2, left_on='id', right_on='user_id')     # different column names

# Multiple keys
pd.merge(df1, df2, on=['date', 'store'])

# Concatenate (stack)
pd.concat([df1, df2], axis=0)           # stack rows
pd.concat([df1, df2], axis=1)           # stack columns
pd.concat([df1, df2], ignore_index=True) # reset index after stacking

# Join on index
df1.join(df2, how='inner')              # joins on index
```

**Interview gotcha:** `merge` default is `how='inner'`. If you forget to specify `how='left'`, you silently lose rows that don't match. Always check `len()` before and after a merge.

## Reshaping Data

```python
# Pivot — long to wide
pivot = df.pivot_table(
    values='score',
    index='student',
    columns='subject',
    aggfunc='mean',
    fill_value=0
)

# Melt — wide to long
long = pd.melt(
    df,
    id_vars=['name'],
    value_vars=['math', 'science'],
    var_name='subject',
    value_name='score'
)

# Stack / Unstack
df.set_index(['name', 'subject']).unstack()  # long → wide
wide.stack()                                  # wide → long
```

## String Operations

```python
df['name'].str.lower()
df['name'].str.contains('ali', case=False)    # boolean mask
df['name'].str.replace('old', 'new', regex=False)
df['name'].str.split(' ', expand=True)        # split into columns
df['name'].str.len()
df['name'].str.extract(r'(\d+)', expand=False) # regex extract first group
```

## DateTime Operations

```python
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['dayofweek'] = df['date'].dt.dayofweek      # 0=Mon, 6=Sun
df['date'].dt.to_period('M')                    # month period

# Date arithmetic
df['days_since'] = (pd.Timestamp.now() - df['date']).dt.days

# Rolling window on datetime index
df.set_index('date')['value'].rolling('7D').mean()
```

## Common ML Data Pipeline Patterns

```python
# Train/test split (before any transforms to avoid leakage)
train = df[df['date'] < cutoff]
test = df[df['date'] >= cutoff]

# Feature engineering with groupby + transform
df['user_avg'] = df.groupby('user_id')['amount'].transform('mean')
df['amount_ratio'] = df['amount'] / df['user_avg']

# One-hot encode categorical
pd.get_dummies(df, columns=['category'], drop_first=True)

# Value counts — quick distribution check
df['target'].value_counts(normalize=True)    # class balance

# Correlation matrix
df[['a', 'b', 'c']].corr()

# Memory optimization
df['category_col'] = df['category_col'].astype('category')
df['int_col'] = pd.to_numeric(df['int_col'], downcast='integer')
```

## Performance Tips

- Prefer vectorized operations over `apply(axis=1)` — `apply` is a loop under the hood.
- Use `category` dtype for low-cardinality string columns (saves memory, speeds up groupby).
- `query()` can be faster than boolean indexing for large DataFrames.
- `eval()` for complex multi-column arithmetic: `df.eval('c = a + b * 2')`.
- Avoid chained indexing for assignment: `df.loc[mask, 'col'] = val` not `df[mask]['col'] = val` (triggers `SettingWithCopyWarning` and may not work).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between loc and iloc slicing?", "options": ["loc is faster than iloc", "loc uses label-based indexing with inclusive ends, iloc uses integer positions with exclusive end", "iloc supports boolean masks, loc does not", "loc only works on rows, iloc works on both rows and columns"], "correct": 1, "explanation": "loc is label-based and inclusive on both ends of slices, while iloc is integer position-based and follows Python convention with exclusive end. This is a common interview gotcha."}, {"question": "What does df.groupby(&#39;category&#39;)[&#39;score&#39;].transform(lambda x: (x - x.mean()) / x.std()) return?", "options": ["One row per group with the z-score summary", "A Series with the same index as the original, containing per-group z-scores", "A DataFrame with group labels as index", "An error because transform cannot take lambda functions"], "correct": 1, "explanation": "transform applies a function per group and broadcasts the result back to the original shape and index. This is ideal for creating normalized features that align with the original rows."}, {"question": "What is the default join type in pd.merge()?", "options": ["left", "right", "outer", "inner"], "correct": 3, "explanation": "pd.merge() defaults to how=&#39;inner&#39;, which only keeps rows that match in both DataFrames. This can silently drop unmatched rows, so always check len() before and after merging."}, {"question": "How do you create a conditional column with multiple conditions in pandas?", "options": ["df.apply() with if/elif", "np.select() with a list of conditions and choices", "df.where() with multiple arguments", "df.query() with chained conditions"], "correct": 1, "explanation": "np.select() takes a list of boolean conditions and corresponding choices, with an optional default value. It is vectorized and much faster than df.apply() with row-level logic."}, {"question": "What does df.ffill() do?", "options": ["Fills missing values with the mean of the column", "Forward fills — propagates the last valid observation forward", "Fills missing values with zero", "Drops rows containing any missing values"], "correct": 1, "explanation": "ffill() (forward fill) propagates the last valid observation forward to fill gaps. This is commonly used in time series data where the previous value is a reasonable estimate for missing entries."}]'></div>

<div class="flashcard-deck" data-deck-id="pandas-essentials" data-cards='[{"front": "What is the key difference between loc and iloc slicing?", "back": "loc uses label-based indexing with inclusive ends. iloc uses integer positions with exclusive end."}, {"front": "What is the default join type in pd.merge()?", "back": "Inner join (how=inner). Unmatched rows are silently dropped, so always check length before and after merging."}, {"front": "What does df.groupby().transform() return compared to df.groupby().agg()?", "back": "transform returns a Series with the same index as the original (broadcasts group result). agg returns one row per group."}, {"front": "How do you create a conditional column with multiple conditions in pandas?", "back": "np.select() with a list of boolean conditions and corresponding choices, plus an optional default value."}, {"front": "What does df.ffill() do?", "back": "Forward fill propagates the last valid observation forward to fill missing values. Common in time series data."}, {"front": "When should you use the category dtype in pandas?", "back": "For low-cardinality string columns to save memory and speed up groupby operations."}, {"front": "What is the difference between pd.merge() and df.join()?", "back": "merge joins on columns by default. join joins on the index. Both support SQL-style joins."}]'></div>
