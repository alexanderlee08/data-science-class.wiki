```python
import pandas as pd
import numpy as np
import statistics

df = pd.DataFrame()
df = [14, 12, 11, 10, 8, 8, 6]
np.mean(df) #9.857142857142858
np.median(df) #10
statistics.mode(df) #8
v = np.var(df) #6.408163265306122
s = v ** 0.5 #2.531435020952764
np.std(df, ddof =1)/np.sqrt(len(df)) #1.0334540197243192
```
I would pick Mean, since the standard error is not that big and its close to median.

```python
df = [14, 12, 11, 10, 8, 8, 7]
print(sum(df)/len(df))
np.median(df)
statistics.mode(df)
np.var(df)
v = np.var(df)
s = v ** 0.5
print(s)
np.std(df, ddof =1)/np.sqrt(len(df))
```
Mean and Median are the same now.  Variance has lowered and Standard Deviation and Standard Error lowered, suggesting that the curve is more regular now.

```python
df = [14, 12, 11, 10, 8, 1, 7]
print(sum(df)/len(df))
np.median(df)
statistics.mode(df)
np.var(df)
v = np.var(df)
s = v ** 0.5
print(s)
np.std(df, ddof =1)/np.sqrt(len(df))
```
I would still pick mean, although variance, standard deviation and standard error have all increased.

I've never heard of SciPhi Phantastic.  Assuming that the other magazines were representative of adult American populations, I would say that that the average might be 20% since this question has 3 magazines that obviously average to 20%.

See work without python: https://docs.google.com/spreadsheets/d/1NOHNHZJIi9z11Cdxy57IoaiqOZcD_CHy8MIMMD5ZbJw/edit?usp=sharing