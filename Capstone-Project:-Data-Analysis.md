# Part 1
The data set comes from here: https://www.kaggle.com/valeriovaccaro/cryptocoinshistoricalprices/data
From the description:  All this dataset come from coinmarketcap historical pages, grabbed using just an R script. 

This data set is interesting because it collects all the non-standard coins.  The set creator asked if there were any exotic coins worth investing in.

The data contains several columns: a day, the opening price, the high price, the low price, the close price, the volume of trade, the market cap, the coin and the change that day between opening and closing price.

## Part 1 Considerations:

1. Since investments have to consider opportunity cost, I need a baseline to compare the coin values to.  I choose BTC because it's the most widely known.  I am assuming that because we know BTC, there would be no point in searching out and investing in an exotic coin if BTC provided the best opportunity.  Therefore all the questions to be asked will be in reference to whatever BTC does.

2. The values of exotic coins are going to be less than BTC per coin.  However, investment isn't about the absolute value but rather about the rate of change.  A coin worth $1000 opening at and closing at $1100 is worth more than a coin that is opening at $10 and closing at $20 but the second coin is a better investment.  The first coin increased 10% whereas the second coin increased 100%.

3. Since BTC is to provide a baseline, the only coins I will consider will be within a timeframe of BTC's activity.  Since the dataset is so large, I am only going to consider coins active within the time period of 2016, 2017 and the first month of 2018. 

## Part 1 Analysis of Data with Considerations

Since investment opportunity is what we are examining, changes in value are more important than absolute value.  Change in value between opening and closing at the day is less interesting than value between high and low that day.  Also, capturing the range of value for a coin within a month is also of interest as is seeing the mean value of a coin within a day.  Considerations will be further examined in the questions we ask in Part 2.

## Part 1 Data Description

The first step to do is to read the data.

```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

iter_csv = pd.read_csv('Google Drive/CryptocoinsHistoricalPrices.csv',chunksize=1000)
df = pd.concat([chunk for chunk in iter_csv])
```

The second step is to parse the data by date.

```python
df['Date'] = pd.to_datetime(df['Date'])
in_range = df[df["Date"].isin(pd.date_range("2015-01-01", "2018-01-31"))]
```

The third step is to group the data by coin, and describe the data to see which coins we might consider for our analysis.  The most interesting coins would be ones which have a high variance between high and low.


# Part 2

I ask these questions:

## Part 2 Question 1
Which coins are good investments in terms of playing the market?

The coins that are good investments for playing the market will show volatility relative to BTC.

To generate this: 

```python
def func(row):
    return row['High'] - row['Low']
#This function will calculate the difference between high and lows per each row.  This information will yield many columns, which are groupedby coin.  What we want is the variance of each coin not each day.

test = in_range.groupby('coin').apply(func)
print(test.groupby('coin').var().sort_values(ascending=False))

#results:
coin
BTWTY        3.315220e+08
NANOX        2.290212e+08
42           1.956618e+07
RMC          1.096905e+07
CEFS         2.739782e+06
XOT          1.312611e+06
PBT          1.285218e+06
BITBTC       1.047588e+06
IDXM         7.368643e+05
TER          4.348785e+05
BTC          1.828185e+05
```

As it turns out there are only a few coins that have higher variability than BTC: BTWTY, NANOX, 42, RMC, CEFS, XOT, PBT, BITBTC, IDXM, TER.  We can show their history relative to bitcoin to verify their relative volitility.



2. Which coins are good investments in terms of acquiring value passively?

Coins which show lots of blue in the chart above 1, or a very aggressive var like NET.

3. Does fluctutation in coins correlate with fluctuations in other coins?  

This seems to be the case when you eyeball the volume, but it's hard to tell.  BTC has one big spike 


### part 3

Since there are so many coins to look at, it's a little overwhelming.

Here are some more questions that could be done:

What does forking do to the value of a coin?  (To answer this, we would need to know which coins are forks of which other coins and when they forked.)   

Why do most of the coins show dramatic rises?  (To answer this, we would need historic data on the history of each coin)

Does intensive trading impact the value of the coin? (To answer this, we would need historic data on how often a coin was traded on each day)

Why do some coins like Sport or CYC lack movement?  (I assume it has to do with lack of trading.)

Does trading in some coins impact the value in other coins? (Again I would need historic data for this.)

I assume that since BTC was around for so long, it's value is much more so than most of these exotic coins. Is BTC's rate of change impacted as new coins are introduced and more value is generated from nothing?

To answer this last question, which seems to encompass all the other questions -- I would need to find out the volume of trading, the total value of each coin per day, and note the relationship of each of the coins.  I don't think I can do this by myself, so it would be best to find a way for a program to track all this information and then graph it.  I imagine it would look like a spreading tree, but I would also ideally need to see how much of what people sold in order to buy other coins, or if selling coins or trading coins had much impact on the value of the coins... or if the coins' values had something to do with outside influences such as politics of the day or the economy of a given country.