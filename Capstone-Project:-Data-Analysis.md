# Part 1
The data set comes from here: https://www.kaggle.com/valeriovaccaro/cryptocoinshistoricalprices/data
From the description:  All this dataset comes from coinmarketcap historical pages, grabbed using an R script. 

This data set is interesting because it collects all the non-standard (exotic) coins.  The set creator asks the question: are there any exotic coins worth investing in?

## Part 1 Data Description

The data contains several columns: date, the opening price, the high price, the low price, the close price, the volume of trade (on that day), the market cap (the total amount of coins available), the coin in question and the change that day between opening and closing price as a directional percentage of the opening price (negative or positive percentage).

All this data is a huge amount of activity.

```python
df.describe()

#results:
	Unnamed: 0	Open	        High	        Low	        Close	        Delta
count	722170.000000	7.216960e+05	7.216700e+05	7.217250e+05	7.216960e+05	721679.000000
mean	361085.500000	4.074847e+01	4.230510e+01	3.998788e+01	4.080070e+01	0.166696
std	208472.666288	1.162591e+03	1.191244e+03	1.173180e+03	1.163235e+03	55.001346
min	1.000000	2.500000e-09	3.200000e-09	9.200000e-14	2.000000e-10	-0.999963
25%	180543.250000	5.620000e-04	6.590000e-04	4.830000e-04	5.630000e-04	-0.068675
50%	361085.500000	9.343000e-03	1.086500e-02	8.124000e-03	9.358000e-03	0.000000
75%	541627.750000	1.414140e-01	1.606507e-01	1.243870e-01	1.415610e-01	0.065693
max	722170.000000	9.991780e+04	9.947900e+04	9.937920e+04	9.990380e+04	34513.333333
```

Some of the data is bound to be unusable.  To find out how much is unusable we can run this code to count the number of NaN for each column.

```python
print(df.isnull().sum())

#results
Unnamed: 0      0
Date            1
Open          474
High          500
Low           445
Close         474
Volume          0
Market.Cap      0
coin            0
Delta         491
dtype: int64
````
This isn't too bad, especially when you consider how big this dataset is:

```python
print(len(df))

#results:
722170
```

With this many rows, we also want to see also how detailed the time is.  The dates are by day.  Looking only at BTC, the dates range from 4/28/2013 to 5/20/2018.  As 5/20/2018 is in the future, it's not useable.  While bitcoin is relatively new, 2013 isn't when BTC started.  This limited date range means most of the data are from very exotic coins, as the number of coins has been increasing with time.

Also, this is the kind of data we have:

```python
df.dtypes

#results:
Unnamed: 0      int64
Date           object
Open          float64
High          float64
Low           float64
Close         float64
Volume         object
Market.Cap     object
coin           object
Delta         float64
dtype: object
```

So to get some statistics on how much info we have on each coin:

```python
df_coin_count = df.groupby('coin').nunique()
print(df_coin_count)
```
I omit the results here because it's a lengthy list (https://github.com/alexanderlee08/data-science-class/wiki/Capstone-Project:-Data-Analysis---Results-for-nunique) So there's an overwhelming amount of data here for an equally overwhelming number of coins at 1507 unique coins (some of which have only 1 entry).  We need to to find a way to focus on just a few key coins.

To do so, we should consider some lines of inquiry before focusing on some coins.

## Part 1 Considerations:

1. Since investments have to consider opportunity cost in order to determine profitability, I need a baseline to compare coin values with.  I choose BTC as a baseline because it's the most widely known.  I am assuming that because we know BTC, there would be no point in searching out and investing in an exotic coin if BTC provided the best opportunity.  Therefore questions 1 and 2 will be asked in reference to whatever BTC does.

2. The values of exotic coins are going to be less than BTC per coin.  However, investment isn't about the absolute value but rather about the rate of change.  A coin worth $1000 at opening and $1100 at closing is worth more than a coin that is $10 at opening and $20 at closing, however, the second coin is a better investment.  The first coin increased 10 times the second coin in absolute value however in relative value, the first coin increased only 10% whereas the second coin increased 100%.

3. Since BTC is to provide a baseline, the only coins I will consider will be within a timeframe of BTC's activity.  Since the dataset is so large, for questions 1 and 2, I am only going to consider coins active within the time period of 2015, 2016, 2017 and the first month of 2018. 

## Part 1 Analysis of Data with Considerations

Since investment opportunity is what we are examining, relative changes in value are more important than absolute value.  Change in value between opening and closing per day is less interesting than the absolute difference in value between the high and low of that day.  Considerations will be further examined in the questions we ask in Part 2.

## Part 1 Data Formating

The first step to do is to read the data.

```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

iter_csv = pd.read_csv('Google Drive/CryptocoinsHistoricalPrices.csv', chunksize=1000)
df = pd.concat([chunk for chunk in iter_csv])
```

The second step is to parse the data by date.

```python
df['Date'] = pd.to_datetime(df['Date'])
in_range = df[df["Date"].isin(pd.date_range("2015-01-01", "2018-01-31"))]
```

The third step is to group the data by coin and describe the data to see which coins we might consider for our analysis.  The most interesting coins would be ones which have a high variance between high and low.


# Part 2

In terms of profit, there are two strategies I will consider with one overall inquiry.  There are two main strategies for making a profit: playing the market vs buying and holding.  Playing the market refers to traders who seek to profit from rises _and falls_ in values of coins.  Investors who only seek to gain from a rise in price are investors who want a buy and hold strategy.

Question 1 will focus on playing the market whereas question 2 will focus on buying and holding.  Question 3 will an exploratory question about predicting the change in value in the market. 

I ask these questions:

## Part 2 Question 1
Which coins are good investments in terms of playing the market?  

### Part 2 Question 1 Analysis
The coins that are good investments for playing the market will show volatility relative to BTC.  High volatility allows options traders to make money on up and down swings in price.  Dramatic changes in price are great opportunities for making a buck, but if the coin's high variance is due to a few dramatic outliers than this coin is not a good investment for playing the market as it is very difficult if not impossible to predict the occurrence of outliers.  Rather, a coin should have a nice fat interquartile range.  While a big interquartile range is not sufficient to demonstrate volatility (a historic chart would be needed, which is answered in question 2) a fat interquartile might be favorable to show frequent instances of a change in value -- although if these changes were in ascending order (information not available with a boxplot) -- then this coin may be a better pick for investors looking to buy and hold.

To generate this: 

```python
#This function will calculate the difference between high and lows per each row.  This information will yield many columns, which are grouped by coin.  What we want is the variance of each coin, not each day.

def func(row):
    return row['High'] - row['Low']

coin_flunctuations = in_range.groupby('coin').apply(func)
print(coin_fluctuations.groupby('coin').var().sort_values(ascending=False))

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

As it turns out there are only a few coins that have higher variability than BTC: BTWTY, NANOX, 42, RMC, CEFS, XOT, PBT, BITBTC, IDXM, TER.  But is this variance evidence of high volatility?  Since the calculation included the entire dataset within the range, might there have been just a handful of days during which each of these coins had extreme values, throwing off the entire variability?  To figure this out, we can do a box plot for each of these coins.

```python
coins = ['BTWTY', 'NANOX', '42', 'RMC', 'CEFS', 'XOT', 'PBT', 'BITBTC', 'IDXM', 'TER']

for coin in coins:
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    in_range[in_range['coin'] == coin].boxplot(column='High')
    plt.subplot(1, 2, 2)
    in_range[in_range['coin'] == coin].boxplot(column='Low')

    plt.show()
```
The following is a brief analysis of boxplots.  Boxplots, however, do not give information on historical trends.  So I supplement this analysis with a plot of the difference between high and low vales per day per coin.  If the difference is erratic but centered around a median value than that will give the investor plenty of opportunity.  If the difference is a gradual change, then that doesn't afford much market play and the median value is not of great interest.

This is the code for the plot of the high-low delta per day.

```python
coins = ['BTC', 'BTWTY', 'NANOX', '42', 'RMC', 'CEFS', 'XOT', 'PBT', 'BITBTC', 'IDXM', 'TER']
import math

#This function calculates the change in daily value but also returns a NaN so as to show missing data.

def funct(high, low):
    if (math.isnan(high) or math.isnan(low)):
        return float('nan')
    else:
        return high - low

for coin in coins:
    plt.figure(figsize=(18, 8))
    ordered = in_range[in_range['coin'] == coin].sort_values(by=['Date'], ascending=True)
    ordered['NewDelta'] = ordered.apply(lambda x: funct(x['High'], x['Low']), axis=1)
    plt.plot(ordered['Date'], ordered['NewDelta'], color='red')
    plt.ylabel('Change per day')
    plt.title(coin)
    plt.show()
```

Further analysis will be given in answer to the 2nd questions as answering that question will be informed by historical charts.  Using historical charts we will decide which coins are worthwhile to look at.  From there we will compare the boxplot of the interquartile (of the change in value per day) and then use a histogram to show the quantities of the change in value per day of the coins with the most promising interquartile.

### Part 2 Question 1 BTWTY
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTWTY%20plot%20delta.png)

When we plot out the history of the closing dates, we actually see that this sample data is no good as this coin is missing lots of data, so we can't do much of an analysis.  I will not consider this coin from this point on.

### Part 2 Question 1 NANOX
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX%20plot%20delta.png)

This data is far more promising in showing a wider range of volatility since there are no outliers.  Rather, we have a nice change in vertical throughout.

When plotting the history, we see that there is plenty of data missing but there is still an opportunity for investment.  The change isn't a dramatic difference daily, so it's not as ideal for a day trader but there is still some good movement. 

### Part 2 Question 1 42
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20plot%20delta.png)

The history shows that most of this coin had no movement.  Towards the end of the analysis range, there is some nice dramatic movement that affords an opportunity, so we will take a closer look at this coin.

### Part 2 Question 1 RMC

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20plot%20delta.png)

This coin looks like there are some historic events that forced the value to change dramatically.  That's interesting, but the daily fluctuations look fairly tame.  When we look at a boxplot for this coin, we will look at only the interesting art, so as to ignore the zeros.

### Part 2 Question 1 CEFS
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20plot%20delta.png)

A historical plot of just this time range does show a nice daily change with plenty of area under the curve. 

While there are some nice ranges in movement, for some reason the variations seem to be getting tamer as we approach the present.  This coin also does not appear to have existed before this year, making it questionable as to whether or not this coin would be of interest for market makers in the future as the novelty of this coin may wear off.

This historic data suggest that this coin may be also increasing in value (as the chart shows the daily change), so this coin might be of interest to investors looking to invest in a coin and hold it.

### Part 2 Question 1 XOT
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/XOT%20plot%20delta.png)

This coin's variance might be skewed by the very high outlier in the chart.  Most of the daily activity has not allowed many variations in price, which doesn't make this coin very attractive.  We will look at a boxplot for this coin but ignoring the one spike.

### Part 2 Question 1 PBT
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20plot%20delta.png)

This coin has a few events in its history which afforded some abrupt jumps in value. There does seem to be a regular activity in change, which is a good sign of possible market play.

Since there are those two spikes, we can take the date range to be within 2017-10 and 2017-12.  This coin hasn't been around too long but if you consider after the right spike in 2017-12, the coin seems to continue fluctuating regularly.

### Part 2 Question 1 BITBTC
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BITBTC%20plot%20delta.png)

The name suggests that this is a fork of BTC.  That may be why most of the activity recently has been greater.  The active area to the right of the chart suggests plenty of range for play. We will look at a boxplot for this coin.

### Part 2 Question 1 IDXM
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/IDXM%20plot%20delta.png)

Although this coin has only been in existence for a month, this chart does indeed suggest that this coin would be a great investment, if the dramatic variation in value continues.  A month is not very long.  I will also not consider this coin from now on.

### Part 2 Question 1 TER
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/TER%20plot%20delta.png)

This chart shows that this coin is in fact not a good investment as for most of its history there has not been any changes in its value.  This coin is also not going to be considered here.

### Part 2 Question 1: Final Analysis
So of all the coins, we are going to compare the interquartile of their change in value.  Since it's hard to compare these coins with different timeframes, I picked the timeframe when they overlap, which was 2017-07 to 2017-12.  The reason for limiting the timeframe is that I wanted to pick a timeframe that would show activity, as many of these coins either did not exist before this date or there was no activity.  The boxplot is as follows.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BOX%203.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BOX%204.png)

When I adjusted the scale to be the same, it is clear that 42 has the biggest interquartile.  I could also show this with a histogram.

Between BITBTC, XOT and PBT and 42, we might want to ask which one of these is the best coin for market play?  I also picked a scale which would show the same values so as to more easily visualize a comparison between them.

```python
import math

def funct(high, low, date):
    if (math.isnan(high) or math.isnan(low)):
        print(date)
        return float('nan')
    else:
        return high - low

in_range_2017_11_2018 = df[df["Date"].isin(pd.date_range("2017-07-01", "2017-12-31"))]

plt.figure(figsize=(10, 5))
coin = '42'
x42_2017_2018 = in_range_2017_11_2018[in_range_2017_11_2018['coin'] == coin].sort_values(by=['Date'], ascending=True)
x42_2017_2018['NewDelta'] = x42_2017_2018.apply(lambda x: funct(x['High'], x['Low'], x['Date']), axis=1)
plt.subplot(1, 2, 1)
plt.hist(x42_2017_2018['NewDelta'])
plt.ylabel('Number of Ranges of Change per day')
plt.xlabel('Range of Change')
plt.xlim(0, 50000)
plt.title(coin)

coin = 'XOT'
XOT_2017_2018 = in_range_2017_11_2018[in_range_2017_11_2018['coin'] == coin].sort_values(by=['Date'], ascending=True)
XOT_2017_2018['NewDelta'] = XOT_2017_2018.apply(lambda x: funct(x['High'], x['Low'], x['Date']), axis=1)
plt.subplot(1, 2, 2)
plt.hist(XOT_2017_2018['NewDelta'])
plt.ylabel('Number of Ranges of Change per day')
plt.xlabel('Range of Change')
plt.xlim(0, 50000)
plt.title(coin)

plt.figure(figsize=(10, 5))
coin = 'PBT'
PBT_2017_2018 = in_range_2017_11_2018[in_range_2017_11_2018['coin'] == coin].sort_values(by=['Date'], ascending=True)
PBT_2017_2018['NewDelta'] = PBT.apply(lambda x: funct(x['High'], x['Low'], x['Date']), axis=1)
plt.subplot(1, 2, 1)
plt.hist(PBT_2017_2018['NewDelta'])
plt.ylabel('Number of Ranges of Change per day')
plt.xlabel('Range of Change')
plt.xlim(0, 50000)
plt.title(coin)

coin = 'BITBTC'
BITBTC_2017_2018 = in_range_2017_11_2018[in_range_2017_11_2018['coin'] == coin].sort_values(by=['Date'], ascending=True)
BITBTC_2017_2018['NewDelta'] = BITBTC.apply(lambda x: funct(x['High'], x['Low'], x['Date']), axis=1)
plt.subplot(1, 2, 2)
plt.hist(BITBTC_2017_2018['NewDelta'])
plt.ylabel('Number Changes')
plt.xlabel('Range of Change')
plt.xlim(0, 50000)
plt.title(coin)
```

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20-%20XOT%20hist%20v2.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20-%20BITBTC%20hist%20v3.png)

As the scales are adjusted to be the same, it becomes clear that 42 offers the greatest range of fluctuation overall even though the frequency of change for each coin is about the same.

### Part 2 Question 1 Conclusion

42 is the best investment for playing the market as it has the biggest interquartile for the difference in value change per day showed both with a boxplot and with a histogram.

## Part 2 Question 2
Which coins are good investments in terms of acquiring value passively?

### Part 2 Question 2 Analysis
Coins that passively acquire value means that these coins are good to buy and hold.  A high variance could suggest a dramatic rise in value but it also could suggest volatility.  Volatility doesn't concern a buy and hold investor.  What matters to this investor is how great the difference in value between when they buy a coin and when they sell it.

To determine the answer to this question (and to some extent to refine question #1) we need to see a historical chart that rises steadily from bottom left to top right.

However, since we know that BTC rises in volume historically, it would be best to compare this coin to BTC to see if the rate of rise is greater than BTC's rate in rise.  The charts in this section will overlay BTC's chart over the coin in question.

Again we will look at the coins from question #1 since they all have higher variance than BTC.

This is the code to show a plot of the daily close.  Since BTC is the baseline, along with these charts, we need to extract the first and last values to see which coin gave the best investment over the time period in question.

```python
BTC = in_range[in_range['coin'] == 'BTC'].sort_values(by=['Date'], ascending=True)
#I want to plot each of the charts against BTC for comparison, so I save this data in a different dataframe.

for coin in coins:
    plt.figure(figsize=(18, 8))
    BIT = in_range[in_range['coin'] == coin].sort_values(by=['Date'], ascending=True)
    plt.plot(BIT['Date'], BIT['Close'], color='b')
    plt.plot(BTC['Date'], BTC['Close'], color='r')
    #BTC is plotted second so that the red shows up against the blue.
    plt.ylabel('Value at Close')
    plt.title(coin)
    plt.show()
```
So for instance, I show BTC plotted against itself (red over blue), so this chart is all in red.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTC%20plot%20close.png)

Many of the coins don't have the same date range as BTC.  At first, I plotted them against BTC in terms of absolute value.  Later I show how well they did at a rate of increase within the period because the rate of return is of interest.  Finally, I show how often they presented a greater rate of change against BTC within the period.

So first, the absolute value comparison.

### Part 2 Question 2 BTWTY & NANOX, RMC & 42

To save space, I plotted these four coins together since their situation is the same.  I also chose the same time frame.  Although there is a lack of data, these coins trade at a much pricer range than BTC and have much more vertical change, so it would be a good investment.

Again, BTWTY was missing data whereas RMC had no trades to the left on its chart.

For reference, here is the code used to generate the charts above.

```python
in_range_2017_10_2018_01 = df[df["Date"].isin(pd.date_range("2017-07-01", "2018-01-15"))]

BTC = in_range_2017_10_2018_01[in_range_2017_10_2018_02['coin'] == 'BTC'].sort_values(by=['Date'], ascending=True)

plt.figure(figsize=(18, 8))
plt.subplot(1, 2, 1)
#BTC = in_range[in_range['coin'] == 'BTC'].sort_values(by=['Date'], ascending=True)
NANOX = in_range_2017_10_2018_01[in_range_2017_10_2018_01['coin'] == 'NANOX'].sort_values(by=['Date'], ascending=True)
plt.plot(NANOX['Date'], NANOX['Close'], color='b')
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.ylabel('Value at Close')
plt.title('NANOX')

plt.subplot(1, 2, 2)
BTWTY = in_range_2017_10_2018_01[in_range_2017_10_2018_01['coin'] == 'BTWTY'].sort_values(by=['Date'], ascending=True)
plt.plot(BTWTY['Date'], BTWTY['Close'], color='b')
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.ylabel('Value at Close')
plt.title('BTWTY')

plt.show()

#plt.figure()
fig, (ax1, ax2) = plt.subplots(figsize=(18, 8), nrows=2, sharey=True)
ax1 = plt.subplot(1, 2, 1)
#BTC = in_range[in_range['coin'] == 'BTC'].sort_values(by=['Date'], ascending=True)
RMC = in_range_2017_10_2018_01[in_range_2017_10_2018_01['coin'] == 'RMC'].sort_values(by=['Date'], ascending=True)
plt.plot(RMC['Date'], RMC['Close'], color='b')
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.ylabel('Value at Close')
plt.ylim((-2500,100000))
plt.title('RMC')

ax2 = plt.subplot(1, 2, 2)
x42 = in_range_2017_10_2018_01[in_range_2017_10_2018_01['coin'] == '42'].sort_values(by=['Date'], ascending=True)
plt.plot(x42['Date'], x42['Close'], color='b')
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.ylabel('Value at Close')
plt.title('42')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX-BTWTY%20plot%20close%20v2.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20-%2042%20plot%20close%20v3.png)

From these four charts, you can see again, that the first two are missing data.  Despite RMC's movement, 42 clearly shows a higher value from start to finish.

### Part 2 Question 2 CEFS & XOT & PBT & IDXM & TER

I used a similar code as above to generate these two subplots.  All five of these coins did not fare well against BTC in terms of absolute value.  IDXM did not have enough data to really compare so I did not bother charting it.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20-%20XOT%20plot%20close%20v2.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/TER%20-%20PBT%20plot%20close%20v2.png)

You can see that CEFS even dropped in value even if it remained above zero.  Since the data is sparse for some of these coins, it's difficult to determine just if they were worth investing and holding.

### Part 2 Question 2 BITBTC

Since BITBTC is a fork of BTC, I treat it separately.  I would expect that as a fork, BITBTC would look very much like BTC.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BITBTC%20plot%20close.png)

You can see that its value matches BTC, but since I had python draw BTC last, you can see clearly that BITBTC has a slightly better value than BTC even if its fate is still tied with BTC in terms of fluctuations.  So it isn't clear if BITBTC offers a better rate.

The question of rate is addressed next.

### Part 2 Question 2 Final Analysis: Which rate?
The question of which coin offers the best buy and hold is really a question as to which coin provides the greatest change in rate within the period between 2017-07 and 2017-12.  Here there are several considerations.  We could consider the normalization of daily delta and the total delta in the period.

The code for the normalization of the daily relative change is below.  We exclude NANOX and BTWTY since both are missing a lot of data.  Instead, we include PBT.  We expect that 42 and RMC will show the highest daily deltas.  Note the date range here is July 2017 to Dec 2017.

```python
RMC = df[(df['Date'] > '2017-07-01') & (df['Date'] < '2017-12-31') & (df['coin'] == 'RMC')]
BTC = df[(df['Date'] > '2017-07-01') & (df['Date'] < '2017-12-31') & (df['coin'] == 'BTC')]
x42 = df[(df['Date'] > '2017-07-01') & (df['Date'] < '2017-12-31') & (df['coin'] == '42')]
PBT = df[(df['Date'] > '2017-07-01') & (df['Date'] < '2017-12-31') & (df['coin'] == 'PBT')]
BITBTC = df[(df['Date'] > '2017-07-01') & (df['Date'] < '2017-12-31') & (df['coin'] == 'BITBTC')]

plt.figure(figsize=(20, 2))
plt.subplot(1, 5, 1)
plt.hist(RMC['Delta'])
plt.xlabel('Delta Value')
plt.ylabel('Number of occurances')
plt.ylim(0, 150)
plt.title('RMC')

plt.subplot(1, 5, 2)
plt.hist(BTC['Delta'])
plt.xlabel('Delta Value')
plt.ylim(0, 150)
plt.title('BTC')

plt.subplot(1, 5, 3)
plt.hist(x42['Delta'])
plt.xlabel('Delta Value')
plt.ylim(0, 150)
plt.title('42')

plt.subplot(1, 5, 4)
plt.hist(PBT['Delta'])
plt.xlabel('Delta Value')
plt.ylim(0, 150)
plt.title('PBT')

plt.subplot(1, 5, 5)
plt.hist(BITBTC['Delta'])
plt.xlabel('Delta Value')
plt.ylim(0, 150)
plt.title('BITBTC')
plt.show()
```
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20-%20BTC%20-%2042%20-%20PBT%20-%20BITBTC%20normal%20v2.png)

The plots look similar but RMC is clearly the expected highest delta.  If you look at the history of RMC, you'll see some pretty aggressive fluctuations, but that is ***for this period*** (the latter half of 2017).

The next calculation is for the ***total*** relative change in the period, which is 2015 to 2018.

```python
final_change = list()
coins = ['BTC', 'BTWTY', 'NANOX', '42', 'RMC', 'CEFS', 'XOT', 'PBT', 'BITBTC', 'IDXM', 'TER']

for coin in coins:
    dfcoin = in_range[in_range['coin'] == coin].sort_values(by=['Date'], ascending=True)
    first = dfcoin['Open'].first_valid_index()
    last = dfcoin['Close'].last_valid_index()
    final_change.append(dict({"coin": dfcoin.iloc[0]['coin'], "Delta": (first - last) / first, "percent_increase": (last / first)}))
    #although we now have all the data we want, we need to sort it to see which coin changed in the greatest %.
sorted(final_change, key=lambda x: x['Delta'], reverse=True)

#results:
[{'Delta': 0.9715271786022434, 'coin': 'BTC'},
 {'Delta': 0.0036016585134973043, 'coin': '42'},
 {'Delta': 0.002685201019967992, 'coin': 'BITBTC'},
 {'Delta': 0.0007661648558550481, 'coin': 'PBT'},
 {'Delta': 0.000483541347346909, 'coin': 'RMC'},
 {'Delta': 0.00041743774601701096, 'coin': 'XOT'},
 {'Delta': 0.0003095251729084997, 'coin': 'TER'},
 {'Delta': 0.00022585959504703193, 'coin': 'NANOX'},
 {'Delta': 0.00021297251548199552, 'coin': 'BTWTY'},
 {'Delta': 3.430531732418525e-05, 'coin': 'CEFS'},
 {'Delta': 1.87635155948269e-05, 'coin': 'IDXM'}]
```
These results present the greatest relative change in value in the period, of which BTC was the greatest, which means that BTC is the best hold for the ***entire*** period.  This is not too surprising since BTC is the most widely traded coin.  It also has the greatest amount of value in it for the entire range of 2015-2018.

### Part 2 Question 2 Conclusion

Since I change the period for analysis in each area, since many of the coins have lengthy periods of non-interest, it might seem difficult to compare them.  For a buy a hold strategy, BITBTC looks like it has a greater value, although RMC has a greater daily delta (for a limited time) whereas BTC has the greatest overall delta for the entire time range.  While for a practical investor for this strategy, however, again it does depend on when they get into the market and when they leave.  However to answer this question, we want to find the coin with the most promise, which means that recent history counts more than less recent history.  All the zeros in the chart from years ago matter less than strong recent activity.

For that reason (of recent history), RMC appears to be the best buy since it has the greatest change in rate and trends seem to suggest that all coins have more activity now than before.

This brings us to the last question for Part 2.

## Part 2 Question 3
Are the relative changes in a coin's value impacted by changes in a coin's volume?

This question is about prediction, not about historical trends, so I am not sure I can answer this conclusively.  Nonetheless, here is my attempt.

Since we are not looking at any particular coin, we might be able to do this test on all the data... however given the past analysis, I already know that many coins have no values or they are missing values.  Since I am not sure which coins are full of junk data, or if there is any regularity, I decide to pick the one coin that I know that doesn't have junk data. I decide to look at BTC.

As a market volume and a delta (daily change in value), we can compare the two as a ratio, with the delta as Y and the market volume as X.

As it turns out, the first issue is that the panda CSV read function read the column volume as a string.  We need to cast volume as float64 to do mathematical operations and to chart it.  The code for this is

```python
def strflo(text):
    if ((text == '-') or (text == '') or (text == 'No data was found for the selected time period.')):
        return 0.0
    else:
        return float(text.replace(',', ''))

iter_csv = pd.read_csv('Google Drive/Python/CryptocoinsHistoricalPrices.csv', converters={'Volume':strflo},chunksize=1000)
df = pd.concat([chunk for chunk in iter_csv])
```

To confirm that Volume is of type float64:

```python
df.dtypes

#results:
Unnamed: 0      int64
Date           object
Open          float64
High          float64
Low           float64
Close         float64
Volume        float64
Market.Cap     object
coin           object
Delta         float64
dtype: object
```

Having confirmed that Volume is float64 we can proceed to chart BTC.

What we expect to see is a relationship where the total trades in a day are related in some way to the change in volume traded that day.  Speculatively, more volume activity in a day suggests that the market is shifting in value one way or another.  It's also possible that the market would maintain an equilibrium.

Since we are comparing changes in volume with changes in value, we should also calculate the relative volume change from the absolute volume value given in the data.

If there was a direct correlation, we should see a nice curve in a scatter plot between changes in volume with changes in value.

```python
#First BTC is extracted between the desired date range and then sorted by date. 
BTC = df[(df['coin'] == 'BTC') & (df['Date'] < '2018-02-01') & (df['Date'] > '2015-01-01')].sort_values(by=['Date'], ascending=True)
#Next we store the previous value with the data in question
BTC['previous_v'] = BTC['Volume'].shift(1)

#Now we process the data to get the delta v.
def dv(v, pv):
    if (pv != float(np.nan)):
        return (v - pv) / pv
    else:
        return float(0)

BTC['delta_v'] = BTC.apply(lambda x: dv(x['Volume'], x['previous_v']), axis=1)

plt.figure(figsize=(18, 16))
plt.scatter(y = BTC['delta_v'], x = BTC['Delta'])
plt.ylim(-3, 15)
plt.xlabel('Change in Value per Day')
plt.ylabel('Change in Volume per Day')
plt.title('BTC change in value per volume per day')
```

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTC%20delta%20v%20v2.png)

There does not seem to be a curve at all.  In fact, we have a fairly flat blob, where there is often no dramatic change in volume relative to a change in value.  Even more surprisingly, there are a few days where there is a big change in volume but no change in value.  It's possible that during some days with much volume trading, traders jump onto a hot market and through excessive trading even out any gains or losses during the day.

To test this, we can run a ttest.

```python
from scipy.stats import ttest_ind
print(ttest_ind(BTC['delta_v'], BTC['Delta'], equal_var=False, nan_policy='omit'))

#results:
Ttest_indResult(statistic=-2.7520538674247663, pvalue=0.006017399746267447)
```

The pvalue is so small but statistic is close to 0.  There is plenty of overlap in the sample population but the pvalue shows there isn't any real correlation between the two.

## Part 2 Question 3 Conclusion

My conclusion at this point is that there isn't an obvious correlation between change in volume and change in price since daily changes in value seem independent that of changes in volume.

# Part 3

Since there are so many coins to look at, it's a little overwhelming.

Here are some more questions that could be done:

Do fluctuations in one coin correlate to fluctuations in another coin?  (Intuitively coins that are forks of each other might be vulnerable to the same kinds of events.  Additionally, coins that are for the same industry, such as blogging or social media, might also be influenced by the same kind of events.  To test for whether one coin causes another coin to change, we'd have to get details on external events and how the coin is used to capture what kinds of exchanges/activities.)

Does the limit of the number of coins for future mining influence the coin's accumulated value?  (For this, we'd have to get the limit of possible future coins as well.)

What does forking do to the value of a coin?  (To answer this, we would need to know which coins are forks of which other coins and when they forked.)   

Why do most of the coins show dramatic rises?  (To answer this, we would need historic data on the history of each coin.)

Does intensive trading impact the value of the coin? (To answer this, we would need historic data on how often a coin was traded on each day.)

Why do some coins like Sport or CYC lack movement?  (I assume it has to do with lack of trading, but it could have external factors as well, especially if a coin was meant for a specific use in a specific industry, like social media.)

Does trading in some coins impact the value in other coins? (Again I would need historic data for this.)

I assume that since BTC was around for so long, it's value is much more so than most of these exotic coins. Is BTC's rate of change impacted as new coins are introduced and more value is generated from nothing?  (To answer this, we'd need data on when each coin started.)

To answer this last question, which seems to encompass all the other questions -- I would need to find out the volume of trading, the total value of each coin per day, and note the relationship of each of the coins.  I don't think I can do this by myself, so it would be best to find a way for a program to track all this information and then graph it.  I imagine it would look like a spreading tree, but I would also ideally need to see how much of what people sold in order to buy other coins, or if selling coins or trading coins had much impact on the value of the coins, or if the coins' values had something to do with outside influences such as politics of the day or the economy of a given country.

This concludes the Data Analysis Capstone Project.