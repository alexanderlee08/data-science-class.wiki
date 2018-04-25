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
Which coins are good investments in terms of playing the market?  Playing the market refers to traders who seek to profit from rises _and falls_ in values of coins.  Investors who only seek to gain from a rise in price are investors who want a buy and hold strategy.

### Part 2 Question 1 Analysis
The coins that are good investments for playing the market will show volatility relative to BTC.  High volatility allows option traders to make money on up and down swings in price.  Dramatic changes in price are great opportunities for making a buck, but if the coin's high variance is due to a few dramatic outliers than this coin is not a good investment for playing the market as it is very difficult if not impossible to predict the occurrence of outliers.  Rather, a coin should have a nice fat interquartile range with much overlap.  While a big interquartile range is not sufficient to demonstrate volatility (a historic chart would be needed, which is answered in question 2) a fat interquartile range would be favorable to show frequent instances of a change in value -- although if these changes were in ascending order -- then this coin would better a better pick to investors looking to buy and hold.

Another case, which would be indicative of **strong** violatility would be if the interquartiles for the high and low charts were separated.  Such a separation would suggest that the coin actually fluctuates dramatically between values in separate ranges on a daily basis.  Daily activity of this sort would provide ample opportunity for investors looking to play the market.

To generate this: 

```python
#This function will calculate the difference between high and lows per each row.  This information will yield many columns, which are grouped by coin.  What we want is the variance of each coin, not each day.
def func(row):
    return row['High'] - row['Low']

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

As it turns out there are only a few coins that have higher variability than BTC: BTWTY, NANOX, 42, RMC, CEFS, XOT, PBT, BITBTC, IDXM, TER.  But is this variance evidence of high volitility?  Since the calculation included the entire dataset within the range, might there have been just a handful of days during which each of these coins had extreme values, throwing off the entire variability?  To figure this out, we can do a box plot for each of these coins.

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
The following is a brief analysis of box charts.  Box charts however, do not give information on historical trends.  So I supplement this analysis with a plot of the difference between high and low vales per day per coin.  If the difference is erratic but centered around a median value than that will give the investor plenty of opportunity.  If the difference is a gradual change, then that doesn't afford much market play.

This is the code for the plot of the high-low delta.

```python
coins = ['BTC', 'BTWTY', 'NANOX', '42', 'RMC', 'CEFS', 'XOT', 'PBT', 'BITBTC', 'IDXM', 'TER']
import math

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

Further analysis will be given in answer to the 2nd questions as answering that question will be informed by historical charts.

### Part 2 Question 1 BTWTY
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTWTY%20plot%20delta.png)

When we plot out the history of the closing dates, we actually see that this sample data is no good as this coin is missing lots of data, so we can't do much of an analysis.

### Part 2 Question 1 NANOX
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX%20box.png)

This data is far more promising in showing a wider range of volatility since there are no outliers.  Rather, we have a nice fat range.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX%20plot%20delta.png)

When plotting the history, we see that there is plenty of data missing but there is still an opportunity for investment.  The change isn't a dramatic difference daily, so it's not as ideal for a day trader but there is still some good movement. 

### Part 2 Question 1 42
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20plot%20delta.png)

The history shows that most of this coin had no movement.  Towards the end of the analysis range, there is some nice dramatic movement that affords an opportunity.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20box%20dif.png)

This boxplot is the range of change per day but only for the tail end of the plot.  We see the outliers really skew the standard deviations.

### Part 2 Question 1 RMC
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20plot%20delta.png)

This coin looks like there are some historic events that forced the value to change dramatically.  That's interesting, but the daily fluctuations look fairly tame.  When we do the box plot for just the tail end, we see the expected result: that the daily fluctuations are not zero, which is great, but there is definitely a skew in the chart due to these single dramatic rises.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20box%20dif.png)

```python
def funct(high, low, date):
    if (math.isnan(high) or math.isnan(low)):
        print(date)
        return float('nan')
    else:
        return high - low

in_range_2017_11_2018 = df[df["Date"].isin(pd.date_range("2017-11-01", "2018-01-31"))]

coin = 'RMC'
plt.figure(figsize=(10, 5))
rangeframe_2017_2018 = in_range_2017_11_2018[in_range_2017_11_2018['coin'] == coin].sort_values(by=['Date'], ascending=True)
rangeframe_2017_2018['NewDelta'] = rangeframe_2017_2018.apply(lambda x: funct(x['High'], x['Low'], x['Date']), axis=1)
plt.boxplot(rangeframe_2017_2018['NewDelta'])
plt.ylabel('Change per day')
plt.title(coin)
plt.show()
```

### Part 2 Question 1 CEFS
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20plot%20delta.png)

The history reveals that there are some nice ranges in movement although for some reason the variations seem to be getting tamer as time approaches the present.  This coin also does not appear to have existed before this year, making it questionable as to whether or not this coin would be of interest for market makers in the future as the novelty wears off.

A box plot of just this time range does show a nice daily change.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20box%20dif.png)

### Part 2 Question 1 XOT
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/XOT%20plot%20delta.png)

This coin's variance might be skewed by the very high outlier in the high chart.  Most of the daily activity has not allowed much variation in price, which doesn't make this coin very attractive.  To test this, I show a boxplot below from 2017-07 to 2018-01.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/XOT%20box%20dif.png)

Here we see that the majority of the variation is non-zero, with two standard deviations above zero.

### Part 2 Question 1 PBT
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20plot%20delta.png)

This coin has a few events in its history which afforded some abrupt jumps in value. There does seem to be regular activity in rise and fall, which is a good sign of possible market play.

Since there are those two spikes, we can take the date range to be within 2017-10 and 2017-12.  This coin hasn't been around too long but if you consider after the right spike in 2017-12, the coin seems to continue fluctuating regularly.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20box%20dif.png)

Despite this promising chart, when we look at the box plot, CEFS looks more favorable because the interquartiles are so much fatter.

### Part 2 Question 1 BITBTC
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BITBTC%20plot%20delta.png)

The name suggests that this is a fork of BTC.  That may be why most of the activity recently has been greater.  The fat area to the right of the chart suggests plenty of range for play.  When we look at the boxplot of the differences there between 2017-07 to 2018-01, we get this:

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BITBTC%20box%20dif.png)

### Part 2 Question 1 IDXM
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/IDXM%20plot%20delta.png)

Although this coin has only been in existence for a month, this chart does indeed suggest that this coin would be a great investment, if the dramatic variation in value continues.  A month is not very long.

### Part 2 Question 1 TER
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/TER%20plot%20delta.png)

This chart shows that this coin is in fact not a good investment as for most of its history there has not been any changes in its value.

### Part 2 Question 1: Further Analysis
Between BITBTC, XOT and PBT and 42, we might want to ask which one of these is the best coin for market play?

Since it's hard to compare these coins with different timeframes, I picked the timeframe when they overlap, which was 2017-07 to 2017-12.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20-%20XOT%20hist.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20-%20BITBTC%20hist.png)

Although the shape of the hist grams look the same (esp as the first bin has about the same number of changes), if you look at the value of change on the X axis, it's clear that 42 offers the greatest range of fluctutation overall even though the frequency of change for each coin is about the same.

## Part 2 Question 2
Which coins are good investments in terms of acquiring value passively?

### Part 2 Question 2 Analysis
The passive acquisition of value means that this coin is good to buy and hold.  High variance could suggest a dramatic rise in value but it also could suggest violatity.  Violatity doesn't concern a buy and hold investor.  To determine the answer to this question (and to some extent to refine question #1) we need to see a historic chart that rises steadily from bottom left to top right.

However, since we know that BTC rises in volume historically, it would be best to compare this coin to BTC to see if the rate of rise is greater than BTC's rate in rise.  Again we will look at the coins from question #1 since they all have higher variance than BTC.

This is the code to show a plot of the daily close.  Since BTC is the baseline, along with these charts, we need to decide what first and last values to see which coin gave the best investment over the time period in question.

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
So for instance, I show BTC plotted against itself, so it should be all in red.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTC%20plot%20close.png)

Many of the coins don't have the same date range as BTC.  At first I plot them against BTC in terms of absolute value.  Later I show how well they did as a rate of increase within the period, because the rate of return is of interest.  Finally I show often they presented a greater rate of change against BTC within the period.

So first, the absolute value comparison.

### Part 2 Question 2 BTWTY & NANOX, RMC & 42
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX-BTWTY%20plot%20close.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20-%2042%20plot%20close.png)

To save space, I plotted these four coins together since their situation is the same.  Although there is a lack of data, this coin trades at a much pricer range than BTC and has much more vertical change, so it would be a good investment.

For reference, here is the code used to generate the charts above.

```python
plt.figure(figsize=(18, 8))
plt.subplot(1, 2, 1)
#BTC = in_range[in_range['coin'] == 'BTC'].sort_values(by=['Date'], ascending=True)
NANOX = in_range[in_range['coin'] == 'NANOX'].sort_values(by=['Date'], ascending=True)
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.plot(NANOX['Date'], NANOX['Close'], color='b')
plt.ylabel('Value at Close')
plt.title('NANOX')

plt.subplot(1, 2, 2)
BTWTY = in_range[in_range['coin'] == 'BTWTY'].sort_values(by=['Date'], ascending=True)
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.plot(BTWTY['Date'], BTWTY['Close'], color='b')
plt.ylabel('Value at Close')
plt.title('BTWTY')

plt.show()

plt.figure(figsize=(18, 8))
plt.subplot(1, 2, 1)
#BTC = in_range[in_range['coin'] == 'BTC'].sort_values(by=['Date'], ascending=True)
RMC = in_range[in_range['coin'] == 'RMC'].sort_values(by=['Date'], ascending=True)
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.plot(RMC['Date'], RMC['Close'], color='b')
plt.ylabel('Value at Close')
plt.title('RMC')

plt.subplot(1, 2, 2)
x42 = in_range[in_range['coin'] == '42'].sort_values(by=['Date'], ascending=True)
plt.plot(BTC['Date'], BTC['Close'], color='r')
plt.plot(x42['Date'], x42['Close'], color='b')
plt.ylabel('Value at Close')
plt.title('42')

plt.show()
```

### Part 2 Question 2 CEFS & XOT & PBT & IDXM & TER

I used a similar code as above to generate these two subplots.  All four of these coins did not faire well against BTC in terms of absolute value.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20-%20XOT%20plot%20close.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20-%20IDXM%20plot%20close.png)

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/TER%20plot%20close.png)

You can see that CEFS even dropped in value even if it remained above zero.  Since the data is sparse for some of these coins, it's difficult to determine just if they were worth investing. as holding.

### Part 2 Question 2 BITBTC

Since BITBTC is a fork of BTC, I treat it separately.  You can see that its value matches BTC, but since I had python draw BTC last, you can see clearly that BITBTC has a slightly better value than BTC.  Its fate is still tied with BTC in terms of fluctuations.  So it isn't clear if BITBTC offers a better rate.

The question of rate is addressed next.

### Part 2 Question 2 Final Analysis: Which rate?
The question of which coin offers the best buy and hold is really a question as to which coin provides the greatest change in rate.  Of curiousity, we might also want to look at which coin increased in the greatest absolute value.  We don't need a chart to answer this question.  We only need to extract the opening value from the first valid value and then the last closing value from the last valid value within the range.

The code is done below:

```python
final_change = list()
coins = ['BTC', 'BTWTY', 'NANOX', '42', 'RMC', 'CEFS', 'XOT', 'PBT', 'BITBTC', 'IDXM', 'TER']

for coin in coins:
    dfcoin = in_range[in_range['coin'] == coin].sort_values(by=['Date'], ascending=True)
    i = 0
    while math.isnan(dfcoin.iloc[i]['Open']):
        i += 1
    first = dfcoin.iloc[i]['Open']
    i = -1
    while math.isnan(dfcoin.iloc[i]['Close']):
        i -= 1
    last = dfcoin.iloc[i]['Close']
    final_change.append(dict({"coin": dfcoin.iloc[0]['coin'], "first": first, "last": last, "change": (last / first), "absolute": (last - first)}))
    #although we now have all the data we want, we need to sort it to see which coin changed in the greatest %.
sorted(final_change, key=lambda x: x['change'], reverse=True)

#result: 
[{'absolute': 80941.78, 'change': 49.113188929573454, 'coin': '42', 'first': 1682.32, 'last': 82624.1},
 {'absolute': 10973.98, 'change': 34.75362942913386, 'coin': 'BITBTC', 'first': 325.12, 'last': 11299.1},
 {'absolute': 9900.66, 'change': 31.897079016352517, 'coin': 'BTC', 'first': 320.44, 'last': 10221.1},
 {'absolute': 569.14, 'change': 5.767465237058134, 'coin': 'XOT', 'first': 119.38, 'last': 688.52},
 {'absolute': 24891.09999999999, 'change': 1.347570188201847, 'coin': 'BTWTY', 'first': 71614.6, 'last': 96505.7},
 {'absolute': 2678.0, 'change': 1.0288239960305117, 'coin': 'NANOX', 'first': 92908.7, 'last': 95586.7},
 {'absolute': -1493.87, 'change': 0.8301310515393581, 'coin': 'IDXM', 'first': 8794.25, 'last': 7300.38},
 {'absolute': -2074.88, 'change': 0.6669074703731173, 'coin': 'CEFS','first': 6229.14, 'last': 4154.26},
 {'absolute': -1856.9899999999998, 'change': 0.6525418654691739, 'coin': 'PBT', 'first': 5344.5, 'last': 3487.51},
 {'absolute': -0.8142299999999999, 'change': 0.17063153745313203, 'coin': 'RMC', 'first': 0.9817469999999999, 'last': 0.167517},
 {'absolute': -4417.92, 'change': 0.00667772876279898, 'coin': 'TER', 'first': 4447.62, 'last': 29.7}]
```

Perhaps it is no surprise then that 42's chart offers the greatest increase in value for a buy an hold strategy by far.  What might be surprising is that BITBTC actually does offer a greater rate increase (which makes sense, since blue is above red).  It's also perhaps not too surprising that BTC is actually rated pretty highly.  Investors would tend to flock to BTC in greater numbers due to its popularity.  Since there is a mathematically limited number of total coins available, BTC's value would in theory rise as more and more coins are mined.

This brings us to the last question for Part 2.

## Part 2 Question 3
Which coin offers investors the best set of options between the two strategies thus analyzed?

In order to answer this question, we can try to balance the absolute rate of return with each coin's variance.


# Part 3

Since there are so many coins to look at, it's a little overwhelming.

Here are some more questions that could be done:

Does fluctuations in one coin correlate to fluctuations in another coin?

Does the limit of the number of coins for future mining influence the coin's accumulated value?

What does forking do to the value of a coin?  (To answer this, we would need to know which coins are forks of which other coins and when they forked.)   

Why do most of the coins show dramatic rises?  (To answer this, we would need historic data on the history of each coin)

Does intensive trading impact the value of the coin? (To answer this, we would need historic data on how often a coin was traded on each day)

Why do some coins like Sport or CYC lack movement?  (I assume it has to do with lack of trading.)

Does trading in some coins impact the value in other coins? (Again I would need historic data for this.)

I assume that since BTC was around for so long, it's value is much more so than most of these exotic coins. Is BTC's rate of change impacted as new coins are introduced and more value is generated from nothing?

To answer this last question, which seems to encompass all the other questions -- I would need to find out the volume of trading, the total value of each coin per day, and note the relationship of each of the coins.  I don't think I can do this by myself, so it would be best to find a way for a program to track all this information and then graph it.  I imagine it would look like a spreading tree, but I would also ideally need to see how much of what people sold in order to buy other coins, or if selling coins or trading coins had much impact on the value of the coins... or if the coins' values had something to do with outside influences such as politics of the day or the economy of a given country.