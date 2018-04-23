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
The coins that are good investments for playing the market will show volatility relative to BTC.  High volatility allows option traders to make money on up and down swings in price.  Dramatic changes in price are great opportunities for making a buck, but if the coin's high variance is due to a few dramatic outliers than this coin is not a good investment for playing the market as it is very difficult if not impossible to predict the occurances of outliers.  Rather, a coin should have a nice fat interquartile range with much overlap.  While a big interquartile range is not sufficient to demonstrate volitility (a historic chart would be needed, which is answered in question 2) a fat interquartile range would be favorable to show frequent instances of a change in value -- although if these changes were in ascending order -- then this coin would better a better pick to investors looking to buy and hold.

Another case, which would be indicative of **strong** violatity would be if the interquartiles for the high and low charts were separated.  Such a separation would suggest that the coin actually fluctates dramatically between values in separate ranges on a daily basis.  Daily activity of this sort would provide ample opportunity for investors looking to play the market.

To generate this: 

```python
def func(row):
    return row['High'] - row['Low']
#This function will calculate the difference between high and lows per each row.  This information will yield many columns, which are grouped by coin.  What we want is the variance of each coin, not each day.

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
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTWTY%20box.png)

At first glance, this data looks weird, since the low values are around the same area as the high.  This actually shows a lower volatility than what variance might suggest, since it's likely for the majority of the period, the value was relatively stable.  The high variance is probably due to the number of low whiskers on the low chart.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BTWTY%20plot%20delta.png)

When we plot out the history of the closing dates, we actually see that this sample data is no good as this coin is missing lots of data.

### Part 2 Question 1 NANOX
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX%20box.png)

This data is far more promising in showing a wider range of volatility since there are no outliers.  Rather, we have a nice fat range.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/NANOX%20plot%20delta.png)

When plotting the history, we see that there is plenty of data missing but there is still opportunity for investment.  The change isn't a dramatic difference daily, so it's not as ideal for a day trader but there is still some good movement. 

### Part 2 Question 1 42
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20box.png)

This chart looks strange.  It's possible that for most of the history this coin had a very low value.  The chart in question #2 will answer this question.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/42%20plot%20delta.png)

The history shows that most of this coin had no movement.  Towards the end of the analysis range, there is some nice dramatic movement that affords opportunity

### Part 2 Question 1 RMC
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20box.png)

This coin also has many outliers, which will throw off the variance analysis.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/RMC%20plot%20delta.png)

This coin looks like there are some historic events that forced the value to change dramatically.  That's interesting, but the daily fluctuations look fairly tame.  This explains the number of the many outliers in the box plot.

### Part 2 Question 1 CEFS
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20box.png)

This coin might be a good investment for playing the market.  An ideal candidate for playing the market, however, would have the interquartiles of both high and low overlapping more frequently.  

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/CEFS%20plot%20delta.png)

The history reveals that there are some nice ranges in movement although for some reason the variations seem to be getting tamer as time approaches the present.  This coin also does not appear to have existed before this year, making it questionable as to whether or not this coin would be of interest for market makers in the future as the novelty wears off.

### Part 2 Question 1 XOT
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/XOT%20box.png)

This coin's variance might be skewed by the very high outlier in the high chart.  Most of the values, however, appear to overlap, which is a positive sign of possible volatility.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/XOT%20plot%20delta.png)

The plot seems to verify that there was one major event.  Most of the daily activity has not allowed much variation in price, which doesn't make this coin very attractive.

### Part 2 Question 1 PBT
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20box.png)

This coin has better promise of violatity since the outer quartiles look to have a much greater range in overlap.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/PBT%20plot%20delta.png)

This coin has a few events in its history which afforded some abrupt jumps in value. There does seem to be regular activity in rise and fall, which is a good sign of possible market play.

### Part 2 Question 1 BITBTC
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BITBTC%20box.png)

While this coin has a wide range of values, the outliers are not of interest since they are difficult to predict.  A history should show how favorable the coin is.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/BITBTC%20plot%20delta.png)

The name suggests that this is a fork of BTC.  That may be why most of the activity recently has been greater.  The fat area to the right of the chart suggests plenty of range for play.

### Part 2 Question 1 IDXM
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/IDXM%20box.png)

This coin has a fairly large range in the outerquartles.  More importantly, the low and high interquartiles appear separated, meaning that this coin regularly stays in the same range on a daily basis but the coin will go up and down dramatically during the day.  This is the kind of coin an investor looking to play the market would appreciate.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/IDXM%20plot%20delta.png)

Although this coin has only been in existence for a month, this chart does indeed suggest that this coin would be a great investment, if the dramatic variation in value continues.  A month is not very long.

### Part 2 Question 1 TER
![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/TER%20box.png)

This coin is difficult to determine as most of the values are in a narrow margin at the bottom of the chart.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/TER%20plot%20delta.png)

This chart shows that this coin is in fact not a good investment as for most of its history there has not been any changes in its value.

## Part 2 Question 2
Which coins are good investments in terms of acquiring value passively?

### Part 2 Question 2 Analysis
The passive acquisition of value means that this coin is good to buy and hold.  High variance could suggest a dramatic rise in value but it also could suggest violatity.  Violatity doesn't concern a buy and hold investor.  To determine the answer to this question (and to some extent to refine question #1) we need to see a historic chart that rises steadily from bottom left to top right.

However, since we know that BTC rises in volume historically, it would be best to compare this coin to BTC to see if the rate of rise is greater than BTC's rate in rise.  Again we will look at the coins from question #1 since they all have higher variance than BTC.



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