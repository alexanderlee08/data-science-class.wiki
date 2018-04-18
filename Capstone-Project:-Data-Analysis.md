### part 1
The data set comes from here: https://www.kaggle.com/valeriovaccaro/cryptocoinshistoricalprices/data
From the description:  All this dataset come from coinmarketcap historical pages, grabbed using just an R script. 

This data set is interesting because it collects all the non-standard coins to see if there is any odd behavior.

The initial analysis was done here: https://github.com/alexanderlee08/data-science-class/blob/master/Capstone%20Project-%20Data%20Analysis/Untitled17.md

Since I'm not analyzing historic events, I need a baseline to compare the coin values to.  I choose BTC because it's the most widely known.  If the point is to see what the better unknown investments are, BTC is a good coin to compare it to.

However, the values of exotic coins are going to be less than BTC.  For that reason, I plot changes in coin value since when I plotted value in absolute dollars, many of the coins don't even show up.  I also need to compare it to time scales, so I first extract all the dates and then cross reference each coin value with a date.  If the coin has no value recorded on that date, I assume that the coin's value was the same.

It's for this reason (I assume) that when I run a comparison, many of the coins have a value around a mean of 1, since I am recording the change in percentage.  Also, since everything is a change in percentage, variance recorded shows high fluctuation, which is good.  I also assume that all coins will increase in value over time, and that seems bourne out since all of the values either hoover at 1 or go way above it.

### part 2

I ask these questions:

1. Which coins are good investments in terms of playing the market?

The coins that are good investments for playing the market will show high volatility relative to BTC:  A coin like BTM or CMT would qualify.  Also AGRS might work, if you want to leverage trade between BTC and AGRS.  What's interesting is that most of the coins seem to perform far better than BTC, probably because their relative values are so much lower.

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