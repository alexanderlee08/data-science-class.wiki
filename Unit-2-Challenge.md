# Unit 2 Challenge

I went through various sites looking for something interesting but also not so difficult that I had no context from which to make any judgment.  The Economics database looked interesting but it did not seem to have the data I wanted.

On Kaggle, I found some data on Los Angeles.  Since I have worked in the mortgage industry and done real estate transactions I have always been curious about how the market was doing.  I was confident that I could find some related charts to show how property development and gentrification has effected Los Angeles.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Complaint%20Vacancies%20Los%20Angeles.png)

I first expected that more complaints about issues with vacant buildings would vary from region to region based on where most of the gentrification has happened.  Instead, we see that the complaints went up as a whole (as more vacant property appeared, so the homeless could squat in them) but then we see that these complaints went down.  The going down was pretty even from all regions, perhaps that reflects how the economy had improved.  One impact is probably due to the fact that the homeless don't stay in one area, they move around.

So this should also suggest that building permits, or new construction should increase.  I didn't find a dataset for this but I did recall that Los Angeles put out programs for helping the homeless.  I verified this happened online and then thought perhaps I could find something about homeless populations or funds spent by the city for various programs.  I didn't find any data set for this either, but I did find that Los Angeles implemented building homes and implementing a first time home buyer program.  I found some data for this. 

![Total, New and Cumulative Housing](https://github.com/alexanderlee08/data-science-class/blob/master/Total%20and%20Affordable%20Housing%20Units.png)

* So on left, you see New Housing built by the city per year (data was originally in quarters but I added them into years).
* In the middle, you see cumulative housing, which is going up as expected.
* On the right, you see something interesting.  The number of first time home buyers completing the program decreases. 

On for new housing, I would expect that the number of housing should increase.  But then, of course, people qualifying for the first time home buyer program should decrease in number as the interest rates rose.  Currently, our mortgage industry (at least for boutiques mortgages) is suffering because of two factors.

* The increase in interest rates after quantitative easing 1 and 2.
* The presence of internet mortgage companies sucking all the new time home buyers.

This leads me to the last chart.  If the number of new houses built dips along with people buying new homes, then this should be correlated with a rise in the Federal interest rate.  From the economics data set website, I grabbed the effective Federal rate and narrowed in on the same date ranges.

![](https://github.com/alexanderlee08/data-science-class/blob/master/Effective%20Federal%20Funds%20Rate.png)

But going back to the first chart a rise in interest rates doesn't seem to suggest a drop in the number of vacancy complaints... unless a better economy (with an increase in interest rates) means less vacant property, and more job opportunity for people to afford housing.

### Conclusion

So indeed you see the trends match.  A better economy will have a rise in interest rates.  A better economy will also mean less vacant building issues.  A rise in interest rates means that there will be less money to be lent. This correlates with a decrease in the number of new properties Los Angeles city can fund as well as a decrease in the number of first time home buyers who qualify. 

