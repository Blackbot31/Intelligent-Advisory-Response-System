# Test rules

The rules for the first part were written before the cholera and influenza files were downloaded. The rules for the second part were written before the local range was run on them.

## Part 1. Scores and forecast

- The forecaster is trained on COVID-19 only and is not changed for other diseases.
- Outcomes are followed for 14 days.
- A week is used if it had at least 20 cases and the week before was not empty. Every eligible week is one test. The future is never used to choose weeks.
- Weekly files are turned into daily averages joined by straight lines.
- 30% of tests get no added effect. The others get a random cut between 0 and 80%, reached over 7 days, with no delay or a 5-day delay.
- The measure is AUC, comparing no effect with a cut of 40% or more. Intervals resample whole countries, districts or influenza seasons.

Two things changed after the first run. The score was cut off at 0 and 1, which hid part of its value, so it is now (expected - observed) / (expected + observed). The number of random draws went from 10 to 40.

## Part 2. Local range

- The range starts from 20 errors of the COVID-19 training countries and adds every local error whose 14 days have ended.
- It is the 80% conformal quantile. The target moves by 0.05 times the gap between 80% and the share of results inside, once a week.
- These settings were chosen on COVID-19 and mpox.
- The goal is 75% to 85% of results inside the range on both cholera and influenza.

## Part 3. Standard forecasting methods

These rules were written on 1 January 2027 before either method was run. The test weeks are those of Part 1, so they are not new data.

- The methods are automatic ARIMA (Hyndman and Khandakar, 2008) and automatic exponential smoothing (Hyndman et al., 2002), with the default settings of the `statsforecast` package.
- Each is fitted again for every test week, on log(x + 1) of the weekly counts of that place up to the day of the decision, at most the last 104 weeks. The forecast is the sum of the next two weeks.
- A count that is missing ends the history. If a method cannot be fitted, the last week is repeated, and the number of such cases is reported.
- COVID-19 and mpox are reported by day, so both methods are also run on the last 56 daily counts with a weekly season. This gives them the same daily detail that the network has.
- The main measure is the mean absolute log error of the 14-day count, as the difference between the network and each method on the same weeks. Intervals resample whole countries, districts or influenza seasons.
- The median percent error, the AUC and the share of runs with the best action ranked first after 100 outcomes are also reported, with each forecast used in the same score.
- All results are reported, also where the network is worse. The network is not changed after this test.

## Added later

`learning_study.py` was written after these results were known, so treat it as exploratory.

The `simple` option of `forecast_comparison.py`, ARIMA(1,1,0) and a damped trend, was added after the Part 3 results were known. A check with another package had shown that simpler settings can do better.
