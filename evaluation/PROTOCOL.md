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

## Added later

`learning_study.py` was written after these results were known, so treat it as exploratory.
