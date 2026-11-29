# Group B positive tip amounts

Group B examined characteristics associated with recorded tip amount among
903,434 valid, positive-tip NYC HVFHV sample trips from 2022-2025. The original
21.4 GiB dataset was processed using 48 monthly Slurm tasks; each worker downloaded
its monthly input, cleaned it and removed temporary raw files. Median cleaning
time was 45.7 seconds; maximum reported task memory was 698 MiB. Final diagnostics
reused the existing cleaned sample locally.

The frozen log-normal working model adjusted for fare, distance, pickup hour,
weekday, year, month, borough and platform, with Duan smearing for dollar
predictions and standard errors clustered by 48 year-month partitions.
Prespecified development/2025 validation comparisons supported this response family.

A 10% higher fare was associated with an 8.24% higher modeled mean positive tip
(95% CI 8.10%-8.38%). Lyft versus Uber was associated with a 13.39% higher mean
(12.59%-14.19%). One later year was associated with a -0.68% difference
(-0.93% to -0.42%). Conditional on fare, one additional mile corresponded to a
0.276% higher standardized mean (0.158%-0.394%). The distance interval holds
baseline predictions and smearing fixed. Standardized platform means were $5.73
for Uber and $6.50 for Lyft.

Prespecified platform interactions added only 0.000118 to R-squared. Tail exclusions
left core associations similar; Gamma retained their directions with different
magnitudes. All four leave-one-year-out fits retained the four core directions.

Final diagnostics reproduced the frozen coefficients and clustered inference but
showed residual structure, unequal spread and pronounced lower-tail non-normality.
For the frozen specification fitted and smeared using 2022-2024 only, 2025 RMSE was
$3.22 and MAE $1.98. The highest predicted-value decile averaged $18.58 observed
versus $16.74 predicted.

These findings describe conditional associations, not causal relationships. Common
smearing and clustered covariance do not eliminate model misspecification or tail
prediction limitations. Conclusions apply to recorded positive-tip trips.
