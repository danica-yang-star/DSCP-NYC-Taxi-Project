# Group B population results draft

Status: the following numbers use the accepted population run. Final diagnostic
findings will be added after the population diagnostic job and group review.
Earlier sample diagnostic findings are not substituted for population diagnostics.

Group B examined recorded tip amounts among 180,532,712 primary-valid positive-tip
NYC HVFHV trips from 2022-2025. Final estimation used all 48 cleaned monthly
partitions, not the earlier 0.5% sample. The frozen log-normal working model
adjusted for fare, distance, pickup hour, weekday, year, month, borough and platform.
Dollar predictions used Duan smearing; inference was clustered by 48 year-month
partitions.

In the prespecified response-family comparison, 2025 population validation favored
log-normal OLS over Gamma-log: RMSE $3.193 versus $3.320 and MAE $1.975 versus
$2.013. These comparison models included the prespecified interactions; their
validation metrics are separate from the final B-Q2 main-effects diagnostic check.

Under the primary model and common-smearing approximation, a 10% higher fare was
associated with an 8.250% higher modeled mean positive tip (95% month-clustered CI
8.121%-8.379%). Lyft versus Uber was associated with a 13.374% higher mean
(12.668%-14.083%). One later calendar year was associated with a -0.645% contrast
(-0.883% to -0.407%). With fare retained, one additional mile corresponded to a
0.246% higher standardized mean (0.151%-0.341%); this interval holds baseline
predictions and smearing fixed. Standardized platform means were $5.727 for Uber
and $6.493 for Lyft.

Prespecified interactions added only 0.000104 to R-squared. Tail exclusions and
four leave-one-year-out fits preserved the core association directions. Gamma
retained the directions with different magnitudes. Omitting fare corresponded to
a much larger distance contrast and reversed the year direction, so distance must
be interpreted conditional on fare.

Both response-family candidates underpredicted the highest validation decile.
Results describe conditional associations among recorded positive-tip trips and
support no causal interpretation. Population diagnostics and the suitability of
common-smearing dollar means remain to be reviewed before final report wording.
