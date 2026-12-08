# Group B population results and limitations

Status: population modeling and diagnostic computation are complete. Independent
acceptance passes and diagnostic figures have been reviewed; group scientific
review remains pending. This section uses population results only.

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

Pickup borough was also associated with positive-tip amount. Relative to
Manhattan, adjusted modeled means were 10.33% lower in Bronx (95% CI
9.98%-10.69% lower), 8.59% lower in Brooklyn (8.39%-8.78% lower), 4.25% lower
in Queens (4.05%-4.45% lower), and 2.98% lower in Staten Island (2.73%-3.23%
lower). Under common smearing, standardized mean positive tips were $6.122,
$5.489, $5.596, $5.861 and $5.939 for Manhattan, Bronx, Brooklyn, Queens and
Staten Island, respectively. These are adjusted model estimates, not raw borough
averages, and they concern amounts among positive-tip trips rather than tipping
probability. Dollar-mean confidence intervals were not estimated.

Prespecified interactions added only 0.000104 to R-squared. Tail exclusions and
four leave-one-year-out fits preserved the core association directions. Gamma
retained the directions with different magnitudes. Omitting fare corresponded to
a much larger distance contrast and reversed the year direction, so distance must
be interpreted conditional on fare.

Full-population diagnostics reproduced the accepted coefficients and clustered
inference. Log residuals show conditional mean structure, unequal SD across
fitted bins (0.421-0.638) and departures from normality in the tails. No rows were
removed following influence screening. In a separate validation of the same
49-parameter B-Q2 specification, fitting and smearing used 2022-2024 only:
2025 MAE was $1.975 and RMSE $3.193. Mean observed versus predicted tip was
$6.309 versus $6.251; in the highest prediction decile it was $18.496 versus
$16.700, a 9.71% shortfall relative to the observed mean. Some middle deciles
were overpredicted. Common smearing therefore does not ensure conditional
calibration, and clustered inference does not repair mean-model misspecification.

These findings support cautious interpretation of the frozen association
estimates, with explicit distributional and calibration limitations; they do not
establish an exact log-normal distribution or reliable individual-trip forecasts.
Results describe conditional associations among recorded positive-tip trips and
support no causal interpretation. Final group review and report assembly remain.

Diagnostic evidence: `reports/group_b/diagnostics/diagnostics_population.json`;
review and file guide: `docs/group_b/final_diagnostics.md`. The calibration plot
can accompany validation discussion; the four-panel diagnostic figure can go in
an appendix. This technical section is input to the group report and should be
condensed when combined with other members' contributions.
