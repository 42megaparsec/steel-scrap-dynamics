# Method summary and interpretation

## Scope and input status

The historical regional comparison covers a fixed sample of 31 countries from 2000 to 2024. The 26 retained countries satisfy both conditional and end-to-end WAPE <= 20% in the final 2020–2024 fold. Earlier folds determine release-model complexity, not the retained domain. Historical plot-only isolated gaps in scrap use are interpolated as the mean of adjacent annual values; generation is reconstructed using national trade. These additional values do not enter fitting or validation. The retained historical regional curves begin in 1996 because of an unresolved Indian gap in 1995. No national historical scrap series are distributed.

BACI annual flows and the five-year mean prior are distinct quantities. GEM capacity is nameplate capacity, not actual output; the electric group combines EAF and IF, and the BOF group combines BOF and OHF. Project dates are conditional scenarios. Historical backtests use retrospective GEM capacity, not announcements available at historical origins.

## Scrap release and TSU histories

The direct fitted response is

```
G_tilde_i(t) = alpha_i * Q_i(t) + sum_{lag=0}^{35} R_i(lag) * TSU_i(t-lag)
```

`R_i(lag)` is `effective_release_weight`, already including beta coefficients; do not multiply by beta a second time. It is a nonnegative mixture of normalized lognormal annual-bin responses. Alpha lies in [0,0.5], and `beta_sum` (rho) lies in [0,1]. Normalized weights equal R/rho for rho>0 and are undefined otherwise. India, Finland and Slovakia have K=0: their fitted model has no delayed component. The kernel is empirical, not a physical lifetime distribution or collection rate.

Early TSU estimates extend back to 1955. A constant, linear or exponential form is chosen by minimum feasible pseudo-holdout WAPE: smooth the available series with a centered five-year mean, withhold up to five earliest values, fit to up to twelve subsequent values, then refit to up to fifteen earliest values for the actual extrapolation. Constant uses the first five fitting values; linear and exponential use ordinary least squares in the original and log scales. Candidate extrapolations must be nonnegative and below the fitting-dependent bound max(1.75*max(T), 2*s), with s=max(median(T),1 kt). There is no slope clipping or complexity penalty in this step. See the exact code for window/availability rules. `tsu_extrapolation_parameters.csv` gives the final selected coefficients at four origins. `loglinear` is the fitting method for an exponential function. With x=year-t0_year, use a_Mt+b*x for `linear` (constant if b=0) or a_Mt*exp(b*x) for `exponential`; output is in Mt. The selection error is not independent validation because smoothing precedes withholding.

## Upstream forecasts, anchoring and scrap requirements

Production in each route r is max(0, Q_r(o)+u_r(o)*(C_r(t)-C_r(o))). Origin route production is reconciled with total production, and the nonnegative residual is held constant. Total production is the sum of the two projected routes and this residual. Utilization is the recent five-year ratio of sums over valid paired data (annual utilization in [0,1.25]); the code uses aggregate utilization when a country-specific ratio is unavailable. Future TSU is max(0, TSU(o)+r(o)*(Q_hat(t)-Q(o))), using the recent paired TSU/Q ratio of sums (annual ratio in [0.25,3]).

Future generation alone is anchored to reconstructed 2024 generation: max(0,G(2024)+G_tilde(t)-G_tilde(2024)). Sensitivity varies projected TSU entering delayed release by +/-10%; it is not a confidence interval. Scrap requirements are projected from route production using common nonnegative intensities lambda_E and lambda_B and a recent country scaling factor. The forecast file excludes upstream predictor series and private observed anchors. The fixed-response replay script does not perform anchoring.

## Validation

Country-wise WAPE = sum(abs(prediction-observation))/sum(abs(observation)) over paired finite values. The conditional forecast uses realized Q/TSU and the end-to-end forecast projects both. Both validate direct generation. Model complexity is selected by training WAPE at origin 2009 and earlier conditional forecast errors at later origins; simpler structures within 0.5 percentage points of minimum WAPE are favored. The final fold is used to select the retained countries, and each selected effective structure is refitted through 2024. Final generation validation in the retained domain uses 129 valid country-year observations. Trade consistency uses 130 because a predicted gap and observed trade exist for Slovenia in 2022 despite missing reconstructed generation. Pooled errors are weighted by underlying generation, not averages of country WAPEs. The public metrics enable checking selection and reported numbers, not recomputing private observational errors.

## Recovery and network allocation

Positive gap = scrap requirement minus generation (the paper's net balance is negative gap). Recovery counterfactuals scale delayed release alone with the forecast anchor and production contribution fixed, limiting rho to one; a zero delayed contribution cannot close the gap. This does not establish achievable physical recycling efficiency.

For the 26 retained countries, the modified RAS allocation minimizes generalized KL divergence from the effective historical prior, with a small positive floor on absent links, subject to net imports equal to projected gap. Gross imports and exports are not separately fixed. External partners have no prescribed balances, and external-to-external flows retain the prior. Microscopic omitted floor-supported flows cause small residuals in the exported sparse matrix. Trade is a conditional reallocation, not a market equilibrium or validated bilateral forecast. Copper is an indicative exposure proxy, not measured exported scrap quality or an optimizer constraint.

The actual V157/V185 source code and exact algorithmic details are available in `research_code/`.
