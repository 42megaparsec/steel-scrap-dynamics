# Reconciliation of BACI annual data and final model inputs

The annual extract and its two snapshot copies are unchanged from the 25 November release. Earlier model inputs did not match that annual extract. In V157 the prior and national trade validation are numerically reconciled; the old discrepancies no longer describe the final analysis.

For model labels only, replace `Czechia` with `Czech Republic` in the annual data, aggregate duplicates by year and directed pair, sum recorded 2020–2024 volumes per pair and divide by five. This yields the exact 5,248-link prior to numerical precision (maximum absolute difference about 4.55e-13 kt). Missing pair/year records contribute no recorded flow to this mean; this is not an assertion of physical zero trade. The model prior totals 107,635.0954432 kt/year. The positive-flow 11,296-row validation-support subset contains all edges touching any of the 31 modeled countries during 2020–2024; its all-partner national import/export sums agree with all 155 model country-year trade comparisons to numerical precision. The 26 retained countries supply the 130 plotted comparisons.

See `baci_reconciliation.json` and `scripts/validate_data.py`. The exact original BACI release vintage and HS revision remain unverified. Numerical reconciliation does not resolve source-version provenance.
