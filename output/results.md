# Results: MD 2024

Sample: 47,503 owner-occupied, first-lien, site-built home-purchase applications with a lender decision.

## Denial rates and gaps

| group    |   applications |   denial_rate |   adjusted_rate |   raw_gap_pp |   adjusted_gap_pp |   share_of_gap_unexplained |
|:---------|---------------:|--------------:|----------------:|-------------:|------------------:|---------------------------:|
| White    |          22139 |         0.04  |           0.054 |        0     |             0     |                    nan     |
| Black    |          13776 |         0.134 |           0.107 |        9.446 |             5.358 |                      0.567 |
| Hispanic |           6842 |         0.101 |           0.085 |        6.102 |             3.154 |                      0.517 |
| Asian    |           4746 |         0.083 |           0.09  |        4.346 |             3.627 |                      0.834 |

## Logit odds ratios (reference: White)

|          |   odds_ratio |   ci_low |   ci_high |   p_value |
|:---------|-------------:|---------:|----------:|----------:|
| Black    |        2.57  |    2.293 |     2.88  |         0 |
| Hispanic |        1.882 |    1.649 |     2.149 |         0 |
| Asian    |        2.025 |    1.756 |     2.335 |         0 |

## Primary denial reason, share of denials (%)

| denial_reason-1           |   White |   Black |   Hispanic |   Asian |
|:--------------------------|--------:|--------:|-----------:|--------:|
| Collateral                |    23.5 |    14.6 |       20.7 |    12.6 |
| Credit history            |     9   |    13.2 |        7.8 |     3.5 |
| Debt-to-income ratio      |    30.6 |    43   |       33.1 |    40.4 |
| Employment history        |     3.2 |     3   |        3.3 |     2.8 |
| Incomplete application    |     9.6 |     4.2 |        5.4 |     7.6 |
| Insufficient cash         |     7.5 |     7.5 |        9   |    11.9 |
| Mortgage insurance denied |     0   |     0.2 |        0   |     0   |
| Other                     |    10.4 |     7.7 |       11.4 |    11.4 |
| Unverifiable information  |     6.2 |     6.6 |        9.3 |     9.8 |

Pseudo R-squared: 0.212
