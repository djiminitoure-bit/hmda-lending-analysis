# MD Mortgage Denial Gaps (HMDA) using data science socially

Black and Hispanic applicants get denied for mortgages more often than White applicants. What I wanted to find out is how much of that gap is left once you account for the things lenders actually look at, like income and debt.

I built this as a project to get experience with a large public dataset and regression analysis. It uses Maryland home-purchase mortgage applications from the CFPB's HMDA data.

**Status:** done for Maryland 2024. Results are below and in the `output/` folder.

## Data

The script pulls loan level data straight from the [CFPB's HMDA Data Browser API](https://ffiec.cfpb.gov/documentation/api/data-browser/), so you don't have to download anything by hand.

I kept owner-occupied, first-lien, site-built, home-purchase applications where the lender made a decision (approved or denied). I dropped business loans, reverse mortgages, and home equity lines of credit since they work differently.

I compare four groups: white, black, asian, and hispanic applicants.

## What the script does

1. Calculates the denial rate for each group and how far each is from the White denial rate (the "raw gap").
2. Runs a logistic regression predicting whether an application was denied, controlling for income, loan amount, debt-to-income ratio, loan-to-value ratio, loan type, and county.
3. Uses that model to estimate what each group's denial rate would be if applicants kept their own financial profile. The gap that's left is the part the controls can't explain (the "adjusted gap").
4. Breaks down the main reason lenders gave for denials in each group.

## How to run it

```bash
pip install -r requirements.txt
python hmda_analysis.py                 # Maryland, 2024
python hmda_analysis.py --year 2023     # a different year
python hmda_analysis.py --state VA      # a different state
```

Results save to the `output/` folder as a table (`results.md`) and a chart (`denial_gaps.png`).

## What I found (Maryland, 2024)

After cleaning, the sample is 47,503 home-purchase applications.

| Group | Applications | Denial rate | Raw gap vs. White | Gap after controls |
|---|---:|---:|---:|---:|
| White | 22,139 | 4.0% | | |
| Black | 13,776 | 13.4% | 9.4 points | 5.4 points |
| Hispanic | 6,842 | 10.1% | 6.1 points | 3.2 points |
| Asian | 4,746 | 8.3% | 4.3 points | 3.6 points |

![Denial rate gaps before and after controls](output/denial_gaps.svg)

- Black applicants were denied more than 3 times as often as White applicants. Income, debt, loan size, loan type, and county explain about 40% of that gap, but more than half of it is still there after the controls.
- The Hispanic gap gets cut about in half. The Asian gap barely moves.
- Debt-to-income ratio was the most common reason lenders gave for denials in every group.

The full tables are in [`output/results.md`](output/results.md).

## Limitations

- HMDA doesn't include credit scores, which matter a lot in lending decisions. So a gap that's left over after my controls shows a disparity, but it doesn't prove discrimination.
- Some variables, like income and loan amount, are rounded or reported in ranges, which makes the estimates less precise.
- The data only covers people who applied and got a decision. It misses anyone who withdrew or never applied at all.

## What I'd add next

- Lender fixed effects, to see whether gaps come from differences between lenders or within the same lender.
- Multiple years, to see if the gaps are shrinking over time.
