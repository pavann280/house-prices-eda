# Ames house prices · What explains the price gap?

Across 1,460 sales, the median price rose from **$133,000 at quality 5** to **$269,750 at quality 8**. Quality is associated with size, location and age, so this comparison cannot isolate the value of a renovation.

![Living area and median prices by quality](overview.png)

## Can the patterns predict later sales?

I trained on 1,285 sales through 2009 and reserved all 175 sales from 2010. The comparison uses the same homes and measures the mean absolute error in dollars.

| Estimate | Average absolute error |
|---|---:|
| Training median | $55,485 |
| Ridge regression | **$22,384** |

The model reduced error by **59.7%**. It uses overall quality, living area, construction year, garage capacity, basement area and neighborhood. The pipeline learns scaling and category encoding on earlier sales only. Among neighborhoods with at least ten holdout sales, average error ranged from $11,034 in SawyerW to $18,655 in NAmes. The small groups make these estimates sensitive to individual sales.

## Was the improvement concentrated in a few expensive sales?

Ridge came closer on **143 of 175 homes**. The average reduction in absolute error was **$33,100 per sale** using unrounded predictions. The paired 95% bootstrap interval ran from **$26,216 to $40,288**.

[Inspect the comparison in analysis.py](analysis.py) · [Read the full output](results.txt)

For each of 5,000 resamples, the script draws 175 sales with replacement and compares the two models on the same homes. A positive difference favors Ridge. Both models stay fixed, so the interval captures variation among 2010 sales. It cannot quantify a future housing market shift or the effect of retraining.

## Explore the data

[Open the notebook](House_Price_EDA.ipynb) · [See the complete run](results.txt) · [Inspect the benchmark](analysis.py)

- Sale price skew fell from 1.88 to 0.12 after log1p. The dollar benchmark retains raw prices for interpretation.
- Two homes over 4,000 square feet sold below $300,000. Both remain in the analysis.
- PoolQC has 1,453 missing entries. Check the data dictionary for absent amenities before imputing. The benchmark uses complete fields.

## Reproduce

Download train.csv from [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) after accepting the competition terms. Place it alongside the notebook. Run from the repository folder in a fresh Python environment.

~~~bash
python -m pip install -r requirements.txt
python analysis.py
~~~

An alternate path works with python analysis.py "path/to/train.csv". For interactive charts, open House_Price_EDA.ipynb in a Jupyter kernel using the same environment. The historical sample covers Ames, Iowa. A current valuation would need recent local sales.
