# Customer satisfaction prediction

**[Try the interactive demo ↗](https://aruzhan1919.github.io/aruzhan1919/#satisfaction)**

Change profile features and quality ratings to compare predictions from the exported Ridge and gradient boosting models.

[![The same customer scores 83.3 from profile features and 65.3 when product and service ratings are included](docs/demo.jpg)](https://aruzhan1919.github.io/aruzhan1919/#satisfaction)

How much can we infer about satisfaction before customers rate the product and service?

On 7,689 held-out customers, age, income and purchase frequency alone gave a **13.03-point mean absolute error**. Adding the two quality ratings reduced it to **5.52 points**. The combined model is most useful when those ratings are already available. Using its score to describe an earlier prediction would overstate accuracy.

[Original notebook](ML_Project.ipynb) · [Project report](ML_Project_Report.pdf) · [Data](satisfaction.csv) · [Benchmark code](src/train.py)

![Mean absolute errors by available features and observed satisfaction score](reports/benchmark.png)

## Results on the original score scale

| Available inputs | Selected estimator | MAE | RMSE | R² | Within 10 points |
|---|---|---:|---:|---:|---:|
| None | Training mean | 13.94 | 16.74 | 0.000¹ | 31.2% |
| Customer profile | Ridge | 13.03 | 15.94 | 0.093 | 42.3% |
| Product and service ratings | Histogram gradient boosting | 6.98 | 9.71 | 0.663 | 72.8% |
| Profile and ratings | Histogram gradient boosting | **5.52** | **7.68** | **0.789** | **81.6%** |

¹ The baseline R² is slightly negative before rounding. See [full metrics](reports/overall.csv).

Adding the profile to a ratings-only model reduced MAE by **1.47 points** (95% paired bootstrap interval 1.35–1.58). The [intervals](reports/paired_gain.csv) resample the same test customers across predictions 2,000 times. They describe test-sample uncertainty with fixed models and exclude variability from retraining.

## Where the model struggles

- **Low scores.** Among 754 customers scoring below 60, the combined model overestimated satisfaction for 600. Its average signed error was +7.59 points and MAE was 9.57. Only 58.5% of predictions were within ten points. The [score bands](reports/by_score.csv) use actual outcomes for retrospective analysis.
- **Ceiling effect.** Exactly 14,052 of 38,444 scores equal 100. In this group the combined model had a test MAE of 2.70, so the overall average obscures larger errors at the low end. The benchmark evaluates raw predictions, including values above 100.
- **Feature availability.** Shuffling service or product quality separately increased MAE by roughly 6.5 points each. [Permutation importance](reports/importance.csv) measures model reliance. The data cannot establish whether changing a rating would cause satisfaction to rise.

## Architecture

The [benchmark](src/train.py) compares three feature sets on the same customer split. Five-fold validation selects the model with the lowest mean RMSE for each set.

```mermaid
flowchart TD
    A["38,444 customers"] --> B["30,755 training customers"]
    A --> C["7,689 held-out customers"]
    B --> D["Profile only · Ridge"]
    B --> E["Ratings only · Gradient boosting"]
    B --> F["Profile and ratings · Gradient boosting"]
    D --> G["Compare with the training mean"]
    E --> G
    F --> G
    C --> G
    G --> H["Overall errors and score bands"]
```

The browser compares the profile-only and combined models. The [CSV predictor](src/predict.py) supports all three feature sets.

## Evaluation design

Each customer appears once. A seeded random split reserves 7,689 customers for evaluation and uses 30,755 for training. There are no timestamps to validate performance on later customers. The original notebook explored the same dataset, so this is an internal comparison.

The benchmark compares the training mean, Ridge, random forest and histogram gradient boosting using the same [five validation folds](reports/validation.csv) for each feature set. It selects the lowest mean validation RMSE before computing test metrics. Ridge fits its scaler inside each fold. The target stays on its original scale. The code excludes customer IDs, gender, country, feedback score and loyalty level from all predictors.

## Reproduce the results

From the repository root, use Python 3.12 and a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-benchmark.txt
python -m unittest discover -s tests -v
python -m src.train
python -m src.plot
```

The [configuration](configs/benchmark.json) controls splitting, validation and resampling. Regenerate the reports after changing the configuration or dataset.

## Score a CSV

```bash
python -m src.predict examples/customers.csv --scenario profile
python -m src.predict examples/customers.csv --scenario ratings
python -m src.predict examples/customers.csv --scenario combined
```

The [example](examples/customers.csv) holds the customer profile constant while varying the ratings. The profile model should return the same score for both rows.

| Scenario | Required numeric columns |
|---|---|
| profile | Age, Income, PurchaseFrequency |
| ratings | ProductQuality, ServiceQuality (1–10) |
| combined | All five columns |

The command refits the validation winner on the original training partition. It appends the raw estimate and a display score bounded to 0–100. Use the raw estimate to reproduce the benchmark. The input file needs complete numeric values for the selected scenario.

## Original Google Colab analysis

The [notebook](ML_Project.ipynb) includes the original grid searches and neural network. Its split and conditional target transformation differ from this benchmark. Open it in Google Colab, run the import cell, choose only `satisfaction.csv` at the upload prompt and run the remaining cells in order. The original [requirements](requirements.txt) are separate from the benchmark dependencies.
