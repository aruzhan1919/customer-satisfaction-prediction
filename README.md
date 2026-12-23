# Customer satisfaction regression

How well can five customer and product attributes predict `SatisfactionScore`?

## Data and approach

[ML_Project.ipynb](ML_Project.ipynb) uses `satisfaction.csv`. It removes duplicate rows and customer IDs, then models service quality, product quality, income, age and purchase frequency. It reserves 25% for testing and a quarter of the remainder for validation. Five-fold grid search compares the classical regressors. A dense network uses the same split seed.

## Results

The saved test R² values are **0.76** for the selected random forest and **0.78** for the neural network on the modeled target. The notebook conditionally log-transforms the target. The small difference comes from one split. See the prediction plots, learning curves and [project report](ML_Project_Report.pdf).

## Run in Google Colab

Open `ML_Project.ipynb` in Google Colab with a Python runtime. Run the import cell, then choose **only** `satisfaction.csv` when the upload prompt appears. Run the remaining cells in order. The upload cell requires Colab. If needed, install the listed packages with `%pip install -r requirements.txt` after uploading that file separately to the runtime.
