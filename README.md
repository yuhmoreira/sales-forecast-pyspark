<p align="center"><img src="images/header.png" alt="" width="100%"></p>

# Sales forecast with PySpark

Forecasts **how many units of each product an online store will sell in the next 4 weeks**, to support purchase decisions. It uses two years of real sales, with more than 1 million rows.

![Average error in each purchase round](images/error_by_round.png)

## Result

The test simulates three purchase rounds in the high season, from September to November 2011, with 8,477 product forecasts.

| Forecast | Average error (units) | Error / sales | Error in value |
|---|---|---|---|
| Moving average, 4 weeks | 101.8 | 52% | £1.77 million |
| Moving average, 8 weeks | 100.1 | 52% | £1.71 million |
| **Model (Gradient Boosting)** | **89.2** | **46%** | **£1.54 million** |

- **The error is 12% lower** than the 4-week moving average, and the model is better in all three rounds.
- **The gain is higher in the products that matter most:** 14% in the top 20% of sales.
- **It is still a difficult forecast.** The model predicts 13% less than the total sold in the high season, like the moving average, so a safety stock is necessary.

## How it works

1. **Cleaning:** removes duplicates, canceled orders and codes that are not products.
2. **Weekly table:** one row per product and week, including the weeks without sales.
3. **Features:** 33 in total, such as recent sales, number of orders, price, trend and **seasonal lift**, which is how much the product grew in the same period of the previous year.
4. **Target:** sales of the next 4 weeks divided by the usual sales, so small and large products can be compared.
5. **Models:** linear regression, random forest and gradient boosting in Spark ML.
6. **Tuning:** 7 combinations of settings, chosen with data from May to August.
7. **Test:** the model is trained again before each purchase round, only with the data available on that day.

**No information from the future:** the features only use past weeks, and there is a 4-week gap between training and forecast.

## What I tried and did not keep

A negative number means a smaller error than the gradient boosting model (GBT).

| Idea | Error vs the GBT | Why it was not kept |
|---|---|---|
| **Prophet**, one model per product | +39% | It needs a longer history and regular sales. Here, about half of the weeks have no sales |
| **Classical time series** (ARIMA, ETS, Theta, Croston, ADIDA) | +10% to +14% for the best one | They look at one product at a time and do not learn from the others |
| **LSTM** (neural network), alone | +2% | Good result using only past sales and orders, but it changes more from one training to another |
| **LSTM + GBT** together | -1% | A small gain for a slower solution that is harder to explain |
| **Clusters** of similar products | -0.5% to +2% | The GBT already separates the products by volume, price and trend |
| **Two models**, UK and other countries | -1.4% | The error is a little lower, but the total forecast is further below the real sales (22% instead of 18%) |

These tests used only the validation period (May to August 2011) and a faster version of the GBT, made with LightGBM. Each idea was compared with the GBT on the same data. The Prophet test used a sample of 500 products.

## Project structure

```text
├── data/
│   ├── raw/                    place for the UCI file
│   └── processed/              CSV created by the notebook
├── notebooks/
│   └── sales_forecast.ipynb    full analysis
├── images/                     charts created by the notebook
├── requirements.txt
└── LICENSE
```

## Run it

```bash
git clone https://github.com/yuhmoreira/sales-forecast-pyspark.git
cd sales-forecast-pyspark
pip install -r requirements.txt
```

PySpark needs Java 8, 11 or 17. Download `online_retail_II.xlsx` from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii), save it in `data/raw` and open `notebooks/sales_forecast.ipynb`. The complete run takes about 12 minutes.

## Limitations

- Large wholesale orders are almost impossible to predict and explain part of the error.
- The data has only two autumns, and only one of them could be used to learn.
- Very new products, and products without sales in the last 8 weeks, are not in the forecast.

---

Data: Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D). UCI Machine Learning Repository, CC BY 4.0.

Made by [Rogerson Moreira](https://github.com/yuhmoreira). MIT License for the code.
