# Space Weather Forecasting 

## Overview

This project develops a machine-learning-based forecasting framework to predict geomagnetic activity using historical solar wind and interplanetary magnetic field observations.

The model uses OMNI2 space weather datasets containing solar wind velocity, proton density, and interplanetary magnetic field Bz measurements to forecast the geomagnetic disturbance index (Dst) three hours ahead.

A HistGradientBoostingRegressor is implemented to learn temporal relationships between solar wind conditions and geomagnetic activity.

The project also evaluates model performance during geomagnetic storm periods and visualizes predicted versus observed Dst variations.

## Objectives

- Analyse historical solar wind and geomagnetic observations.
- Investigate relationships between solar wind parameters and geomagnetic activity.
- Develop a machine learning model for short-term Dst forecasting.
- Construct time-lagged input features from previous solar wind observations.
- Evaluate forecasting performance using chronological training and testing.
- Assess model performance during geomagnetic storm conditions.

## Dataset

**Dataset:** OMNI2 historical solar wind and geomagnetic observations.

The implementation uses the following parameters:

| Parameter | Description |
|---|---|
| Bz | Interplanetary magnetic field Bz component |
| Speed | Solar wind speed |
| Density | Solar wind plasma density |
| Dst | Geomagnetic disturbance index |
| Year | Observation year |
| DOY | Day of year |
| Hour | Observation hour |

The model uses the preceding six hours of Bz, solar wind speed, and density measurements to predict Dst three hours into the future.

## Methodology

**1. Data preprocessing**

- Load historical OMNI2 data files.
- Construct a datetime index using year, day of year, and hour.
- Identify and remove missing-value indicators.
- Handle missing observations using interpolation.
- Remove duplicate timestamps and sort observations chronologically.

**2. Feature engineering**

Generate six time-lagged observations for each of the following variables:

- Interplanetary magnetic field Bz.
- Solar wind speed.
- Solar wind density.

**3. Machine learning**

The HistGradientBoostingRegressor algorithm is trained to estimate the future Dst index using the engineered solar wind features.

**4. Model validation**

A chronological train-test split is implemented instead of random shuffling.

**5. Performance evaluation**

The model is evaluated using:

- Root Mean Squared Error (RMSE).
- Coefficient of determination (R²).
- RMSE during geomagnetic storm hours (Dst below −50 nT).

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- HistGradientBoostingRegressor
- OMNI2 dataset
- Time-series feature engineering
- Machine learning
- Space weather analysis

## Experimental Configuration

| Parameter | Configuration |
|---|---|
| Forecast target | Dst index |
| Forecast horizon | 3 hours |
| Historical input window | 6 hours |
| Input variables | Bz, speed, density |
| Algorithm | HistGradientBoostingRegressor |
| Random state | 0 |
| Data splitting | Chronological |

## Results

The experiment using the 2015 OMNI2 dataset produced the following results:

| Evaluation metric | Result |
|---|---:|
| Overall RMSE | 12.88 nT |
| R² score | 0.614 |
| Storm-hour RMSE | 23.71 nT |

The model demonstrates the ability to learn relationships between solar wind conditions and subsequent geomagnetic disturbances.

The predicted and observed Dst time series are compared during the strongest geomagnetic storm identified in the test period.

The higher storm-hour RMSE also demonstrates the additional difficulty of forecasting intense geomagnetic disturbances.

## Visualizations

The project generates:

- Observed versus predicted Dst time-series comparison.
- Geomagnetic storm evolution during the test period.
- Model performance evaluation.

## How to Run

Install the required packages:

```bash
pip install numpy pandas matplotlib scikit-learn
```

Place the downloaded OMNI2 dataset files in the `/content` directory when using Google Colab.

Supported filenames include:

```text
omni2_2015.txt
omni2_2016.txt
omni2_2017.txt
```

Run the Python script:

```bash
python space_weather_forecast.py
```

The model generates:

```text
dst_forecast.png
```

## Scientific Significance

This project explores the application of machine learning to space weather forecasting and geomagnetic activity prediction.

Understanding the relationship between solar wind conditions and geomagnetic disturbances is important for studying solar-terrestrial interactions and assessing space weather impacts on satellite operations, communication systems, navigation, and technological infrastructure.

## Model Limitations

- The experiment uses historical observations rather than a live forecasting feed.
- The model uses only three solar wind input variables.
- The six-hour historical window may not capture all relevant storm development.
- Geomagnetic storm events are more difficult to predict accurately than quieter conditions.
- Interpolation and preprocessing should be further tested to prevent temporal information leakage.
- Model performance should be validated on additional years and independent storm events before operational use.

## Author

Srikanth Shanmugam

**Field:** Space Physics | Scientific Machine Learning | Computational Physics
