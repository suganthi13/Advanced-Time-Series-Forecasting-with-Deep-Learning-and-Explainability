# Advanced Time Series Forecasting with Transformer & Explainability

## Project Summary
This project focuses on **developing an advanced deep learning framework** for forecasting multivariate time series data using a **Transformer-based model**. The aim is to accurately predict future values in complex datasets that exhibit non-linear interactions, trends, seasonality, and noise. The project demonstrates the integration of **modern sequence modeling techniques** with **interpretability tools** to provide insights into feature contributions over time. By comparing deep learning predictions with classical benchmark models such as SARIMA, this project highlights the advantages of attention-based architectures in capturing long-term dependencies and intricate patterns across multiple features. Additionally, it incorporates **Bayesian hyperparameter optimization** to systematically tune model parameters for optimal performance.

## Project Overview
This project demonstrates **advanced multivariate time series forecasting** using a **Transformer model**. The focus is on building a deep learning model capable of capturing complex non-linear interactions, seasonality, and trends while providing **interpretability** via attention visualization.

## Dataset
- **Type:** Synthetic multivariate time series
- **Observations:** 2,000
- **Features:** 5 (f0–f4)
- **Characteristics:**
  - Non-stationary
  - Seasonality (sine & cosine patterns)
  - Trend component (exponential growth)
  - Interaction between features
  - Noise component
- **Target:** Non-linear combination of features with noise

## Model Architecture
- **Type:** Transformer-based sequence model
- **Input:** Sequence of 20 timesteps (lookback window) with 5 features
- **Layers:**
  - Multi-Head Attention (default 2 heads)
  - Layer Normalization
  - Global Average Pooling
  - Dropout (default 0.2)
  - Dense output layer (1 neuron for target prediction)
- **Loss:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Early Stopping:** Monitors validation loss to prevent overfitting

## Hyperparameter Tuning
- **Method:** Bayesian Optimization using `skopt` (`gp_minimize`)
- **Tuned Parameters:**
  - Number of attention heads (`num_heads`)
  - Feed-forward dimension (`ff_dim`)
  - Dropout rate (`dropout_rate`)

## Evaluation Metrics
- **RMSE:** Root Mean Squared Error
- **MAE:** Mean Absolute Error
- **MAPE:** Mean Absolute Percentage Error
- **Benchmark:** Comparison against SARIMA on the univariate target

## Explainability
- **Method:** Attention Visualization
- **Description:** The Transformer model’s attention weights highlight which timesteps and features are most influential for the model’s predictions.
- **Plot:** Heatmap showing attention scores for sequences, aiding interpretation of feature contributions over time.

## Usage
1. Load the dataset or generate it using the provided Python script.
2. Preprocess and scale features.
3. Create sequences for training (lookback window = 20).
4. Train Transformer model with early stopping.
5. Evaluate using RMSE, MAE, MAPE.
6. Visualize attention heatmaps for interpretability.
7. Optionally, perform Bayesian hyperparameter tuning to optimize model performance.

## Key Insights
- The Transformer captures long-term dependencies and non-linear feature interactions better than classical models.
- Attention heatmaps provide actionable insight into which features influence predictions at each timestep.
- Bayesian optimization allows efficient tuning of Transformer hyperparameters for better generalization.

## Dependencies
- Python >= 3.8
- numpy, pandas, matplotlib
- scikit-learn
- tensorflow
- shap
- skopt
- statsmodels
- prophet

---

**Note:** This project is designed for educational purposes to demonstrate advanced forecasting techniques and interpretability in multivariate time series data.

