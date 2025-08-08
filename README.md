# LSTM Options Trading Model

This repository contains a complete implementation of an LSTM neural network for predicting options trading movements using synthetic market data.

## Features

- **Synthetic Market Data Generation**: Creates realistic market data including:
  - Underlying asset prices with trend and noise
  - Implied volatility (IV) with inverse correlation to price
  - Put-Call Ratio (PCR) as a sentiment indicator
  - Option Greeks (Delta) simulation

- **LSTM Model Architecture**: 
  - Sequential model with LSTM layer (50 units)
  - Dropout layer for regularization (0.2)
  - Dense layers for classification
  - Binary classification to predict >2% price increase in next 5 days

- **Data Processing**:
  - Time series sequence creation (10-day lookback window)
  - MinMax scaling for feature normalization
  - Train/test split with stratification

- **Visualization**:
  - Training history plots (loss and accuracy)
  - Model performance metrics

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sajaljaincode/keras.git
cd keras
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the complete model training and evaluation:

```bash
python lstm_options_trading_model.py
```

The script will:
1. Generate synthetic market data (2 years of daily data)
2. Prepare data for LSTM input format
3. Train the model for 20 epochs
4. Evaluate model performance
5. Make sample predictions
6. Display training history plots

## Model Architecture

- **Input**: 10-day sequences of 4 features (price, IV, PCR, delta)
- **LSTM Layer**: 50 units with ReLU activation
- **Dropout**: 0.2 for regularization
- **Dense Layer**: 20 units with ReLU activation
- **Output Layer**: 1 unit with sigmoid activation (binary classification)

## Expected Output

The model typically achieves reasonable accuracy on the synthetic data and provides:
- Training and validation loss/accuracy curves
- Test set evaluation metrics
- Sample predictions with probability scores

## Requirements

- Python 3.7+
- TensorFlow 2.13+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Note

This implementation uses synthetic data for demonstration purposes. For real trading applications, replace the synthetic data generation with actual market data feeds.
