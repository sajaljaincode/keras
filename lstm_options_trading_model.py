import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

num_days = 252 * 2  # Two years of daily data
np.random.seed(42) # For reproducibility

underlying_price = 100 + np.cumsum(np.random.randn(num_days) * 0.5) + np.sin(np.linspace(0, 10, num_days)) * 5

implied_volatility = 0.2 + np.random.randn(num_days) * 0.02 + (underlying_price < 95) * 0.05
implied_volatility = np.clip(implied_volatility, 0.1, 0.5) # Keep IV in a reasonable range

pcr = 1.0 + np.random.randn(num_days) * 0.1 - (underlying_price / 100 - 1) * 0.5
pcr = np.clip(pcr, 0.7, 1.5) # Keep PCR in a reasonable range

delta = 0.5 + np.random.randn(num_days) * 0.1
delta = np.clip(delta, 0.1, 0.9)

data = pd.DataFrame({
    'underlying_price': underlying_price,
    'implied_volatility': implied_volatility,
    'pcr': pcr,
    'delta': delta
})

future_price_change = data['underlying_price'].shift(-5) / data['underlying_price'] - 1
data['target'] = (future_price_change > 0.02).astype(int) # 1 if price rises >2%, 0 otherwise

data.dropna(inplace=True)

print("Sample of synthetic data:")
print(data.head())
print("\nTarget variable distribution:")
print(data['target'].value_counts())

timesteps = 10  # Look back 10 days
features = ['underlying_price', 'implied_volatility', 'pcr', 'delta']

X = []
y = []

for i in range(len(data) - timesteps):
    X.append(data[features].iloc[i:i+timesteps].values)
    y.append(data['target'].iloc[i+timesteps])

X = np.array(X)
y = np.array(y)

scaler = MinMaxScaler(feature_range=(0, 1))
X_reshaped_for_scaling = X.reshape(-1, X.shape[-1])
X_scaled_reshaped = scaler.fit_transform(X_reshaped_for_scaling)
X_scaled = X_scaled_reshaped.reshape(X.shape[0], X.shape[1], X.shape[2])

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nShape of X_train: {X_train.shape}")
print(f"Shape of y_train: {y_train.shape}")
print(f"Shape of X_test: {X_test.shape}")
print(f"Shape of y_test: {y_test.shape}")

model = models.Sequential([
    layers.LSTM(units=50, activation='relu', input_shape=(timesteps, len(features))),
    layers.Dropout(0.2),
    layers.Dense(units=20, activation='relu'),
    layers.Dense(units=1, activation='sigmoid') # Sigmoid for binary classification (0 or 1)
])

model.summary()

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

print("\nTraining the model...")
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)

print("\nEvaluating the model...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f'\nTest accuracy: {test_acc:.4f}')

sample_to_predict = X_test[0:1]
prediction = model.predict(sample_to_predict)
print(f"\nPrediction for a sample data point (probability of 'up'): {prediction[0][0]:.4f}")

if prediction[0][0] > 0.5:
    print("Model predicts the price will likely go up (>2% in 5 days).")
else:
    print("Model predicts the price will likely not go up (>2% in 5 days).")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()
