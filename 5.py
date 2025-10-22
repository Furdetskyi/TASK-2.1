import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# --- 1. Генерація випадкових даних (активність користувачів) ---
np.random.seed(42)
dates = pd.date_range(start='2024-09-01', periods=30, freq='D')
activity = np.random.randint(80, 150, size=30) + np.random.normal(0, 5, 30)

df = pd.DataFrame({'Дата': dates, 'Активність': activity})
df.set_index('Дата', inplace=True)

# --- 2. Побудова простої моделі прогнозування (аналог STATISTICA Time Series) ---
model = ARIMA(df['Активність'], order=(1,1,1))
result = model.fit()

# --- 3. Прогноз на 5 днів вперед ---
forecast = result.forecast(steps=5)

# --- 4. Візуалізація ---
plt.figure(figsize=(10,5))
plt.plot(df['Активність'], label='Історичні дані', marker='o')
plt.plot(pd.date_range(df.index[-1], periods=6, freq='D')[1:], forecast, 
         label='Прогноз STATISTICA-аналог', linestyle='--', color='red')
plt.title('Прогноз активності користувачів електронної бібліотеки')
plt.xlabel('Дата')
plt.ylabel('Кількість дій користувачів')
plt.legend()
plt.grid(True)
plt.show()
