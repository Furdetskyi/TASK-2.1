import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# -------------------------------
# 1. Генерація динамічного ряду
# -------------------------------
np.random.seed(42)
dates = pd.date_range(start='2025-10-01', end='2025-10-14')

# Випадкові відвідування
base_visits = np.random.randint(100, 200, size=len(dates))

# Тренд: поступове зростання активності
trend = np.arange(len(dates)) * 2

# Сезонність: менша активність у вихідні
seasonality = np.array([0, 5, 10, 15, 10, -5, -10, 0, 5, 10, 15, 10, -5, -10])

# Остаточні дані
visits = base_visits + trend + seasonality

# Створюємо DataFrame
df = pd.DataFrame({'Дата': dates, 'Відвідування': visits})
df.set_index('Дата', inplace=True)

# -------------------------------
# 2. Декомпозиція динамічного ряду
# -------------------------------
decomposition = seasonal_decompose(df['Відвідування'], model='additive', period=7)
df['Тренд'] = decomposition.trend
df['Сезонність'] = decomposition.seasonal
df['Випадковість'] = decomposition.resid

# -------------------------------
# 3. Візуалізація
# -------------------------------
plt.figure(figsize=(10,6))
plt.plot(df['Відвідування'], label='Фактичні відвідування', marker='o', color='blue')
plt.plot(df['Тренд'], label='Тренд', linestyle='--', color='red')
plt.plot(df['Сезонність'], label='Сезонність', linestyle=':', color='green')
plt.title('Динамічний часовий ряд: активність користувачів електронної бібліотеки')
plt.xlabel('Дата')
plt.ylabel('Кількість відвідувань')
plt.legend()
plt.grid(True)
plt.show()
