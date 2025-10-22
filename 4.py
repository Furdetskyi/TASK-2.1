import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Генеруємо випадкові дані ---
np.random.seed(42)
dates = pd.date_range(start='2024-09-01', periods=30, freq='D')
# Створюємо активність із шумом
activity = np.random.randint(80, 150, size=30) + np.random.normal(0, 10, 30)

data = pd.DataFrame({'Дата': dates, 'Активність': activity})

# --- 2. Згладжування ковзним середнім ---
data['MA_5'] = data['Активність'].rolling(window=5).mean()

# --- 3. Експоненціальне згладжування ---
data['ExpSmooth'] = data['Активність'].ewm(alpha=0.3, adjust=False).mean()

# --- 4. Візуалізація результатів ---
plt.figure(figsize=(10,5))
plt.plot(data['Дата'], data['Активність'], label='Початкові дані', marker='o', alpha=0.6)
plt.plot(data['Дата'], data['MA_5'], label='Ковзне середнє (5 днів)', color='orange', linewidth=2)
plt.plot(data['Дата'], data['ExpSmooth'], label='Експоненціальне згладжування', color='red', linewidth=2)
plt.title('Згладжування часових рядів активності користувачів електронної бібліотеки')
plt.xlabel('Дата')
plt.ylabel('Кількість дій користувачів')
plt.legend()
plt.grid(True)
plt.show()
