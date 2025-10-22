import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# --- 1. Генеруємо випадкові дані ---
np.random.seed(42)
dates = pd.date_range(start='2024-09-01', periods=30, freq='D')  # 30 днів навчання
activity = np.random.randint(50, 150, size=30) + np.linspace(0, 40, 30)  # тренд + випадковість

# --- 2. Створюємо DataFrame ---
data = pd.DataFrame({'Дата': dates, 'Активність_користувачів': activity})

# --- 3. Побудова лінії тренду за допомогою лінійної регресії ---
X = np.arange(len(data)).reshape(-1, 1)
y = data['Активність_користувачів'].values
model = LinearRegression().fit(X, y)
trend_line = model.predict(X)

# --- 4. Візуалізація ---
plt.figure(figsize=(10,5))
plt.plot(data['Дата'], data['Активність_користувачів'], label='Фактична активність', marker='o')
plt.plot(data['Дата'], trend_line, color='red', label='Тренд (лінійна регресія)', linewidth=2)
plt.title('Тренд активності користувачів електронної бібліотеки')
plt.xlabel('Дата')
plt.ylabel('Кількість дій користувачів')
plt.legend()
plt.grid(True)
plt.show()

# --- 5. Висновок ---
coef = model.coef_[0]
if coef > 0:
    print(f"Активність користувачів має зростаючий тренд (коефіцієнт={coef:.2f})")
elif coef < 0:
    print(f"Активність користувачів має спадний тренд (коефіцієнт={coef:.2f})")
else:
    print("Тренд відсутній, активність стабільна.")
