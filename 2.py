# Імпорт необхідних бібліотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# -------------------------------
# 1. Генерація випадкових даних
# -------------------------------
np.random.seed(42)

# Створимо дати (2 тижні)
dates = pd.date_range(start='2025-10-01', end='2025-10-14')

# Генеруємо базові дані: випадкові коливання відвідувань
base_visits = np.random.randint(100, 200, size=len(dates))

# Додаємо тренд (поступове зростання)
trend = np.linspace(0, 30, len(dates))

# Додаємо сезонність (менше у вихідні)
seasonality = np.sin(np.arange(len(dates)) * (2 * np.pi / 7)) * 10

# Остаточні дані: тренд + сезонність + випадковість
visits = base_visits + trend + seasonality

# Створюємо DataFrame
df = pd.DataFrame({'Дата': dates, 'Відвідування': visits})
df.set_index('Дата', inplace=True)

# -------------------------------
# 2. Декомпозиція часових рядів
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
plt.title('Компоненти часових рядів: активність користувачів електронної бібліотеки')
plt.xlabel('Дата')
plt.ylabel('Кількість відвідувань')
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# 4. Висновок (коментар у коді)
# -------------------------------
# Ми бачимо, що часовий ряд складається з трьох основних компонентів:
# Тренд – загальне зростання кількості відвідувань бібліотеки.
# Сезонність – регулярні коливання протягом тижня.
# Випадковість – непередбачувані зміни, спричинені зовнішніми чинниками.
