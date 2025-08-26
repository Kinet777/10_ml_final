import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Параметры
eps = 1e-6
max_iter = 100
x1 = 1.0  # начальное приближение
x2 = 0.5  # произвольное начальное приближение x2

# Функции φ₁ и φ₂:
def phi1(x1, x2):
    return 1.5 - np.cos(x1)

def phi2(x1, x2):
    return (2 - np.sin(x1)) / 2

# МПИ
iterations = []
for i in range(1, max_iter + 1):
    x1_new = x1  # x1 не меняется (по сути фиксирован)
    x2_new_1 = phi1(x1, x2)
    x2_new_2 = phi2(x1, x2)

    delta1 = abs(x2_new_1 - x2)
    delta2 = abs(x2_new_2 - x2)

    iterations.append([i, x1, x2_new_1, delta1, delta2])

    if delta1 < eps and delta2 < eps:
        break

    x2 = (x2_new_1 + x2_new_2) / 2  # усреднение между двумя выражениями
    # Если бы x1 тоже обновлялся по ψ1 — здесь бы была формула для x1 = ψ1(x2), но в данной постановке его можно фиксировать

# Таблица
df = pd.DataFrame(iterations, columns=["Итерация", "x1", "x2", "Δ1", "Δ2"])
print(df)

# График
x1_vals = np.linspace(0, 2, 500)
phi1_vals = phi1(x1_vals, 0)
phi2_vals = phi2(x1_vals, 0)

plt.figure(figsize=(10, 6))
plt.plot(x1_vals, 1.5 - np.cos(x1_vals), label=r"$\varphi_1(x_1) = 1.5 - \cos(x_1)$", color='blue')
plt.plot(x1_vals, (2 - np.sin(x1_vals)) / 2, label=r"$\varphi_2(x_1) = \frac{2 - \sin(x_1)}{2}$", color='green')
plt.plot(x1, x2, 'ro', label='Итоговая точка')
plt.title("Графики φ₁ и φ₂ + итоговое значение")
plt.xlabel("x₁")
plt.ylabel("x₂")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
