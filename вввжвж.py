import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

# Итерационные функции
def phi1(x1):  # x2 = φ₁(x₁)
    return 1.5 - math.cos(x1)

def phi2(x1):  # x2 = φ₂(x₁)
    return (2 - math.sin(x1)) / 2

# Метод простой итерации
def simple_iteration(x1_0, eps=1e-6, max_iter=100):
    iterations = []
    x1 = x1_0

    for i in range(max_iter):
        x2 = phi1(x1)
        delta = abs(phi1(x1) - phi2(x1))
        iterations.append((i+1, x1, x2, delta))

        if abs(delta) < eps:
            break

        x1 = x1 - (phi1(x1) - phi2(x1))

    return x1, phi1(x1), iterations

# Метод Зейделя
def seidel_iteration(x1_0, eps=1e-6, max_iter=100):
    iterations = []
    x1 = x1_0

    for i in range(max_iter):
        x2 = phi1(x1)
        x1_new = x1 + (phi2(x1) - x2)
        delta = abs(x1_new - x1)
        iterations.append((i+1, x1_new, phi1(x1_new), delta))

        if delta < eps:
            break
        x1 = x1_new

    return x1, phi1(x1), iterations

# Функция проверки решения
def check_solution(x1, x2):
    eq1 = math.sin(x1) + 2*x2 - 2
    eq2 = math.cos(x1) + x2 - 1.5
    return eq1, eq2

# Начальная точка
x1_0 = 1.0

# Метод простой итерации
x1_mpi, x2_mpi, iter_log_mpi = simple_iteration(x1_0)

# Метод Зейделя
x1_seidel, x2_seidel, iter_log_seidel = seidel_iteration(x1_0)

# Проверка решений
mpi_eq1, mpi_eq2 = check_solution(x1_mpi, x2_mpi)
seidel_eq1, seidel_eq2 = check_solution(x1_seidel, x2_seidel)

# Таблицы итераций
print("Метод простой итерации (МПИ):")
df_mpi = pd.DataFrame(iter_log_mpi, columns=["Итерация", "x1", "x2", "Δ(x2) = |φ₁ - φ₂|"])
print(df_mpi)
print(f"\nПроверка решения МПИ: sin(x1) + 2x2 - 2 = {mpi_eq1:.10f}, cos(x1) + x2 - 1.5 = {mpi_eq2:.10f}")

print("\nМетод Зейделя:")
df_seidel = pd.DataFrame(iter_log_seidel, columns=["Итерация", "x1", "x2", "Δx1"])
print(df_seidel)
print(f"\nПроверка решения Зейделя: sin(x1) + 2x2 - 2 = {seidel_eq1:.10f}, cos(x1) + x2 - 1.5 = {seidel_eq2:.10f}")

# Построение графиков
x_vals = np.linspace(0.5, 1.5, 500)
y1_vals = [phi1(x) for x in x_vals]
y2_vals = [phi2(x) for x in x_vals]

plt.figure(figsize=(10, 6))
plt.plot(x_vals, y1_vals, label=r"$\varphi_1(x) = 1.5 - \cos(x)$", color='blue')
plt.plot(x_vals, y2_vals, label=r"$\varphi_2(x) = \frac{2 - \sin(x)}{2}$", color='green')
plt.plot(x1_mpi, x2_mpi, 'ro', label='Решение (МПИ)')
plt.plot(x1_seidel, x2_seidel, 'mo', label='Решение (Зейдель)')
plt.grid(True)
plt.legend()
plt.title("Поиск решения: φ₁(x₁) = φ₂(x₁)")
plt.xlabel("x₁")
plt.ylabel("x₂")
plt.tight_layout()
plt.show()