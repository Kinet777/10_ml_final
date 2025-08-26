import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate

# Исходные уравнения
def f1(x1, x2):
    return np.sin(x1) + 2 * x2 - 2

def f2(x1, x2):
    return np.cos(x1) + x2 - 1.5

# Преобразованные уравнения
def phi1(x2):  # x1 = arcsin(2 - 2*x2)
    return np.arcsin(2 - 2 * x2)

def phi2(x1):  # x2 = 1.5 - cos(x1)
    return 1.5 - np.cos(x1)

# Производные для проверки сходимости
def d_phi1_dx2(x2):
    arg = 2 - 2 * x2
    if abs(arg) >= 1:
        return np.inf
    return -2 / np.sqrt(1 - arg**2)

def d_phi2_dx1(x1):
    return np.sin(x1)

# Проверка условия сходимости
def check_convergence(x1, x2):
    J = np.array([
        [0, d_phi1_dx2(x2)],
        [d_phi2_dx1(x1), 0]
    ])
    norm_J = np.max(np.sum(np.abs(J), axis=1))
    return norm_J < 1

# Проверка решения
def check_solution(x1, x2, tol=1e-6):
    res1 = f1(x1, x2)
    res2 = f2(x1, x2)
    print("\nПроверка решения:")
    print(f"f1(x1, x2) = sin({x1:.6f}) + 2*{x2:.6f} - 2 = {res1:.6e}")
    print(f"f2(x1, x2) = cos({x1:.6f}) + {x2:.6f} - 1.5 = {res2:.6e}")
    
    if abs(res1) < tol and abs(res2) < tol:
        print("✓ Решение удовлетворяет системе уравнений с заданной точностью")
    else:
        print("✗ Решение НЕ удовлетворяет системе уравнений")
    return abs(res1) < tol and abs(res2) < tol

# Метод простых итераций
def simple_iteration(x1_guess, x2_guess, omega=0.7, eps=1e-6, max_iter=100):
    x1, x2 = x1_guess, x2_guess
    iterations = []
    
    print("Метод простых итераций:")
    print("Проверка условия сходимости:")
    if not check_convergence(x1, x2):
        print("Условие сходимости выполнено")
    else:
        print("⚠️ Внимание: условие сходимости не выполнено в начальной точке!")
    
    for i in range(max_iter):
        x1_new = (1 - omega) * x1 + omega * phi1(x2)
        x2_new = (1 - omega) * x2 + omega * phi2(x1_new)
        
        error = max(abs(x1_new - x1), abs(x2_new - x2))
        iterations.append([i+1, x1_new, x2_new, error])
        
        if error < eps:
            print(f"\nРешение найдено за {i+1} итераций")
            check_solution(x1_new, x2_new)
            break
            
        x1, x2 = x1_new, x2_new
    
    return iterations

# Метод Зейделя
def seidel_method(x1_guess, x2_guess, omega=0.77, eps=1e-6, max_iter=100):
    x1, x2 = x1_guess, x2_guess
    iterations = []
    
    print("\nМетод Зейделя:")
    print("Проверка условия сходимости:")
    if not check_convergence(x1, x2):
        print("Условие сходимости выполнено")
    else:
        print("⚠️ Внимание: условие сходимости не выполнено в начальной точке!")
    
    for i in range(max_iter):
        # Основное отличие Зейделя - используем уже обновленное значение x1_new при вычислении x2_new
        x1_new = (1 - omega) * x1 + omega * phi1(x2)
        x2_new = (1 - omega) * x2 + omega * phi2(x1_new)  # используем x1_new вместо x1
        
        error = max(abs(x1_new - x1), abs(x2_new - x2))
        iterations.append([i+1, x1_new, x2_new, error])
        
        if error < eps:
            print(f"\nРешение найдено за {i+1} итераций")
            check_solution(x1_new, x2_new)
            break
            
        x1, x2 = x1_new, x2_new
    
    return iterations

# Начальное приближение
x1_initial, x2_initial = 0.6, 0.7

# Запуск обоих методов
si_iterations = simple_iteration(x1_initial, x2_initial)
sd_iterations = seidel_method(x1_initial, x2_initial)

# Визуализация
plt.figure(figsize=(10, 6))


# Графическое решение
plt.subplot(1, 1, 1)
x1_vals = np.linspace(0, np.pi, 400)
x2_vals = np.linspace(0, 2, 400)
plt.plot(x1_vals, phi2(x1_vals), label='x₂ = 1.5 − cos(x₁)')
plt.plot(phi1(x2_vals), x2_vals, label='x₁ = arcsin(2 − 2x₂)')
plt.scatter(si_iterations[-1][1], si_iterations[-1][2], color='red', 
            label=f'Просты итерации (~{si_iterations[-1][1]:.5f}, ~{si_iterations[-1][2]:.5f})')
plt.scatter(sd_iterations[-1][1], sd_iterations[-1][2], color='blue', 
            label=f'Зейдель (~{sd_iterations[-1][1]:.5f}, ~{sd_iterations[-1][2]:.5f})')
plt.xlabel('x₁')
plt.ylabel('x₂')
plt.title('Графическое решение системы уравнений')
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()

# Вывод таблиц итераций
headers = ["Итерация", "x₁", "x₂", "Ошибка"]

print("\nМетод простых итераций:")
print(tabulate(si_iterations, 
               headers=headers, floatfmt=".8f", tablefmt="grid"))

print("\nМетод Зейделя:")
print(tabulate(sd_iterations, 
               headers=headers, floatfmt=".8f", tablefmt="grid"))