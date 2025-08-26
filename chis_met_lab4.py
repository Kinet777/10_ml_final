import numpy as np

# Новые φ-функции
def phi1(x2):  # x1 = arccos(1.5 - x2)
    arg = 1.5 - x2
    if abs(arg) > 1:
        raise ValueError("аргумент выходит за пределы области определения arccos")
    return np.arccos(arg)

def phi2(x1):  # x2 = 1 - 0.5*sin(x1)
    return 1 - 0.5 * np.sin(x1)

# Производные для проверки сходимости
def d_phi1_dx2(x2):
    arg = 1.5 - x2
    if abs(arg) >= 1:
        return np.inf
    return 1 / np.sqrt(1 - arg**2)

def d_phi2_dx1(x1):
    return 0.5 * np.cos(x1)

# Проверка условия сходимости
def check_convergence(x1, x2):
    J = np.array([
        [0, d_phi1_dx2(x2)],
        [d_phi2_dx1(x1), 0]
    ])
    norm_J = np.max(np.sum(np.abs(J), axis=1))
    print(f"\n‣ Норма Якоби матрицы: {norm_J:.5f}")
    return norm_J < 1

# Метод простых итераций
def simple_iteration_modified(x1_guess, x2_guess, eps=1e-6, max_iter=100):
    x1, x2 = x1_guess, x2_guess
    print("\nМодифицированный метод простых итераций:")
    
    if check_convergence(x1, x2):
        print("✓ Условие сходимости выполнено.")
    else:
        print("✗ Условие сходимости НЕ выполнено (измените начальные приближения!)")

    for i in range(max_iter):
        x1_new = phi1(x2)
        x2_new = phi2(x1_new)
        error = max(abs(x1_new - x1), abs(x2_new - x2))

        print(f"Итерация {i+1:2d}: x1 = {x1_new:.8f}, x2 = {x2_new:.8f}, ошибка = {error:.2e}")
        
        if error < eps:
            print(f"\nРешение найдено за {i+1} итераций:")
            print(f"x1 = {x1_new:.8f}, x2 = {x2_new:.8f}")
            return x1_new, x2_new
        
        x1, x2 = x1_new, x2_new
    
    print("\nРешение не достигнуто за max_iter")
    return x1, x2
# Начальные приближения, где точно выполняется условие сходимости
x1_0 = 0.3
x2_0 = 1.4

simple_iteration_modified(x1_0, x2_0)
