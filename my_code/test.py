import numpy as np
from scipy.optimize import fsolve

# 定义方程组，要求所有项移到等式左边，右边为 0
def equations(vars):
    x1, x2, a, k = vars
    eq1 = a * x1 + k * x1**3 - 1/0.635
    eq2 = -a/(2*x1) + 1.5 * k * x1 - 0.443
    eq3 = a * x2 + k * x2**3 - 1/2.09
    eq4 = -a/(2*x2) + 1.5 * k * x2 - 1.039
    return [eq1, eq2, eq3, eq4]

# 初始猜测值 (x1, x2, a, k) —— 你可以在这里修改
initial_guess = [6, 7, 1, 1]

# 求解
solution = fsolve(equations, initial_guess)

# 输出结果
x1_sol, x2_sol, a_sol, k_sol = solution
print("求解结果：")
print(f"x1 = {x1_sol:.6f}")
print(f"x2 = {x2_sol:.6f}")
print(f"a  = {a_sol:.6f}")
print(f"k  = {k_sol:.6f}")

# 可选：验证结果，将解代入原方程，看残差是否接近 0
residuals = equations(solution)
print("\n残差（应接近 0）：")
print(f"eq1: {residuals[0]:.2e}")
print(f"eq2: {residuals[1]:.2e}")
print(f"eq3: {residuals[2]:.2e}")
print(f"eq4: {residuals[3]:.2e}")