import numpy as np
import matplotlib.pyplot as plt

# 生成 x 数值，从 0 到 1
x = np.linspace(0, 1, 200)

# 1. 高次幂函数：x^3, x^4, x^5
y_x3 = x**3
y_x4 = x**4
y_x5 = x**5

# 2. 归一化的指数函数
def norm_exponential(x, k=10):
    return (np.exp(k * x) - 1) / (np.exp(k) - 1)

y_exp = norm_exponential(x, k=10)

# 3. 三角函数变形：1 - cos(pi/2 * x)
y_trig = 1 - np.cos((np.pi/2) * x)

# 绘图比较
plt.figure(figsize=(10, 6))
plt.plot(x, y_x3, label=r"$x^3$")
plt.plot(x, y_x4, label=r"$x^4$")
plt.plot(x, y_x5, label=r"$x^5$")
plt.plot(x, y_exp, label=r"$\frac{e^{5x}-1}{e^{5}-1}$", linestyle='--')
plt.plot(x, y_trig, label=r"$1-\cos\left(\frac{\pi}{2}x\right)$", linestyle='-.')
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("几种简单函数在 [0,1] 上的变化曲线")
plt.legend()
plt.grid(True)
plt.show()
