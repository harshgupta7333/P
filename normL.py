import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
X = 2 * np.random.rand(100, 1)  
true_slope = 3
true_intercept = 4
noise = np.random.randn(100, 1) 
y = true_intercept + true_slope * X + noise  # Linear relationship with noise

X_b = np.c_[np.ones((100, 1)), X]  # shape becomes (100, 2)


# θ = (X^T * X)^(-1) * X^T * y
theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

print(f"Calculated intercept: {theta_best[0][0]:.2f}")
print(f"Calculated slope: {theta_best[1][0]:.2f}")

y_pred = X_b.dot(theta_best)


plt.scatter(X, y, color='blue', label='Noisy data')
plt.plot(X, y_pred, color='red', linewidth=2, label='Fitted line')
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression using Normal Equation")
plt.legend()
plt.show()
