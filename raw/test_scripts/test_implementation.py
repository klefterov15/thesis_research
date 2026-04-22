import numpy as np
import matplotlib.pyplot as plt



# Generate a random seed for the GBM
# np.random.seed(7)

# S0 = 100        # starting price
# mu = -0.10       # annual drift
# sigma = 0.20    # annual volatility
# n_steps = 252   # trading days
# dt = 1 / 252

# 1000 simulations in an annual timeframe
# N_SIMs = 1000
# n_steps = 252

# Correlation coeff.
# rho = 0.8


# Z = np.random.standard_normal(n_steps)
# increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
# log_path = np.cumsum(increments)
# price_path = S0 * np.exp(np.insert(log_path,0, 0))
#
# plt.plot(price_path)
# plt.title("Single GBM path")
# plt.xlabel("Time step")
# plt.ylabel("Price")
# plt.show()


# print(Z)
#
# increments = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
# print("shape", increments.shape)
#
# # Compute for the columns this is what axis = 1 means
# log_paths = np.cumsum(increments, axis = 1)
#
# print(log_paths)
# print(log_paths.shape)

#  Create GBM for two tickers ( could be stocks, etfs, etc.)
# Z = np.random.standard_normal((N_SIMs, n_steps, 2))
# print(Z.shape)

# test = Z[:, :, 1]
# print(test) - prints 2-D ndarr ( 1000 simulations, 252 timesteps )

# Create a correlation matrix for the two tickers
# C = np.array ([[1.0, rho], [rho, 1.0]])
# print(C.shape)
# Perform Cholesky decomposition to create a correlated GBM btw. the two tickers

# L = np.linalg.cholesky(C)
# print(L.shape)

# Transform Z to a correlated GBM:

# Z_corr = Z @ L.T # Matrix multiplication of Z and L transpose
# print(Z_corr)
# z1 = Z_corr[:, :, 0].flatten()
# z2 = Z_corr[:, :, 1].flatten()
# print(z1)
# print('\n')
# print(z2)
#
# z_final = np.corrcoef(z1, z2)[0,1]
