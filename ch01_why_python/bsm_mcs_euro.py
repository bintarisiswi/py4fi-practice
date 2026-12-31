# Monte carlo valuation of European call option using Black-Scholes-Merton model
# bsm_mcs_euro.py

import numpy as np

# parameter values
S0 = 100.0      # initial stock price
K = 105.0       # strike price
T = 1.0         # time to maturity
r = 0.05        # risk-free rate
sigma = 0.2    # volatility

I = 100000     # number of simulations

# valuation algorithm
z = np.random.standard_normal(I)  # pseudorandom numbers
ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)  # stock price at maturity
# index values at maturity
hT = np.maximum(ST - K, 0)  # payoff at maturity
c0 = np.exp(-r * T) * np.sum(hT) / I  # Monte Carlo estimator

# results output
print("European Call Option Value %5.3f" % c0)
