# %% [markdown]
# ***This file is for calculating the initialisation for $c$ by calculating the distance probability of the $X_{train}$ with the mean eta_k_tilde estimated from the $X_{pretrain}$***

# %%
import numpy as np 
from scipy.optimize import minimize
from numba import njit
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import softmax
import sys
import time

# %% [markdown]
# ## Estimate c

# %%
''' Estimate Prior for c using eta_k_tilde ''' 
def c_initialisation(X, weight_1, weight_2, K, K_tilde, eta_k_tilde, s):
    if K==K_tilde:
        X_np = np.array(X)
        N = X_np.shape[0]
        # s = 2
        dists_sq = np.zeros((N,K_tilde))
        for i in range(N):
            for k in range(K_tilde):
                dists_sq[i,k] =  np.linalg.norm(X_np[i,:]-eta_k_tilde[k,:])  # ||x_i - eta_k||^2
        
        d = softmax(-dists_sq / s**2, axis=1)  #take the exponential
        c_distance_based = d / np.sum(d, axis=1, keepdims=True)  # shape (N, K)
        
        xl = 5 * np.ones(K_tilde)
        c_random = np.zeros((N,K_tilde))
        for i in range(N):
            c_random[i,:] = np.random.dirichlet(xl)
            
        c_balanced = (weight_1 *c_distance_based + weight_2*c_random)
        c_balanced = c_balanced / np.sum(c_balanced, axis=1, keepdims=True) 
        return c_balanced
    else:
        print('Error, case not defined.')
        xl = 2 * np.ones(K)
        c_random = np.zeros((N,K))
        for i in range(N):
            c_random[i,:] = np.random.dirichlet(xl)
        return c_random


