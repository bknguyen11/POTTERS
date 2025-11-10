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
def c_initialisation(X, weight, s, noise, K_tilde,K_prime, N, eta_k_tilde):
    X_np = np.array(X)
    K = K_tilde + K_prime
    
    c_tilde = np.zeros((N, K_tilde))
    c_prime = np.zeros((N,K_prime))
    c_random = np.zeros((N,K_tilde))
    
    #old clusters
    dists_sq = np.zeros((N,K_tilde))
    for k in range(K_tilde):
        for i in range(N):
            dists_sq[i,k] =  np.linalg.norm(X_np[i,:]-eta_k_tilde[k,:])  # ||x_i - eta_k||^2
    c_tilde = softmax(-dists_sq / (s ** 2 + 1e-8), axis=1)
    
    epsilon = noise * np.ones(K_tilde)
    c_random = np.zeros((N,K_tilde))
    for i in range(N):
        c_random[i,:] = np.random.dirichlet(epsilon)
    
    for k in range(K_tilde):
        c_tilde[:,k] = (c_tilde[:,k] + weight *c_random[:,k])
     
    #new clusters 
    coeff_c_prime = 0.05
    c_prime = coeff_c_prime * np.ones((N, K_prime))
    
    #combine old and new clusters
    c = np.concatenate([c_tilde, c_prime], axis=1)   
    c_normalised = c / np.sum(c, axis=1, keepdims=True) 
    
    return c_normalised

# %%
''' Estimate Prior for c using eta_k_tilde ''' 
def c_initialisation_correct(Y, weight, noise, K, N):
    c = np.zeros((N, K))
    c_random = np.zeros((N,K))
    
    #old clusters
    Y_flatten = Y.flatten()
    for i in range(N):
        for k in range(K): 
            if Y_flatten[i] == k:
                c[i,k] = 1
    
    epsilon = noise * np.ones(K)
    c_random = np.zeros((N,K))
    for i in range(N):
        c_random[i,:] = np.random.dirichlet(epsilon)
    
    c = (c + weight *c_random)
     
    c_normalised = c / np.sum(c, axis=1, keepdims=True) 
    
    return c_normalised


