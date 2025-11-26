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
def c_initialisation(X, weight1, s, noise, K_tilde,K_prime, N, eta_k_tilde, coeff_c_prime = 1):
    X_np = np.array(X) 
    N = X_np.shape[0]
    print(X_np.shape)
    K_tilde = int(K_tilde)
    N = int(N)
    K = K_tilde + K_prime
    
    # c_tilde = np.zeros((N, K_tilde))
    # c_prime = np.zeros((N,K_prime))
    c_random = np.zeros((N,K_tilde))
    
    #old clusters
    dist_sq = np.zeros((N,K_tilde))
    dist_sq_prime = np.zeros((N,K_prime))
    for k in range(K_tilde):
        for i in range(N):
            dist_sq[i,k] = np.linalg.norm(X_np[i,:]-eta_k_tilde[k,:])**2  # ||x_i - eta_k||^2
    #new clusters
    dist_sq_prime = coeff_c_prime* np.ones((N,K_prime)) * np.quantile(np.min(dist_sq, axis = 1),0.75)
        
    dist = np.concatenate([dist_sq, dist_sq_prime], axis = 1)
    
    c = softmax(- dist/ (s ** 2 + 1e-8), axis=1)
    
    #adding noises 
    epsilon = noise * np.ones(K)
    c_random = np.zeros((N,K))
    for i in range(N):
        c_random[i,:] = np.random.dirichlet(epsilon)
    
    # for k in range(K):
    #     c[:,k] = (c[:,k] + weight1 *c_random[:,k])
    
    c = c + weight1 * c_random 
     
    # #new clusters 
    # coeff_c_prime = 0.01
    # c_prime = coeff_c_prime * np.ones((N, K_prime))
    
    #combine old and new clusters
    # c = np.concatenate([c_tilde, c_prime], axis=1)   
    # c_normalised = c / np.sum(c, axis=1, keepdims=True) 
    
    c_normalised = c/np.sum(c, axis=1, keepdims=True) 
    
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


