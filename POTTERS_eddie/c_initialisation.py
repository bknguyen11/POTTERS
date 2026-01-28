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
    K_tilde = int(K_tilde)
    N = int(N)
    K = K_tilde + K_prime
    
    # c_tilde = np.zeros((N, K_tilde))
    # c_prime = np.zeros((N,K_prime))
        
    #old clusters
    dist_sq = np.zeros((N,K_tilde))
    dist_sq_prime = np.zeros((N,K_prime))
    for k in range(K_tilde):
        for i in range(N):
            dist_sq[i,k] = np.linalg.norm(X_np[i,:] - eta_k_tilde[k,:]) # ||x_i - eta_k||^2
            # dist_sq[i,k] = np.sum((X_np[i] - eta_k_tilde[k])**2)

    #new clusters
    dist_sq_prime = coeff_c_prime* np.ones((N,K_prime)) * np.quantile(np.min(dist_sq, axis = 1),0.75)
            
    dist = np.concatenate([dist_sq, dist_sq_prime], axis = 1)
    
    c = softmax(- dist/ (s ** 2), axis=1)
    # scale = np.median(dist)
    # c = softmax(-0.5* dist/scale, axis=1)
    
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
# ''' Estimate Prior for c after PCA ''' 
# def c_initialisation(X_pca, pca_variance, weight1, s, noise, 
#                      K_tilde, K_prime, N, eta_k_tilde, coeff_c_prime=1):

#     # Convert inputs to numpy
#     X_np = np.array(X_pca, dtype=float)               # shape (N, D)
#     eta_k_tilde = np.array(eta_k_tilde, dtype=float)  # shape (K_tilde, D)
#     pca_variance = np.array(pca_variance, dtype=float)

#     N = X_np.shape[0]
#     D = X_np.shape[1]
#     K_tilde = int(K_tilde)
#     K_prime = int(K_prime)
#     K = K_tilde + K_prime

#     # OLD clusters — Mahalanobis distance
#     diff = X_np[None, :, :] - eta_k_tilde[:, None, :]          # (K_tilde, N, D)
#     dist_sq = np.sum((diff**2) / pca_variance[None, None, :], axis=2).T   # (N, K_tilde)
#     # X_norm = X_np / np.sqrt(pca_variance)[None, :]
#     # eta_norm = eta_k_tilde / np.sqrt(pca_variance)[None, :]
#     # diff = X_norm[None, :, :] - eta_norm[:, None, :]
#     # dist_sq = np.sum(diff**2, axis=2).T

#     # NEW clusters 
#     dist_sq_prime = coeff_c_prime * np.ones((N, K_prime)) * np.quantile(np.min(dist_sq, axis=1), 0.75)

#     dist = np.concatenate([dist_sq, dist_sq_prime], axis=1)

#     c = softmax(-dist / (s**2), axis=1)

#     # Adding noise
#     epsilon = noise * np.ones(K)
#     c_random = np.random.dirichlet(epsilon, size=N)  # (N, K)

#     c = c + weight1 * c_random

#     c_normalised = c / np.sum(c, axis=1, keepdims=True)

#     return c_normalised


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


