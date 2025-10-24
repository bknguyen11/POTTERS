# %% [markdown]
# ***This file is for estimating priors from the pre-training data.*** 
# 
# def pretrain_prior_est (X_tilde, Y_tilde, target_variable_name, 
#                             zeta,eta_0_tilde, kappa_0_tilde, nu_0_tilde, psi_0_tilde): 
# 
#     return: 
#     - eta_k_tilde
#     - kappa_k_tilde
#     - nu_k_tilde
#     - psi_k_tilde 
# 
# def pretrain_Lambda_est(coords_tilde, Y_tilde, target_variable_name, n_init = 10, maxiter = 100): 
#     
#     return: Lambda

# %%
import numpy as np 
import pandas as pd
from scipy.optimize import minimize
from numba import njit
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import softmax
import sys
import time

# %% [markdown]
# ## Estimate parameters 

# %%
def pretrain_prior_est(X_tilde, Y_tilde,
                       zeta,
                       eta_0_tilde, 
                       kappa_0_tilde, 
                       nu_0_tilde, 
                       psi_0_tilde_inv):  
    
    Y_tilde_flat = Y_tilde.flatten()
    
    ''' Caclculate N_k_tilde, x_bar_k_tilde, S_k_tilde'''
    n_k_tilde = np.zeros(K_tilde)
    class_means = np.zeros((K_tilde, D_tilde))
    S_k_tilde = np.zeros((K_tilde, D_tilde, D_tilde))

    # Loop over clusters
    for k in range(K_tilde):
        X_k = X_tilde[Y_tilde_flat == k]         # select points in cluster k
        n_k_tilde[k] = X_k.shape[0]               # number of points in cluster k
        class_means[k] = np.mean(X_k, axis=0)   # mean of points in cluster k

        # Compute scatter matrix          
        S_k_tilde[k] = np.cov(X_k,rowvar=False, ddof=0)  #divided by n_k
        
        
    ''' Update the prior from pretraining data '''
    eta_k_tilde = np.zeros((K,D))
    kappa_k_tilde = np.zeros(K)
    nu_k_tilde = np.zeros(K)
    psi_k_tilde = np.zeros((K,D,D))
    beta_k_tilde= np.zeros(K)
    for k in range(K):
        eta_k_tilde[k,:] = (kappa_0_tilde[k]/(kappa_0_tilde[k] + n_k_tilde[k]) *eta_0_tilde[k,:] 
                    + n_k_tilde[k]/(kappa_0_tilde[k] + n_k_tilde[k])* class_means[k,:])
        kappa_k_tilde[k] = kappa_0_tilde[k] + n_k_tilde[k]   
        nu_k_tilde[k] = nu_0_tilde[k] + n_k_tilde[k]
        diff = np.outer(class_means[k,:] - eta_0_tilde[k,:], class_means[k,:] - eta_0_tilde[k,:])
        psi_k_tilde[k,:,:] = psi_0_tilde_inv[k,:,:] + n_k_tilde[k]*S_k_tilde[k,:,:] + ((kappa_0_tilde[k] * n_k_tilde[k])/(kappa_0_tilde[k] + n_k_tilde[k]))*diff
        beta_k_tilde[k] = (1/kappa_k_tilde[k] + 1/zeta)**(-1)
    
    return eta_k_tilde, kappa_k_tilde, nu_k_tilde, psi_k_tilde, beta_k_tilde
        

# %% [markdown]
# ## Estimate Lambda using Pseudolikelihood

# %%
''' Define the optimisation function '''
''' --------------------------------------- '''
@njit
def pseudolikelihood(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde):
    Lambda = Lambda_flat.reshape(K, K)
    log_pl = 0.0  # total log-pseudolikelihood
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde)   # ensure 1‑D

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K:   # Z[i]=K indicates that this pixel is not labelled
            
            # Determine local window bounds (for boundary handling)
            l_x_min, l_x_max = 0, 3
            l_y_min, l_y_max = 0, 3

            if i < N1_tilde:
                l_y_min = 1  # bottom edge
            elif i >= N1_tilde * (N2_tilde-1):
                l_y_max = 2  # top edge

            if i % N1_tilde == 0:
                l_x_min = 1  # left edge
            elif (i + 1) % N1_tilde == 0:
                l_x_max = 2  # right edge

            # Collect neighbors of i
            neighbors = []
            for l_x in range(l_x_min, l_x_max):
                for l_y in range(l_y_min, l_y_max):
                    if l_x != 1 or l_y != 1:  # exclude center (i itself)
                        j = i + (-1 + l_x) + (-1 + l_y) * N1_tilde
                        if Z_grid[int(j)]!=K: # Z[j]=K indicates that this pixel is not labelled
                            neighbors.append(j)

            # Compute score for assigning each possible label to i
            scores = np.zeros(K)
            for k in range(K):
                for j in neighbors:
                    h = Z_grid[int(j)] 
                    scores[k] += Lambda[k, h]

            # Convert scores to probabilities
            # scores -= np.max(scores)  # for numerical stability
            exp_scores = np.exp(scores)
            prob = exp_scores[Z_grid[int(i)]] / np.sum(exp_scores)
            log_pl += np.log(prob + 1e-12)  # prevent log(0)
            
    return -log_pl  #NOTE: should it be log_pl instead of -log_pl? 


# %%
'''Another version of pseudolikelihood (when Potts are defined differently)'''
#NOTE: New!!
#---------------------------------------------------------------------------# 
@njit
def pseudolikelihood_modified(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde):
    Lambda = Lambda_flat.reshape(K, K)
    log_pl = 0  # total log-pseudolikelihood
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde)   # ensure 1‑D

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K:   # Only consider labeled pixel. Z[i]=K indicates that this pixel is not labelled
            
            # Determine local window bounds (for boundary handling)
            l_x_min, l_x_max = 0, 3
            l_y_min, l_y_max = 0, 3

            if i < N1_tilde:
                l_y_min = 1  # bottom edge
            elif i >= N1_tilde * (N2_tilde-1):
                l_y_max = 2  # top edge

            if i % N1_tilde == 0:
                l_x_min = 1  # left edge
            elif (i + 1) % N1_tilde == 0:
                l_x_max = 2  # right edge

            # Collect neighbors of i
            neighbors = []
            for l_x in range(l_x_min, l_x_max):
                for l_y in range(l_y_min, l_y_max):
                    if l_x != 1 or l_y != 1:  # exclude center (i itself)
                        j = i + (-1 + l_x) + (-1 + l_y) * N1_tilde
                        neighbors.append(j)

            # Compute score for assigning each possible label to i
            # scores = np.zeros(K)
            # # for k in range(K): #NOTE: New here, we don't want to search through all the clusters
            # k = Z_grid[int(i)]
            # scores[k] = Lambda[k,k]
            # for j in neighbors:
            #     h = Z_grid[int(j)]
            #     if h!=k: #NOTE: New here, we only consider neighbors that are in different classes
            #         scores[k] -= Lambda[k, h]

            # # Convert scores to probabilities
            # # scores -= np.max(scores)  # for numerical stability
            # exp_scores = np.exp(scores)
            # prob = exp_scores[Z_grid[int(i)]] / np.sum(exp_scores)
            # log_pl += np.log(prob + 1e-12)  # prevent log(0)
        
            zi = Z_grid[i]
            num_score = 0
            for j in neighbors:
                h = Z_grid[j]
                if zi != h:
                    num_score += Lambda[zi, h]

            # Denominator: loop over all possible labels k
            den_scores = np.zeros(K)
            for k in range(K):
                for j in neighbors:
                    h = Z_grid[j]
                    if k != h:
                        den_scores[k] += Lambda[k, h]

            # Convert to probabilities
            prob = np.exp(num_score)/np.sum(np.exp(den_scores))

            if prob <= 1e-12:
                print(f"Warning: probability too small at pixel {i}")
                break  # stop if warning

            log_pl += np.log(prob) 
            
    return -log_pl  
#---------------------------------------------------------------------------# 

# %%
''' The function to run the optimisation problem'''
'''--------------------------------------------------'''
def pretrain_Lambda_est(coords_tilde, Y_tilde, Lambda_init, Lambda_init_non_sym, target_variable_name, n_init = 10, maxiter = 100):
    start = time.time()
    #Run the optimisation
    #Lambda_init = np.eye(K_tilde) / K_tilde + 0.1*np.ones((K_tilde,K_tilde)) # initial symmetric stochastic matrix
    Lambda = minimize(
        lambda Lambda_flat: pseudolikelihood_modified(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        # method='L-BFGS-B',
        method='Powell',
        options={'disp': True, 'maxiter': maxiter}
    )

    Lambda_opt = Lambda.x.reshape(K_tilde, K_tilde)+Lambda.x.reshape(K_tilde, K_tilde).T  # K x K matrix
    pseudo_ll_opt = pseudolikelihood_modified(Lambda_opt.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
    print("pseudo_ll_opt:", pseudo_ll_opt)
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')
    
    noise_level = 0.01  # Adjust this value as needed

    for ii in range(n_init):
        # Lambda_init_non_sym = np.random.normal(size=K_tilde*K_tilde)  # initial symmetric stochastic matrix, vector of length K^2
        Lambda_init_non_sym1 = Lambda_init_non_sym
        if(ii>0):
            Lambda_init_non_sym1 = Lambda_init_non_sym.reshape(K_tilde, K_tilde) + np.random.normal(0, noise_level, size=Lambda_init_non_sym.shape)
            np.fill_diagonal(Lambda_init_non_sym1, 0) 
        Lambda_init1 = Lambda_init_non_sym1.reshape(K_tilde, K_tilde)+Lambda_init_non_sym1.reshape(K_tilde, K_tilde).T  # K x K matrix
        Lambda = minimize(
            lambda Lambda_flat: pseudolikelihood_modified(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
            Lambda_init1.flatten(),
            # method='L-BFGS-B',
            method='Powell',
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x.reshape(K_tilde, K_tilde)+Lambda.x.reshape(K_tilde, K_tilde).T   # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood_modified(Lambda_current.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
        print("pseudo_ll_current:", pseudo_ll_current)
        if pseudo_ll_current < pseudo_ll_opt:  
            Lambda_opt = Lambda_current    # K x K matrix
            pseudo_ll_opt = pseudo_ll_current

    return Lambda_opt

# %%
def pretrain_Lambda_est2(coords_tilde, Y_tilde, Lambda_init, target_variable_name, noise_level = 0.01, n_init = 10, maxiter = 100):
    start = time.time()
    #Run the optimisation
    Lambda = minimize(
        lambda Lambda_flat: pseudolikelihood(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        method='L-BFGS-B',
        # method='BFGS',
        options={'disp': True, 'maxiter': maxiter}
    )

    Lambda_opt = Lambda.x.reshape(K_tilde, K_tilde)+Lambda.x.reshape(K_tilde, K_tilde).T  # K x K matrix
    pseudo_ll_opt = pseudolikelihood(Lambda_opt.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
    print("pseudo_ll_opt:", pseudo_ll_opt)
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    if(n_init>1):
        for ii in range(n_init-1):
            # Lambda_init_non_sym = np.random.normal(size=K_tilde*K_tilde)  # initial symmetric stochastic matrix, vector of length K^2
            Lambda_init_noisy = Lambda_init.reshape(K_tilde, K_tilde) + np.random.normal(0, noise_level, size=Lambda_init.shape)
            Lambda_init_noisy = Lambda_init_noisy.reshape(K_tilde, K_tilde)+Lambda_init_noisy.reshape(K_tilde, K_tilde).T  # K x K matrix
            Lambda = minimize(
                lambda Lambda_flat: pseudolikelihood(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
                Lambda_init_noisy.flatten(),
                method='L-BFGS-B',
                # method='BFGS',
                options={'disp': False, 'maxiter': maxiter}
            )

            Lambda_current = Lambda.x.reshape(K_tilde, K_tilde)+Lambda.x.reshape(K_tilde, K_tilde).T   # symmetric K x K matrix
            pseudo_ll_current = pseudolikelihood(Lambda_current.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
            print("pseudo_ll_current:", pseudo_ll_current)
            if pseudo_ll_current<pseudo_ll_opt:
                Lambda_opt = Lambda_current    # K x K matrix
                pseudo_ll_opt = pseudo_ll_current

    return Lambda_opt, pseudo_ll_opt

# %% [markdown]
# ## Estimate Lambda using DFD

# %%
''' Define the likelihood function '''
''' --------------------------------------- '''

@njit
def discrete_fisher_divergence(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde):
    Lambda = Lambda_flat.reshape(K, K)
    dpd = 0
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde) 

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K:   # Z[i]=K indicates that this pixel is not labelled as the labels are from 0 to K-1
            
            # Determine local window bounds 
            l_x_min, l_x_max = 0, 3
            l_y_min, l_y_max = 0, 3

            if i < N1_tilde:
                l_y_min = 1  # bottom edge
            elif i >= N1_tilde * (N2_tilde-1):
                l_y_max = 2  # top edge

            if i % N1_tilde == 0:
                l_x_min = 1  # left edge
            elif (i + 1) % N1_tilde == 0:
                l_x_max = 2  # right edge

            # Collect neighbors of i
            neighbors = []
            for l_x in range(l_x_min, l_x_max):
                for l_y in range(l_y_min, l_y_max):
                    if l_x != 1 or l_y != 1:  # exclude center (i itself)
                        j = i + (-1 + l_x) + (-1 + l_y) * N1_tilde
                        if j >= 0 and j < N1_tilde * N2_tilde:
                            # if Z_grid[int(j)] != K:
                            neighbors.append(j)
            
            # # Skip pixels with no labelled neighbors
            # if len(neighbors) == 0:
            #     continue
            
            zi = Z_grid[i]
            zi_minus = (Z_grid[i] - 1)%K      #take modulo because if z_i = 0, then z_i - 1 = K. 
            zi_plus = (Z_grid[i] + 1)%K       #if z_i = K, then z_i + 1 = 0.

            #Term1 
            num1 = 0
            den1 = 0
            for j in neighbors:
                zj = Z_grid[j]
                for k in range(K): 
                    for h in range(K):
                        num1 += Lambda[zi_minus, zj] * (1 if (zi == k and zj == h) else 0)
                        den1 += Lambda[zi, zj] * (1 if (zi == k and zj == h) else 0)
            diff1 = num1 - den1
            diff1_clipped = max(-50, min(diff1, 50))
            term1 = np.exp(2*diff1_clipped)
            # term1 = np.exp(2*diff1)
            # term1 = np.exp(2*(num1 - den1))

            # Term2
            num2 = 0
            den2 = 0
            for j in neighbors:
                zj = Z_grid[j]
                for k in range(K):
                    for h in range(K):
                        num2 += Lambda[zi, zj] * (1 if (zi == k and zj == h) else 0)
                        den2 += Lambda[zi_plus, zj] * (1 if (zi == k and zj == h) else 0)
            diff2 = num2 - den2
            diff2_clipped = max(-50, min(diff2, 50))
            # term2 = np.exp(num2 - den2)
            # term2 = np.exp(diff2)
            term2 = np.exp(diff2_clipped)
            
            dpd += term1 - 2*term2
            
    return dpd

# %%
''' Define the likelihood function - DFD extended '''
''' --------------------------------------- '''

@njit
def discrete_fisher_divergence_extended(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde):
    Lambda = Lambda_flat.reshape(K, K)
    dpd = 0
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde) 

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K:   # Z[i]=K indicates that this pixel is not labelled as the labels are from 0 to K-1
            
            # Determine local window bounds 
            l_x_min, l_x_max = 0, 3
            l_y_min, l_y_max = 0, 3

            if i < N1_tilde:
                l_y_min = 1  # bottom edge
            elif i >= N1_tilde * (N2_tilde-1):
                l_y_max = 2  # top edge

            if i % N1_tilde == 0:
                l_x_min = 1  # left edge
            elif (i + 1) % N1_tilde == 0:
                l_x_max = 2  # right edge

            # Collect neighbors of i
            neighbors = []
            for l_x in range(l_x_min, l_x_max):
                for l_y in range(l_y_min, l_y_max):
                    if l_x != 1 or l_y != 1:  # exclude center (i itself)
                        j = i + (-1 + l_x) + (-1 + l_y) * N1_tilde
                        if j >= 0 and j < N1_tilde * N2_tilde:
                            # if Z_grid[int(j)] != K:
                            neighbors.append(j)
                        
            #Term
            k = Z_grid[i]
            for h in range(K):
                if h !=k:
                    term = 0
                    for j in neighbors:
                        zj = Z_grid[j]
                        if zj != h:
                            term += Lambda[h,zj]
                        if zj !=k: 
                            term -= Lambda[k,zj]
                    term = max(-30, min(term, 30))
                
                term1 = np.exp(2*term)
                term2 = np.exp(term)
            
                dpd += term1 - 2*term2
            
    return dpd

# %%
''' Function to run the optimisation problem '''
''' --------------------------------------- '''

def pretrain_Lambda_est_dpd(coords_tilde, Y_tilde, Lambda_init, n_init, maxiter):
    start = time.time()
    Lambda_opt = None
    pseudo_ll_current = np.inf
    
    #Run the optimisation
    
    # Lambda_init = np.eye(K) / K + 0.1*np.ones((K,K)) # initial symmetric stochastic matrix
    Lambda = minimize(
        lambda Lambda_flat: discrete_fisher_divergence_extended(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        # method='L-BFGS-B',
        method='Powell',
        options={'disp': True, 'maxiter': maxiter}
    )

    Lambda_opt = Lambda.x.reshape(K, K)+Lambda.x.reshape(K, K).T  # K x K matrix
    pseudo_ll_opt = discrete_fisher_divergence_extended(Lambda_opt.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        # coeff_2 = np.random.uniform(0.01, 0.05) 
        # coeff_3 = np.random.uniform(0.5, 1)
        coeff_2 = 0.01
        coeff_3 = 0.5
        Lambda_init_non_sym = coeff_2 * np.ones((K_tilde, K_tilde)) + coeff_3 * np.eye(K_tilde)
        # Lambda_init_non_sym = np.random.normal(size=K*K)  # initial symmetric stochastic matrix, vector of length K^2
        Lambda_init_sym = Lambda_init_non_sym.reshape(K, K)+Lambda_init_non_sym.reshape(K, K).T  # K x K matrix
        Lambda = minimize(
            lambda Lambda_flat: discrete_fisher_divergence_extended(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
            Lambda_init_sym.flatten(),
            # method='L-BFGS-B',
            method='Powell',
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x.reshape(K, K)+Lambda.x.reshape(K, K).T   # symmetric K x K matrix
        pseudo_ll_current = discrete_fisher_divergence_extended(Lambda_current.flatten(),Y_tilde, K_tilde, N1_tilde, N2_tilde)
        if pseudo_ll_current<pseudo_ll_opt:
            Lambda_opt = Lambda_current    # K x K matrix
            pseudo_ll_opt = pseudo_ll_current
    # try:
    #     # Lambda_loaded = np.load(Lambda_name)
    #     pseudo_ll_loaded = discrete_fisher_divergence(Lambda_loaded.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
    #     if pseudo_ll_loaded<pseudo_ll_opt:
    #         Lambda_opt = Lambda_loaded    # K x K matrix
    #         pseudo_ll_opt = pseudo_ll_loaded
    # except:
    #     print("Comparing with loaded Lambda did not succeed, either no Lambda was found or sizes incorrect.")
    
    # np.save(Lambda_name,Lambda_opt)
    # print("Optimal Lambda stored.")

    return Lambda_opt


