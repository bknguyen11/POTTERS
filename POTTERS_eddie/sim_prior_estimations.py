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
                       psi_0_tilde_inv, K_tilde, D_tilde):  
    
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
    eta_k_tilde = np.zeros((K_tilde,D))
    kappa_k_tilde = np.zeros(K_tilde)
    nu_k_tilde = np.zeros(K_tilde)
    psi_k_tilde = np.zeros((K_tilde,D,D))
    beta_k_tilde= np.zeros(K_tilde)
    for k in range(K_tilde):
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
        
            zi = Z_grid[i]
            num_score = 0
            for j in neighbors:
                h = Z_grid[j]
                if zi != h:
                    num_score += Lambda[zi, h]
            
            #Check to debug
            # num_score_arr = np.zeros(N1_tilde*N2_tilde)           # store numerator scores
            # num_score_arr[i] = num_score
            #######
            
            # Denominator: loop over all possible labels k
            den_scores = np.zeros(K)
            for k in range(K):
                for j in neighbors:
                    h = Z_grid[j]
                    if k != h:
                        den_scores[k] += Lambda[k, h]
            
            #Check to debug
            # den_scores_arr = np.zeros((N,K))            
            # den_scores_max_arr = np.zeros(N)
            # den_scores_arr[i,:] = den_scores
            ######################
            # Convert to probabilities
            # prob = np.exp(num_score)/np.sum(np.exp(den_scores))

            # if prob <= 1e-12:
            #     print(f"Warning: probability too small at pixel {i}")
            #     break  # stop if warning
            
            # log_pl += np.log(prob)
            
            # log-sum-exp trick
            den_scores_max = np.max(den_scores)
            # den_scores_max_arr[i] = den_scores_max
            log_prob = num_score - (den_scores_max + np.log(np.sum(np.exp(den_scores - den_scores_max))))  
            
            log_pl += log_prob
            negative_log_pl = -log_pl
            
            #Check to debug
            # log_prob_arr = np.zeros(N)            
            # log_pl_arr = np.zeros(N)
            # log_prob_arr[i] = log_prob
            # log_pl_arr[i] = log_pl
            ##############################3

    # return negative_log_pl, num_score_arr, den_scores_arr, log_prob_arr, log_pl_arr, den_scores_max_arr
    return negative_log_pl
#---------------------------------------------------------------------------# 

# %%
''' The function to run the optimisation problem for Lambda matrix'''
'''--------------------------------------------------'''
def pretrain_Lambda_est(Y_tilde, N1_tilde, N2_tilde, K_tilde, Lambda_init, n_init = 10, maxiter = 100):
    # Y_tilde = Y_tilde.flatten().astype(np.int32)
    start = time.time()
    
    #Set the bounds 
    bounds = []
    for i in range(K_tilde):
        for j in range(K_tilde):
            if i == j:
                bounds.append((0, 0))       # diagonal cố định = 0
            else:
                bounds.append((-2, 1))    # off-diagonal vẫn có bound

    #Run the optimisation
    Lambda = minimize(
        lambda Lambda_flat: pseudolikelihood_modified(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        method='L-BFGS-B',
        # method='Powell',  #Powell doesn't support bounds
        bounds=bounds,   
        options={'disp': True, 'maxiter': maxiter}
    )

    Lambda_opt = Lambda.x.reshape(K_tilde, K_tilde)  # K x K matrix
    np.save("Lambda_opt.npy", Lambda_opt)
    pseudo_ll_opt = pseudolikelihood_modified(Lambda_opt.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
    print("pseudo_ll_opt:", pseudo_ll_opt)
    end = time.time()

    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')
    
    for ii in range(n_init):
        off_diag_coeff = np.random.uniform(-2, 1)
        Lambda_init_non_sym = off_diag_coeff * np.random.rand(K_tilde, K_tilde)
        np.fill_diagonal(Lambda_init_non_sym, 0)
        
        Lambda_init1 = Lambda_init_non_sym.reshape(K_tilde, K_tilde) 

        Lambda = minimize(
            lambda Lambda_flat: pseudolikelihood_modified(Lambda_flat, Y_tilde, K_tilde, N1_tilde, N2_tilde),
            Lambda_init1.flatten(),
            method='L-BFGS-B',
            # method='Powell',
            bounds=bounds,
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x.reshape(K_tilde, K_tilde)   # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood_modified(Lambda_current.flatten(), Y_tilde, K_tilde, N1_tilde, N2_tilde)
        print("pseudo_ll_current:", pseudo_ll_current)
        
        if pseudo_ll_current < pseudo_ll_opt:  
            Lambda_opt = Lambda_current    # K x K matrix
            pseudo_ll_opt = pseudo_ll_current
        print("pseudo_ll_opt", pseudo_ll_opt) 

    return Lambda_opt


# %% [markdown]
# # Estimate fixed Lambda

# %%
'''Define the Pseudolikelihood with fixed lambda'''
'''---------------------------------------------------------------------------'''
@njit
def pseudolikelihood_fixed_Lambda(lambda_val, Z_grid, K_tilde, N1_tilde, N2_tilde):
    log_pl = 0  # total log-pseudolikelihood
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde)   # ensure 1‑D

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K_tilde:   # Z[i]=K indicates that this pixel is not labelled
            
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
                        if Z_grid[int(j)]!=K_tilde: # Z[j]=K indicates that this pixel is not labelled
                            neighbors.append(j)
        
            zi = Z_grid[i]
            num_score = 0
            for j in neighbors:
                h = Z_grid[j]
                if zi != h:
                    num_score += lambda_val

            # Denominator: loop over all possible labels k
            den_scores = np.zeros(K_tilde)
            for k in range(K_tilde):
                for j in neighbors:
                    h = Z_grid[j]
                    if h != k:
                        den_scores[k] += lambda_val
            
            # log-sum-exp trick
            den_scores_max = np.max(den_scores)
            log_prob = num_score - (den_scores_max + np.log(np.sum(np.exp(den_scores - den_scores_max))))
            log_pl += log_prob
            neg_log_pl = - log_pl 
            
    return neg_log_pl
#---------------------------------------------------------------------------# 

# %%

def pretrain_Lambda_fixed_est(Y_tilde, K_tilde, N1_tilde, N2_tilde, n_init = 10, maxiter = 100):
    start = time.time()
    Lambda_opt = None
    pseudo_ll_opt = np.inf
    
    #Run the optimisation
    
    Lambda = minimize(
        lambda lambda_fixed: pseudolikelihood_fixed_Lambda(lambda_fixed[0], Y_tilde, K_tilde, N1_tilde, N2_tilde),
        x0 = [-0.9],
        # method='Powell',
        method='L-BFGS-B',
        bounds=[(-2, 1)],
        options={'disp': True, 'maxiter': maxiter} 
    )

    Lambda_opt = Lambda.x[0] # K x K matrix
    pseudo_ll_opt = pseudolikelihood_fixed_Lambda(Lambda_opt, Y_tilde, K, N1_tilde, N2_tilde)
    print('pseudo_ll_opt:', pseudo_ll_opt)
    
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        x_init_loop = np.random.uniform(-2, 1)

        Lambda = minimize(
            lambda lambda_fixed: pseudolikelihood_fixed_Lambda(lambda_fixed[0], Y_tilde, K_tilde, N1_tilde, N2_tilde),
            x0 = [x_init_loop],
            # method='Powell',
            method='L-BFGS-B',
            bounds=[(-2, 1)],
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x[0]  # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood_fixed_Lambda(Lambda_current, Y_tilde, K_tilde, N1_tilde, N2_tilde)
        print("current pseudo_ll:", pseudo_ll_current)
        
        if pseudo_ll_current < pseudo_ll_opt:
            Lambda_opt = Lambda_current    # K x K matrix
            pseudo_ll_opt = pseudo_ll_current
            print("updated pseudo_ll_opt", pseudo_ll_opt)
    # try:
    #     Lambda_loaded = np.load(Lambda_name)
    #     pseudo_ll_loaded = pseudolikelihood(Lambda_loaded.flatten(), Z_grid, K, N1_tilde, N2_tilde)
    #     if pseudo_ll_loaded < pseudo_ll_opt:
    #         Lambda_opt = Lambda_loaded    # K x K matrix
    #         pseudo_ll_opt = pseudo_ll_loaded
    # except:
    #     print("Comparing with loaded Lambda did not succeed, either no Lambda was found or sizes incorrect.")

    return Lambda_opt


