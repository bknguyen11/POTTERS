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
# # 1. Estimate prior parameters 

# %%
def pretrain_prior_est(X_tilde, Y_tilde, target_variable_name,
                       zeta,
                       eta_0_tilde, 
                       kappa_0_tilde, 
                       nu_0_tilde, 
                       psi_0_tilde):  

    X_Y_tilde = pd.DataFrame([])
    X_Y_tilde = pd.concat([X_tilde,Y_tilde],axis=1)
    X_Y_tilde = X_Y_tilde.dropna()
    
    D = np.shape(X_tilde)[1]
    
    classes = list(set(X_Y_tilde[target_variable_name]))
    K = len(classes)

    ''' Estimate \tilde{N_k} the number of observations in each clusters, class means (\tilde{x_bar}), S_k_tilde '''
    n_k_tilde = np.zeros(K)
    class_means = np.zeros((K,D))
    S_k_tilde = np.zeros((K,D,D))
    for k in range(K):
        layer_filtered = X_Y_tilde.loc[X_Y_tilde[target_variable_name]==classes[k]].drop(columns=[target_variable_name])
        n_k_tilde[k] = len(layer_filtered)
        class_means[k,:] = np.mean(layer_filtered,axis=0)
        S_k_tilde[k,:,:] = np.cov(np.array(layer_filtered), rowvar=False, ddof=0)  # rowvar=False: Treat columns as variables, ddof = 0: divide by (n)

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
        psi_k_tilde[k,:,:] = np.linalg.inv(np.linalg.inv(psi_0_tilde[k,:,:]) + n_k_tilde[k]*S_k_tilde[k,:,:] + 
                ((kappa_0_tilde[k] * n_k_tilde[k])/(kappa_0_tilde[k] + n_k_tilde[k]))*diff)
        beta_k_tilde[k] = (1/kappa_k_tilde[k] + 1/zeta)**(-1)
    
    return eta_k_tilde, kappa_k_tilde, nu_k_tilde, psi_k_tilde, beta_k_tilde
        

# %% [markdown]
# # 2. Estimate Lambda

# %% [markdown]
# ## 2.1. Using PSEUDOLIKELIHOOD ESTIMATION

# %%
# '''Original version of pseudolikelihood '''
# ''' ------------------------------------------- '''
# @njit
# def pseudolikelihood(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde):
#     Lambda = Lambda_flat.reshape(K, K)
#     log_pl = 0.0  # total log-pseudolikelihood

#     for i in range(N1_tilde*N2_tilde):
#         if Z_grid[int(i)]!=K:   # Z[i]=K indicates that this pixel is not labelled
            
#             # Determine local window bounds (for boundary handling)
#             l_x_min, l_x_max = 0, 3
#             l_y_min, l_y_max = 0, 3

#             if i < N1_tilde:
#                 l_y_min = 1  # bottom edge
#             elif i >= N1_tilde * (N2_tilde-1):
#                 l_y_max = 2  # top edge

#             if i % N1_tilde == 0:
#                 l_x_min = 1  # left edge
#             elif (i + 1) % N1_tilde == 0:
#                 l_x_max = 2  # right edge

#             # Collect neighbors of i
#             neighbors = []
#             for l_x in range(l_x_min, l_x_max):
#                 for l_y in range(l_y_min, l_y_max):
#                     if l_x != 1 or l_y != 1:  # exclude center (i itself)
#                         j = i + (-1 + l_x) + (-1 + l_y) * N1_tilde
#                         if Z_grid[int(j)]!=K: # Z[j]=K indicates that this pixel is not labelled
#                             neighbors.append(j)

#             # Compute score for assigning each possible label to i
#             scores = np.zeros(K)
#             zi = Z_grid[int(i)]
#             for k in range(K):
#                 for j in neighbors:
#                     h = Z_grid[int(j)] 
#                     if k!=h:
#                         scores[k] += Lambda[k, h]

#             # Convert scores to probabilities
#             exp_scores = np.exp(scores - np.max(scores))  # for numerical stability
#             # exp_scores = np.exp(scores)
#             prob = exp_scores[zi] / np.sum(exp_scores)
#             if prob <= 1e-12: 
#                 print("Warning: the probability is too small")
#             log_pl += np.log(prob)              
#     return -log_pl


# %%
'''Another version of pseudolikelihood (when Potts are defined differently)'''
#NOTE: New!!
'''---------------------------------------------------------------------------'''
@njit
def pseudolikelihood(Lambda_flat, rho, Z_grid, K_tilde, N1_tilde, N2_tilde):
    Lambda = Lambda_flat.reshape(K_tilde, K_tilde)
    log_pl = 0  # total log-pseudolikelihood
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde)   # ensure 1‑D

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K_tilde:   # Only consider labeled pixel. Z[i]=K indicates that this pixel is not labelled
            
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

            # Denominator: loop over all possible labels k
            den_scores = np.zeros(K_tilde)
            for k in range(K_tilde):
                for j in neighbors:
                    h = Z_grid[j]
                    if h != k:
                        den_scores[k] += Lambda[k, h]

            # Convert to probabilities
            # prob = np.exp(num_score)/np.sum(np.exp(den_scores))

            # if prob <= 1e-12:
            #     print(f"Warning: probability too small at pixel {i}")
            #     break  # stop if warning
            
            # log_pl += np.log(prob)
            
            # log-sum-exp trick
            den_scores_max = np.max(den_scores)
            log_prob = num_score - (den_scores_max + np.log(np.sum(np.exp(den_scores - den_scores_max))))
            log_pl += log_prob
    neg_log_pl = -log_pl + rho * np.dot(Lambda_flat, Lambda_flat)
    return neg_log_pl
#---------------------------------------------------------------------------# 

# %%
''' Estimate Lambda with Pseudolikelihood '''
def pretrain_Lambda_est(coords_tilde, Y_tilde, K_tilde, Lambda_init, target_variable_name, Lambda_name, lower_bound, upper_bound, rho, n_init = 10, maxiter = 100):
    
    classes = list(set(Y_tilde[target_variable_name]))
    
    class_to_index = {name: idx for idx, name in enumerate(classes)}  
    Z = np.array(Y_tilde[target_variable_name].map(class_to_index),dtype=np.int32)

    ''' Create a matrix of size N1_tilde x N2_tilde for fast calculation of neighbours, only needed if gaps in the Sentinel image exist '''
    coords_tilde = np.array(coords_tilde)
    N1_tilde, N2_tilde = coords_tilde.max(axis=0)

    if N1_tilde*N2_tilde > len(Z):
        print('Image not a perfect grid, creating Z_grid to estimate Lambda.')  #not perfect means some pixels are not labelled 
        Z_grid = K_tilde*np.ones(N1_tilde*N2_tilde,dtype=np.int32)

        Z_and_coords = np.zeros((len(Z),3))
        Z_and_coords[:,0] = coords_tilde[:,0]
        Z_and_coords[:,1] = coords_tilde[:,1]
        Z_and_coords[:,2] = Z
        Z_and_coords = Z_and_coords[Z_and_coords[:, 0].argsort(kind='mergesort')]
        Z_and_coords = Z_and_coords[Z_and_coords[:, 1].argsort(kind='mergesort')]
        l = 0
        for j in range(N2_tilde):
            for i in range(N1_tilde):
                if (i==Z_and_coords[l,0] and j==Z_and_coords[l,1]):
                    Z_grid[i+j*N2_tilde] = Z_and_coords[l,2]
                    l+=1
            
    elif N1_tilde*N2_tilde < len(Z):   
        print('Error, check Z_grid.')
        Z_grid = Z
    else:
        Z_grid = Z
    
    print('Preparation done, commencing the optimisation routine to estimate Lambda!')

    start = time.time()
    Lambda_opt = None
    # pseudo_ll_current = np.inf
    pseudo_ll_opt = np.inf

    #Set the bounds 
    bounds = []
    for i in range(K_tilde):
        for j in range(K_tilde):
            if i == j:
                bounds.append((0, 0))       # diagonal cố định = 0
            else:
                bounds.append((lower_bound, upper_bound))    # off-diagonal vẫn có bound
    
    #Run the optimisation
    
    Lambda = minimize(
        lambda Lambda_flat: pseudolikelihood(Lambda_flat, rho, Z_grid, K_tilde, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        method='L-BFGS-B',
        bounds = bounds,
        options={'disp': True, 'maxiter': maxiter} 
    )

    Lambda_opt = Lambda.x.reshape(K_tilde, K_tilde)  # K x K matrix
    pseudo_ll_opt = pseudolikelihood(Lambda_opt.flatten(),rho, Z_grid, K_tilde, N1_tilde, N2_tilde)
    print('pseudo_ll_opt:', pseudo_ll_opt)
    
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        off_diag_coeff = np.random.choice(np.arange(0.03, 0.09, 0.01))
        diag_coeff = 0
        Lambda_init_non_sym = off_diag_coeff*np.random.rand(K_tilde,K_tilde)
        np.fill_diagonal(Lambda_init_non_sym, diag_coeff*np.random.rand(K_tilde))
        
        Lambda_init_sym = Lambda_init_non_sym.reshape(K_tilde, K_tilde) # K x K matrix
        Lambda = minimize(
            lambda Lambda_flat: pseudolikelihood(Lambda_flat, rho, Z_grid, K_tilde, N1_tilde, N2_tilde),
            Lambda_init_sym.flatten(),
            method='L-BFGS-B',
            bounds = bounds,
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x.reshape(K_tilde, K_tilde)  # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood(Lambda_current.flatten(), rho, Z_grid, K_tilde, N1_tilde, N2_tilde)
        print("pseudo_ll_current:", pseudo_ll_current)
        print(Lambda_init_sym)
        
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
    
    np.save(Lambda_name,Lambda_opt)
    print("Optimal Lambda stored.")

    return Lambda_opt

# %% [markdown]
# # 3. Estimate fixed Lambda

# %%
'''Define the Pseudolikelihood with fix lambda'''
'''---------------------------------------------------------------------------'''
@njit
def pseudolikelihood_fixed_Lambda(lambda_val, rho, Z_grid, K_tilde, N1_tilde, N2_tilde):
    log_pl = 0  # total log-pseudolikelihood
    Z_grid = Z_grid.reshape(N1_tilde * N2_tilde)   # ensure 1‑D

    for i in range(N1_tilde*N2_tilde):
        if Z_grid[int(i)]!=K_tilde:   # Only consider labeled pixel. Z[i]=K indicates that this pixel is not labelled
            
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
                    num_score += lambda_val

            # Denominator: loop over all possible labels k
            den_scores = np.zeros(K_tilde)
            for k in range(K_tilde):
                for j in neighbors:
                    h = Z_grid[j]
                    if h != k:
                        den_scores[k] += lambda_val

            # Convert to probabilities
            # prob = np.exp(num_score)/np.sum(np.exp(den_scores))

            # if prob <= 1e-12:
            #     print(f"Warning: probability too small at pixel {i}")
            #     break  # stop if warning
            
            # log_pl += np.log(prob)
            
            # log-sum-exp trick
            den_scores_max = np.max(den_scores)
            log_prob = num_score - (den_scores_max + np.log(np.sum(np.exp(den_scores - den_scores_max))))
            log_pl += log_prob
            
            #adding a regularisation term 
    neg_log_pl = -log_pl + rho * lambda_val * lambda_val
            
    return neg_log_pl  
#---------------------------------------------------------------------------# 

# %%
def pretrain_Lambda_fixed_est(coords_tilde, Y_tilde, K_tilde, target_variable_name, Lambda_name, lower_bound, upper_bound, rho, n_init = 10, maxiter = 100):
    
    classes = list(set(Y_tilde[target_variable_name]))
    
    class_to_index = {name: idx for idx, name in enumerate(classes)}  
    Z = np.array(Y_tilde[target_variable_name].map(class_to_index),dtype=np.int32)

    ''' Create a matrix of size N1_tilde x N2_tilde for fast calculation of neighbours, only needed if gaps in the Sentinel image exist '''
    coords_tilde = np.array(coords_tilde)
    N1_tilde, N2_tilde = coords_tilde.max(axis=0)

    if N1_tilde*N2_tilde > len(Z):
        print('Image not a perfect grid, creating Z_grid to estimate Lambda.')  #not perfect means some pixels are not labelled 
        Z_grid = K_tilde*np.ones(N1_tilde*N2_tilde,dtype=np.int32)

        Z_and_coords = np.zeros((len(Z),3))
        Z_and_coords[:,0] = coords_tilde[:,0]
        Z_and_coords[:,1] = coords_tilde[:,1]
        Z_and_coords[:,2] = Z
        Z_and_coords = Z_and_coords[Z_and_coords[:, 0].argsort(kind='mergesort')]
        Z_and_coords = Z_and_coords[Z_and_coords[:, 1].argsort(kind='mergesort')]
        l = 0
        for j in range(N2_tilde):
            for i in range(N1_tilde):
                if (i==Z_and_coords[l,0] and j==Z_and_coords[l,1]):
                    Z_grid[i+j*N2_tilde] = Z_and_coords[l,2]
                    l+=1
            
    elif N1_tilde*N2_tilde < len(Z):   
        print('Error, check Z_grid.')
        Z_grid = Z
    else:
        Z_grid = Z
    
    print('Preparation done, commencing the optimisation routine to estimate Lambda!')

    start = time.time()
    Lambda_opt = None
    # pseudo_ll_current = np.inf
    pseudo_ll_opt = np.inf
    
    #Run the optimisation
    
    Lambda = minimize(
        lambda lambda_fixed: pseudolikelihood_fixed_Lambda(lambda_fixed[0], rho, Z_grid, K_tilde, N1_tilde, N2_tilde),
        x0 = [-0.00001],
        method='L-BFGS-B',
        bounds = [(lower_bound, upper_bound)],
        # method='Nelder-Mead',
        options={'disp': True, 'maxiter': maxiter} 
    )

    Lambda_opt = Lambda.x[0] # K x K matrix
    pseudo_ll_opt = pseudolikelihood_fixed_Lambda(Lambda_opt, rho, Z_grid, K_tilde, N1_tilde, N2_tilde)
    print('pseudo_ll_opt:', pseudo_ll_opt)
    
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        x_init_loop = np.random.uniform(3, 9)
        
        Lambda = minimize(
            lambda lambda_fixed: pseudolikelihood_fixed_Lambda(lambda_fixed[0], rho, Z_grid, K_tilde, N1_tilde, N2_tilde),
            x0 = [x_init_loop],
            method='L-BFGS-B',
            bounds = [(lower_bound, upper_bound)],
            # method='Nelder-Mead',
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x[0]  # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood_fixed_Lambda(Lambda_current, rho, Z_grid, K_tilde, N1_tilde, N2_tilde)
        print("pseudo_ll_current:", pseudo_ll_current)
        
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
    
    np.save(Lambda_name,Lambda_opt)
    print("Optimal Lambda stored.")

    return Lambda_opt


