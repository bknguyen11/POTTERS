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
'''Another version of pseudolikelihood (when Potts are defined differently)'''
#NOTE: New!!
'''---------------------------------------------------------------------------'''
@njit
def pseudolikelihood(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde):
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

            # Denominator: loop over all possible labels k
            den_scores = np.zeros(K)
            for k in range(K):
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
            
    return -log_pl  
#---------------------------------------------------------------------------# 

# %%

def pretrain_Lambda_est(coords_tilde, Y_tilde, K, Lambda_init, target_variable_name, Lambda_name,  n_init = 10, maxiter = 100):
    
    classes = list(set(Y_tilde[target_variable_name]))
    
    class_to_index = {name: idx for idx, name in enumerate(classes)}  
    Z = np.array(Y_tilde[target_variable_name].map(class_to_index),dtype=np.int32)

    ''' Create a matrix of size N1_tilde x N2_tilde for fast calculation of neighbours, only needed if gaps in the Sentinel image exist '''
    coords_tilde = np.array(coords_tilde)
    N1_tilde, N2_tilde = coords_tilde.max(axis=0)

    if N1_tilde*N2_tilde > len(Z):
        print('Image not a perfect grid, creating Z_grid to estimate Lambda.')  #not perfect means some pixels are not labelled 
        Z_grid = K*np.ones(N1_tilde*N2_tilde,dtype=np.int32)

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
    bounds = []
    for i in range(K):
        for j in range(K):
            if i == j:
                bounds.append((0, 0))       
            else:
                bounds.append((-2, 1)) 
                
    Lambda_opt = None
    pseudo_ll_opt = np.inf
    
    #Run the optimisation
    
    Lambda = minimize(
        lambda Lambda_flat: pseudolikelihood(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        method='L-BFGS-B',
        bounds = bounds,
        # method='Nelder-Mead',
        options={'disp': True, 'maxiter': maxiter} 
    )

    Lambda_opt = Lambda.x.reshape(K, K)  # K x K matrix
    pseudo_ll_opt = pseudolikelihood(Lambda_opt.flatten(), Z_grid, K, N1_tilde, N2_tilde)
    print('pseudo_ll_opt:', pseudo_ll_opt)
    
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        off_diag_coeff = np.random.choice(np.arange(0.03, 0.09, 0.01))
        diag_coeff = 0
        Lambda_init_non_sym = off_diag_coeff*np.random.rand(K,K)
        np.fill_diagonal(Lambda_init_non_sym, diag_coeff*np.random.rand(K))
        
        Lambda_init_sym = Lambda_init_non_sym.reshape(K, K) # K x K matrix
        Lambda = minimize(
            lambda Lambda_flat: pseudolikelihood(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde),
            Lambda_init_sym.flatten(),
            method='L-BFGS-B',
            # method='Nelder-Mead',
            bounds = bounds,
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x.reshape(K, K)  # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood(Lambda_current.flatten(), Z_grid, K, N1_tilde, N2_tilde)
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
# ## 2.2. Using DPD 

# %%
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
def pretrain_Lambda_est_dpd(coords_tilde, Y_tilde, Lambda_init, target_variable_name, Lambda_name, n_init = 10, maxiter = 10):
    
    classes = list(set(Y_tilde[target_variable_name]))
    K = len(classes)
    
    class_to_index = {name: idx for idx, name in enumerate(classes)}  
    Z = np.array(Y_tilde[target_variable_name].map(class_to_index),dtype=np.int32)

    ''' Create a matrix of size N1_tilde x N2_tilde for fast calculation of neighbours, only needed if gaps in the Sentinel image exist '''
    coords_tilde = np.array(coords_tilde)
    # N1_tilde, N2_tilde = coords_tilde.max(axis=0)
    N1_tilde = int(coords_tilde[:,0].max()) + 1
    N2_tilde = int(coords_tilde[:,1].max()) + 1


    if N1_tilde*N2_tilde > len(Z):
        print('Image not a perfect grid, creating Z_grid to estimate Lambda.')  #not perfect means some pixels are not labelled 
        Z_grid = K*np.ones(N1_tilde*N2_tilde,dtype=np.int32)
        #create a matrix with coords and labels 
        Z_and_coords = np.zeros((len(Z),3))
        Z_and_coords[:,0] = coords_tilde[:,0]
        Z_and_coords[:,1] = coords_tilde[:,1]
        Z_and_coords[:,2] = Z
        Z_and_coords = Z_and_coords[Z_and_coords[:, 0].argsort(kind='mergesort')]
        Z_and_coords = Z_and_coords[Z_and_coords[:, 1].argsort(kind='mergesort')]
        #loop over the grid and fill in the observed labels and only keep the labels of observed pixels
        l = 0
        for j in range(N2_tilde):
            for i in range(N1_tilde):
                if (i==Z_and_coords[l,0] and j==Z_and_coords[l,1]):
                    Z_grid[i+j*N1_tilde] = Z_and_coords[l,2]              #Z_grid is 1D array of length N1_tilde * N2_tilde
                    l+=1
            
    elif N1_tilde*N2_tilde < len(Z):   
        print('Error, check Z_grid.')
        Z_grid = Z
    else:
        Z_grid = Z

    print('Preparation done, commencing the optimisation routine to estimate Lambda!')
    start = time.time()
    Lambda_opt = None
    pseudo_ll_current = np.inf
    
    #Run the optimisation
    
    # Lambda_init = np.eye(K) / K + 0.1*np.ones((K,K)) # initial symmetric stochastic matrix
    Lambda = minimize(
        lambda Lambda_flat: discrete_fisher_divergence(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde),
        Lambda_init.flatten(),
        method='L-BFGS-B',
        # method='Nelder-Mead',
        options={'disp': True, 'maxiter': maxiter}
    )

    Lambda_opt = Lambda.x.reshape(K, K)+Lambda.x.reshape(K, K).T  # K x K matrix
    pseudo_ll_opt = discrete_fisher_divergence(Lambda_opt.flatten(), Z_grid, K, N1_tilde, N2_tilde)
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        coeff_2 = np.random.uniform(0.01, 0.05) 
        coeff_3 = np.random.uniform(0.5, 1)
        Lambda_init_non_sym = coeff_2 * np.ones((K_tilde, K_tilde)) + coeff_3 * np.eye(K_tilde)
        # Lambda_init_non_sym = np.random.normal(size=K*K)  # initial symmetric stochastic matrix, vector of length K^2
        Lambda_init_sym = Lambda_init_non_sym.reshape(K, K)+Lambda_init_non_sym.reshape(K, K).T  # K x K matrix
        Lambda = minimize(
            lambda Lambda_flat: discrete_fisher_divergence(Lambda_flat, Z_grid, K, N1_tilde, N2_tilde),
            Lambda_init_sym.flatten(),
            method='L-BFGS-B',
            # method='Nelder-Mead',
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x.reshape(K, K)+Lambda.x.reshape(K, K).T   # symmetric K x K matrix
        pseudo_ll_current = discrete_fisher_divergence(Lambda_current.flatten(), Z_grid, K, N1_tilde, N2_tilde)
        if pseudo_ll_current<pseudo_ll_opt:
            Lambda_opt = Lambda_current    # K x K matrix
            pseudo_ll_opt = pseudo_ll_current
    try:
        Lambda_loaded = np.load(Lambda_name)
        pseudo_ll_loaded = discrete_fisher_divergence(Lambda_loaded.flatten(), Z_grid, K, N1_tilde, N2_tilde)
        if pseudo_ll_loaded<pseudo_ll_opt:
            Lambda_opt = Lambda_loaded    # K x K matrix
            pseudo_ll_opt = pseudo_ll_loaded
    except:
        print("Comparing with loaded Lambda did not succeed, either no Lambda was found or sizes incorrect.")
    
    np.save(Lambda_name,Lambda_opt)
    print("Optimal Lambda stored.")

    return Lambda_opt

# %% [markdown]
# # 3. Estimate fixed Lambda

# %%
'''Define the Pseudolikelihood with fixed lambda'''
'''---------------------------------------------------------------------------'''
@njit
def pseudolikelihood_fixed_Lambda(lambda_val, Z_grid, K_tilde, N1_tilde, N2_tilde):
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
            log_prob = num_score - (den_scores_max + np.log(np.sum(np.exp(den_scores - den_scores_max)) + 1e-12))
            log_pl += log_prob
            
    return -log_pl  
#---------------------------------------------------------------------------# 

# %%
def pretrain_Lambda_fixed_est(coords_tilde, Y_tilde, K_tilde, target_variable_name, Lambda_name,  n_init = 10, maxiter = 100):
    
    classes = list(set(Y_tilde[target_variable_name]))
    
    class_to_index = {name: idx for idx, name in enumerate(classes)}  
    Z = np.array(Y_tilde[target_variable_name].map(class_to_index),dtype=np.int32)

    ''' Create a matrix of size N1_tilde x N2_tilde for fast calculation of neighbours, only needed if gaps in the Sentinel image exist '''
    coords_tilde = np.array(coords_tilde)
    N1_tilde, N2_tilde = coords_tilde.max(axis=0)

    if N1_tilde*N2_tilde > len(Z):
        print('Image not a perfect grid, creating Z_grid to estimate Lambda.')  #not perfect means some pixels are not labelled 
        Z_grid = K*np.ones(N1_tilde*N2_tilde,dtype=np.int32)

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
        lambda lambda_fixed: pseudolikelihood_fixed_Lambda(lambda_fixed[0], Z_grid, K_tilde, N1_tilde, N2_tilde),
        x0 = [0.05],
        method='L-BFGS-B',
        # method='Nelder-Mead',
        bounds=[(-2, 1)],
        options={'disp': True, 'maxiter': maxiter} 
    )

    Lambda_opt = Lambda.x[0] # K x K matrix
    pseudo_ll_opt = pseudolikelihood_fixed_Lambda(Lambda_opt, Z_grid, K, N1_tilde, N2_tilde)
    print('pseudo_ll_opt:', pseudo_ll_opt)
    
    end = time.time()
    time.sleep(1)
    print('\n\nFirst iteration done! Estimated time for all iterations: ' + str(round((end-start)*n_init/60,2)) + ' minutes.')

    for i in range(n_init):
        x_init_loop = np.random.uniform(3, 9)
        
        Lambda = minimize(
            lambda lambda_fixed: pseudolikelihood_fixed_Lambda(lambda_fixed[0], Z_grid, K_tilde, N1_tilde, N2_tilde),
            x0 = [x_init_loop],
            method='L-BFGS-B',
            # method='Nelder-Mead',
            bounds=[(-2, 1)],
            options={'disp': False, 'maxiter': maxiter}
        )

        Lambda_current = Lambda.x[0]  # symmetric K x K matrix
        pseudo_ll_current = pseudolikelihood_fixed_Lambda(Lambda_current, Z_grid, K_tilde, N1_tilde, N2_tilde)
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


