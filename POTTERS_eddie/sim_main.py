# %% [markdown]
# # This is the MAIN file where everything will be imported and ran. 
# ## Note that in this file, we run with **simulated data** as the pretraining and **simulated data** as the training data.

# %%
from pystac.client import Client
from odc.stac import load, configure_rio
import xarray as xr
# import rioxarray
import numpy as np
# import cartopy.crs as ccrs
from odc.algo import to_rgba
#%matplotlib inline
import matplotlib.pyplot as plt 

np.set_printoptions(threshold=50)

# %%
from plot_image import *

# %% [markdown]
# # 1. Pretraining 

# %% [markdown]
# ## Load the simulated data 

# %% [markdown]
# We load the simulated data here as pretraining and training data set

# %%
color_map = {
    0: 'blue',
    1: 'orange',
    2: 'green',
    3: 'red',
    4: 'purple',
    5: 'brown',
    6: 'pink',
    7: 'grey',
    8: 'black',
    9: 'cyan'
}

# %%
from sim_simulated_data import *

# %%
N1_tilde, N2_tilde = 100, 80
K_tilde, D_tilde = 7, 2
row_blocks = [10, 25, 45]  # total rows = N2 
col_blocks = [20, 45, 35]  # total columns = N1 
mean, sigma_coefficient = 3, 0.2

X_tilde, Y_tilde, coords_tilde = sim_data(N1_tilde, N2_tilde, K_tilde, D_tilde, row_blocks, col_blocks, mean, sigma_coefficient, color_map)


# %%
# def class_neighbor_count( Z_grid, K, N1_tilde, N2_tilde):   #Z_grid is the Y_tilde in simulation data
#     Z_grid = Z_grid.reshape(N1_tilde * N2_tilde)   
#     count_matrix = np.zeros((K,K)) 
    
#     for i in range(N1_tilde*N2_tilde):
#         if Z_grid[int(i)]!=K:   # Only consider labeled pixel. Z[i]=K indicates that this pixel is not labelled
            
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
#                         neighbors.append(j)
  
#             k = Z_grid[i]
#             for j in neighbors: 
#                 h = Z_grid[j] 
#                 count_matrix[k,h] += 1
                
#     count_matrix = count_matrix/2
#     return count_matrix

# count_matrix = class_neighbor_count(Y_tilde, K_tilde, N1_tilde, N2_tilde)
# print(count_matrix)
# # np.savetxt("count_matrix_sim.txt", count_matrix)

# %% [markdown]
# # Estimate the prior parameters from the processed pretraining data

# %%
from sim_prior_estimations import *

# %%
'''Define prior values for old clusters '''
''' ------------------------------ '''
K_prime = 1
K = K_tilde + K_prime
D = X_tilde.shape[1]
N_tilde = N1_tilde *N2_tilde
# '''alpha with no new clusters'''
# alpha = 1/K*np.ones(K) # prior value
'''alpha with new clusters'''
alpha = np.zeros(K)
for k in range(K):
    if k < K_tilde:
        alpha[k] = 0.8   #N_tilde = 8000
    else:
        alpha[k] = 0.1    #or 1 
''''''
zeta = 1e3
eta_0_tilde = 0*np.ones((K_tilde,D))
kappa_0_tilde = 1e-3*np.ones(K_tilde)    #should be small 
nu_0_tilde = (D+2)*np.ones(K_tilde)
psi_0_tilde = np.zeros((K_tilde,D,D))
for k in range(K_tilde):
    psi_0_tilde[k] = 50*np.eye(D) 
    
''' Define prior for new clusters '''
''' ------------------------------ '''
eta_0_prime = 0*np.ones((K_prime,D))
kappa_0 = 1e-3*np.ones(K_prime)   #should be small 
nu_0_prime = (D+2)*np.ones(K_prime)
psi_0_prime = np.zeros((K_prime,D,D))
for k in range(K_prime):
    psi_0_prime[k] = 50*np.eye(D)

# %%
''' Estimate the prior from pretraining data'''
target_variable_name = None 
eta_k_tilde, kappa_k_tilde, nu_k_tilde, psi_k_tilde, beta_k_tilde= pretrain_prior_est(X_tilde, Y_tilde,
                                                                                      zeta,
                                                                                      eta_0_tilde, 
                                                                                      kappa_0_tilde, 
                                                                                      nu_0_tilde, 
                                                                                      psi_0_tilde, K_tilde, D_tilde)


nu_k_tilde_prime = (zeta*nu_k_tilde + D + 1)/(zeta +1)
psi_k_tilde_prime = zeta/(zeta+1)*psi_k_tilde

# %% [markdown]
# ## Estimate Lambda (pseudolikelihood)

# %%
from sim_prior_estimations import *

# %%
# ''' -----------------------''' 
#''' Estimate Lambda with different initial points '''
#load_Lambda = False
#Lambda_name = 'Lambda_nonfixed_sim_data_newPotts.npy'

#if load_Lambda:
#    try:
#        Lambda = np.load(Lambda_name)
#    except:
#        print("No file with the specified name found.")

#else:
#    print('Recalcaulating Lambda!')
#    with open('notes_sim_data.txt', 'a') as f:
#        f.write('\n' + '='*60 + '\n')
#        f.write('NON-FIXED Lambda estimation with different starting points \n\n')
    
#        Lambda_init = -0.5*np.ones((K_tilde, K_tilde))   
#        np.fill_diagonal(Lambda_init, 0)

#        Lambda_est = pretrain_Lambda_est(Y_tilde, N1_tilde, N2_tilde, K_tilde, Lambda_init, n_init = 100, maxiter = 1000)

#        f.write("\n Done! Print NON-FIXED Lambda to check the optimal value now \n")
#        f.write(f" Optimal NON-FIXED Lambda:\n{Lambda_est}\n")

#print(Lambda_est)
#np.save("Lambda_non_fixed_sim_data.npy", Lambda_est)

# # %%
#''' Estimate the fixed Lambda '''
#load_Lambda = False
#Lambda_name = 'Lambda_fixed_sim_data_newPotts.npy'

#if load_Lambda:
#    try:
#        Lambda = np.load(Lambda_name)
#    except:
#        print("No file with the specified name found.")

#else:
#    print('Recalcaulating Lambda!')
#    with open('notes_sim_data.txt', 'a') as f:
#        f.write('\n' + '='*60 + '\n')
#        f.write('FIXED Lambda estimation with different starting points \n\n')
    
#        Lambda_fixed = pretrain_Lambda_fixed_est(Y_tilde, K_tilde, N1_tilde, N2_tilde, n_init = 100, maxiter = 1000)

#        f.write("\n Done! Print FIXED Lambda to check the optimal value now \n")
#        f.write(f" Optimal FIXED Lambda:\n{Lambda_est}\n")


# %%
#print(Lambda_fixed)
#np.save("Lambda_fixed_sim_data.npy", Lambda_fixed)


# %%
# ''' Combine Lambda '''
#K = K_tilde + K_prime
#Lambda = np.zeros((K,K))
#Lambda[:K_tilde, :K_tilde] = Lambda_est
#Lambda[:K_tilde, K_tilde:] = Lambda_fixed  #2nd block 
#Lambda[K_tilde:, :K_tilde] = Lambda_fixed  #3rd block
#Lambda[K_tilde:, K_tilde:] = Lambda_fixed  #4th block
#np.fill_diagonal(Lambda, 0)
#print(Lambda)

#np.save("Lambda_sim_data.npy", Lambda)


# %% [markdown]
# ## Non-Potts model

# %%
Lambda_test_no_Potts = 0 * np.eye(K)
np.fill_diagonal(Lambda_test_no_Potts, 0)

print(Lambda_test_no_Potts)

# %% [markdown]
# # 2. Training

# %% [markdown]
# ## 2.1. Generate a training data

# %%
N1, N2 = 500, 1000
D = D_tilde
# row_blocks = [200, 350, 450]   #=N2
col_blocks = [200, 200, 100]    #=N1
row_blocks = [450,350,200]
mean, sigma_coefficient = 3, 0.2

X, Y, coords = sim_data(N1, N2, K_tilde + 1, D, row_blocks, col_blocks, mean, sigma_coefficient, color_map)
N = N1 * N2

# %% [markdown]
# ## 2.2 Run the CAVI

# %%
# %run c_initialisation.ipynb 
from POTTERS_eddie.c_initialisation import *

# %%
# %run CAVI_alg_new_Potts.ipynb 
# %run CAVI_alg.ipynb 
from new_clusters_CAVI_alg import *

# %%
''' Run CAVI with different starting points '''    
with open('notes_sim_main.txt', 'a') as f:
    f.write('\n' + '='*60 + '\n')
    f.write('Running CAVI with random starting points each iteration\n\n')
       
    n_restarts = 100
    # np.random.seed(42)

    best_elbo = -np.inf
    a_best = c_best = m_best = b_best = v_best = C_best = None

    for restart in range(n_restarts):
        # Draw random parameters for this restart
        w = np.random.uniform(1,3)
        s = np.random.uniform(0.3, 0.5)
        noise = 5
        
        f.write(f"\nTesting [weight = {w}, s = {s}]\n")
        print(f"Testing [weight = {w}, s = {s}]")
            
        # Different starting point for each restart
        c_0 = c_initialisation(X, w, s, noise, K_tilde,K_prime, N, eta_k_tilde)

        # Run CAVI
        elbo, a_t, c_t, m_t, b_t, v_t, C_t = cavi_alg(X, c_0, alpha, 
                                                        beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, 
                                                        kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,
                                                        Lambda_test_no_Potts,
                                                        K_tilde, K_prime, D,N1, N2,
                                                        n_iterations=100, tol=1e-7, seed=None)
        print(elbo)
        f.write(f"  Final ELBO: {elbo:.2f}\n")
                                                
        # Save best results overall
        if elbo > best_elbo:
            best_elbo = elbo
            a_best, c_best, m_best = a_t, c_t, m_t
            b_best, v_best, C_best = b_t, v_t, C_t
            elbos_best = elbo
            best_weights_and_s = (w, s)
        f.write("  --> New best so far!\n")
            
        # Final summary
        f.write('\nSummary of best run:\n')
        f.write(f"  Best ELBO: {best_elbo:.2f}\n")
        f.write(f"  Best parameters: weight={best_weights_and_s[0]:.4f}, s={best_weights_and_s[1]:.4f}\n")
        f.write('='*60 + '\n\n')

np.save("c_best_sim_data_without_Lambda.npy", c_best)
np.save("m_best_sim_data_without_Lambda.npy", m_best)

# %%
cluster_assignment = np.argmax(c_best, axis = 1) 
print(np.where(cluster_assignment == 7))  #check if new clusters really exists 
