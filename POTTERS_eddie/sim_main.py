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

# %%
from plot_image.ipynb import *

# %% [markdown]
# # 1. Pretraining 

# %% [markdown]
# ## Load the simulated data 

# %% [markdown]
# We load the simulated data here as pretraining and training data set

# %%
from sim_simulated_data.ipynb import *

# %%
N1_tilde, N2_tilde = 100, 80
K_tilde, D_tilde = 7, 2
row_blocks = [10, 25, 45]  # total rows = N2 
col_blocks = [20, 45, 35]  # total columns = N1 
mean, sigma_coefficient = 3, 4

X_sim_pretrain, labels_pretrain, coords_tilde = sim_data(N1_tilde, N2_tilde, K_tilde, D_tilde, row_blocks, col_blocks, mean, sigma_coefficient)


# %% [markdown]
# ## Estimate the prior parameters from the processed pretraining data

# %%
from sim_prior_estimations.ipynb import *

# %%
'''Define prior values'''
K = K_tilde
D = 2
alpha = 1/K*np.ones(K) # prior value
zeta = 1e2
eta_0_tilde = 0.5*np.ones((K,D))
kappa_0_tilde = 1e-3*np.ones(K)
nu_0_tilde = (D+1)*np.ones(K)
psi_0_tilde = np.zeros((K,D,D))
for k in range(K):
    for d in range(D):
        psi_0_tilde[k,d,d]=1

# %%
''' Estimate the prior from pretraining data'''
target_variable_name = None 
eta_k_tilde, kappa_k_tilde, nu_k_tilde, psi_k_tilde, beta_k_tilde= pretrain_prior_est(X_sim_pretrain, labels_pretrain,
                                                                                      zeta,
                                                                                      eta_0_tilde, 
                                                                                      kappa_0_tilde, 
                                                                                      nu_0_tilde, 
                                                                                      psi_0_tilde)
# print('\neta_k_tilde =\n', np.array2string(np.round(eta_k_tilde, 2), suppress_small=True))
# print('\nkappa_k_tilde = ', kappa_k_tilde)
# print('\nbeta_k_tilde = ', beta_k_tilde)
# print('\nnu_k_tilde = ', nu_k_tilde)
# print('\psi_k_tilde = \n', np.array2string(psi_k_tilde, suppress_small=True))


nu_k_tilde_prime = (zeta*nu_k_tilde + D + 1)/(zeta +1)
psi_k_tilde_prime = zeta/(zeta+1)*psi_k_tilde

# %% [markdown]
# ## Estimate Lambda (pseudolikelihood)

# %% [markdown]
# This is code that Torben wrote to obtain a "reasonable" starting point for the Lambda optimization, that checks if two clusters share a border to determine a good `lambda_init`. Different choices can be made (see the different ways to define `B[k,h]` in hte second loop) and it can be added to our exploration of a good Lambda estimate.

# %%
# Lambda_init = np.ones((K,K))
# B = np.zeros((K,K))
# N_K = np.zeros(K)

# Z = labels_pretrain.flatten()
# N_pretrain = X_sim_pretrain.shape[0]

# for i in range(N_pretrain):
#     l_x_min, l_x_max = 0, 3
#     l_y_min, l_y_max = 0, 3
#     if i < N2_tilde:
#         l_y_min = 1  # top edge
#     elif i >= (N1_tilde - 1) * N2_tilde:
#         l_y_max = 2  # bottom edge
#     if i % N2_tilde == 0:
#         l_x_min = 1  # left edge
#     elif (i + 1) % N2_tilde == 0:
#         l_x_max = 2  # right edge
#     for l_x in range(l_x_min, l_x_max):
#         for l_y in range(l_y_min, l_y_max):
#             if l_x != 1 or l_y != 1:
#                 j = int(i + (-1 + l_x) + (-1 + l_y) * N2_tilde)
#                 k = Z[i]
#                 h = Z[j]
#                 B[k,h] += 1
#                 N_K[k] += 1

# for k in range(K):
#     for h in range(K):
#         B[k,h] = B[k,h]/np.sqrt(N_K[k]*N_K[h])
#         # B[k,h] = B[k,h]/(N_K[k]*N_K[h])
#         # B[k,h] = B[k,h]/N_K[k]
# for k in range(K):
#     for h in range(K):
#         Lambda_init[k,h] = B[k,h] - np.mean(B[:,h])

# print(Lambda_init)

# %%
''' -----------------------''' 
''' Estimate Lambda with different initial points '''

# coeff_1 = np.random.choice(np.arange(0.01, 0.05, 0.01))
# coeff_2 = np.random.choice(np.arange(0.1,0.5, 0.1))
# Lambda_init = coeff_1 + coeff_2*np.random.rand(K,K)  # small offset to avoid zeros and overflow. The Lambda difference is very small. 

Lambda_init = 0.5*np.ones((K, K))   
np.fill_diagonal(Lambda_init, 0)

coeff_1 = np.random.choice(np.arange(0.1, 0.5, 0.1))
coeff_2 = np.random.choice(np.arange(0.1, 0.5, 0.1))
Lambda_init_non_sym = coeff_1 + coeff_2*np.random.rand(K,K)  # small offset to avoid zeros and overflow. The Lambda difference is very small. 
np.fill_diagonal(Lambda_init_non_sym, 0)


Lambda = pretrain_Lambda_est(coords_tilde, labels_pretrain, Lambda_init, Lambda_init_non_sym, target_variable_name, n_init = 100, maxiter = 100)


# %%
np.savetxt("Lambda_newPotts_100inits.txt", Lambda)

# %% [markdown]
# ## Non-Potts model

# %%
Lambda_no_Potts = np.zeros((K_tilde, K_tilde))

# %% [markdown]
# ## Estimate Lambda (DFD)

# %%
from sim_prior_estimations.ipynb import *

# %%
''' -----------------------''' 
''' Estimate Lambda with different initial points '''

# coeff_1 = np.random.choice(np.arange(1, 5, 1))
# coeff_2 = np.random.choice(np.arange(1,5, 1))
# Lambda_init = coeff_1 + coeff_2*np.random.rand(K,K)  # small offset to avoid zeros and overflow. The Lambda difference is very small. 

# Lambda_init = 0.1*np.ones((K, K))   
# np.fill_diagonal(Lambda_init, 0)

# Lambda = pretrain_Lambda_est_dpd(coords_tilde, labels_pretrain, Lambda_init, n_init = 1, maxiter = 100)
# #print the objective function
# print(Lambda)

# %%
# print(Lambda)

# %%
# print(np.array2string(Lambda, precision=3, suppress_small=True))

# %% [markdown]
# ## Training
# 
# Generate another simulated data as the training data 

# %%
N1, N2 = 500, 1000
K, D = K_tilde, D_tilde
row_blocks = [200, 350, 450]   #=N2
col_blocks = [100, 200, 200]   #=N1
mean, sigma_coefficient = 3, 4

X, Y, coords = sim_data(N1, N2, K, D, row_blocks, col_blocks, mean, sigma_coefficient)

# %% [markdown]
# Estimate the prior for c

# %%
from c_initialisation.ipynb import *

# %% [markdown]
# Run the CAVI algorithm

# %%
from CAVI_alg.ipynb import *

# %%
''' Run CAVI with different starting points '''    
n_restarts = 1
np.random.seed(42)
N = N1 * N2

best_elbo = -np.inf
a_best = c_best = m_best = b_best = v_best = C_best = elbos_best = None

for restart in range(n_restarts):
    # Draw random parameters for this restart
    w1 = 1        # weight_distance
    w2 = np.random.uniform(1,3)       # weight_noise
    s = np.random.uniform(0.3, 0.5)
    
    # Different starting point for each restart
    N = N1 * N2
    c_0 = c_initialisation(X, w1, w2, K, K_tilde,N, eta_k_tilde, s)

    # Run CAVI
    elbo, a_t, c_t, m_t, b_t, v_t, C_t = cavi_alg(
        X, c_0,
        alpha,
        beta_k_tilde, eta_k_tilde, nu_k_tilde_prime, psi_k_tilde_prime, Lambda_no_Potts,
        n_iterations=100, tol=1e-4, seed=None
    )
    # Save best results overall
    if elbo > best_elbo:
        best_elbo = elbo
        a_best, c_best, m_best = a_t, c_t, m_t
        b_best, v_best, C_best = b_t, v_t, C_t
        elbos_best = elbo
        best_weights_and_s = (w1, w2, s)

# %% [markdown]
# Plot the result

# %%
from plot_image.ipynb import *

# %%
def plot_map(X, c_t, N1, N2):
    cluster_assignments = np.argmax(c_t, axis=1)
    # cluster_assignments_matrix = cluster_assignments.reshape(N1, N2)
    cluster_assignments_matrix = cluster_assignments.reshape(N2, N1)
    cluster_probs = np.max(c_t, axis=1)
    # cluster_probs_matrix = cluster_probs.reshape(N1, N2)
    cluster_probs_matrix = cluster_probs.reshape(N2, N1)

    n_clusters = c_t.shape[1]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))  # 1 row, 3 columns  # 20 height, 6 width

    #Plot the original data 
    # im0 = axes[0].imshow(X[:,0].reshape((N1,N2)))
    im0 = axes[0].imshow(X[:,0].reshape((N2,N1)))
    # cbar = axes[0].figure.colorbar(im0, ax=axes)
    axes[0].set_title('Original Data')
    axes[0].axis('off')
    fig.colorbar(im0, ax=axes[0], shrink=0.8)
    
    # Plot the cluster assignment map
    # im1 = axes[1].imshow(cluster_assignments_matrix, cmap='tab10')
    # axes[1].set_title('Clustered Map')
    # axes[1].axis('off')
    # # fig.colorbar(im1, ax=axes[1], shrink=0.8)

    # Discrete colormap for clusters
    cmap = plt.get_cmap('tab10', n_clusters)
    norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5, 1), n_clusters)
    im1 = axes[1].imshow(cluster_assignments_matrix, cmap=cmap, norm=norm)
    axes[1].set_title('Clustered Map')
    axes[1].axis('off')
    cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.8, ticks=np.arange(n_clusters))
    cbar1.ax.set_yticklabels([str(i) for i in range(n_clusters)])

    im2 = axes[2].imshow(cluster_probs_matrix, cmap='viridis')
    axes[2].set_title('Probability Map')
    axes[2].axis('off')
    fig.colorbar(im2, ax=axes[2], shrink=0.8)

    plt.tight_layout()
    plt.show()

# %%
plot_map(X, c_best, N1, N2)

# %%
w1 = 1
w2 = 5
s = 0.5
c_0 = c_initialisation(X, w1, w2, K, K_tilde, eta_k_tilde, s)
plot_map(X, c_0, N1,N2)

# %%
plot_scatter(X, c_best, eta_k_tilde)

# %%
''' Initialisation for variational parameters '''
Lambda_est = np.eye(K_tilde) * 0.3
weight_2 = [1,5,10]
best_elbo = -np.inf
for w in weight_2:
    c_0 = c_initialisation(X, 10, w, s, K, K_tilde, N, eta_k_tilde)
    print(f"The loop when [c = {w}]")
    elbo, a_t, c_t, m_t, b_t, v_t, C_t, elbos = cavi_alg(X, c_0, alpha, 
                                              beta_k_tilde, eta_k_tilde,nu_k_tilde, psi_k_tilde, Lambda_est,
                                              n_iterations=51, n_restarts=1, tol=1e-6, seed=None)
    if elbo > best_elbo:
        best_elbo = elbo
        a_best, c_best, m_best, b_best, v_best, C_best, elbos_best = a_t, c_t, m_t, b_t, v_t, C_t, elbos

# %%
from datetime import datetime
print(datetime.now().time())

import os
os.system('say "done"')


