# %% [markdown]
# # This is the MAIN file where everything will be imported and ran. 
# ## Note that in this file, we run with **Glensaugh** as the pretraining and **Glensaugh** as the training data.

# %%
from pystac.client import Client
from odc.stac import load, configure_rio
import xarray as xr
import rioxarray
import numpy as np
import cartopy.crs as ccrs
from odc.algo import to_rgba
import matplotlib.pyplot as plt 
import matplotlib.patches as mpatches
from scipy.optimize import minimize
from numba import njit
import os
import random 

np.set_printoptions(precision=4, suppress=True)  #Set correct to 4 decimals
np.set_printoptions(threshold=20) #show 20 elements of a vector

# %% [markdown]
# ## Initialisation of global parameters for Sentinel imagery
# 
# Specify the Sentinel bands to be used and the time frames of interest (used for both pretraining and test images).

# %%
stac_client = Client.open("https://earth-search.aws.element84.com/v1")
collection = 'sentinel-2-c1-l2a'
filters = {"eo:cloud_cover":{"lt":50}}

''' Specifiy the names of the Sentinel bands to be used, the last one needs to be "scl" which is only used to filter out clouds, it is not used for classification. '''
selected_bands = ["red", "green", "blue", "nir", "swir22", "swir16", "scl"] 

# %% [markdown]
# ## Pretraining 
# 
# Specify the boundaries of the pretraining domain, and the source file for the labelled data set, as well as the name of its target variable.

# %%
''' Specifiy the boundaries of a domain of interest for which labelled data is available. '''
bbox_pretrain = [-2.46, 55.28, -2.32, 55.347] #England  #left, bottom, right, top
# bbox_pretrain = [-2.49, 55.27, -2.30, 55.357] #make it bigger 

''' Specifiy the time frames of interest. '''
pretrain_months = ['2019-09-01/2019-11-30', '2020-03-01/2020-05-31']
# pretrain_months = ['2023-03-01/2023-05-31', '2023-09-01/2023-11-30']

''' Specify the name of the file containing the (pre)training data, needs to fall into the bbox defined above. '''
label_file_name_pretrain = "Living_England_test_map.geojson"

''' Specifiy the name of the target variable in the data, which contains the classes in the file specified above. '''
target_variable_name = 'A_pred'

# %% [markdown]
# Run the Pretraining files and preprocess the sentinel images

# %%
from pretrain_image_processing import *

# %%
# class_color_dict_Glensaugh = {
#     'Native pine woodlands': '#1b9e77',      # deep green
#     'Upland acid grassland': '#d95f02',      # burnt orange
#     'Upland heathland': '#7570b3',           # muted purple
#     'Eutrophic standing waters': '#1f78b4',  # teal
#     'Aquatic marginal vegetation': '#fc8d62',# coral orange
#     'Other coniferous woodland': '#8da0cb',  # soft blue-purple
#     'Upland birchwoods': '#e78ac3',          # pink
#     'Bracken': '#a6d854',                    # light green
#     'Inland Rock Outcrop and Scree Habitats': '#ffd92f', # bright yellow
#     'Willow scrub': '#e5c494',               # beige
#     'Other woodland; mixed': '#b3b3b3',      # gray
#     'Wet woodland': '#66c2a5',               # teal (same tone as water)
#     'Blanket Bog': '#fc8d62',                # coral orange
#     'Modified Grassland': '#8dd3c7',         # aqua
#     'Other broadleaved woodland': '#bebada', # light lilac
#     'Other neutral grassland': '#fb8072',    # salmon red
#     'Gorse scrub': '#80b1d3'                 # soft blue
# }

# %%
X_tilde, coords_tilde, Y_tilde, classes, K_tilde, data_tilde = get_labelled_pretraining_data(stac_client,
                                                                                            collection, 
                                                                                            bbox_pretrain, 
                                                                                            filters, 
                                                                                            pretrain_months, 
                                                                                            selected_bands,
                                                                                            label_file_name_pretrain, 
                                                                                            target_variable_name,
                                                                                            )


# %%
# green_0 = X_tilde["green_0"]  
# nir_0   = X_tilde["nir_0"]    
# green_1 = X_tilde["green_1"]  
# nir_1   = X_tilde["nir_1"]   

# # Calculate NDWI
# NDWI_0 = (green_0.values - nir_0.values) / (green_0.values + nir_0.values) 
# NDWI_1 = (green_1.values - nir_1.values) / (green_1.values + nir_1.values) 

# # Thêm NDWI vào feature matrix
# X_tilde = np.concatenate([X_tilde, NDWI_0[:, None], NDWI_1[:, None]], axis=1)
# selected_bands.append("NDWI_0")
# selected_bands.append("NDWI_1")

# %% [markdown]
# We would expect an image made of a full grid, however, some pixels may not be observed due to removal by the cloud cover algorithm. This may impact the estimation of Lambda below, so we check the values here:

# %%
N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)
print('Expected number of labelled data points:',(N1_tilde+1)*(N2_tilde+1))
print('Observed number of labelled data points:',len(Y_tilde))

# %% [markdown]
# # Infer the prior parameters from the processed pretraining data, and estimate Lambda.

# %%
from prior_estimations import *

# %%
'''Define initialisations for pretrain estimation '''
'''--------------------------------------------------'''
mean = X_tilde.mean(axis=0)
cov = np.cov(X_tilde, rowvar=False)
'''Define prior values for old clusters '''
''' ------------------------------ '''
K_prime = 7
K = K_tilde + K_prime
D = X_tilde.shape[1]
N_tilde = N1_tilde *N2_tilde
''' Fix pi_k with new clusters'''
pi_k = np.zeros(K)
for k in range(K):
    if k < K_tilde:
        pi_k[k] = 0.5*(np.sum(Y_tilde == k) / N_tilde) + 0.5*1/K
    else: 
        pi_k[k] = 0.5*1/K
''''''
zeta = 1e-2 #or 1e2,..
# eta_0_tilde = 0.05*np.ones((K_tilde,D))
eta_0_tilde = np.tile(mean, (K_tilde, 1))
kappa_0_tilde = 1e-2*np.ones(K_tilde)    #should be small 
nu_0_tilde = (D+2)*np.ones(K_tilde)
# psi_0_tilde = np.zeros((K_tilde,D,D))
# for k in range(K_tilde):
#     psi_0_tilde[k] = 0.5*np.eye(D)
psi_0_tilde = np.tile(cov, (K_tilde, 1, 1))/(K**(2/D))
    
''' Define prior for new clusters '''
''' ------------------------------ '''
# eta_0_prime = 0.05*np.ones((K_prime,D))
eta_0_prime = np.tile(mean, (K_prime, 1))
kappa_0 = 1e-2*np.ones(K_prime)   #should be small 
nu_0_prime = (D+2)*np.ones(K_prime)
# psi_0_prime = np.zeros((K_prime,D,D))
# for k in range(K_prime):
#     psi_0_prime[k] = 0.5*np.eye(D)   #shoudn't be too small.
psi_0_prime = np.tile(cov, (K_prime, 1, 1))/(K**(2/D))

# %%
''' Estimate the prior from pretraining data'''
eta_k_tilde, kappa_k_tilde, nu_k_tilde, psi_k_tilde, beta_k_tilde= pretrain_prior_est(X_tilde, Y_tilde, target_variable_name, 
                                                                                      zeta,
                                                                                      eta_0_tilde, 
                                                                                      kappa_0_tilde, 
                                                                                      nu_0_tilde, 
                                                                                      psi_0_tilde)
nu_k_tilde_prime = (zeta*nu_k_tilde + D + 1)/(zeta +1)
psi_k_tilde_prime = zeta/(zeta+1)*psi_k_tilde

# %% [markdown]
# # Estimate Lambda

# %% [markdown]
# ## Without Lambda

# %%
Lambda_test_no_Potts = 0 * np.eye(K)
np.fill_diagonal(Lambda_test_no_Potts, 0)

print(Lambda_test_no_Potts.shape)

# %% [markdown]
# ## Lambda estimated from Pseudolikelihood Estimation

# %%
from prior_estimations import *

# %%
load_Lambda = False
Lambda_name = 'Lambda_Glensaugh.npy'
job_id = os.environ.get('JOB_ID', f"{int(time.time())}_{random.randint(0,999)}")
Lambda_name = f"Lambda_England_{job_id}.npy"

# %%
# if load_Lambda:
#     try:
#         Lambda = np.load(Lambda_name)
#     except:
#         print("No file with the specified name found.")

# else:
#     print('Recalcaulating Lambda!')
#     with open('notes_Glensaugh_Glensaugh.txt', 'a') as f:
#         lower_bound, upper_bound = float('-inf'),0
#         rho1 = 0.1
#         rho2 = 0.1
        
#         f.write('\n' + '='*60 + '\n')
#         f.write(f'Lambda estimation with different starting points with {lower_bound} and {upper_bound}\n\n')
    
#         Lambda_init = -0.1*np.ones((K_tilde, K_tilde))   
#         np.fill_diagonal(Lambda_init, 0)
        
#         #Lambda for old clusters
#         Lambda_est = pretrain_Lambda_est(coords_tilde, Y_tilde, K_tilde, Lambda_init, target_variable_name, Lambda_name, lower_bound, upper_bound, rho1, n_init = 1, maxiter = 100)
#         #Estimate the fixed Lambda
#         Lambda_fixed = pretrain_Lambda_fixed_est(coords_tilde, Y_tilde, K_tilde, target_variable_name, Lambda_name, lower_bound, upper_bound, rho2, n_init = 1, maxiter = 100)
#         #Combine Lambda
#         Lambda = np.zeros((K,K))
#         Lambda[:K_tilde, :K_tilde] = Lambda_est
#         Lambda[:K_tilde, K_tilde:] = Lambda_fixed  #2nd block 
#         Lambda[K_tilde:, :K_tilde] = Lambda_fixed  #3rd block
#         Lambda[K_tilde:, K_tilde:] = Lambda_fixed  #4th block
#         np.fill_diagonal(Lambda, 0)
        
#         f.write("\n Done! Print Lambda to check the optimal value now \n")
#         f.write(f" Optimal Lambda:\n{Lambda}\n")
        
#         print(Lambda) 

# np.save(Lambda_name, Lambda)

# %%
Lambda = np.load("Lambda_England_52141434.npy") #Lambda with rho = 2

# %% [markdown]
# # Target data
# 
# ### Preprocess the satellite images in the test area

# %%
from train_image_processing import *

# %%
''' Load the test data '''

''' Specifiy the boundaries of a domain of interest for which labelling is desired. '''
bbox_target = [-2.60, 56.85, -2.50, 56.95]   # Glensaugh
test_months = ['2023-09-01/2023-11-30', '2024-03-01/2024-05-31']

X, N1, N2 = test_parameters(stac_client, 
                           collection, 
                           bbox_target, 
                           filters, 
                           test_months, 
                           selected_bands)
N = N1 * N2 

# %% [markdown]
# # Fit the CAVI

# %%
from new_clusters_c_initialisation import *

# %%
from new_clusters_CAVI_alg_fixed_pi import *

#take the task id 
job_id = os.environ.get('JOB_ID', f"{int(time.time())}_{random.randint(0,999)}")
c_best_file = f"c_best_England_Glensaugh_{job_id}.npy"
# m_best_file = f"m_best_England_Glensaugh_{job_id}.npy"
elbo_hist_file = f"elbo_hist_England_Glensaugh_{job_id}.npy"

# %%
''' Run CAVI with different starting points '''
with open('notes_Glensaugh_Glensaugh.txt', 'a') as f:
    f.write('\n' + '='*60 + '\n')
    f.write('Running CAVI with random starting points each iteration\n\n')
    
    n_restarts = 1
    # np.random.seed(42)

    best_elbo = -np.inf
    best_elbo_history = None
    a_best = c_best = m_best = b_best = v_best = C_best = elbos_best = None

    for restart in range(n_restarts):
        # Draw random parameters for this restart
        # w_noise = 0.07356033542252256
        # s = 0.06874190220274373
        # noise = 0.12318792058695674
        # coeff_c_prime = 4.659854693567136
        
        w_noise= np.random.uniform(0.02,0.15)
        s= np.random.uniform(0.03, 0.1) 
        noise= np.random.uniform(0.1, 0.5)  
        coeff_c_prime= np.random.uniform(4,5)      

        f.write(f"\n--- Restart {restart+1} of {n_restarts} ---\n")
        f.write(f"  Prior: eta_0_tilde = mean of X, eta_0_prime = 0.1, nu = D+2, psi_0_tilde = cov of X, psi_0_prime = 0.02, alpha = (1, 0.00001), Lambda_bounds = (-1,0), c0: median\n")
        f.write(f"  Random parameters: weight={w_noise:.4f}, s={s:.4f}, coeff_c_prime ={coeff_c_prime:.4f}\n")
        
        print(f"\n--- Restart {restart+1} of {n_restarts} ---")
        print(f"  Random parameters: weight={w_noise:.4f}, s={s:.4f}, noise={noise:.4f}, coeff_c_prime={coeff_c_prime:.4f}")

        # Different starting point for each restart
        c_0 = c_initialisation(X, w_noise, s, noise, K_tilde,K_prime, N, eta_k_tilde, coeff_c_prime) 

        # Run CAVI
        elbo, c_t, m_t, b_t, v_t, C_t, elbo_history = cavi_alg(X, c_0, pi_k, 
                                                        beta_k_tilde, eta_k_tilde, nu_k_tilde_prime, psi_k_tilde_prime, 
                                                        kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,
                                                        Lambda,
                                                        K_tilde, K_prime, D, N1, N2,
                                                        n_iterations=1000, tol=1e-3, seed=None)

        print(elbo)
        f.write(f" Final ELBO: {elbo:.2f}\n")

        # Save best results overall
        if elbo > best_elbo:
            best_elbo = elbo
            best_elbo_history = elbo_history
            c_best, m_best = c_t, m_t
            b_best, v_best, C_best = b_t, v_t, C_t
            elbos_best = elbo
            best_weights_and_s_and_noise_and_coeff = (w_noise, s, noise, coeff_c_prime)
            f.write("  --> New best so far!\n")

    # Final summary
    f.write('\nSummary of best run:\n')
    f.write(f"  Best ELBO: {best_elbo:.2f}\n")
    f.write(f"  Best parameters: weight={best_weights_and_s_and_noise_and_coeff[0]:.4f}, s={best_weights_and_s_and_noise_and_coeff[1]:.4f}, noise = {best_weights_and_s_and_noise_and_coeff[2]:.4f}, coef = {best_weights_and_s_and_noise_and_coeff[3]:.4f} \n")
    f.write('='*60 + '\n\n')

print("Best ELBO:", best_elbo)
print("Best weight, s, noise and coeff", best_weights_and_s_and_noise_and_coeff)


np.save(c_best_file, c_best)
# np.save(m_best_file, m_best)
np.save(elbo_hist_file, best_elbo_history)

