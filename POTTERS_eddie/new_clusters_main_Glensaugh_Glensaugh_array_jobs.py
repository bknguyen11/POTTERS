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
import pandas as pd
import joblib
from joblib import Parallel, delayed 
import os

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
''' Specifiy the time frames of interest. '''
pretrain_months = ['2023-09-01/2023-11-30', '2024-03-01/2024-05-31']
# test_months = ['2024-04-01/2024-05-31', '2024-06-15/2024-08-15']
# test_months = ['2024-04-01/2024-05-31', '2024-06-15/2024-08-15', '2024-09-01/2024-10-31']

''' Specifiy the boundaries of a domain of interest for which labelled data is available. '''
bbox_pretrain = [-2.60, 56.85, -2.50, 56.95]  # Glensaugh
# bbox_pretrain = [-2.58, 56.88, -2.50, 56.92]  # Glensaugh tiny for faster processing

''' Specify the name of the file containing the training data, needs to fall into the bbox defined above. '''
label_file_name_pretrain = "Glensaugh_UKHAB_ReclassYoungWoodland.gpkg"

''' Specifiy the name of the target variable, which contains the classes in the file specified above. '''
target_variable_name = 'UKHAB_L4_Name'

# %% [markdown]
# Run the Pretraining files and preprocess the sentinel images

# %%
from pretrain_image_processing import *

# %%
class_color_dict_Glensaugh = {
    'Native pine woodlands': '#1b9e77',      # deep green
    'Upland acid grassland': '#d95f02',      # burnt orange
    'Upland heathland': '#7570b3',           # muted purple
    'Eutrophic standing waters': '#1f78b4',  # teal
    'Aquatic marginal vegetation': '#fc8d62',# coral orange
    'Other coniferous woodland': '#8da0cb',  # soft blue-purple
    'Upland birchwoods': '#e78ac3',          # pink
    'Bracken': '#a6d854',                    # light green
    'Inland Rock Outcrop and Scree Habitats': '#ffd92f', # bright yellow
    'Willow scrub': '#e5c494',               # beige
    'Other woodland; mixed': '#b3b3b3',      # gray
    'Wet woodland': '#66c2a5',               # teal (same tone as water)
    'Blanket Bog': '#fc8d62',                # coral orange
    'Modified Grassland': '#8dd3c7',         # aqua
    'Other broadleaved woodland': '#bebada', # light lilac
    'Other neutral grassland': '#fb8072',    # salmon red
    'Gorse scrub': '#80b1d3'                 # soft blue
}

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

print("Done getting pretraining image")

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
D = X_tilde.shape[1]
zeta= 1e3
eta_0_tilde = 0.05*np.ones((K_tilde,D))
kappa_0_tilde = 1e-3*np.ones(K_tilde)    #should be small 
nu_0_tilde = (D+2)*np.ones(K_tilde)
psi_0_tilde = np.zeros((K_tilde,D,D))
for k in range(K_tilde):
    psi_0_tilde[k] = np.eye(D)

K_prime = 5
K = K_tilde + K_prime 
N_tilde = N1_tilde *N2_tilde
alpha = np.zeros(K)
for k in range(K):
    if k < K_tilde:
        alpha[k] = N_tilde   #or N/K_tilde 1/K_tilde  
    else:
        alpha[k] = 1       #or 1 or 1/K 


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
# Without Lambda

# %%
Lambda_test_tilde = 0 * np.eye(K_tilde,K_tilde)
Lambda_test_prime = 0 * np.eye(K_prime, K_prime)

# Lambda_test = 0* np.eye((K_tilde,K_tilde))

# %% [markdown]
# Lambda estimated from Pseudolikelihood Estimation

# %%
load_Lambda = False
Lambda_name = 'Lambda_nonfixed_Glensaugh.npy'

if load_Lambda:
    try:
        Lambda = np.load(Lambda_name)
    except:
        print("No file with the specified name found.")

else:
    print('Recalcaulating Lambda!')
    with open('notes_Glensaugh_Glensaugh.txt', 'a') as f:
        f.write('\n' + '='*60 + '\n')
        f.write('Lambda estimation with different starting points \n\n')
    
        Lambda_init = -0.5*np.ones((K_tilde, K_tilde))   
        np.fill_diagonal(Lambda_init, 0)
        
        Lambda_est = pretrain_Lambda_est(coords_tilde, Y_tilde, K_tilde, Lambda_init, target_variable_name, Lambda_name, n_init = 2, maxiter = 100)
        
        f.write("\n Done! Print Lambda to check the optimal value now \n")
        f.write(f" Optimal Lambda:\n{Lambda_est}\n")
        
print(Lambda_est)
np.save("Lambda_nonfixed_Glensaugh.npy", Lambda_est)


# %%
from prior_estimations import *

# %%
''' Estimate the fixed Lambda '''
load_Lambda = False
Lambda_name = 'Lambda_fixed_Glensaugh.npy'

if load_Lambda:
    try:
        Lambda = np.load(Lambda_name)
    except:
        print("No file with the specified name found.")

else:
    print('Recalcaulating Lambda!')
    with open('notes_Glensaugh_Glensaugh.txt', 'a') as f:
        f.write('\n' + '='*60 + '\n')
        f.write('Lambda estimation with different starting points \n\n')
        
        Lambda_fixed = pretrain_Lambda_fixed_est(coords_tilde, Y_tilde, K_tilde, target_variable_name, Lambda_name, n_init = 10, maxiter = 100)
        
        f.write("\n Done! Print Lambda to check the optimal value now \n")
        f.write(f" Optimal Lambda:\n{Lambda_est}\n")
        
print(Lambda_est)
np.save("Lambda_fixed_Glensaugh.npy", Lambda_fixed)

# %%
''' Combine Lambda '''
Lambda = np.zeros((K,K))
Lambda[:K_tilde, :K_tilde] = Lambda_est
Lambda[:K_tilde, K_tilde:] = Lambda_fixed  #2nd block 
Lambda[K_tilde:, :K_tilde] = Lambda_fixed  #3rd block
Lambda[K_tilde:, K_tilde:] = Lambda_fixed  #4th block
np.fill_diagonal(Lambda, 0)
print(Lambda)

# %% [markdown]
# ## Target data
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

# %%
from new_clusters_c_initialisation import *

from new_clusters_CAVI_alg import *

# %%
''' Initialisation for new clusters' parameters '''

eta_0_prime = 0.05*np.ones((K_prime,D))
b_0_prime = 1e-3*np.ones(K - K_tilde)  #should be similar to kappa 
nu_0_prime = (D+2)*np.ones(K_prime)
psi_0_prime = np.zeros((K_prime,D,D))
for k in range(K_prime):
    psi_0_prime[k] = np.eye(D)

# %%
''' Run CAVI with different starting points '''
#Define link to saved file 
task_id = int(os.environ.get('SGE_TASK_ID', 1))
note_file = f'new_clusters_notes_Glensaugh_Glensaugh_{task_id}.tex'
c_best_file = f'c_best_Glensaugh_Glensaugh_{task_id}.npy'


def run_single_restart(seed):
    np.random.seed(seed)
    w = np.random.uniform(1,3)
    s = np.random.uniform(0.1, 0.3)
    noise = np.random.uniform(0.1, 5)

    c_0 = c_initialisation(X, w, s, noise, K_tilde,K_prime, N, eta_k_tilde)
    
    elbo, a_t, c_t, m_t, b_t, v_t, C_t = cavi_alg(X, c_0, alpha, 
                                                        beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, #Initialisation for old clusters
                                                        b_0_prime, eta_0_prime, nu_0_prime, psi_0_prime,    #Initialisation for new clusters 
                                                        Lambda,
                                                        K_tilde, K_prime, D, N1, N2,
                                                        n_iterations=100, tol=1e-2, seed=None)
    return elbo, a_t, c_t, m_t, b_t, v_t, C_t, (w, s, noise)

# Run Parallel for n_restarts
n_restarts = 10   #number of restart per 1 job (If we do 10 jobs, then we have 5x10 = 50 starting points)
n_jobs = 16   #number of cores in each task
base_seed = 42 + task_id * 1000
seeds = [base_seed + i for i in range(n_restarts)]
results = Parallel(n_jobs=n_jobs)(delayed(run_single_restart)(seed) for seed in seeds)

# Select the best result
best_elbo = -np.inf
for res in results:
    elbo, a_t, c_t, m_t, b_t, v_t, C_t, weights = res
    if elbo > best_elbo:
        best_elbo = elbo
        a_best, c_best, m_best = a_t, c_t, m_t
        b_best, v_best, C_best = b_t, v_t, C_t
        best_weights_and_s = weights

# Save to the file
with open(note_file, 'a') as f:
    f.write('\n' + '='*60 + '\n')
    f.write(f'Best ELBO: {best_elbo:.2f}\n')
    f.write(f'Best parameters: weight_dis={best_weights_and_s[0]:.4f}, '
            f'weight_noise={best_weights_and_s[1]:.4f}, s={best_weights_and_s[2]:.4f}\n')
    f.write('='*60 + '\n\n')

np.save(c_best_file, c_best)
print(f"[Task {task_id}] Saved c_best to {c_best_file}")
