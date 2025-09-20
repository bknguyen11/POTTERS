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
import pandas as pd
import joblib
from joblib import Parallel, delayed 
import os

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

print("Done")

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

print("Done")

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

print("Done")
print('K_tilde'+str(K_tilde))
# %%
# data, img_composite = pretraining_satellite_image_data(stac_client, 
#                            collection, 
#                            bbox_pretrain, 
#                            filters, 
#                            pretrain_months, 
#                            selected_bands)
# #Plot the labelled image
# plot_labels_on_satellite(img_composite, data, data_tilde, target_variable_name, class_color_dict_Glensaugh)

# %%
''' Do PCA '''
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D

#Convert the Y_tilde to array 
labels = Y_tilde.iloc[:, 0].values
#Convert string to numeric values 
class_to_num = {cls_name: i for i, cls_name in enumerate(classes)}
numeric_labels = np.array([class_to_num[label] for label in labels])

# Step 1: Fit PCA to reduce to 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_tilde)

# Step 2: Plot
plt.figure(figsize=(10,6))
scatter = plt.scatter(X_pca[:,0], X_pca[:,1], c=numeric_labels, cmap='tab20', s=50, alpha=0.7)
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.title('PCA of X_tilde colored by clusters')
plt.colorbar(scatter, label='Cluster label')
plt.grid(True)

handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=plt.cm.tab20(i / len(classes)), markersize=8)
           for i in range(len(classes))]
plt.legend(handles, classes, title='Cluster', loc='center left', bbox_to_anchor=(1.2, 0.5))
plt.tight_layout()

plt.show()

# %% [markdown]
# We would expect an image made of a full grid, however, some pixels may not be observed due to removal by the cloud cover algorithm. This may impact the estimation of Lambda below, so we check the values here:

# %%
N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)  #N1 is x-axis, N2 is y-axis
print(N1_tilde, N2_tilde)

# %%
N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)
print('Expected number of labelled data points:',(N1_tilde+1)*(N2_tilde+1))
print('Observed number of labelled data points:',len(Y_tilde))

# %% [markdown]
# # Infer the prior parameters from the processed pretraining data, and estimate Lambda.

# %%
from prior_estimation import *

# %%
'''Define initialisations'''
K = K_tilde
D = X_tilde.shape[1]
alpha = 1/K*np.ones(K) 
zeta= 1e3
eta_0_tilde = 0.05*np.ones((K,D))
kappa_0_tilde = 1e-3*np.ones(K)    #should be small 
nu_0_tilde = (D+1)*np.ones(K)
psi_0_tilde = np.zeros((K,D,D))
for k in range(K):
    for d in range(D):
        psi_0_tilde[k,d,d]=0.01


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

# %%
# k=8
# print(X_tilde.loc[Y_tilde[target_variable_name]==classes[k]])
# np.shape(X)
# np.shape(X_tilde)
# np.cov(X.loc[Y_tilde[target_variable_name]==classes[k]].T)
# print(Y_tilde.loc[Y_tilde[target_variable_name]==classes[k]])

# %%
Lambda_test = 0* np.eye(K_tilde)

# %%
load_Lambda = False
Lambda_name = 'Lambda_Glensaugh.npy'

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
    
        coeff_1 = np.random.uniform(0.5,2)
        Lambda_init = coeff_1*np.ones((K_tilde, K_tilde))
        # for k in range(K):
        #     Lambda_init[k,k]=0
        Lambda = pretrain_Lambda_est(coords_tilde, Y_tilde, Lambda_init, target_variable_name, Lambda_name,K_tilde,n_init = 5, maxiter = 50)
        
        f.write("\n Done! Print Lambda to check the optimal value now \n")
        f.write(f" Optimal Lambda:\n{Lambda}\n")

# %%
print(Lambda)
Lambda_scaled = Lambda/10

# %%
print(Lambda_scaled)

# %% [markdown]
# ## Training data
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
#N = N1 * N2 

# %%
# X_tilde.iloc[0]
# X_tilde.iloc[1]
# X_tilde.iloc[2]

print("Start running algorithm")

# %%
from c_initialisation import * 

# %%
# '''
# The following is just for checking what the initialization looks like, can ignore: 
# '''

# max_probs = np.max(c_0, axis=1)         # Maximum probability in each row
# max_indices = np.argmax(c_0, axis=1)    # Index of the max (most likely cluster) in each row

# plt.figure(figsize=(6, 4))
# plt.hist(max_probs, bins=30, edgecolor='black')
# plt.xlabel('Maximum Probability')
# plt.ylabel('Frequency')
# plt.title('Histogram of Maximum Probabilities per Row')
# plt.show()

# %%
from CAVI_alg import *

# %%
''' Run CAVI with different starting points '''
#Define link to saved file 
task_id = int(os.environ.get('SGE_TASK_ID', 1))
note_file = f'notes_Glensaugh_Glensaugh_{task_id}.tex'
c_best_file = f'c_best_Glensaugh_Glensaugh_{task_id}.npy'

# Run for 1 restart
def run_single_restart(seed):
    np.random.seed(seed)
    w1 = 1
    w2 = np.random.uniform(1, 5)
    s = np.random.uniform(0.3, 0.5)

    c_0 = c_initialisation(X, w1, w2, K, K_tilde, eta_k_tilde, s)
    elbo, a_t, c_t, m_t, b_t, v_t, C_t = cavi_alg(
        X, c_0,
        alpha,
        beta_k_tilde, eta_k_tilde, nu_k_tilde_prime, psi_k_tilde_prime, Lambda_test,
        n_iterations=100, tol=1e-2, seed=None)
    return elbo, a_t, c_t, m_t, b_t, v_t, C_t, (w1, w2, s)

# Run Parallel for n_restarts
n_restarts = 5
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


# %%
from plot_image import *

# %%
class_color_dict = {
    'Native pine woodlands': '#1b9e77',      # deep green
    'Upland acid grassland': '#d95f02',      # burnt orange
    'Upland heathland': '#7570b3',           # muted purple
    'Eutrophic standing waters': '#1f78b4',  # teal
    'Aquatic marginal vegetation': '#fc8d62', # coral orange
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
    'Other neutral grassland': '#fb8072',    # salmon 
    'Gorse scrub': '#80b1d3'                 # soft blue
}



plot_map_with_legend(c_t, classes, class_color_dict, Y_tilde, target_variable_name, X)

