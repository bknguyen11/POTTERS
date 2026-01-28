# %% [markdown]
# # This is the MAIN file where everything will be imported and ran. 
# ## Note that in this file, we run with **Glensaugh** as the pretraining and **Glensaugh** as the training data.

# %%
import os
#os.environ['OPENBLAS_NUM_THREADS'] = '1'
#os.environ["OMP_NUM_THREADS"] = "1"
#os.environ["MKL_NUM_THREADS"] = "1"


from pystac_client import Client
from odc.stac import load, configure_rio
import xarray as xr
import rioxarray
import numpy as np 
import cartopy.crs as ccrs
from odc.algo import to_rgba
#import matplotlib.pyplot as plt 
#import matplotlib.patches as mpatches
from scipy.optimize import minimize
from numba import njit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import random 
import time

np.set_printoptions(precision=4, suppress=True)  #Set correct to 4 decimals
np.set_printoptions(threshold=20) #show 20 elements of a vector

start_time = time.time()

# %% [markdown]
# # Load the data 
# 
# Specify the boundaries of the pretraining domain, and the source file for the labelled data set, as well as the name of its target variable.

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

# %%
''' Specifiy the boundaries of a domain of interest for which labelled data is available. '''
bbox_pretrain = [-2.46, 55.28, -2.32, 55.347] #England  #left, bottom, right, top

''' Specifiy the time frames of interest. '''
pretrain_months = ['2019-09-01/2019-11-30', '2020-03-01/2020-05-31', '2020-06-01/2020-08-31']

''' Specify the name of the file containing the (pre)training data, needs to fall into the bbox defined above. '''
label_file_name_pretrain = "Living_England_test_map.geojson"

''' Specifiy the name of the target variable in the data, which contains the classes in the file specified above. '''
target_variable_name = 'A_pred'

# %% [markdown]
# ## Pretraining 

# %%
from pretrain_image_processing import *

# %%
class_color_dict = {
    'Water': '#1f78b4',                                # ~ 'Eutrophic standing waters'
    'Fen, Marsh and Swamp': '#fc8d62',                 # ~ 'Aquatic marginal vegetation'
    'Bog': '#ffb347',                                  # ~ 'Blanket Bog'
    'Broadleaved, Mixed and Yew Woodland': '#bebada',  # ~ 'Other broadleaved woodland'
    'Built-up Areas and Gardens': '#F7C81E',           
    'Improved Grassland': '#8dd3c7',                   # ~ 'Modified Grassland'
    'Bracken': '#a6d854',                              # ~ 'Bracken'
    'Unclassified': '#d9d9d9',                         
    'Coniferous Woodland': '#1b9e77',                  # ~ 'Native pine woodlands'
    'Arable and Horticultural': '#c14446',            
    'Dwarf Shrub Heath': '#7570b3',                    # ~ 'Upland heathland'
    'Acid, Calcareous, Neutral Grassland': '#fb8072'   # ~ 'Other neutral grassland'
}


# %%
np.random.seed(42)
X_tilde, coords_tilde, Y_tilde, classes, K_tilde, data_tilde = get_labelled_pretraining_data(stac_client,
                                                                                            collection, 
                                                                                            bbox_pretrain, 
                                                                                            filters, 
                                                                                            pretrain_months, 
                                                                                            selected_bands,
                                                                                            label_file_name_pretrain, 
                                                                                            target_variable_name,
                                                                                            class_color_dict)

job_id = os.environ.get('JOB_ID', f"{int(time.time())}_{random.randint(0,999)}")
classes_file = f"classes_{job_id}.npy"
np.save(classes_file, classes)

#Add NDWI Channels
green_1 = X_tilde["green_0"]  
nir_1   = X_tilde["nir_0"]    
green_2 = X_tilde["green_1"]  
nir_2   = X_tilde["nir_1"]   
green_3 = X_tilde["green_2"]  
nir_3   = X_tilde["nir_2"]  

# Calculate NDWI
NDWI_1_tilde = (green_1.values - nir_1.values) / (green_1.values + nir_1.values) 
NDWI_2_tilde = (green_2.values - nir_2.values) / (green_2.values + nir_2.values) 
NDWI_3_tilde = (green_3.values - nir_3.values) / (green_3.values + nir_3.values) 

X_tilde["NDWI_1"] = NDWI_1_tilde
X_tilde["NDWI_2"] = NDWI_2_tilde
X_tilde["NDWI_3"] = NDWI_3_tilde


# %%
# # Check the scale 
# datetime="2020-09-01/2020-11-30"

# query = stac_client.search(
#     collections=[collection],
#     bbox=bbox_pretrain,
#     query=filters,
#     datetime=datetime
# )

# items = list(query.items())

# print("Number of items:", len(items))
# assert len(items) > 0

# item = items[0]
# print("Item type:", type(item))

# baseline = item.properties.get("processing:baseline")
# print("Processing baseline:", baseline)

# for band in selected_bands:
#     asset = item.assets[band]
#     raster = asset.extra_fields["raster:bands"][0]

#     print(
#         band,
#         "scale =", raster.get("scale"),
#         "offset =", raster.get("offset", 0)
#     )

# %%
print("NaN in X:", np.isnan(X_tilde).sum())
print("Inf in X:", np.isinf(X_tilde).sum())

# %% [markdown]
# We would expect an image made of a full grid, however, some pixels may not be observed due to removal by the cloud cover algorithm. This may impact the estimation of Lambda below, so we check the values here:

# %%
N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)
print('Expected number of labelled data points:',(N1_tilde+1)*(N2_tilde+1))
print('Observed number of labelled data points:',len(Y_tilde))

# %% [markdown]
# ## Training data

# %%
from train_image_processing import *

# %%
''' Load the test data '''

''' Specifiy the boundaries of a domain of interest for which labelling is desired. '''
bbox_target = [-2.60, 56.85, -2.50, 56.95]   # Glensaugh
test_months = ['2023-09-01/2023-11-30', '2024-03-01/2024-05-31', '2024-06-01/2024-08-31']

np.random.seed(42)
X, N1, N2 = test_parameters(stac_client, 
                           collection, 
                           bbox_target, 
                           filters, 
                           test_months, 
                           selected_bands)
N = N1 * N2 

# Add the NDWI channel 
green_1 = X[:,1]  #green_0
nir_1   = X[:,3]  #nir_0  
green_2 = X[:,7]  
nir_2   = X[:,9]
green_3 = X[:,13]  #green_0
nir_3   = X[:,15]  #nir_0  

# Calculate NDWI
NDWI_1 = (green_1 - nir_1) / (green_1 + nir_1) 
NDWI_2 = (green_2 - nir_2) / (green_2 + nir_2) 
NDWI_3 = (green_3 - nir_3) / (green_3 + nir_3) 


X = np.concatenate([X, NDWI_1[:, None], NDWI_2[:, None],NDWI_3[:, None]], axis=1)
# %%
# Check the scale 

# datetime="2024-03-01/2024-05-31"

# query = stac_client.search(
#     collections=[collection],
#     bbox=bbox_target,
#     query=filters,
#     datetime=datetime
# )

# items = list(query.items())

# print("Number of items:", len(items))
# assert len(items) > 0

# item = items[0]
# print("Item type:", type(item))

# baseline = item.properties.get("processing:baseline")
# print("Processing baseline:", baseline)

# for band in selected_bands:
#     asset = item.assets[band]
#     raster = asset.extra_fields["raster:bands"][0]

#     print(
#         band,
#         "scale =", raster.get("scale"),
#         "offset =", raster.get("offset", 0)
#     )

# %% [markdown]
# # PCA 
scaler = StandardScaler()
X_tilde_scaled = scaler.fit_transform(X_tilde)
X_scaled = scaler.fit_transform(X)

# X_tilde_scaled_np = X_tilde_scaled.values  # hoặc X_tilde.to_numpy()

pca = PCA(n_components=0.95, svd_solver='full', random_state=42)
pca.fit(X_tilde_scaled)

X_tilde_pca = pca.transform(X_tilde_scaled)
X_pca = pca.transform(X_scaled)

# %%
X_tilde_pca_df = pd.DataFrame(X_tilde_pca, columns=[f'PC{i+1}' for i in range(X_tilde_pca.shape[1])])

# %% [markdown]
# # Estimate Prior parameters and Lambda from Pretraining data

# %%
from prior_estimations import *

# %%
# FOR PCA DATA 
K_prime = 5
K = K_tilde + K_prime
D = X_tilde_pca.shape[1]
N_tilde = N1_tilde *N2_tilde
# '''Define initialisations for pretrain estimation '''
# '''--------------------------------------------------'''
mean = X_tilde_pca.mean(axis=0)
cov = np.cov(X_tilde_pca, rowvar=False)

# '''Define prior values for old clusters '''
# ''' ------------------------------ '''
# ''' Fix pi_k with new clusters'''
pi_k = np.zeros(K)
pi_ratio = 0.999999
for k in range(K):
    if k < K_tilde:
        pi_k[k] = pi_ratio*(np.sum(Y_tilde == k) / N_tilde) + (1-pi_ratio)*1/K
    else: 
        pi_k[k] = (1-pi_ratio)*1/K
        

zeta = 1e-2 #or 1e2,..
eta_0_tilde = np.tile(mean, (K_tilde, 1))
kappa_0_tilde = 1e-2*np.ones(K_tilde)    #should be small 
nu_0_tilde = (D+2)*np.ones(K_tilde)
psi_0_tilde =  np.tile(cov, (K_tilde, 1, 1))/(K**(2/D))


eta_0_prime = np.tile(mean, (K_prime, 1))
kappa_0 = 1e-2*np.ones(K_prime)   #should be small 
nu_0_prime = (D+2)*np.ones(K_prime)
psi_0_prime = np.tile(cov, (K_prime, 1, 1))/(K**(2/D))

# %%
#For FULL (NO PCA) Data
#K_prime = 17 #(7)
#K = K_tilde + K_prime
#D = X_tilde.shape[1]
#N_tilde = N1_tilde *N2_tilde

#Define initialisations for pretrain estimation 
#mean = X.mean(axis=0)
#cov = np.cov(X, rowvar=False)

'''Define prior values for old clusters '''
''' Fix pi_k with new clusters'''
#pi_k = np.zeros(K)
#pi_ratio = 0.99999
#for k in range(K):
#    if k < K_tilde:
#        pi_k[k] = pi_ratio*(np.sum(Y_tilde == k) / N_tilde) + (1-pi_ratio)*1/K
#    else: 
#        pi_k[k] = (1-pi_ratio)*1/K
        

#zeta = 1e-2 #or 1e2,..
#eta_0_tilde = np.tile(mean, (K_tilde, 1))
#kappa_0_tilde = 1e-2*np.ones(K_tilde)    #should be small 
#nu_0_tilde = (D+2)*np.ones(K_tilde)
#psi_0_tilde =  np.tile(cov, (K_prime, 1, 1))/(K**(2/D))

''' Define prior for new clusters '''

#eta_0_prime = np.tile(mean, (K_prime, 1))
#kappa_0 = 1e-2*np.ones(K_prime)   #should be small 
#nu_0_prime = (D+2)*np.ones(K_prime)
#psi_0_prime = np.tile(cov, (K_prime, 1, 1))/(K**(2/D))

# %%
''' Estimate the prior from pretraining data'''
np.random.seed(42)
eta_k_tilde, kappa_k_tilde, nu_k_tilde, psi_k_tilde, beta_k_tilde= pretrain_prior_est(X_tilde_pca_df, Y_tilde, target_variable_name, 
                                                                                      zeta,
                                                                                      eta_0_tilde, 
                                                                                      kappa_0_tilde, 
                                                                                      nu_0_tilde, 
                                                                                      psi_0_tilde)
nu_k_tilde_prime = (zeta*nu_k_tilde + D + 1)/(zeta +1)
psi_k_tilde_prime = zeta/(zeta+1)*psi_k_tilde

# %% [markdown]
# ## Estimate Lambda

# %% [markdown]
# WITHOUT LAMBDA

# %%
Lambda_test_no_Potts = 0 * np.eye(K)
np.fill_diagonal(Lambda_test_no_Potts, 0)

# %% [markdown]
# PSEUDOLIKELIHOOD ESTIMATION 

## %%
#load_Lambda = False
#job_id = os.environ.get('JOB_ID', f"{int(time.time())}_{random.randint(0,999)}")
#Lambda_name = f"Lambda_England_{job_id}.npy"
#np.random.seed(42)

# %%
#if load_Lambda:
#    try:
#        Lambda = np.load(Lambda_name)
#    except:
#        print("No file with the specified name found.")

#else:
#    print('Recalcaulating Lambda!')
#    with open('notes_England_Glensaugh.txt', 'a') as f:
#        lower_bound, upper_bound = float('-inf'),0
#        rho1 = 0.01
#        rho2 = 0.01
        
#        f.write('\n' + '='*60 + '\n')
#        f.write(f'Lambda estimation with different starting points with {lower_bound} and {upper_bound}\n\n')
    
#        Lambda_init = -0.1*np.ones((K_tilde, K_tilde))   
#        np.fill_diagonal(Lambda_init, 0)
        
        #Lambda for old clusters
#        Lambda_est = pretrain_Lambda_est(coords_tilde, Y_tilde, K_tilde, Lambda_init, target_variable_name, Lambda_name, lower_bound, upper_bound, rho1, n_init = 10, maxiter = 1000)
        #Estimate the fixed Lambda
#        Lambda_fixed = pretrain_Lambda_fixed_est(coords_tilde, Y_tilde, K_tilde, target_variable_name, Lambda_name, lower_bound, upper_bound, rho2, n_init = 20, maxiter = 1000)
        #Combine Lambda
#        Lambda = np.zeros((K,K))
#        Lambda[:K_tilde, :K_tilde] = Lambda_est
#        Lambda[:K_tilde, K_tilde:] = Lambda_fixed  #2nd block 
#        Lambda[K_tilde:, :K_tilde] = Lambda_fixed  #3rd block
#        Lambda[K_tilde:, K_tilde:] = Lambda_fixed  #4th block
#        np.fill_diagonal(Lambda, 0)
        
#        f.write("\n Done! Print Lambda to check the optimal value now \n")
#        f.write(f" Optimal Lambda:\n{Lambda}\n")
        
#        print(Lambda) 

# %%
#np.save(Lambda_name, Lambda)
#print(Lambda.shape)

# %% [markdown]
# # Fit the CAVI

# %%
from new_clusters_c_initialisation import *

# %%
from new_clusters_CAVI_alg_fixed_pi import *

# %%
# Lambda = np.load("/Users/nguyenbaokhanh/Desktop/Lambda_England_52141434.npy")  #rho = 0.1
#Lambda = np.load("/Users/nguyenbaokhanh/Desktop/Lambda_England_52141184.npy")  #rho = 1
# Lambda = np.load("/Users/nguyenbaokhanh/Desktop/Lambda_England_52768506.npy")  #rho = 2
# Lambda = np.load("/Users/nguyenbaokhanh/Desktop/Lambda_England_52773546.npy")  #rho = 0.01
# Lambda = np.load("/Users/nguyenbaokhanh/Desktop/Lambda_England_52786408.npy")   #rho = 0.01 but K' = 17
Lambda = np.load("Lambda_England_54044977.npy")
print("Lambda shape:",Lambda.shape)

job_id = os.environ.get('JOB_ID', f"{int(time.time())}_{random.randint(0,999)}")
c_best_file = f"c_best_England_Glensaugh_{job_id}.npy"
m_best_file = f"m_best_England_Glensaugh_{job_id}.npy"
b_best_file = f"b_best_England_Glensaugh_{job_id}.npy"
v_best_file = f"v_best_England_Glensaugh_{job_id}.npy"
Psi_best_file = f"C_best_England_Glensaugh_{job_id}.npy"
elbo_hist_file = f"elbo_hist_England_Glensaugh_{job_id}.npy"
c_0_file = f"c_0_England_Glensaugh_{job_id}.npy"
# %%
''' Run CAVI with different starting points '''
with open('notes_Glensaugh_Glensaugh.txt', 'a') as f:
    f.write('\n' + '='*60 + '\n')
    f.write('Running CAVI with random starting points each iteration\n\n')
    
    n_restarts = 1
    np.random.seed(42)

    best_elbo = -np.inf
    best_elbo_history = None
    a_best = c_best = m_best = b_best = v_best = C_best = elbos_best = None

    for restart in range(n_restarts):
        #Best for K'=20, 3 images
        #w_noise = 0.3468
        #s = 0.1839
        #noise = 0.0378
        #coeff_c_prime =4.2323  
       
        #Best for K'=0, 3 images 
        #w_noise = 0.2891228882185011
        #s = 0.29243527478079234
        #noise = 0.07702847810042372
        #coeff_c_prime = 0.07702847810042372
       
        #Best for K'= 2, 3 images 
        #w_noise = 0.32734101907041646
        #s = 0.1196319073280986
        #noise = 0.017230819259953702
        #coeff_c_prime = 4.758937595148529

        #Best for K' = 5, 3 images 
        w_noise	= 0.10693539182738217
        s = 0.209412367490608
        noise =0.027965055016563517
        coeff_c_prime = 4.236541451407207

        #Best for K' = 10, 3 images 
        #w_noise =0.17324340211849223
        #s = 0.15527028603268936
        #noise = 0.025992415446246177
        #coeff_c_prime = 4.115892836866682

        #Search for the best params
        #w_noise= np.random.uniform(0.01,0.35)
        #s= np.random.uniform(0.03, 0.3) 
        #noise= np.random.uniform(0.01, 0.1)  
        #coeff_c_prime= np.random.uniform(4,5)
        
        #Best params for CAVI without Lambda
        #w_noise= 0.056433934291366505
        #s= 0.041382740722184175
        #noise= 0.12029529780357043
        #noise = 0.001  
        #coeff_c_prime= 4.219340565745574      
       

        f.write(f"\n--- Restart {restart+1} of {n_restarts} ---\n")
        f.write(f"  Prior: eta_0_tilde = mean of X, eta_0_prime = 0.1, nu = D+2, psi_0_tilde = cov of X, psi_0_prime = 0.02, alpha = (1, 0.00001), Lambda_bounds = (-1,0), c0: median\n")
        f.write(f"  Random parameters: weight={w_noise:.4f}, s={s:.4f}, coeff_c_prime ={coeff_c_prime:.4f}\n")
        
        print(f"\n--- Restart {restart+1} of {n_restarts} ---")
        print(f"  Random parameters: weight={w_noise:.4f}, s={s:.4f}, noise={noise:.4f}, coeff_c_prime={coeff_c_prime:.4f}")

        # Different starting point for each restart
        c_0 = c_initialisation(X_pca, w_noise, s, noise, K_tilde, K_prime, N, eta_k_tilde, coeff_c_prime)
        # Run CAVI
        elbo, c_t, m_t, b_t, v_t, C_t, elbo_history = cavi_alg(X_pca, c_0, pi_k, 
                                                        beta_k_tilde, eta_k_tilde, nu_k_tilde_prime, psi_k_tilde_prime,
                                                        kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,
                                                        Lambda,
                                                        K_tilde, K_prime, D, N1, N2,
                                                        n_iterations=10000, tol=1e-8, seed=None)

        print(elbo)
        f.write(f" Final ELBO: {elbo:.2f}\n")

        # Save best results overall
        if elbo > best_elbo:
            best_elbo = elbo
            best_elbo_history = elbo_history
            c_best, m_best = c_t, m_t
            b_best, v_best, C_best = b_t, v_t, C_t
            elbos_best = elbo
            best_param = (w_noise, s, noise, coeff_c_prime)
            f.write("  --> New best so far!\n")

    # Final summary
    f.write('\nSummary of best run:\n')
    f.write(f"  Best ELBO: {best_elbo:.2f}\n")
    f.write(f"  Best parameters: weight={best_param[0]:.4f}, s={best_param[1]:.4f}, noise = {best_param[2]:.4f}, coef = {best_param[3]:.4f} \n")
    f.write('='*60 + '\n\n')

print("Best ELBO:", best_elbo)
print("Best weight, s, noise and coeff", best_param) 

np.save(c_0_file, c_0)
np.save(c_best_file, c_best)
np.save(m_best_file, m_best)
np.save(b_best_file, b_best)
np.save(v_best_file, v_best)
np.save(Psi_best_file,C_best)
np.save(elbo_hist_file, best_elbo_history)

end_time = time.time()
total_time = end_time - start_time
print(f"Total runtime: {total_time:.4f} seconds")
