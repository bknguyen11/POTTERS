# %% [markdown]
# # This is the MAIN file where everything will be imported and ran. 
# ## Note that in this file, we run with **Glensaugh** as the pretraining and **Glensaugh** as the training data.

# %%
import os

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
import pandas as pd 
import random 
import time

np.set_printoptions(precision=4, suppress=True)  #Set correct to 4 decimals
np.set_printoptions(threshold=20) #show 20 elements of a vector

start_time = time.time()

# %% [markdown]
# # Load the data 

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

# job_id = os.environ.get('JOB_ID', f"{int(time.time())}_{random.randint(0,999)}")
# classes_file = f"classes_{job_id}.npy"
# np.save(classes_file, classes)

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

np.save("X_tilde.npy", X_tilde)
np.save("coords_tilde.npy", coords_tilde)
np.save("Y_tilde.npy", Y_tilde)
np.save("data_tilde.npy", data_tilde)
np.save("classes.npy", classes)
print("K_tilde:", K_tilde)


N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)
print('Expected number of labelled data points:',(N1_tilde+1)*(N2_tilde+1))
print('Observed number of labelled data points:',len(Y_tilde))

# %% [markdown]
# ## Training data

# %%
from train_image_processing import *

# %%
''' Load the test data '''

# bbox_target = [-2.60, 56.85, -2.50, 56.95]   # Glensaugh
bbox_target = [-2.58, 56.884 , -2.51, 56.928]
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

np.save("X.npy", X)
print("N1:",N1)
print("N2:",N2)

######## PCA ###########
# Combine 2 data sets
# combined_data = np.concatenate([X_tilde, X], axis=0)

# %%
scaler = StandardScaler()
# combined_data_scaled = scaler.fit_transform(combined_data)
X_tilde_scaled = scaler.fit_transform(X_tilde)
X_scaled       = scaler.transform(X)

pca = PCA(n_components=0.95, svd_solver='full', random_state=42)
pca.fit(X_tilde_scaled)
# pca.fit(combined_data_scaled)

# combined_data_pca = pca.transform(combined_data_scaled)
X_tilde_pca = pca.transform(X_tilde_scaled)
X_pca = pca.transform(X_scaled)


# %%
X_tilde_pca_df = pd.DataFrame(X_tilde_pca, columns=[f'PC{i+1}' for i in range(X_tilde_pca.shape[1])])


# np.save("combined_data.npy", combined_data)
np.save("X_tilde_pca.npy", X_tilde_pca)
np.save("X_pca.npy", X_pca)
np.save("X_tilde_pca_df.npy", X_tilde_pca_df)