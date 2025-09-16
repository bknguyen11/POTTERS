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
#%matplotlib inline
import matplotlib.pyplot as plt 
import matplotlib.patches as mpatches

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
%run pretrain_image_processing.ipynb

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
%run prior_estimations.ipynb 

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


#First choice
# K = K_tilde
# D = 12
# alpha = 1/K*np.ones(K) 
# zeta=1e-10
# eta_0_tilde = 0.5*np.ones((K,D))
# kappa_0_tilde = 0.5*np.ones(K)
# nu_0_tilde = (D+1)*np.ones(K)
# psi_0_tilde = np.zeros((K,D,D))
# for k in range(K):
#     for d in range(D):
#         psi_0_tilde[k,d,d]=1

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
        
        Lambda = pretrain_Lambda_est(coords_tilde, Y_tilde, Lambda_init, target_variable_name, Lambda_name,n_init = 5, maxiter = 50)
        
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
%run train_image_processing.ipynb 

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
X_rows = set(map(tuple, X))
different_indices = [i for i, row in enumerate(X_tilde_array) if tuple(row) not in X_rows]
print(different_indices)

# %%
# X_tilde.iloc[0]
# X_tilde.iloc[1]
# X_tilde.iloc[2]

# %%
%run c_initialisation.ipynb 

# %%
# np.random.seed(42)
# weight_dist = 5
# weight_noise = 1
# s = 2
# c_0 = c_initialisation(X, weight_dist, weight_noise, K, K_tilde, eta_k_tilde,s)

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
%run CAVI_alg.ipynb 

# %%
''' Run CAVI with different starting points '''
with open('notes_Glensaugh_Glensaugh.txt', 'a') as f:
    f.write('\n' + '='*60 + '\n')
    f.write('Running CAVI with random starting points each iteration\n\n')
    
    n_restarts = 2
    np.random.seed(42)

    best_elbo = -np.inf
    a_best = c_best = m_best = b_best = v_best = C_best = elbos_best = None

    for restart in range(n_restarts):
        # Draw random parameters for this restart
        w1 = np.random.uniform(9, 10)        # weight_distance
        w2 = np.random.uniform(1, 1.5)        # weight_noise
        s = np.random.uniform(0.1, 0.3)       # s

        f.write(f"\n--- Restart {restart+1} of {n_restarts} ---\n")
        f.write(f"  Random parameters: weight_dis={w1:.4f}, weight_noise={w2:.4f}, s={s:.4f}\n")
        print(f"\n--- Restart {restart+1} of {n_restarts} ---")
        print(f"  Random parameters: weight_dis={w1:.4f}, weight_noise={w2:.4f}, s={s:.4f}")

        # Different starting point for each restart
        c_0 = c_initialisation(X, w1, w2, K, K_tilde, eta_k_tilde, s)

        # Run CAVI
        elbo, a_t, c_t, m_t, b_t, v_t, C_t = cavi_alg(
            X, c_0,
            alpha,
            beta_k_tilde, eta_k_tilde, nu_k_tilde_prime, psi_k_tilde_prime, Lambda_test,
            n_iterations=100, tol=1e-3, seed=None
        )
        print(elbo)
        f.write(f"  Final ELBO: {elbo:.2f}\n")

        # Save best results overall
        if elbo > best_elbo:
            best_elbo = elbo
            a_best, c_best, m_best = a_t, c_t, m_t
            b_best, v_best, C_best = b_t, v_t, C_t
            elbos_best = elbo
            best_weights_and_s = (w1, w2, s)
            f.write("  --> New best so far!\n")

    # Final summary
    f.write('\nSummary of best run:\n')
    f.write(f"  Best ELBO: {best_elbo:.2f}\n")
    f.write(f"  Best parameters: weight_dis={best_weights_and_s[0]:.4f}, weight_noise={best_weights_and_s[1]:.4f}, s={best_weights_and_s[2]:.4f}\n")
    f.write('='*60 + '\n\n')


# %%
%run plot_image.ipynb

# %%
class_color_dict = {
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



plot_map_with_legend(c_best, classes, class_color_dict, Y_tilde, target_variable_name, X)

# %%
np.random.seed(42)
weight_dist = 10
weight_noise = 0
s = 0.2
c_0 = c_initialisation(X, weight_dist, weight_noise, K, K_tilde, eta_k_tilde, s)

# %%
plot_map_with_legend(c_0, classes, class_color_dict, Y_tilde, target_variable_name, X)

# %% [markdown]
# Check with different starting points for c_0

# %%
''' Test which weight we should include for the c_initialisation and SAVE in the notes_Glensaugh.txt file '''

with open('/Users/nguyenbaokhanh/Library/CloudStorage/OneDrive-UniversityofEdinburgh/POTTERS/notes_Glensaugh.txt', 'a') as f:    #the function with does open and close automatically
    f.write('\n' + '='*60 + '\n')
    f.write('Weight search for the c_initialisation:\n\n')

    np.random.seed(42)
    weight_dis = [1, 5, 10]
    weight_noise = [1, 5, 10]
    best_elbo = -np.inf

    a_best = c_best = m_best = b_best = v_best = C_best = elbos_best = None

    for w1 in weight_dis:
        for w2 in weight_noise:
            f.write(f"\nTesting [weight_dis = {w1}, weight_noise = {w2}]\n")
            print(f"Testing [weight_dis = {w1}, weight_noise = {w2}]")

            # Generate initial responsibilities
            c_0 = c_initialisation(X, w1, w2, K, K_tilde, eta_k_tilde)

            # Run CAVI
            elbo, a_t, c_t, m_t, b_t, v_t, C_t, elbos = cavi_alg(
                X, c_0,
                alpha,
                beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, Lambda_scaled,
                n_iterations=30, n_restarts=2, tol=1e-6, seed=None
            )

            f.write(f"  Final ELBO: {elbo:.2f}\n")

            # Save best results
            if elbo > best_elbo:
                best_elbo = elbo
                a_best, c_best, m_best = a_t, c_t, m_t
                b_best, v_best, C_best = b_t, v_t, C_t
                elbos_best = elbos
                best_weights = (w1, w2)
                f.write("  <-- Best so far\n")

    # Final summary
    f.write('\nOverall:\n')
    f.write(f"  Best ELBO: {best_elbo:.2f}\n")
    f.write(f"  Best weights: weight_dis = {best_weights[0]}, weight_noise = {best_weights[1]}\n")
    f.write('='*60 + '\n\n')  #write = 60 times and \n is a space 


# %%
from datetime import datetime
print(datetime.now().time())

import os
os.system('say "done"')

# %% [markdown]
# # Check using Package

# %% [markdown]
# # K-Means

# %%
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=K, random_state=0)
labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_

print(centroids)

# %%
D = X.shape[1]
S_k = np.zeros((K, D, D))
x_bar = np.zeros((K, D))

for k in range(K):
    X_k = X[labels == k]
    if X_k.shape[0] > 0:
        x_bar[k] = X_k.mean(axis=0)
        diff = X_k - x_bar[k]
        S_k[k] = (diff.T @ diff) / X_k.shape[0]
    else:
        # If empty cluster, assign identity covariance
        x_bar[k] = np.zeros(D)
        S_k[k] = np.eye(D)

# %%
psi = np.zeros((K,D,D))
for k in range(K):
    psi[k] = S_k[k] * (nu_0_tilde[k] - D- 1)

print(psi)

# %%
kmeans_image = labels.reshape(N1,N2)

plt.figure(figsize=(6, 6))
plt.imshow(kmeans_image, cmap='tab10')  # tab10 for up to 10 classes
plt.title("K-Means Clustered Image")
plt.axis('off')
plt.colorbar(label='Cluster ID')
plt.tight_layout()
plt.show()

# %% [markdown]
# # BayesianGaussianMixture

# %%
from sklearn.mixture import BayesianGaussianMixture

# %%
# Create the model
bgmm = BayesianGaussianMixture(
    n_components=7,              # max number of components
    covariance_type='full',       # or 'tied', 'diag', 'spherical'
    weight_concentration_prior_type='dirichlet_process',  # nonparametric Bayesian prior
    max_iter=1000,
    random_state=42
)

# Fit the model to your data
bgmm.fit(X)

# Predict the cluster assignments
labels = bgmm.predict(X)

# Get responsibilities (posterior probabilities)
responsibilities = bgmm.predict_proba(X)


# %%
plot_map(X, responsibilities, N1, N2)

