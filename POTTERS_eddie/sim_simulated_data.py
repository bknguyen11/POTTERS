# %% [markdown]
# ***This file is for automatically generating simulated data. We simulate data for K clusters on an N1 x N2 grid,automatically dividing the grid into K rectangular blocks.***
# 
# **Parameters:**
#     
#     - mu: list of length K of mean vectors
# 
#     - Sigma: covariance matrix (shared)
# 
#     - N1, N2: grid dimensions 
# 
#     - K: number of clusters
# 
# **Returns:**
#     
#     - X_sim: simulated data points, shape (N1*N2, D)
# 
#     - labels: grid of cluster labels, shape (N1, N2)

# %%
import numpy as np
import numba as nb
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import BoundaryNorm,ListedColormap

# %%
def make_labels(N1, N2, K):
    labels = np.zeros((N2, N1), dtype=int)
    for i in range(N2):
        shift = np.random.randint(0, K)   
        for j in range(N1):
            labels[i, j] = (i + j + shift) % K
    return labels

# def make_labels(N1, N2, K, block_size=5):
#     labels_small = np.zeros((N2, N1), dtype=int)
#     for i in range(N2):
#         shift = np.random.randint(0, K)
#         for j in range(N1):
#             labels_small[i, j] = (i + j + shift) % K
    
#     labels_big = np.repeat(np.repeat(labels_small, block_size, axis=0), block_size, axis=1)
#     return labels_big



# %%
def sim_data(N1, N2, K, D, row_blocks, col_blocks, mean, sigma_coefficient, color_map):
    """
    Generate label matrix with custom block sizes.
    
    row_blocks, col_blocks : lists of integers summing to N2 and N1 respectively.
                             Example: row_blocks = [20, 30, 50]
    """ 
    
    ''' ----- Original code --------'''
    labels = np.zeros((N2, N1), dtype=int)  # N2 rows, N1 columns

    # Validate input
    if sum(row_blocks) != N2 or sum(col_blocks) != N1:
        raise ValueError("Sum of row_blocks must equal N2, and sum of col_blocks must equal N1.")

    cluster_id = 0
    row_start = 0

    for r_size in row_blocks:
        row_end = row_start + r_size
        col_start = 0
        for c_size in col_blocks:
            col_end = col_start + c_size

            if cluster_id >= K:
                cluster_id = K - 1  # Assign remaining blocks to last cluster

            labels[row_start:row_end, col_start:col_end] = cluster_id
            cluster_id += 1
            col_start = col_end
        row_start = row_end
    '''-----------------------------------------'''
    
    # ''' test'''
    # labels = make_labels(N1, N2, K)
    # ''''''
    
    x_vals = np.tile(np.arange(N1), N2)
    y_vals = np.repeat(np.arange(N2), N1)
    coords = pd.DataFrame({"x_val": x_vals, "y_val": y_vals})
    
    # Flatten labels
    z = labels.flatten()
    
    #Define the mean and covariance
    mu = [np.array([i*mean, i*mean]) for i in range(K)]      #if mean = 0, mu = (0,0); mean = 1, mu = (3,3), and so on
    Sigma = sigma_coefficient*np.eye(D)

    # Generate data points using corresponding cluster mean and covariance
    X_sim = np.array([np.random.multivariate_normal(mu[k], Sigma) for k in z])

    '''PLOT THE DATA '''
    n_clusters = K
    colors = [color_map[k] for k in range(K)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, K + 0.5, 1), K)

    plt.figure()
    im = plt.imshow(labels, cmap=cmap, norm=norm)
    plt.title(f"Cluster Labels for K={K}")
    cbar = plt.colorbar(im, ticks=np.arange(n_clusters))
    cbar.ax.set_yticklabels([str(i) for i in range(n_clusters)])
    plt.show()
    
    fig, ax = plt.subplots()
    # ax.figure(figsize=(7, 7))
    im = ax.imshow(X_sim[:,0].reshape((N2,N1)))

    # Create colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    ax.axis('off')
    plt.show()
    
    # Scatter plot with fixed colors
    plt.figure(figsize=(6, 6))
    for k in range(K):
        idx = np.where(z == k)[0]
        plt.scatter(X_sim[idx, 0], X_sim[idx, 1], color=color_map[k], label=f'Class {k}', alpha=0.7)
    plt.legend()
    plt.title(f"Sampled Data with K={K} Clusters")
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.grid(True)
    plt.show()
    
    return X_sim, labels, coords

# %%
''' This is the previous version where all the blocks sharing the same size'''
# def sim_data_same_size(N1, N2, K, D, rows_split, cols_split, mean, sigma_coefficient):
#     labels = np.zeros((N2, N1), dtype=int)     #N2 is rows, N1 is columns

#     # Compute the height and width of each block
#     row_block_size = N2 // rows_split
#     col_block_size = N1 // cols_split

#     cluster_id = 0
#     for r in range(rows_split):
#         for c in range(cols_split):
#             if cluster_id >= K:
#                 # Assign remaining blocks to the last cluster
#                 cluster_id = K - 1

#             row_start = r * row_block_size
#             # For last row block, include remainder
#             if r == rows_split - 1:
#                 row_end = N1
#             else:
#                 row_end = (r + 1) * row_block_size

#             col_start = c * col_block_size
#             # For last col block, include remainder
#             if c == cols_split - 1:
#                 col_end = N1
#             else:
#                 col_end = (c + 1) * col_block_size

#             labels[row_start:row_end, col_start:col_end] = cluster_id
#             cluster_id += 1
    
#     x_vals = np.tile(np.arange(N1), N2)
#     y_vals = np.repeat(np.arange(N2), N1)
#     coords = pd.DataFrame({"x_val": x_vals, "y_val": y_vals})
    
#     # Flatten labels
#     z = labels.flatten()
    
#     #Define the mean and covariance
#     mu = [np.array([i*mean, i*mean]) for i in range(K)]      #if mean = 0, mu = (0,0); mean = 1, mu = (3,3), and so on
#     Sigma = sigma_coefficient*np.eye(D)

#     # Generate data points using corresponding cluster mean and covariance
#     X_sim = np.array([np.random.multivariate_normal(mu[k], Sigma) for k in z])

#     '''PLOT THE DATA '''
#     n_clusters = K
#     cmap = plt.get_cmap('tab10', n_clusters)
#     norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5, 1), n_clusters)

#     plt.figure()
#     im = plt.imshow(labels, cmap=cmap, norm=norm)
#     plt.title(f"Cluster Labels for K={K}")
#     cbar = plt.colorbar(im, ticks=np.arange(n_clusters))
#     cbar.ax.set_yticklabels([str(i) for i in range(n_clusters)])
#     plt.show()
    
#     fig, ax = plt.subplots()
#     # ax.figure(figsize=(7, 7))
#     im = ax.imshow(X_sim[:,0].reshape((N2,N1)))

#     # Create colorbar
#     cbar = ax.figure.colorbar(im, ax=ax)
#     ax.axis('off')
#     plt.show()
    
#     plt.figure(figsize=(6, 6))
#     for k in range(K):
#         idx = np.where(z == k)[0]
#         plt.scatter(X_sim[idx, 0], X_sim[idx, 1], label=f'Class {k}', alpha=0.7)
#     plt.legend()
#     plt.title(f"Sampled Data with K ={K} Clusters")
#     plt.xlabel('Feature 1')
#     plt.ylabel('Feature 2')
#     plt.grid(True)
#     plt.show()
    
#     return X_sim, labels, coords  #X_sim gives us the data set, labels is the Y_sim


