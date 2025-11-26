# %% [markdown]
# ***This file is to plot the clustered map and probability map.***

# %%
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

# %%
''' Plot the cluster and probability maps with legend'''
def plot_map_with_legend(c_t, classes, class_color_dict, Y_tilde, target_variable_name, X):

    # Map class names in Y_tilde to their index based on classes list,
    class_to_index = {cls: i for i, cls in enumerate(classes)}
    print(class_to_index)
    # Map true labels to indices (some may be missing or NaN -> fill with -1)\n",
    Y_indices = Y_tilde[target_variable_name].map(class_to_index).fillna(-1).astype(int).values

    # Cluster assignment: take argmax across clusters\n",
    cluster_assignments = np.argmax(c_t, axis=1)
    cluster_assignments_matrix = cluster_assignments.reshape(N1, N2)
    print(np.unique(cluster_assignments))
    cluster_probs = np.max(c_t, axis=1)
    cluster_probs_matrix = cluster_probs.reshape(N1, N2)
    identified_classes_list = np.unique(cluster_assignments)
    identified_classes = [classes[i] for i in identified_classes_list]
    print(identified_classes)
    
    custom_colors = [class_color_dict[cls] for cls in classes]
    cmap = ListedColormap(custom_colors)
    norm = BoundaryNorm(np.arange(-0.5, len(classes)+0.5), cmap.N)
    
    #Plot 
    # fig, axes = plt.subplots(1, 3, figsize=(21,7))
    fig = plt.figure(figsize=(21,7)) 

    #1. Original data (first channel),
    axes0 = fig.add_axes([0.05, 0.1, 0.28, 0.8])
    im0 = axes0.imshow(X[:, 0].reshape((N1, N2)), aspect='equal')
    axes0.set_title('Satellite Image', fontsize = 18)
    axes0.axis('off')

    # 2. Clustered map,
    # im1 = axes[1].imshow(cluster_assignments_matrix, cmap=cmap, norm=norm, aspect='equal')\n",
    axes1 = fig.add_axes([0.28, 0.1, 0.28, 0.8]) 
    im1 = axes1.imshow(cluster_assignments_matrix, cmap=cmap, norm=norm, aspect='equal',interpolation='nearest')
    axes1.set_title('Clustered map', fontsize = 18)
    # axes1.axis('off')
    
    # Legend patches,
    patches = [mpatches.Patch(color=class_color_dict[cls], label=cls) for cls in identified_classes]
    axes1.legend(handles=patches, loc='center left', bbox_to_anchor=(1.02, 0.5), 
                   fontsize=14, frameon=False, title="Classes", title_fontsize = 18),
 
    #3. Probability map,
    axes2 = fig.add_axes([0.62, 0.1, 0.28, 0.8])
    im2 = axes2.imshow(cluster_probs_matrix, cmap='viridis', aspect = 'equal')
    axes2.set_title('Probability Map', fontsize = 18)
    axes2.axis('off')
    # fig.colorbar(im2, ax=axes[2], shrink=1, fraction=0.05, pad=0.04)
    fig.colorbar(im2, ax=axes2, shrink=1, fraction=0.049, pad=0.02)

    # plt.tight_layout()
    # plt.subplots_adjust(wspace=0.01)
    plt.show()

    #Plot the probabiliy map for each cluster
    fig2, axes2 = plt.subplots(1,K+1, figsize=(21,7))
    for i in range(K):
        im = axes2[i].imshow(c_t[:,i].reshape((N1, N2)), cmap='viridis', aspect = 'equal')
        axes2[i].axis('off')
    plt.show()
    

# %%
# def plot_map(X, c_t, N1, N2):
#     cluster_assignments = np.argmax(c_t, axis=1)
#     # cluster_assignments_matrix = cluster_assignments.reshape(N1, N2)
#     cluster_assignments_matrix = cluster_assignments.reshape(N2, N1)
#     cluster_probs = np.max(c_t, axis=1)
#     # cluster_probs_matrix = cluster_probs.reshape(N1, N2)
#     cluster_probs_matrix = cluster_probs.reshape(N2, N1)

#     n_clusters = c_t.shape[1]

#     fig, axes = plt.subplots(1, 3, figsize=(20, 6))  # 1 row, 3 columns  # 20 height, 6 width

#     #Plot the original data 
#     # im0 = axes[0].imshow(X[:,0].reshape((N1,N2)))
#     im0 = axes[0].imshow(X[:,0].reshape((N2,N1)))
#     # cbar = axes[0].figure.colorbar(im0, ax=axes)
#     axes[0].set_title('Original Data')
#     axes[0].axis('off')
#     fig.colorbar(im0, ax=axes[0], shrink=0.8)
    
#     # Plot the cluster assignment map
#     # im1 = axes[1].imshow(cluster_assignments_matrix, cmap='tab10')
#     # axes[1].set_title('Clustered Map')
#     # axes[1].axis('off')
#     # # fig.colorbar(im1, ax=axes[1], shrink=0.8)

#     # Discrete colormap for clusters
#     cmap = plt.get_cmap('tab10', n_clusters)
#     norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5, 1), n_clusters)
#     im1 = axes[1].imshow(cluster_assignments_matrix, cmap=cmap, norm=norm)
#     axes[1].set_title('Clustered Map')
#     axes[1].axis('off')
#     cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.8, ticks=np.arange(n_clusters))
#     cbar1.ax.set_yticklabels([str(i) for i in range(n_clusters)])

#     im2 = axes[2].imshow(cluster_probs_matrix, cmap='viridis')
#     axes[2].set_title('Probability Map')
#     axes[2].axis('off')
#     fig.colorbar(im2, ax=axes[2], shrink=0.8)

#     plt.tight_layout()
#     plt.show()

# %%
# def plot_scatter(X, c_t, eta_k_tilde):
#     labels = np.argmax(c_t, axis=1)
#     labels = labels.flatten()

#     K = c_t.shape[1]

#     plt.figure(figsize=(6, 6))
#     colors = plt.cm.tab10.colors  # get tab10 colors

#     count = 0

#     for k in range(K):
#         idx = np.where(labels == k)[0]
#         count += len(idx)
#         plt.scatter(X[idx, 0], X[idx, 1], label=f'Class {k}', alpha=0.7, color=colors[k % len(colors)])

#     for k in range(K):
#         plt.scatter(eta_k_tilde[k, 0], eta_k_tilde[k, 1], 
#                     label=f'mu_{k}', 
#                     alpha=1, 
#                     edgecolor='black', 
#                     s=100, 
#                     marker='X', 
#                     color=colors[k % len(colors)])
    
#     plt.legend()
#     plt.title(f"Sampled Data with K ={K} Clusters")
#     plt.xlabel('Feature 1')
#     plt.ylabel('Feature 2')
#     plt.grid(True)
#     plt.show()

# %%
def plot_scatter(X, c_t, eta_k_tilde):
    labels = np.argmax(c_t, axis=1)
    labels = labels.flatten()
    K = c_t.shape[1]
    max_probs = np.max(c_t, axis=1)

    # Get enough distinct colors for K clusters using tab20 or a dynamic colormap
    if K <= 10:
        colors = plt.cm.tab10.colors
    elif K <= 20:
        colors = plt.cm.tab20.colors
    else:
        # Generate K distinct colors from hsv colormap
        colors = [plt.cm.hsv(i / K) for i in range(K)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # First plot: colored by cluster label
    for k in range(K):
        idx = np.where(labels == k)[0]
        axes[0].scatter(X[idx, 0], X[idx, 1], label=f'Class {k}', alpha=0.7, color=colors[k % len(colors)])
    for k in range(K):
        axes[0].scatter(eta_k_tilde[k, 0], eta_k_tilde[k, 1], 
                        label=f'mu_{k}', 
                        alpha=1, 
                        edgecolor='black', 
                        s=100, 
                        marker='X', 
                        color=colors[k % len(colors)])
    axes[0].legend()
    axes[0].set_title(f"Sampled Data with K ={K} Clusters")
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    axes[0].grid(True)

    # Second plot: colored by probability of belonging to assigned cluster
    sc = axes[1].scatter(X[:, 0], X[:, 1], c=max_probs, cmap='viridis', alpha=0.7)
    # for k in range(K):
    #     axes[1].scatter(eta_k_tilde[k, 0], eta_k_tilde[k, 1], 
    #                     label=f'mu_{k}', 
    #                     alpha=1, 
    #                     edgecolor='black', 
    #                     s=100, 
    #                     marker='X', 
    #                     color=colors[k % len(colors)])
    plt.colorbar(sc, ax=axes[1], label='Max Probability')
    axes[1].set_title("Points colored by cluster probability")
    axes[1].set_xlabel('Feature 1')
    axes[1].set_ylabel('Feature 2')
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

# %%
# ''' Plot labelled pretraining map - Ceicilia's version '''
# def plot_map_with_legend(Y_tilde, target_variable_name, coords_tilde):
#     # Robust color-label matching using a fixed master class order
#     N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)+1
    
#     master_class_order = ['Acid, Calcareous, Neutral Grassland', 
#                           'Bog', 
#                           'Coniferous Woodland', 
#                           'Water',
#                           'Broadleaved, Mixed and Yew Woodland',
#                           'Bracken', 
#                           'Built-up Areas and Gardens', 
#                           'Unclassified', 
#                           'Dwarf Shrub Heath', 
#                           'Fen, Marsh and Swamp', 
#                           'Arable and Horticultural', 
#                           'Improved Grassland']
    
#     class_color_dict = {
#         "Improved Grassland": "#b2df8a",
#         "Broadleaved, Mixed and Yew Woodland": "#228B22",
#         "Fen, Marsh and Swamp": "#41b6c4",
#         "Water": "#1f78b4",
#         "Built-up Areas and Gardens": "#e31a1c",
#         "Bracken": "#e66101",
#         "Bog": "#5e3c99",
#         "Acid, Calcareous, Neutral Grassland": "#d9ef8b",
#         "Unclassified": "#969696",
#         "Dwarf Shrub Heath": "#c68642",
#         "Coniferous Woodland": "#006400",
#         "Arable and Horticultural": "#ffd92f"
#     }

#     # 2. Filter to only classes present in your data, but keep the master order
#     present_classes = [cls for cls in master_class_order if cls in Y_tilde[target_variable_name].unique()]
#     class_to_index = {name: idx for idx, name in enumerate(present_classes)}
#     custom_colors = [class_color_dict[name] for name in present_classes]
#     custom_colors_with_unavailable = ["#ffffff"] + custom_colors
#     class_names_with_unavailable = ["Unavailable"] + present_classes

#     # 3. Map to integer labels
#     Y_int = Y_tilde[target_variable_name].map(class_to_index).fillna(-1).astype(int)
#     Y_int_arr = np.asarray(Y_int)
#     cluster_assignments_matrix = Y_int_arr.reshape(N2_tilde, N1_tilde)

#     from matplotlib.colors import ListedColormap, BoundaryNorm
#     import matplotlib.patches as mpatches
#     cmap_custom = ListedColormap(custom_colors_with_unavailable)
#     norm = BoundaryNorm(boundaries=range(-1, len(custom_colors)), ncolors=len(custom_colors_with_unavailable))
#     handles = [mpatches.Patch(color=custom_colors_with_unavailable[i], label=class_names_with_unavailable[i]) for i in range(len(class_names_with_unavailable))]

#     fig, ax = plt.subplots(figsize=(7, 7))
#     im = ax.imshow(cluster_assignments_matrix, cmap=cmap_custom, norm=norm)
#     ax.set_title('Clustered Map')
#     ax.axis('off')

#     # Add the legend to the right of the plot
#     fig.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=16, title="Classes")
#     plt.tight_layout()
#     plt.show()


# %%
''' This is the code for plotting labeled pretraining data - Bao's version'''
def plot_pretraining_map_with_legend(Y_tilde, target_variable_name, coords_tilde, classes, class_color_dict):

    #Plot the labeled PRETRAINING map with class colors.
    # 1. Create class-to-index mapping based on master class list,
    class_to_index = {cls: i for i, cls in enumerate(classes)}

    #2. Map class labels to indices, drop invalid rows
    Y_mapped = Y_tilde[target_variable_name].map(class_to_index)
    valid_mask = ~Y_mapped.isna()
    Y_int = Y_mapped[valid_mask].astype(int).values
    coords_filtered = np.array(coords_tilde)[valid_mask.values]

    # 3. Create full-size matrix and assign values at known coordinates,
    N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0) + 1
    print( N1_tilde, N2_tilde)
    label_matrix = np.full((N1_tilde, N2_tilde), -1)  # fill with "Unavailable",

    for (x, y), label in zip(coords_filtered, Y_int):
        label_matrix[x, y] = label  # note: y, x because of imshow shape"
        
    # 4. Build colormap,
    custom_colors = [class_color_dict[c] for c in classes]
    custom_colors_with_unavailable = ["#ffffff"] + custom_colors
    class_names_with_unavailable = ["Unavailable"] + classes

    cmap_custom = ListedColormap(custom_colors_with_unavailable)
    norm = BoundaryNorm(np.arange(-0.5, len(classes) + 0.5), cmap_custom.N)

    handles = [mpatches.Patch(color=custom_colors_with_unavailable[i], label=class_names_with_unavailable[i]) for i in range(len(class_names_with_unavailable))]
    
    # 5. Plotting\n",
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(label_matrix, cmap=cmap_custom, norm=norm)
    ax.set_title('Labeled Pretraining Map')
    ax.axis('off')

    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10, title="Classes"),
    plt.tight_layout()
    plt.show()


