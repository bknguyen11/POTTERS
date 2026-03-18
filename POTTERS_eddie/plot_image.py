# %% [markdown]
# ***This file is to plot the clustered map and probability map.***

# %%
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm, to_hex
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from scipy.spatial.distance import cdist

# %%
''' Plot the cluster and probability maps with legend'''
def plot_map_with_legend(c_t, classes, class_color_dict, Y_tilde,K, target_variable_name, X):
    # Cluster assignment
    cluster_assignments = np.argmax(c_t, axis=1)
    cluster_assignments_matrix = cluster_assignments.reshape(N1, N2)
    cluster_probs = np.max(c_t, axis=1)
    cluster_probs_matrix = cluster_probs.reshape(N1, N2)
    identified_classes_list = np.unique(cluster_assignments)
    print("Clusters found:", identified_classes_list)
    
    # Full classes list including new clusters
    full_classes = classes.copy()
    for k in identified_classes_list:
        if k >= len(full_classes):
            new_cls = f"Cluster_{k}"
            full_classes.append(new_cls)
            # Assign a color (change tab20 if needed)
            class_color_dict[new_cls] = mcolors.to_hex(plt.cm.tab20b(k % 20))
    
    # Map class names in Y_tilde to their index based on classes list,
    class_to_index = {cls: i for i, cls in enumerate(full_classes)}
    print(class_to_index)
        
    #Prepare colormap 
    custom_colors = [class_color_dict[cls] for cls in full_classes]
    cmap = ListedColormap(custom_colors)
    norm = BoundaryNorm(np.arange(-0.5, len(full_classes)+0.5), cmap.N)
    
    #Plot 
    # fig, axes = plt.subplots(1, 3, figsize=(21,7))
    fig = plt.figure(figsize=(21,7)) 

    #1. Original data (first channel),
    axes0 = fig.add_axes([0.05, 0.1, 0.28, 0.8])
    
    R = X[:, 0].reshape(N1, N2)
    G = X[:, 1].reshape(N1, N2)
    B = X[:, 2].reshape(N1, N2)

    X_rgb = np.stack([R, G, B], axis=-1)
    vmin, vmax = np.percentile(X_rgb, [2, 98])
    X_rgb = np.clip((X_rgb - vmin) / (vmax - vmin), 0, 1)
    
    im0 = axes0.imshow(X_rgb, aspect='equal')
    axes0.set_title('Satellite Image', fontsize = 18) 
    axes0.axis('off')

    # 2. Clustered map,
    axes1 = fig.add_axes([0.28, 0.1, 0.28, 0.8]) 
    im1 = axes1.imshow(cluster_assignments_matrix, cmap=cmap, norm=norm, aspect='equal',interpolation='nearest')
    axes1.set_title('Clustered map', fontsize = 18)
    axes1.axis('off')
    
    # Legend patches,
    patches = [mpatches.Patch(color=class_color_dict[cls], label=cls) for cls in full_classes if cls in class_color_dict]
    axes1.legend(handles=patches, loc='center left', bbox_to_anchor=(1.02, 0.5), 
                   fontsize=14, frameon=False, title="Classes", title_fontsize = 18),
 
    #3. Probability map,
    axes2 = fig.add_axes([0.62, 0.1, 0.28, 0.8])
    im2 = axes2.imshow(cluster_probs_matrix, cmap='viridis', aspect = 'equal')
    axes2.set_title('Probability Map', fontsize = 18)
    axes2.axis('off')
    fig.colorbar(im2, ax=axes2, shrink=1, fraction=0.049, pad=0.02)

    # plt.tight_layout()
    # plt.subplots_adjust(wspace=0.01)
    plt.show()

    '''#Plot the probabiliy map for each cluster'''        
    fig2, axes2 = plt.subplots(1, len(full_classes), figsize=(2*len(full_classes), 5))
    for i, cls in enumerate(full_classes):
        im = axes2[i].imshow(c_t[:, i].reshape((N1, N2)), cmap='viridis', aspect='equal')
        axes2[i].set_xlabel(cls, fontsize=20, rotation=75, ha="right")  # dùng cls từ full_classes

    # Add one shared colorbar
    # fig2.colorbar(im, ax=axes2, shrink=0.8, fraction=0.05, pad=0.02)
    
    plt.tight_layout()
    plt.show()

# %%
''' Plot all the plots separately, save each as a PDF file '''
def plot_map_with_legend_separate(c_t, classes, class_color_dict, X, N1, N2, plot_output_name):
    """
    Plot 3 main maps separately and save each as a PDF:
        1. Satellite Image (RGB)
        2. Clustered map
        3. Probability map
    """
    
    # --- Cluster assignment ---
    cluster_assignments = np.argmax(c_t, axis=1)
    cluster_assignments_matrix = cluster_assignments.reshape(N1, N2)
    cluster_probs = np.max(c_t, axis=1)
    cluster_probs_matrix = cluster_probs.reshape(N1, N2)
    identified_classes_list = np.unique(cluster_assignments)
    print("Clusters found:", identified_classes_list)

    # --- Full classes list including new clusters ---
    full_classes = classes.copy()
    for k in identified_classes_list:
        if k >= len(full_classes):
            new_cls = f"Cluster_{k}"
            full_classes.append(new_cls)
            # Assign a color automatically for new clusters
            class_color_dict[new_cls] = to_hex(plt.cm.tab20b(k % 20))

    # Prepare colormap for clustered map
    custom_colors = [class_color_dict[cls] for cls in full_classes]
    cmap = ListedColormap(custom_colors)
    norm = BoundaryNorm(np.arange(-0.5, len(full_classes)+0.5), cmap.N)

    # --- 1. Satellite Image ---
    R = X[:, 0].reshape(N1, N2)
    G = X[:, 1].reshape(N1, N2)
    B = X[:, 2].reshape(N1, N2)
    X_rgb = np.stack([R, G, B], axis=-1)
    vmin, vmax = np.percentile(X_rgb, [2, 98])
    X_rgb = np.clip((X_rgb - vmin) / (vmax - vmin), 0, 1)

    fig = plt.figure(figsize=(7,7))
    plt.imshow(X_rgb, aspect='equal')
    plt.title('Satellite Image', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"{plot_output_name}_satellite_image.pdf")
    plt.close(fig)

    # --- 2. Clustered Map ---
    fig = plt.figure(figsize=(8,8))
    plt.imshow(cluster_assignments_matrix, cmap=cmap, norm=norm, aspect='equal', interpolation='nearest')
    plt.title('Clustered Map', fontsize=12)
    plt.axis('off')

    # Legend
    patches = [mpatches.Patch(color=class_color_dict[cls], label=cls) for cls in full_classes if cls in class_color_dict]
    plt.legend(handles=patches, loc='center left', bbox_to_anchor=(1.02, 0.5),
               fontsize=14, frameon=False, title="Classes", title_fontsize=14, ncol=2)

    plt.tight_layout()
    plt.savefig(f"{plot_output_name}_clustered_map.pdf", bbox_inches='tight',dpi=200)
    plt.close(fig)

    # --- 3. Probability Map ---
    fig = plt.figure(figsize=(6,6))
    im = plt.imshow(cluster_probs_matrix, cmap='viridis', aspect='equal')
    plt.title('Probability Map', fontsize=14)
    plt.axis('off')
    plt.colorbar(im, shrink=1, fraction=0.056, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{plot_output_name}_probability_map.pdf",dpi=200, bbox_inches='tight')
    plt.close(fig)

    # --- 4. Probability Map for each classes ---
    # --- Probability map for each cluster separately ---
    for i, cls in enumerate(full_classes):
        fig = plt.figure(figsize=(7,7))
        
        prob_map = c_t[:, i].reshape((N1, N2))
        im = plt.imshow(prob_map, cmap='viridis', aspect='equal')
        
        plt.title(f'Probability Map: {cls}', fontsize=12)
        plt.axis('off')
        plt.colorbar(im, fraction=0.066, pad=0.04)
        plt.tight_layout()
        
        # Save each cluster probability map as a separate PDF
        plt.savefig(f"{plot_output_name}_probability_map_{cls}.pdf", dpi=200, bbox_inches='tight')
        plt.close(fig)

    print("Plots saved as PDF files successfully!")


# %%
#Plot scatter plot 
def plot_scatter(X, c_t, eta_k_tilde, eta_0_tilde, m_best, K, color_map):
    labels = np.argmax(c_t, axis=1)
    labels = labels.flatten()
    max_probs = np.max(c_t, axis=1)
    true_mean = np.concatenate([eta_k_tilde, eta_0_tilde], axis=0) 

    # Assign color map to each class
    colors = [color_map.get(k, 'black') for k in range(K)]  # default black for missing

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # First plot: colored by cluster label
    for k in range(K):
        idx = np.where(labels == k)[0]
        axes[0].scatter(X[idx, 0], X[idx, 1], label=f'Class {k}', alpha=0.7, color=colors[k % len(colors)])
    for k in range(K):
        axes[0].scatter(m_best[k, 0], m_best[k, 1], 
                        label=f'true_mean_{k}', 
                        alpha=1, 
                        edgecolor='black', 
                        s=100, 
                        marker='X', 
                        color=colors[k])
    
    # axes[0].legend(
    #             bbox_to_anchor=(1.05, 1),     # dịch sang phải
    #             loc='center',             # neo trên trái
    #             borderaxespad=0.,             # khoảng cách sát trục
    #             frameon=True,                 # có khung legend
    #             shadow=False,                 # không đổ bóng (tùy)
    #             fontsize=9)
    # axes[0].set_title(f"Sampled Data with K ={K} Clusters")
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    axes[0].grid(True)

    # Second plot: colored by probability of belonging to assigned cluster
    sc = axes[1].scatter(X[:, 0], X[:, 1], c=max_probs, cmap='viridis', alpha=0.7, vmin=0, vmax=1)

    plt.colorbar(sc, ax=axes[1], label='Max Probability')
    # axes[1].set_title("Points colored by cluster probability")
    axes[1].set_xlabel('Feature 1')
    axes[1].set_ylabel('Feature 2')
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

# %%
def plot_simulated_result(X, c_t, color_map, N1, N2, filename_result_cluster_map, filename_result_prob_map):
    cluster_assignments = np.argmax(c_t, axis=1)
    # cluster_assignments_matrix = cluster_assignments.reshape(N1, N2)
    cluster_assignments_matrix = cluster_assignments.reshape(N2, N1)
    cluster_probs = np.max(c_t, axis=1)
    # cluster_probs_matrix = cluster_probs.reshape(N1, N2)
    cluster_probs_matrix = cluster_probs.reshape(N2, N1)

    #assign colors 
    n_clusters = c_t.shape[1]
    identified_classes_list = np.unique(cluster_assignments)
    
    for k in identified_classes_list:
        if k >= K_tilde:
            color_map[k] = to_hex(plt.cm.tab20(k % 20))

    # Create color list
    colors = [color_map.get(i, 'white') for i in range(n_clusters)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5, 1), n_clusters)
    
    #------ Cluster map -------- 
    fig, ax = plt.subplots(figsize=(6, 6))
    im1 = ax.imshow(cluster_assignments_matrix, cmap=cmap, norm=norm, interpolation='nearest' )
    # axes[1].set_title('Clustered Map')
    ax.axis('off')
    
    cbar1 = fig.colorbar(im1, ax=ax, shrink=0.64, ticks=np.arange(n_clusters))
    cbar1.ax.set_yticklabels([str(i) for i in range(n_clusters)])
    
    plt.show()
    fig.savefig(filename_result_cluster_map, dpi =300, bbox_inches="tight")
    plt.close(fig)

    #---------Probability map ----------
    fig, ax = plt.subplots(figsize=(6, 6))
    im2 = ax.imshow(cluster_probs_matrix, cmap='viridis',vmin=0, vmax=1)
    # axes.set_title('Probability Map')
    ax.axis('off')
    fig.colorbar(im2, ax=ax, shrink=0.64)
    
    plt.show()
    fig.savefig(filename_result_prob_map, dpi = 300, bbox_inches="tight")
    plt.close(fig)
    
    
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
# ''' This is the code for plotting labeled pretraining data - Bao's version'''
# def plot_pretraining_map_with_legend(Y_tilde, target_variable_name, coords_tilde, classes, class_color_dict):

#     #Plot the labeled PRETRAINING map with class colors.
#     # 1. Create class-to-index mapping based on master class list,
#     class_to_index = {cls: i for i, cls in enumerate(classes)}

#     #2. Map class labels to indices, drop invalid rows
#     Y_mapped = Y_tilde[target_variable_name].map(class_to_index)
#     valid_mask = ~Y_mapped.isna()
#     Y_int = Y_mapped[valid_mask].astype(int).values
#     coords_filtered = np.array(coords_tilde)[valid_mask.values]

#     # 3. Create full-size matrix and assign values at known coordinates,
#     N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0) + 1
#     print( N1_tilde, N2_tilde)
#     label_matrix = np.full((N1_tilde, N2_tilde), -1)  # fill with "Unavailable",

#     for (x, y), label in zip(coords_filtered, Y_int):
#         label_matrix[x, y] = label  # note: y, x because of imshow shape"
        
#     # 4. Build colormap,
#     custom_colors = [class_color_dict[c] for c in classes]
#     custom_colors_with_unavailable = ["#ffffff"] + custom_colors
#     class_names_with_unavailable = ["Unavailable"] + classes

#     cmap_custom = ListedColormap(custom_colors_with_unavailable)
#     norm = BoundaryNorm(np.arange(-0.5, len(classes) + 0.5), cmap_custom.N)

#     handles = [mpatches.Patch(color=custom_colors_with_unavailable[i], label=class_names_with_unavailable[i]) for i in range(len(class_names_with_unavailable))]
    
#     # 5. Plotting\n",
#     fig, ax = plt.subplots(figsize=(7, 7))
#     im = ax.imshow(label_matrix, cmap=cmap_custom, norm=norm)
#     ax.set_title('Labeled Pretraining Map')
#     ax.axis('off')

#     fig.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10, title="Classes"),
#     plt.tight_layout()
#     plt.show()


