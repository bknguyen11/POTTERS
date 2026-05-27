# %% [markdown]
# ***This is the file to preprocess the PRETRAINING data. This returns the data combining images from different time_months***
# 
# We Load the label data and merge it with the satellite image to get the label for each pixel point.
# 
# This has 3 functions: 
# - `pretrain_satellite_image_data` returns the image after processing (remove clouds, geographical techniques)
# - `get_labelled_pretraining_data` returns X_tilde, coords_tilde, Y_tilde, classes, K (WITH DROPPING NAs)
# - `plot_labels_on_satellite` returns the labelled map on the satellite image

# %%
from pystac.client import Client
from odc.stac import load, configure_rio
import xarray as xr
import rioxarray
import numpy as np
import cartopy.crs as ccrs
from odc.algo import to_rgba

import matplotlib.pyplot as plt 

import json
import geojson
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
import matplotlib.patches as mpatches

# %% [markdown]
# # 1. 
# 

# %%
#filters: filter cloud percentage
def pretraining_satellite_image_data(stac_client, 
                           collection, 
                           bbox_Borders, 
                           filters, 
                           test_months, 
                           selected_bands,
                           filename_output):
    
    month_datasets = []
    img_composites = []
    season_map = {
            test_months[0]: "spring",
            test_months[1]: "summer",
            test_months[2]: "autumn"}
    
    for test_month in test_months: 
        query = stac_client.search(collections=[collection], bbox=bbox_Borders, query=filters ,datetime=test_month)
        first_item = next(query.items()).to_dict()
        
        # Get the first item from the search results
        item = next(query.items())
        data = load(query.items(), bands=selected_bands, bbox=bbox_Borders, groupby="solar_day", chunks={'x':5120, 'y':5120})
        
        # Select pixels classified as no data (0), cloud shadow (3), medium prob cloud (8), high prob cloud (9), thin cirrus (10), snow (11) and set to nodata
        data['cloud_mask'] = xr.where(data['scl'].isin([0, 3, 8, 9, 10, 11]),np.nan,1)
        image_bands = [x for x in list(data.data_vars) if x not in ["scl", "cloud_mask"]]
        for band in image_bands:
            data[band] = data[band]*data['cloud_mask']
        data = data.drop_vars(['scl', 'cloud_mask'])

        ''' Need to make this automatic based on month '''
        # data = data * 0.0001  # for images before 2022 scaling = 10000, no offset. after 2022: scaling = 10000, offset = 0.1 (see next line)
        data = data * 0.0001 - 0.1  # re-normalise using offset and scaling
        
        oneimg = data.isel(time=0)
        red_one_img = np.array(oneimg.red.values)
    
        data_median = data.median(dim='time')

        ''' Create a plot of the satellite images we use for each respective time period '''
        img_composite = np.zeros((red_one_img.shape[0],red_one_img.shape[1],3))
        for i in range(3):
            img_composite[:,:,i] = data_median[selected_bands[i]]
            
        img_composites.append(img_composite)
        season_name = season_map[test_month]
            
        fig_month, ax = plt.subplots(figsize=(8, 8),dpi=400)
        ax.imshow((img_composite * 4 * 255).astype(np.uint8), vmin=0, vmax=255)
        ax.axis('off')
        # ax.set_title(test_month)
        fig_month.savefig(f"{filename_output}_{season_name}.pdf", dpi=300, bbox_inches='tight')
        plt.close(fig_month)
        
        ''' Rename the variables so we can merge them later '''
        for x in list(data_median.data_vars):
            data_median[x + '_' + str(test_months.index(test_month))] = data_median[x]
            data_median = data_median.drop([x])
        month_datasets.append(data_median)

    #Combine all the plot into 1 figure 
    fig_combined, axes = plt.subplots(1, len(test_months), figsize=(6 * len(test_months), 6),dpi=400)

    for i, (test_month, img_composite) in enumerate(zip(test_months, img_composites)):
        axes[i].imshow((img_composite * 4 * 255).astype(np.uint8), vmin=0, vmax=255)
        # axes[i].axis('off')
        # axes[i].set_title(test_month)

    plt.tight_layout()
    fig_combined.savefig(f"{filename_output}.pdf", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig_combined)
    plt.show()

    # Combine images at different time periods together
    data = xr.merge(month_datasets)  

    return data, img_composite

# %% [markdown]
# # 2. 

# %%
''' NOTE: DROP NAs if the pixel has no label - Original version. 
If don't want to DROP NAs, in line 24, delete .dropna()'''

def get_labelled_pretraining_data(stac_client, 
               collection, 
               bbox_Borders, 
               filters, 
               test_months, 
               selected_bands,
               label_file_name, 
               target_variable_name,
               class_color_dict):

    D_tilde = len(selected_bands)-1
    dat, image_composite = pretraining_satellite_image_data(stac_client, collection, bbox_Borders, filters, test_months, selected_bands)
    
    ''' GET THE LABELS '''
    df = gpd.read_file(label_file_name)     #Load the labelled data 
    df_reprojected = df.to_crs(epsg=32630)
    df_reprojected[target_variable_name] = (df_reprojected[target_variable_name]
                                            .astype(str)
                                            .str.strip())
    colors = df_reprojected[target_variable_name].map(class_color_dict)
    colors = colors.fillna("#cccccc") 
    df_reprojected.plot(color=colors)
    # df_reprojected.plot(column = target_variable_name) # PLOT: if you want to see the polygons
    
    classes = list(set(df_reprojected[target_variable_name]))
    # classes = sorted(list(set(df_reprojected[target_variable_name])))
    print('\nClasses existing in labelled data: ',classes)
    
    # data_pd = dat.to_dataframe().reset_index().dropna()
    data_pd = dat.to_dataframe().reset_index()
    data_pd['coords'] = list(zip(data_pd['x'],data_pd['y'])) #Creates a new column coords that contains a tuple of (x, y) for each row
    data_pd['coords'] = data_pd['coords'].apply(Point)  #make GeoDataFrame 

    data_gpd = gpd.GeoDataFrame(data_pd, geometry='coords', crs=df_reprojected.crs)
    
    ''' Perform spatial join to match points and polygons, giving a dataframe with labelled coordinates '''
    data_tilde = gpd.tools.sjoin(data_gpd, df_reprojected, predicate="intersects", how='inner')   #first choice: predicate = "within"
    ''' ################## '''
    data_tilde = data_tilde.drop_duplicates(subset=['x', 'y'], keep='first')  #deduplicate 
    ''' ################# '''
    data_tilde = data_tilde.sort_values(by=['x','y']).reset_index(drop=True)
    
    data_tilde = data_tilde.drop(columns=['index_right'])
    # data_tilde = data_tilde.dropna()

    classes_used = list(set(data_tilde[target_variable_name]))  
    # classes_used = sorted(list(set(data_tilde[target_variable_name])))
    if "Unclassified" in classes_used:
        classes_used.remove("Unclassified")
    print('\nClasses used are after processing: ',classes_used)
    class_to_idx = {cls: i for i, cls in enumerate(classes_used)}
    print("Mapping:", class_to_idx)

    K=len(classes_used)
    if pd.isnull(classes_used).any():
        K -= 1

    # add a plot here
    Y_tilde = pd.DataFrame([])
    Y_tilde[target_variable_name] = data_tilde[target_variable_name]
    
    X_tilde  = pd.DataFrame([])
    for j in range(len(test_months)):
        for i in range(len(selected_bands)-1):
            X_tilde[selected_bands[i]+'_'+str(j)] = data_tilde[selected_bands[i]+'_'+str(j)]

    # coords_tilde = pd.DataFrame([])
    
    # distinct_x_values = list(set(data_tilde['x']))  #set() removes duplicates, then list() converts to list
    # distinct_x_values_sorted = sorted(distinct_x_values)
    # class_to_index_x = {name: idx for idx, name in enumerate(distinct_x_values_sorted)}  
    # coords_tilde['x_val'] = data_tilde['x'].map(class_to_index_x)  #replaces value x by applying a mapping to class_to_index
    
    # distinct_y_values = list(set(data_tilde['y']))
    # distinct_y_values_sorted = sorted(distinct_y_values)
    # class_to_index_y = {name: idx for idx, name in enumerate(distinct_y_values_sorted)}  
    # coords_tilde['y_val'] = data_tilde['y'].map(class_to_index_y)
    
    coords_tilde = pd.DataFrame([])
    
    distinct_x_values_sorted = sorted(list(set(data_pd['x'])))      # Dùng toàn bộ ảnh để tạo mapping nhất quán
    distinct_y_values_sorted = sorted(list(set(data_pd['y'])))
    class_to_index_x = {name: idx for idx, name in enumerate(distinct_x_values_sorted)}
    class_to_index_y = {name: idx for idx, name in enumerate(distinct_y_values_sorted)}
    
    # Map labeled pixels theo index của toàn ảnh
    coords_tilde['x_val'] = data_tilde['x'].map(class_to_index_x)
    coords_tilde['y_val'] = data_tilde['y'].map(class_to_index_y)
    
    ###################
    print("data_pd x unique:", len(set(data_pd['x'])), 
        "range:", data_pd['x'].min(), "→", data_pd['x'].max())
    print("data_tilde x unique:", len(set(data_tilde['x'])),
        "range:", data_tilde['x'].min(), "→", data_tilde['x'].max())

    # Kiểm tra labeled pixels có nằm đúng trong grid không
    coords_arr = np.array(coords_tilde)
    print("coords_tilde max:", coords_arr.max(axis=0))
    print("coords_tilde min:", coords_arr.min(axis=0))
    print("Unique pairs:", len(set(map(tuple, coords_arr))))
    print("Total rows:", len(coords_arr))

    return X_tilde, coords_tilde, Y_tilde, classes_used, K, data_tilde

# %% [markdown]
# # 3.

# %%
''' PLOT THE LABELLED MAP '''
def plot_labels_on_satellite(img_composite, data, data_tilde, target_variable_name, class_color_dict):
    H, W = img_composite.shape[:2]

    # --- Grey background ---
    background = np.ones((H, W, 3), dtype=np.uint8) * 240

    # --- Prepare label colors ---
    labels = data_tilde[target_variable_name].tolist()
    colors = [class_color_dict.get(l, "#FFFFFF") for l in labels]  # NaN → white

    # --- Build lookup from coords → pixel index
    x_coords = data['x'].values
    y_coords = data['y'].values
    x_to_idx = {v: i for i, v in enumerate(x_coords)}
    y_to_idx = {v: i for i, v in enumerate(y_coords)}

    xs = data_tilde['x'].map(x_to_idx).values
    ys = data_tilde['y'].map(y_to_idx).values

    # # --- Make overlay ---
    overlay = background.copy()
    for (x, y, col) in zip(xs, ys, colors):
        if pd.notna(x) and pd.notna(y):
            xi, yi = int(x), int(y)
            if 0 <= yi < H and 0 <= xi < W:
                overlay[yi, xi, :] = np.array(colors.to_rgb(col))

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_composite.astype(np.uint8), alpha=0.7)  # satellite
    ax.imshow(overlay, alpha=0.6)                         # labels

    patches = [mpatches.Patch(color=c, label=l) for l, c in class_color_dict.items()]
    patches.append(mpatches.Patch(color="#FFFFFF", label="No Label"))
    ax.legend(handles=patches, loc='center left', bbox_to_anchor=(1.05, 0.5), frameon=False, fontsize=12)

    # ax.set_axis_off()
    plt.title("Labelled Pixels on Satellite Image")
    plt.tight_layout()
    plt.show()


# %%
''' NOTE: This is the version when we need to cut some part of the satellite image that only in the labelled polygon - version 2'''

def get_to_plot_labelled_pretraining_data(stac_client, collection, bbox_Borders, filters, test_months, selected_bands,
                                 label_file_name, target_variable_name):
    # Import the satellite image
    data = pretraining_satellite_image_data(stac_client, collection, bbox_Borders, filters, test_months, selected_bands)
    # Flatten satellite data to dataframe
    data_pd = data.to_dataframe().reset_index()
    # Xóa dòng thiếu dữ liệu theo các band hiện có (bỏ band cuối cùng nếu là thời gian, target,...)
    bands_for_check = [b for b in selected_bands if b in data_pd.columns]
    data_pd = data_pd.dropna(subset=bands_for_check)
    data_pd = data_pd.drop_duplicates(subset=['x','y'])
    
    
    # Import the labeled data (shapefile, geojson...)
    df = gpd.read_file(label_file_name)
    # Convert to satellite data coordiate system 
    try:
        df_reprojected = df.to_crs(data.crs)
    except Exception:
        df_reprojected = df.to_crs(epsg=32630)  
    print('\nClasses existing in labelled data: ', sorted(df_reprojected[target_variable_name].unique()))
    
    
    # Creat 'coords' column 
    data_pd['coords'] = data_pd.apply(lambda r: Point(r['x'], r['y']), axis=1)
    data_gpd = gpd.GeoDataFrame(data_pd, geometry='coords', crs=df_reprojected.crs)
    
    # Spatial join between satellite image vs labeled data
    labelled = gpd.sjoin(data_gpd, df_reprojected, predicate="within", how='inner')  #inner -> only take the points also in the labeled data
    
    # Determine min/max of x,y coordiate that has label to create bounding box
    min_x, max_x = labelled['x'].min(), labelled['x'].max()
    min_y, max_y = labelled['y'].min(), labelled['y'].max()
    
    # List all the satisfied x,y inside the bounding box label
    sat_x_vals = np.sort(data_pd['x'].unique())
    sat_y_vals = np.sort(data_pd['y'].unique())
    
    x_vals = sat_x_vals[(sat_x_vals >= min_x) & (sat_x_vals <= max_x)]
    y_vals = sat_y_vals[(sat_y_vals >= min_y) & (sat_y_vals <= max_y)]
    
    # Create full grid (x,y) that is inside bounding box
    full_grid = pd.DataFrame([(x, y) for x in x_vals for y in y_vals], columns=['x', 'y'])
    
    # Map the coordiate to index 0,1,..,N-1
    x_to_idx = {x_val: idx for idx, x_val in enumerate(x_vals)}
    y_to_idx = {y_val: idx for idx, y_val in enumerate(y_vals)}
    
    full_grid['x_val'] = full_grid['x'].map(x_to_idx)
    full_grid['y_val'] = full_grid['y'].map(y_to_idx)
    
    # Combine full grid with label data ( NaN for points have no label) - prepare for creating coords_tilde and Y_tilde
    labelled_points = labelled[['x', 'y', target_variable_name]]  #label pixels in the grid with its label
    merged = pd.merge(full_grid, labelled_points, on=['x', 'y'], how='left')
    merged = merged.drop_duplicates(subset=['x', 'y'])
    
    # Create coords_tilde 
    coords_tilde = merged[['x_val', 'y_val']]
    
    # Create Y_tilde (with NaN)
    Y_tilde = pd.DataFrame({target_variable_name: merged[target_variable_name]})
    
    # Create X_tilde by filter data_pd containing points inside the bounding box
    data_subset = data_pd[(data_pd['x'] >= min_x) & (data_pd['x'] <= max_x) & 
                          (data_pd['y'] >= min_y) & (data_pd['y'] <= max_y)]
    # Map x,y with x_val, y_val
    data_subset['x_val'] = data_subset['x'].map(x_to_idx)
    data_subset['y_val'] = data_subset['y'].map(y_to_idx)
    
    # Combine satellite image vs full_grid (NaN if missing) -> để chắc chắn đủ dữ liệu 
    full_grid_coords = full_grid[['x_val','y_val']]
    merged_features = pd.merge(full_grid_coords, data_subset, on=['x_val','y_val'], how='left')
    
    # Select feature columns needed to put in the X_tilde
    feature_cols = [col for col in selected_bands if col in merged_features.columns]
    X_tilde = merged_features[feature_cols]
    
    # Classes after processing
    classes = sorted(labelled[target_variable_name].dropna().unique())
    print('\nClasses used are after processing: ',classes)
    K_tilde = len(classes)
        
    return X_tilde, coords_tilde, Y_tilde, classes, K_tilde



