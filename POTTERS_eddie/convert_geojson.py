# %% [markdown]
# # This is the file to convert the result to geojson file 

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
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import os
import geopandas as gpd

np.set_printoptions(precision=4, suppress=True)  #Set correct to 4 decimals
np.set_printoptions(threshold=20) #show 20 elements of a vector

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
# pretrain_months = ['2019-09-01/2019-11-30', '2020-03-01/2020-05-31']
pretrain_months = ['2019-09-01/2019-11-30', '2020-03-01/2020-05-31', '2020-06-01/2020-08-31']

''' Specify the name of the file containing the (pre)training data, needs to fall into the bbox defined above. '''
label_file_name_pretrain = "Living_England_test_map.geojson"

''' Specifiy the name of the target variable in the data, which contains the classes in the file specified above. '''
target_variable_name = 'A_pred'

# %% [markdown]
# ## Pretraining 

# %%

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
# Check the scale 
datetime="2019-09-01/2019-11-30"
 
query = stac_client.search(
    collections=[collection],
    bbox=bbox_pretrain,
    query=filters,
    datetime=datetime
)

items = list(query.items())

print("Number of items:", len(items))
assert len(items) > 0

item = items[0]
print("Item type:", type(item))


#Note that the datetime and processing version can be different. 
#An image captured before 2022 with processing version <04.00 will have no offset. 
#However, an image can be captured before 2022 but only processed with higher version after 2022 (in our case with England data)
baseline = item.properties.get("s2:processing_baseline")
print("Processing baseline:", baseline)

for band in selected_bands:
    asset = item.assets[band]
    raster = asset.extra_fields["raster:bands"][0]

    print(
        band,
        "scale =", raster.get("scale"),
        "offset =", raster.get("offset", 0)
    )

# %%
X_tilde = np.load("/Users/nguyenbaokhanh/Desktop/UoE-PhD/Project_1_Land_Map_Covering/POTTERS/data/X_tilde.npy")
X_tilde_df = pd.DataFrame(X_tilde)
coords_tilde = np.load("/Users/nguyenbaokhanh/Desktop/UoE-PhD/Project_1_Land_Map_Covering/POTTERS/data/coords_tilde.npy")
Y_tilde = np.load("/Users/nguyenbaokhanh/Desktop/UoE-PhD/Project_1_Land_Map_Covering/POTTERS/data/Y_tilde.npy", allow_pickle=True)
data_tilde = np.load("/Users/nguyenbaokhanh/Desktop/UoE-PhD/Project_1_Land_Map_Covering/POTTERS/data/data_tilde.npy", allow_pickle=True)
classes = np.load("/Users/nguyenbaokhanh/Desktop/UoE-PhD/Project_1_Land_Map_Covering/POTTERS/data/classes.npy", allow_pickle=True)
K_tilde = 11
Y_tilde_df = pd.DataFrame(Y_tilde, columns=["A_pred"])

# %% [markdown]
# We would expect an image made of a full grid, however, some pixels may not be observed due to removal by the cloud cover algorithm. This may impact the estimation of Lambda below, so we check the values here:

# %%
N1_tilde, N2_tilde = np.array(coords_tilde).max(axis=0)
print('Expected number of labelled data points:',(N1_tilde+1)*(N2_tilde+1))
print('Observed number of labelled data points:',len(Y_tilde))

# %% [markdown]
# ## Training data


# %%
''' Specifiy the boundaries of a domain of interest for which labelling is desired. '''
bbox_target = [-2.60, 56.85, -2.50, 56.95]   # Glensaugh
test_months = ['2023-09-01/2023-11-30', '2024-03-01/2024-05-31', '2024-06-01/2024-08-31']

# %%
# Check the scale 

datetime="2024-06-01/2024-08-31"

query = stac_client.search(
    collections=[collection],
    bbox=bbox_target,
    query=filters,
    datetime=datetime
)

items = list(query.items())

print("Number of items:", len(items))  #print the number of items after the search 
assert len(items) > 0  #Stop if no items were found 

item = items[0]
print("Item type:", type(item)) #take the first item and check the type of item 


baseline = item.properties.get("s2:processing_baseline") #search on properties on STAC the processing version 
print("Processing baseline:", baseline)    #it returns version 05.11, we need to add the offset 


for band in selected_bands:
    asset = item.assets[band]
    raster = asset.extra_fields["raster:bands"][0]

    print(
        band,
        "scale =", raster.get("scale"),
        "offset =", raster.get("offset", 0)  #get the offset, if None, return 0
    )

# %%
X = np.load("/Users/nguyenbaokhanh/Desktop/UoE-PhD/Project_1_Land_Map_Covering/POTTERS/data/X.npy")
N1 = 1118
N2 = 617
N = N1 * N2

print(X.shape)
print(N)

# %%
c_best= np.load("c_best_England_Glensaugh_54630824.npy")
classes_list = classes.tolist()

# %% [markdown]
# # CONVERT TO GEOJSON 

# %%
def convert_to_geojson(stac_client, 
                    collection, 
                    bbox_Borders, 
                    filters,
                    test_months,
                    selected_bands,
                    c_best, classes):
    month_datasets = []
    
    for test_month in test_months: 
        
        query = stac_client.search(
            collections=[collection], 
            bbox=bbox_Borders, 
            query=filters,
            datetime=test_month
        )

        items = list(query.items())
        item = items[0]

        # Extract metadata
        tile_id = item.properties.get("s2:mgrs_tile", None)  #get the Tile ID
        uuid = item.id   #Universally Unique Identifier

        data = load(
            items, 
            bands=selected_bands, 
            bbox=bbox_Borders, 
            groupby="solar_day",
            chunks={'x':5120, 'y':5120}
        )

        # Cloud mask
        data['cloud_mask'] = xr.where(
            data['scl'].isin([0,3,8,9,10,11]),
            np.nan,
            1
        )

        image_bands = [x for x in list(data.data_vars) if x not in ["scl", "cloud_mask"]]

        for band in image_bands:
            data[band] = data[band] * data['cloud_mask']

        data = data.drop_vars(['scl', 'cloud_mask'])

        # reflectance scaling
        data = data * 0.0001 - 0.1

        oneimg = data.isel(time=0)
        red_one_img = np.array(oneimg.red.values)

        data_median = data.median(dim='time')

        # rename bands
        for x in list(data_median.data_vars):
            data_median[x + '_' + str(test_months.index(test_month))] = data_median[x]
            data_median = data_median.drop([x])

        month_datasets.append(data_median)

    # merge months
    data = xr.merge(month_datasets)

    N1, N2 = red_one_img.shape

    # convert to dataframe
    data = data.to_dataframe().reset_index()

    # Create feature matrix
    X = pd.DataFrame([])

    for j in range(len(test_months)):
        for i in range(len(selected_bands)-1):
            X[selected_bands[i]+'_'+str(j)] = data[selected_bands[i]+'_'+str(j)]

    # Extract spatial metadata
    Easting = data["x"]
    Northing = data["y"]

    Pixel_ID = np.arange(len(data))

    # CRS
    epsg = data_median.rio.crs.to_epsg()

    # Geometry
    geometry = gpd.points_from_xy(Easting, Northing)

    # Build GeoDataFrame
    X_gdf = gpd.GeoDataFrame(
        {
            "Pixel_ID": Pixel_ID,
            "Easting": Easting,
            "Northing": Northing,
            "Tile_ID": tile_id,
            "UUID": uuid
        },
        geometry=geometry,
        crs=f"EPSG:{epsg}"
    )

    # Add spectral features
    for col in X.columns:
        X_gdf[col] = X[col]
    
    # Add label to the data frame 
    cluster_assignments = np.argmax(c_best, axis=1)
    X_gdf["Class_index"] = cluster_assignments
    
    classes_list = classes.tolist()
    full_classes = classes_list.copy()
    identified_classes_list = np.unique(cluster_assignments)
    for k in identified_classes_list:
        if k >= len(full_classes):
            new_cls = f"Cluster_{k}"
            full_classes.append(new_cls)
    X_gdf["Land_cover_type"] = [full_classes[i] for i in X_gdf["Class_index"]]
        
    cluster_probs = np.max(c_best, axis=1)
    X_gdf['UQ'] = cluster_probs
    
    # Export GeoJSON
    #X_gdf.to_file(output_file, driver="GeoJSON")
    # X_geojson = X_gdf.to_json()

    return X_gdf

# %%
X_gdf = convert_to_geojson(stac_client, 
                    collection, 
                    bbox_target, 
                    filters,
                    test_months,
                    selected_bands,
                    c_best, classes)

# %%
X_gdf.to_file("Glensaugh_final_map.geojson", driver="GeoJSON")


