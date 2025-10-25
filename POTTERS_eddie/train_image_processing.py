# %% [markdown]
# ***This is the file to preprocess the TRAINING data. It returns the data combining images from different time_months***
# 
# We remove some clouds from the image, then combine images at different time period using the median and print out the composite data as an array.

# %%
# %pip install pystac-client odc-stac xarray rioxarray numpy cartopy odc-algo matplotlib

# %%
from pystac.client import Client
from odc.stac import load, configure_rio
import xarray as xr
import rioxarray
import numpy as np
import cartopy.crs as ccrs
from odc.algo import to_rgba
import matplotlib.pyplot as plt 
import pandas as pd

# %%
#filters: filter cloud percentage
def test_parameters(stac_client, 
                    collection, 
                    bbox_Borders, 
                    filters,
                    test_months,
                    selected_bands):
    
    month_datasets = []
    fig = plt.figure(figsize=(12,8))
    
    for test_month in test_months: 
        query = stac_client.search(collections=[collection], bbox=bbox_Borders, query=filters ,datetime=test_month)
        first_item = next(query.items()).to_dict()
        # Get the first item from the search results
        item = next(query.items())
        data = load(query.items(), bands=selected_bands, bbox=bbox_Borders, groupby="solar_day", chunks={'x':5120, 'y':5120})
        # Select pixels classified as no data (0), cloud shadow (3), medium prob cloud (8), high prob cloud (9), thin cirrus (10), snow (11) and set to nodata
        data['cloud_mask'] = xr.where(data['scl'].isin([0, 3, 8, 9, 10, 11]),np.nan,1)  #If pixels classified as 0,3,6,8,9,10,11 then set it = NaN, otherwises, set = 1
        image_bands = [x for x in list(data.data_vars) if x not in ["scl", "cloud_mask"]]
        for band in image_bands:
            data[band] = data[band]*data['cloud_mask']
        data = data.drop_vars(['scl', 'cloud_mask'])

        ''' Need to make this automatic based on month '''
        # data = data * 0.0001  # for images before 2022 scaling = 10000, no offset. after 2022: scaling = 10000, offset = 0.1 (see next line)
        data = data * 0.0001 - 0.1 # re-normalise using offset and scaling
        
        oneimg = data.isel(time=0)
        red_one_img = np.array(oneimg.red.values)
    
        data_median = data.median(dim='time')

        ''' Create a plot of the satellite images we use for each respective time period '''
        ''' We combine the image based on the median as it is more stable than the mean'''
        img_composite = np.zeros((red_one_img.shape[0],red_one_img.shape[1],3))
        for i in range(3):
            img_composite[:,:,i] = data_median[selected_bands[i]]
        plt.subplot(1, len(test_months), test_months.index(test_month)+1)
        plt.imshow((img_composite*4 * 255).astype(np.uint8),vmin=0, vmax=255)

        ''' Rename the variables so we can merge them later '''
        for x in list(data_median.data_vars):
            data_median[x + '_' + str(test_months.index(test_month))] = data_median[x]
            data_median = data_median.drop([x])
        month_datasets.append(data_median)

    plt.show()

    data = xr.merge(month_datasets)  #combine images at different time periods together

    N1, N2 = red_one_img.shape

    data = data.to_dataframe().reset_index()

    X  = pd.DataFrame([])
    for j in range(len(test_months)):
        for i in range(len(selected_bands)-1): # minus 1 as we don't want to include the scl colour channel (only used for the cloud)
            X[selected_bands[i]+'_'+str(j)] = data[selected_bands[i]+'_'+str(j)]

    return np.array(X), N1, N2


