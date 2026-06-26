**Scalable Bayesian Spatial Mixture Modelling for Remote Sensing Image Segmentation**

This code was used for numerical experiment and case study experiment using POTTERS model described in the paper ***Scalable Bayesian Spatial Mixture Modelling for Remote Sensing Image Segmentation***.

We have 3 folders with a folder named `POTTERS` contains files required to run the algorithm for both cases. The two other folders named `simulation_study` and `case_study` corresponding to the Numerical Simulation Study and Case Study experiments in our paper. 

To reproduce the code, one need go to the corresponding folder and redirect to `main.ipynb` file. In the main file, all required files will be loaded. The file was designed step-by-step, so one can easily follow the workflow and run the code.   

In the `simulation_study` folder: 
- `sim_simulated_data.ipynb` is used for generating the simulated data. 
- `sim_prior_estimations.ipynb` includes functions for calculating prior parameters and the matrix Lambda

In the `case_study` folder: 
- `pretrain_image_processing.ipynb` and `train_image_processing.ipynb` includes required functions to preprocess the data. 
- `data_preprocessing.ipynb` helps run the preprocessing for both labelled external data and the target data using functions in `pretrain_image_processing.ipynb` and `train_image_processing.ipynb`. 
- `prior_estimations.ipynb` provides functions for estimating prior parameters and spatial correlation Lambda. 
- `validation.ipynb` is the place where the validation process is processed. 

In the `POTTERS` folder:
- `c_initilisation.ipynb` is used for generating the initialisation for c_0.
- `CAVI_alg.ipynb` includes functions to run CAVI algorithm.
- `plot_image.ipynb` contains functions for plots in our paper. 

The labelled data for England region can be found in the `case_study` folder. Because of the confidential reason, we cannot share the labelled data for our target region (Glensaugh), which is used for validation. 

Please get in touch with me if you have any questions or struggle to get the code running.
