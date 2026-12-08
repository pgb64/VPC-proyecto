# Define basic imports
import cv2 as cv
import numpy as np 
import matplotlib.pyplot as plt

# Fs imports 
from .pps_functions import Thresholding, KMeans, GMM, Watershed



class Segmentation():

    def __init__(self):
    
        # Define the available operations
        self.operations = {
            "thresholding": Thresholding(),
            "kmeans": KMeans(),
            "gmm": GMM(),
            "watershed": Watershed()
        }



    
    def __call__(self, x:list[np.ndarray], configs:dict[str, list[dict]])->np.ndarray:


        # Copy input image
        outputs = [img.copy() for img in x]

        # Iterate over preprocessing operations
        for operation, params_list in configs.items():

            # Info print
            print(f' ·(segmentation) Conducting ({operation})')

            # Check operation
            if operation not in self.operations:
                raise ValueError(
                    f"Unknown segmentation operation: {operation}"
                )

            # Retrieve function
            function = self.operations[operation]

            # Define storage
            procesed_images = []

            # Apply per image
            for img in outputs:
                # Apply params and get output
                processed = function(src = img, params = params_list)
                # Store it
                procesed_images.append(processed)

            # Update output
            outputs = procesed_images


        return outputs
