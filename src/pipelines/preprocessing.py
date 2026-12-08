# Define basic imports
import numpy as np 
import matplotlib.pyplot as plt

# Fs imports 
from .pps_functions import NoiseRemoval, SPCSwitch, CHSelection, MeanFilter, GaussianFilter, MedianFilter, BilateralFilter




class Preprocessing():

    def __init__(self):

            # Define the available operations
            self.operations = {
                "noise_removal": NoiseRemoval(),
                "color_conversion": SPCSwitch(),
                "channel_selection": CHSelection(),
                "mean_filter": MeanFilter(),
                "gaussian_filter": GaussianFilter(),
                "median_filter": MedianFilter(),
                "bilateral_filter": BilateralFilter()
            }


    
    def __call__(self, x:list[np.ndarray], configs:dict[str, list[dict]])->np.ndarray:

        # Copy input image
        outputs = [img.copy() for img in x]

        # Iterate over preprocessing operations
        for operation, params_list in configs.items():

            # Info print
            print(f'  ·(preprocessing) Conducting ({operation})')

            # Check operation
            if operation not in self.operations:
                raise ValueError(
                    f"Unknown preprocessing operation: {operation}"
                )

            # Retrieve function
            function = self.operations[operation]
            processed_images = []

            # Apply to all images
            for img in outputs:

                # Apply params and get output
                processed = function(src = img, params = params_list)
                # Store in processed
                processed_images.append(processed)
            # Update output
            outputs = processed_images

        return outputs