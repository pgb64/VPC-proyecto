# Define basic imports
import numpy as np 
import matplotlib.pyplot as plt

# Fs imports 
from .pp_functions import noise_removal




class Preprocessing():

    def __init__(self):

            # Define the available operations
            self.operations = {
                "noise_removal": noise_removal
            }


    
    def __call__(self, x:np.ndarray, configs:dict[str, list[dict]])->np.ndarray:

        # Copy input image
        output = x.copy()

        # Iterate over preprocessing operations
        for operation, params_list in configs.items():

            # Check operation
            if operation not in self.operations:
                raise ValueError(
                    f"Unknown preprocessing operation: {operation}"
                )

            # Retrieve function
            function = self.operations[operation]

            # Apply params and get output
            output = function(src = output, **params_list)

        return output