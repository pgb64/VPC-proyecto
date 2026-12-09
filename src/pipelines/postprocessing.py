# Define basic imports
import numpy as np 
import matplotlib.pyplot as plt

# From fs
from .pps_functions import Morfo

class Postprocessing():
    

    def __init__(self):
   
               # Define the available operations
               self.operations = {
                   "morfo": Morfo()
               }
   
   
    def __call__(self, x:list[np.ndarray], configs:dict[str, list[dict]])->np.ndarray:

        # Copy input image
        outputs = [img.copy() for img in x]

        # Iterate over postprocessing operations
        for operation, params_list in configs.items():

            # Info print
            print(f'  ·(postprocessing) Conducting ({operation})')

            # Check operation
            if operation not in self.operations:
                raise ValueError(
                    f"Unknown postprocessing operation: {operation}"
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