# Define basic imports
import numpy as np 
from abc import ABC, abstractmethod


class BasePP(ABC):
    """
        Base class that every preprocessing inherits from.
    """

    def __init__(self):
        pass

    @abstractmethod
    def forward(self, src:np.ndarray, params:dict):
        """
            Applies the function to the input image.

            Params:
                src (np.ndarray): 
                    The input image
                params(dict):
                    The dictionary of params

            Returns:
                output(np.ndarray):
                    The output array
        """
        pass

    def __call__(self, src:np.ndarray, params:dict)->np.ndarray:
        """  
            Function aimed to avoid
            explicitly call forward

            Params:
                src(np.ndarray):  
                    The input image
                params(dict):
                    The params' dictionary
            Returns:
                x(np.ndarray):
                    The output image
        """

        # Call forward
        return self.forward(src = src, params = params)

