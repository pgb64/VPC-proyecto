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
    def forward(self, x:np.ndarray):
        """
            Applies the function to the input image.

            Params:
                x (np.ndarray): 
                    The input image

            Returns:
                output(np.ndarray):
                    The output array
        """
        pass

    def __call__(self, x:np.ndarray)->np.ndarray:
        """  
            Function aimed to avoid
            explicitly call forward

            Params:
                x(np.ndarray):  
                    The input image
            Returns:
                x(np.ndarray):
                    The output image
        """

        # Call forward
        self.forward(x = x)

        return x

