# Define basic imports 
import cv2 as cv
import numpy as np


# Define fs imports 
from .base_function import BasePP



class Thresholding(BasePP):

    def __init__(self):
        pass



    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
        """     
            Function aimed to apply 
            data thresholding 

            Params:
                src(np.ndarray):
                    The input image
                params(dict):
                    The configuration dict
            Returns:
                thresh(np.ndarray):
                    The thresholded image
        """
        
        # Define the tresholding
        _,thresh = cv.threshold(src, **params)

        return thresh