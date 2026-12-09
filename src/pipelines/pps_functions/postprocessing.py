# Define basic imports 
import cv2 as cv
import numpy as np


# Define fs imports 
from .base_function import BasePP


class Morfo(BasePP):

    """     
        Function aimed to conduct a morfological 
        operation over a previosuly computated
        mask 
    """

    def __init__(self):
        pass


    def forward(self, src:np.ndarray, params:dict):
        """    
            Params:
                src(np.ndarray):
                    The input image
                params(dict):
                    The configuration dict           
        """
        # Get ksize  and op from params
        ksize = params.get("ksize")
        morfo = params.get("op")
        config = params.get("config")

        # Define kernel 
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,ksize)

        # Select the operation
        match(morfo.lower()):
            case "erode":
                output = cv.erode(src = src, kernel = kernel, **config)
            case "dilation":
                output = cv.dilate(src = src, kernel = kernel, **config)
            case "opening":
                output = cv.morphologyEx(src = src, op = cv.MORPH_OPEN, kernel = kernel, **config)
            case "closing":
                output = cv.morphologyEx(src = src, op = cv.MORPH_CLOSE, kernel = kernel, **config)
            case _:
                raise ValueError(f"Unknown morphological operation: {morfo}")


        return output