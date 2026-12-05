# Define basic imports
import cv2 as cv
import numpy as np


class Utils:

    @staticmethod
    def switch_space(img:np.ndarray, flag:int)->np.ndarray:
        """  
            Function aimed to switch the color
            space


            Params:
                img(np.ndarray):
                    The input image
                flag(int):
                    The flag
            Returns:
                output(np.ndarray):
                    The output image
        """

        # Switch the space
        new_space = cv.cvtColor(src = img, code = flag) 
        return new_space