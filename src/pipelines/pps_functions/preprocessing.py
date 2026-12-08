# Define basic imports 
import cv2 as cv

# Define fs imports 
from .base_function import BasePP


# Define basic imports 
import cv2 as cv
import numpy as np 

# Fs imports
from .base_function import BasePP




class SPCSwitch(BasePP):
    def __init__(self):
            pass
    
    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
        """
            Params:
                src(np.ndarray):
                    The input image
                params(dict):
                    The dictionary of params

            Returns:
                x(np.ndarray):
                    The selected channel
        """

        # Get seeked channel 
        code = getattr(cv, params.get('name', 0))
        return cv.cvtColor(src = src, code = code)


class CHSelection(BasePP):
    def __init__(self):
        pass

    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
            """
                Params:
                    src(np.ndarray):
                        The input image
                    params(dict):
                        The dictionary of params
    
                Returns:
                    x(np.ndarray):
                        The selected channel
            """

            # Get selected indx
            idx = params.get('ch', 0)
    
            # Check dims
            dims = src.shape[-1]

            # Channel selection
            if dims <= idx:
                return None
            else:
                return src[:,:,idx]


class NoiseRemoval(BasePP):

    def clean_exclusion(self, mask: np.ndarray) -> np.ndarray:
        """
            Params:
                mask(np.ndarray):
                    The given mask
        
            Returns:
                image(np.ndarray):
                    The cleaned image
        """
        # Set mask as uint8
        mask = mask.astype(np.uint8)
        # Remove isolated points (opening)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        opened_mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, kernel)


        return opened_mask

    def noise_removal(self, src: np.ndarray) -> np.ndarray:
        """
            Function designed to conduct noise removal.

            Params:
                src (np.ndarray): Input image.

            Returns:
                cleaned(np.ndarray):
                    Image after noise removal. (H, W, C)
        """

        # Apply Gaussian blur.
        smoothed = cv.GaussianBlur(src, (3, 3), 0.5)
        # Appy bilateral filter
        smoothed = cv.bilateralFilter(smoothed, 7, 10.0, 6.0)
        # Swith color space
        h, s, v = cv.split(cv.cvtColor(src = smoothed, code =  cv.COLOR_RGB2HSV))


        # Detect blue sky and whitish regions connected to the top edge.
        blue = (h >= 75) & (h <= 135) & (s >= 35) & (v >= 60)
        light = (s < 45) & (v > 190)
        sky = (blue | light)


        # Protect greenish tones near yellow regions.
        yellow = (h >= 24) & (h <= 34) & (s >= 95) & (v >= 80)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        near_yellow = cv.dilate(yellow.astype(np.uint8), kernel) > 0
        protect_green = near_yellow & (h >= 23) & (h <= 46) & (s >= 65) & (v >= 55)

        # Get removable greens
        green = (h >= 40) & (h <= 85) & (s >= 30) & (v >= 35)
        green = self.clean_exclusion(green & ~protect_green)

        # Remove brown regions, such as soil and wood, using adjustable parameters.
        brown_hue_min, brown_hue_max = 5, 25
        brown_sat_min, brown_sat_max = 40, 130
        brown_val_min, brown_val_max = 40, 160

        brown = (
            (h >= brown_hue_min) & (h <= brown_hue_max)
            & (s >= brown_sat_min) & (s <= brown_sat_max)
            & (v >= brown_val_min) & (v <= brown_val_max)
        )

        # Also protect reddish tones close to highly saturated red regions.
        red = (s >= 100) & (v >= 50)
        near_red = cv.dilate(red.astype(np.uint8), kernel) > 0
        protect_red = near_red & ((h <= 25) | (h >= 170)) & (s >= 65) & (v >= 45)

        # Exclude protected regions
        brown = self.clean_exclusion(brown & ~protect_green & ~protect_red)
        sky = sky & ~protect_green & ~protect_red

        # Combine wood, sky and environment exclusion
        sky = sky.astype(np.bool)
        green = green.astype(np.bool)
        brown = brown.astype(np.bool)
        preserve = ~(sky | green | brown)


        mask = np.zeros_like(src)
        # Indices
        indices = (h>75) & (h<=255)

        # Apply mask to smoothed picture
        cleaned = smoothed.copy()
        cleaned[indices] = 0

    
        return cleaned


    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
        """
            Params:
                src(np.ndarray):
                    The input image
                params(dict):
                    The dictionary of params

            Returns:
                x(np.ndarray):
                    The modified image
        
        """

        # Call denoising
        x = self.noise_removal(src = src, **params)
        return x