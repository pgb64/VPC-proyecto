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



class KMeans(BasePP):

    def __init__(self):
        pass


    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
        """
            Function aimed to segment an image
            using K-means over its color channels.
            Apple clusters are those whose center
            in 'select_ch' reaches 'min_center'

            Params:
                src(np.ndarray):
                    The input image (h, w, c)
                params(dict):
                    The configuration dict
            Returns:
                mask(np.ndarray):
                    The segmented mask (h, w)
        """

        # Get params
        chs = params.get("chs", [1, 2])
        k = params.get("k", 3)
        col = chs.index(params.get("select_ch", 1))
        min_center = params.get("min_center", 150)

        # Define features (H, W, C) -> (H*W, C)
        features = src[:, :, chs].reshape(-1, len(chs)).astype(np.float32)

        # Apply K-means
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        inertia, labels, centers = cv.kmeans(features, k, None, criteria, 10, cv.KMEANS_PP_CENTERS)

        # Keep pixels considered as apple -> index in the specified channel (study knowledge)
        mask = centers[labels.ravel(), col] >= min_center
        if params.get('inverse', False):
            return ~mask.reshape(src.shape[:2]).astype(np.uint8) * 255

        # Check debug mode
        debug_flag = params.get("debug", False)
        if debug_flag is True:
            return inertia, features, labels, centers, mask.reshape(src.shape[:2]).astype(np.uint8) * 255

        return mask.reshape(src.shape[:2]).astype(np.uint8) * 255



class GMM(BasePP):

    def __init__(self):
        pass


    def posterior(self, x:np.ndarray, weights:np.ndarray, means:np.ndarray, var:np.ndarray)->np.ndarray:
        """
            Function aimed to get the probability
            of each pixel belonging to each gaussian

            Params:
                x(np.ndarray):
                    The features (n, c)
                weights(np.ndarray):
                    The gaussian weights (k, )
                means(np.ndarray):
                    The gaussian means (k, c)
                var(np.ndarray):
                    The gaussian variances (k, c)
            Returns:
                probs(np.ndarray):
                    The probabilities (n, k)
        """
        # Work with sum of logs

        # Log of weight * N(x | mean, var) -> (n, k)
        log_p = np.log(weights) - 0.5 * (np.log(2 * np.pi * var).sum(axis = 1) + ((x[:, None] - means) ** 2 / var).sum(axis = 2))

        # Normalize per pixel
        probs = np.exp(log_p - log_p.max(axis = 1, keepdims = True))

        return probs / probs.sum(axis = 1, keepdims = True)


    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
        """
            Function aimed to segment an image using
            a Gaussian Mixture Model fitted with EM.

            Apple gaussians are those whose mean
            in 'select_ch' reaches 'min_center'

            Params:
                src(np.ndarray):
                    The input image (h, w, ft)
                params(dict):
                    The configuration dict
            Returns:
                mask(np.ndarray):
                    The segmented mask (h, w)
        """

        # Get params
        chs = params.get("chs", [1, 2])
        k = params.get("k", 3)
        col = chs.index(params.get("select_ch", 1))
        min_center = params.get("min_center", 150)
        init_mode = params.get('basic', True)

        # Define features (h*w, ft)
        x = src[:, :, chs].reshape(-1, len(chs)).astype(np.float64)

        if init_mode:
            # RNG generator
            rng = np.random.default_rng(0)
            # Initialize uniform weights (k, )
            weights = np.full(k, 1 / k)
            # Initialize mean from data (k, c)
            means = x[rng.choice(len(x), size = k, replace = False)]
            # Initialize variance (k, c)
            var = np.repeat((x.var(axis = 0) + 1)[None, :], k, axis = 0)

        else:
            # Initialize means using K-Means centroids
            criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.5)

            _, labels, centers = cv.kmeans(
                x.astype(np.float32),
                k,
                None,
                criteria,
                10,
                cv.KMEANS_PP_CENTERS
            )

            # Get means
            means = centers.astype(np.float64)

            # Initialize weights: based on cluster size
            nk = np.bincount(labels.ravel(), minlength = k)
            weights = nk / len(x)

            # Initialize variances: use cluster variances
            var = np.zeros((k, x.shape[1]))

            for i in range(k):
                cluster = x[labels.ravel() == i]
                var[i] = cluster.var(axis=0) + 1

        # Expectation-Maximization 
        for _ in range(params.get("iters", 20)):

            # E-step: probability of each pixel per gaussian
            probs = self.posterior(x = x, weights = weights, means = means, var = var)

            # M-step: update weights, means and variances
            nk = probs.sum(axis = 0) + 1e-9
            weights = nk / len(x)
            means = (probs.T @ x) / nk[:, None]
            var = (probs.T @ x ** 2) / nk[:, None] - means ** 2 + 1

        # Decode gaussian belonging
        labels = self.posterior(x = x, weights = weights, means = means, var = var).argmax(axis = 1)


        # Mark apple-like means
        mask = means[labels, col] >= min_center

        # Switch debug mode
        if params.get('debug') is True:
            return x, labels, means, mask.reshape(src.shape[:2]).astype(np.uint8) * 255

        if params.get('inverse', False):
            return ~mask.reshape(src.shape[:2]).astype(np.uint8) * 255
        

        return mask.reshape(src.shape[:2]).astype(np.uint8) * 255



class Watershed(BasePP):

    def __init__(self):
        pass


    def forward(self, src:np.ndarray, params:dict)->np.ndarray:
        """
            Function aimed to segment an image using
            marker based watershed. Markers come from
            a thresholded channel: sure foreground from
            its distance transform and sure background
            from its dilation

            Params:
                src(np.ndarray):
                    The input image (h, w, 3)
                params(dict):
                    The configuration dict
            Returns:
                mask(np.ndarray):
                    The segmented mask (h, w)
        """

        # Threshold the channel to inspect
        mask = (src[:, :, params.get("ch", 1)] > params.get("thresh", 150)).astype(np.uint8) * 255

        # Remove small noise->dilation + erosion
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, tuple(params.get("open_ksize", [5, 5])))
        mask = cv.morphologyEx(src = mask, op = cv.MORPH_OPEN, kernel = kernel)

        # Check if there is something to segment
        if mask.max() == 0:
            return mask

        # Dilate bg
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, tuple(params.get("bg_ksize", [15, 15])))
        sure_bg = cv.dilate(src = mask, kernel = kernel)

        # Distance transform to ensure appleness
        dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
        sure_fg = (dist > params.get("fg_ratio", 0.5) * dist.max()).astype(np.uint8) * 255

        # Get markers from connected components (0: bg)
        _, markers = cv.connectedComponents(sure_fg)
        # Since 0 is unk  for ws
        markers = markers + 1
        # Filter markers: sure bg not fg:0
        markers[(sure_bg > 0) & (sure_fg == 0)] = 0

        # Apply watershed over the image
        markers = cv.watershed(src, markers)

        # Keep only detected objects
        output = markers > 1

        return output.astype(np.uint8) * 255
