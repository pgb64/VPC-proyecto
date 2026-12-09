# Define imports
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt



class Visualizations():

    @staticmethod
    def show_images(imgs:list[np.ndarray], other_images:list[np.ndarray] = None, config:dict = {}, title:str = None, labels:list[str] = None)->None:
        """  
        Function aimed to display images 
        together with their masks

        Params:
            imgs(list(np.ndarray)):
                The input images
            other_images(list(np.ndarray)):
                The images mapping first images
                Default value is None
            config(dict):
                The image plot config
            title(str):
                The title for the plot
                Default value is None
            labels(list(str)):
                The plot labels
                Default value is None
    """

        # Check types
        if isinstance(imgs, np.ndarray):
            imgs = [imgs]
        if other_images is not None and isinstance(other_images, np.ndarray):
            other_images = [other_images]
            
        # Get amount of pics
        n = len(imgs)

        # Define the figure
        fig, axis = plt.subplots(n, 2 if other_images is not None else 1, figsize = (5, 9), squeeze = False)

        # Iterate over axis
        for i in range(n):
            # Get img
            img = imgs[i]
            # Plot the img
            axis[i, 0].imshow(img, **config)
            # Enhance the plot
            axis[i, 0].set_axis_off()

            # Get other_images
            if other_images is not None:
                other_image = other_images[i]
                # Plot 
                axis[i, 1].imshow(other_image)
                axis[i, 1].set_axis_off()
        if labels is not None:
            if len(labels) != n:
                raise ValueError("labels must contain one label per input image")
            for i, label in enumerate(labels):
                axis[i, 0].set_title(label)

        if title is not None:
            fig.suptitle(title)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
        else:
            fig.tight_layout()


    @staticmethod
    def histo(data:np.ndarray, config:dict)->None:
        """  
            Function aimed to plot 
            img histogram

            Params:
                data(np.ndarray):
                    The data to visualize

            Returns:
                None:
                    No value is returned
        """

        # Create a hist using matplot
        plt.hist(x = data, **config)
        plt.show()