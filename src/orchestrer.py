# Define the basic imports 
import numpy as np


# Fs based imports
from .eval import Metrics
from data_loading import DataLoading
from pipelines import Preprocessing, Postprocessing, Segmentation



class Orchestrer():

    # Define constants
    base_path = 'images'

    def __init__(self, path:str)->None:
        

        # Set up yaml path
        self.config  = self.config


        # Retrieve mode
        self.mode = self.config.get('mode', True)

        # Define metrics object
        self.metrics = Metrics()

        # Retrieve metrics config
        self.metrics_config = self.config.get('metrics')
        # Retrieve loading config
        self.load_config = self.config.get('images')
        # Retrieve preprocessing params
        self.prepro_config = self.config.get('prepro')
        # Retrieve postprocessing params
        self.postpro_config = self.config.get('postpro')
        # Retrieve segmentation params
        self.segmentate_config = self.config.get('segment')

        # Instantiate pipe
        self.initialize()



    def initialize(self, )->None:
        """ 
            Function aimed to initialize preprocessing
            and postprocessing pipelines

            Returns:
                None:
                    No value is returned

        """
        # Define preprocessing pipe 
        self.preprocessing_pipe = Preprocessing()

        # Define segmentation pipe
        self.segmentation_pipe = Segmentation()

        # Define postprocessing pipe
        self.postprocessing_pipe = Postprocessing()

    def run(self)->None:
        """ 
            Function aimed to conduct running. 
            That is, we take a given config
            conduct preprocessing, segmentation 
            and postprocessing. Then, we evaluate 
            the results

        
            Returns:
                None:
                    No value is returned
        

        """
        # Build the path
        path = DataLoading.create_path(c_name = [self.base_path, 'train' if self.mode else 'test'])
        # Load the images
        images, masks = DataLoading.img_acquisitiion(base_path = path, **self.load_config)

        # Call preprocessing 
        x = self.preprocessing_pipe(x = images, configs = self.prepro_config)


        # Calling segmentation 
        x = self.segmentation_pipe(x = x, configs = self.segmentate_config)

        # Call postprocessing 
        x = self.postprocessing_pipe(x = x, configs = self.postpro_config)

        # Compute metrics
        results = self.metrics.evaluate(predictions = x, masks = masks, **self.metrics_config)



        


        