# Define the basic imports 
import numpy as np


# Fs based imports
from eval import Metrics
from data_loading import DataLoading
from pipelines import Preprocessing, Postprocessing, Segmentation



class Orchestrer():

    def __init__(self, config:dict)->None:

        # Set config
        self.config = config

        # Prepare data
        self.mode = self.config.get('mode', True)
        self.data_config = config.get('data')
        self.acquire_data()

        # Metrics config
        self.metrics_config = config.get("metrics")
        self.metrics = Metrics()

        # Initialize pipelines
        self.initialize()


    def acquire_data(self)->None:
        """  
            Function aimed to acquire images
            and masks
        """
        # Get config
        img_config = self.data_config.get('img_config')
        # Get images and masks
        print(f'(och) Loading imgs and masks')
        self.images, self.masks = DataLoading.img_acquisition(mod = self.mode, img_config = img_config)


    def initialize(self)->None:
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

        # Get configs per pipe
        prepo_config = self.config.get('prepo_config', {})
        pospro_config = self.config.get('pospro_config', {})
        segmentation_config = self.config.get('sm_config', {})

        # Call preprocessing 
        x = self.preprocessing_pipe(x = self.images, configs = prepo_config)
        print(f'(och) Finished preprocessing ({len(x)})')

        # Calling segmentation 
        x = self.segmentation_pipe(x = x, configs = segmentation_config)
        print(f'(och) Finished segmentating ()')

        # Call postprocessing 
        x = self.postprocessing_pipe(x = x, configs = pospro_config)
        print(f'(och) Finished postprocessing ()')

        # Compute metrics
        results = self.metrics.evaluate(predictions = x, masks = self.masks, **self.metrics_config)
        print(f'(och) Finished evaluating ()')



        


        