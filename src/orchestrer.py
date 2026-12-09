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
        self.data_config = config.get('data')
        self.mode = self.config.get('mode', "train")
        self.acquire_data()

        # Metrics config
        self.metrics_config = config.get("metrics_config", {})
        self.metrics = Metrics()

        # Initialize pipelines
        self.initialize()


    def retrieve_data(self)->tuple[list[np.ndarray]]:
        """     
            Function aimed to act as a 
            getter for images and masks

            Returns:
                images(list[np.ndarray]):
                    The images
                masks(list[np.ndarray]):
                    The masks
        """

        return self.images.copy(), self.masks.copy()


    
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
        print(f'(och) Finished loading imgs and masks\n')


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

    def run_pipeline(self, config:dict)->list[np.ndarray]:

        """
            Function aimed to conduct preprocessing
            and postprocessing steps

            Params:
                config(dict):
                    The configuration params

            Returns:
                x(np.ndarray):
                    The postprocessed array
            
        """
        # Get configs per pipe
        prepro_config = config.get('prepro_config', {})
        postpro_config = config.get('postpro_config', {})
        segmentation_config = config.get('sm_config', {})
        

        # Call preprocessing 
        print(f' (pipe) Conducting preprocessing')
        x = self.preprocessing_pipe(x = self.images, configs = prepro_config)
        print(f' (pipe) Finished preprocessing ({len(x)})\n')

        # Calling segmentation 
        print(f' (pipe) Conducting segmentation')
        x = self.segmentation_pipe(x = x, configs = segmentation_config)
        print(f' (pipe) Finished segmentating ()\n')

        # Call postprocessing 
        print(f' (pipe) Conducting postprocessing')
        x = self.postprocessing_pipe(x = x, configs = postpro_config)
        print(f' (pipe) Finished postprocessing ()\n')

        return x


    def merge_predictions(self, predictions:dict)->list[np.ndarray]:
        """  
            Function aimed to merge predictions 
            coming from each pipeline

            Params:
                predictions(dict):
                    Dict containing masks per pipe
            Returns:
                merges(list[np.ndarray]):
                    The merged masks using logical or
        """

        # Define storage
        merged_list = []

        # Check pipes len
        n_pipes = len(predictions)
        if n_pipes==1:
            return list(predictions.values())[0]


        # Iterate over images
        for i in range(len(self.images)):

            # Get the mask
            masks = [predictions[key][i]>0 for key in predictions.keys()]
            # Merge the masks
            merged = np.logical_or.reduce(masks)
            # Store merged
            merged_list.append(merged)
        return merged_list

    def run(self)->dict:
        """ 
            Function aimed to conduct running. 
            That is, we take a given config
            conduct preprocessing, segmentation 
            and postprocessing. Then, we evaluate 
            the results. Two pipelines are conducted
            red apples and green apples one

            Returns:
                results(dict):
                    The eval results
        

        """

        # Get pipelines config
        pipelines_config = self.config.get("pipelines", {})

        # Define storage
        predictions = {}

        # Iterate over pipes 
        for pipe_name, pipe_config in pipelines_config.items():

            # Info print
            print(f'\n(och) RUNNING PIPELINE: {pipe_name}')

            # Run pipe
            pp = self.run_pipeline(pipe_config)
            predictions[pipe_name] = pp

        # Put masks together
        merged = self.merge_predictions(predictions)


        # Compute metrics
        results = self.metrics.evaluate(predictions = merged, masks = self.masks, **self.metrics_config)
        print(f' (pipe) Finished evaluating ()\n')

        return results
        