# Define imports
import os
import random
import cv2 as cv
import numpy as np
import yaml
from pathlib import Path

# Get base path
BASE_PATH = os.path.join(Path.cwd().parents[0], 'dataset')

class DataLoading():
    """ 
    
        Class aimed to contain dataloading functionalities
    
    """
    base_path = "../"
    @staticmethod
    def load_yaml(path:str, **kwargs)->dict:
        """ 
            Function aimed to load and 
            vaidate a given yaml file

            Params:
                path (str):
                    The base path for the file

            Returns:
                configuration (dict):
                    The configuration values
        
        """

        # Load the file 
        with open(path, 'r') as file:
            data = yaml.safe_load(file)

        return data

        
    @staticmethod
    def check_dir_existance(path:list[str], info:bool = False)->bool:
        """
            Function aimed to check path existance

            Params:
                path(list[str]):
                    The sources to check
                info(bool):
                    Check to activate debug info
            
            Returns:
                flag(bool):
                    Bool representing path existance
        """

        # Check path
        flag = os.path.exists(path = path)

        # Info display
        if info:
            print(f"(check_dir) Path ({path}):{'exists' if flag else 'does not exist'}")

        return flag

    @staticmethod
    def create_path(c_name:list[str])->str:
        """     
            Function aimed to compose a path 
            given some input str

            Params:
                c_name(list(str)):
                    The composable path name
            Returns:
                composed_path(str):
                    The composed path 
        """

        # Compose the path
        composed_path = os.path.join(*c_name)
        return composed_path

    @staticmethod
    def load_data(folder:str, size:int, config:dict = {}, info:bool = False)->list[np.ndarray]:

        """
            Function aimed to load data
            given some configuration

            Params:
                folder(str):
                    The already checked folder
                    where data is stored
                size(int):
                    The amount of images to load
                config(dict):
                    The configuration dict for 
                    loading
                info(bool):
                    Debug about image acquisition
            Returns:
                loaded_data(list[np.ndarray]):
                    The list of loaded arrays
        """


        # Retrieve dir
        all_data = sorted(list(os.scandir(folder)), key = lambda x: x.name)[:size]
    
        # Load data 
        loaded_data = [cv.imread(filename = data, **config) for data in all_data]

        # Info check 
        if info:
            for i,(img, data) in enumerate(zip(loaded_data, all_data)):
                print(f'    (img_load) IMG({data.name}) --> {img.shape}')
            print()
        return loaded_data


    @staticmethod 
    def generate_splits(size:int, ratio:float, seed:int)->tuple[list[int], list[int]]:
        """
            Function aimed to divide data using
            a given range of indices

            Params:
                size(int):
                    The amount of data
                ratio(float):
                    The split ratio
                seed(int):
                    The seed used to shuffle
            Returns:
                A tuple of:
                    train_indices(list[int]):
                        The train indices
                    val_indices(list[int]):
                        The validation indices
        """
        # Define the range
        indices = list(range(size))
        # Shuffle list (reproducible with seed)
        random.Random(seed).shuffle(indices)

        # Generate splits
        marker = int(size*ratio)
        train_indices, val_indices = indices[:marker], indices[marker:]

        return train_indices, val_indices

  
    @staticmethod
    def img_acquisition(mod:str, img_config:dict, index:int = None, debug:bool = False)->tuple[list[np.ndarray]]:
        """ 
            Function aimed to load images as an 
            array-like collection

            Params:
                mod(str):
                    Switch between train and test
                img_config(dict):
                    The img loading config
                debug(bool):
                    Marker to display debug messages
                index(int):
                    The index to retrieve

            Returns:
                A tuple of:
                loaded_masks(list(np.ndarray)):
                    The list of loaded masks
                loaded_imgs(list(np.ndarray)):
                    The list of loaded imagess
        
        """ 
        # Folder specific
        fs = mod
        # Build folders
        img_folder = DataLoading.create_path(c_name = [BASE_PATH, fs, 'images'])
        mask_folder = DataLoading.create_path(c_name = [BASE_PATH, fs, 'masks'])
        # Check dirs existance
        flag = (DataLoading.check_dir_existance(path = img_folder, info = debug) and  
                DataLoading.check_dir_existance(path = mask_folder, info = debug)
        )

        if not flag:
            return None

        # Load the imgs
        loaded_imgs = DataLoading.load_data(folder = img_folder, **img_config, info = False)
        print(f'    (img_acq) Size of the loaded imgs:{len(loaded_imgs)}')

        # Load the masks
        loaded_masks = DataLoading.load_data(folder = mask_folder,  **img_config, info = False)
        print(f'    (img_acq) Size of the loaded masks:{len(loaded_masks)}')

        if index is not None:
            # Check index values
            index = min(max(0, index), len(loaded_imgs)-1)
            return [loaded_imgs[index]], [loaded_masks[index]]
        return loaded_imgs, loaded_masks