# Basic imports
import os
import cv2 as cv
import numpy as np
from pathlib import Path


# Get masks path
root = Path.cwd().parents[1]
print(root)
MASK_DIR = os.path.join(root, "dataset/masks")

# Storing dirs
BASE_IMAGES = './results/apple_segmentation/'  
BASE_CSV = './results/metrics/'  

GREEN = [0, 255, 0]
RED = [255, 0, 0]
BLUE = [0, 0, 255]


class Metrics:

    def ensure_dir(self, path:str)->None:
        """ 
            Function aimed to ensure
            path existance

            Params:
                path(str):
                    The path to check
            Returns:
                None:
                    No value is returned  
        """

        # Ensure path
        os.makedirs(path, exist_ok = True)

    def normalize(self, imgs: np.ndarray) -> np.ndarray:
        """  
            Function aimed to normalize data

            Params:
                imgs(np.ndarray):
                    The input images
            Returns:
                output(np.ndarray):
                    The normalized images
        """
        if imgs.ndim == 4:
            imgs = imgs.max(axis = -1)
        return (imgs > 0).astype(np.uint8)

    def compare(self, preds: np.ndarray, gts: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """  
            Function aimed to compare predictions 
            and ground truths

            Params:
                preds(np.ndarray):
                    The predicted mask (b, h, w)
                gts(np.ndarray):
                    The ground truth mask (b, h, w)
            Returns:
                A tuple of:
                    - comps(np.ndarray):
                        The colored image
                    - count(dict):
                        The dictionary of counts

        
        """
        # Compute cf matrix metrics -> (b, h, w)
        tp = (preds == 1) & (gts == 1)
        fp = (preds == 1) & (gts == 0)
        fn = (preds == 0) & (gts == 1)
        tn = (preds == 0) & (gts == 0)

        # Define coloring -> (b, h, w) --> (b, h, w, c)
        comps = np.zeros((*gts.shape, 3), dtype = np.uint8)
        comps[tp] = GREEN
        comps[fp] = RED
        comps[fn] = BLUE

        # Get counts: each val is (N, )
        counts = {k: v.sum(axis=(1, 2)) for k, v in {"tp": tp, "tn": tn, "fp": fp, "fn": fn}.items()}
        return counts, comps

    def scores(self, tp: np.ndarray, tn: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, float]:
        """  
            Function aimed to get scores from data

            Params:
                tp(np.ndarray):
                    The array of True positives (N, )
                tn(np.ndarray):
                    The array of True negatives (N, )
                fp(np.ndarray):
                    The array of False positives (N, )
                fn(np.ndarray):
                    The array of False negatives (N, )
            Returns:
                results(dict(str, float)):
                    The dict containing metrics 
                    values

                                
        """
        # Define storage
        storage = np.zeros(shape = (tp.shape[0], ))

        # Compute acc (tp + tn)/(tp  + tn +fp +fn)
        acc = (tp + tn) / (tp + tn + fp + fn)

        # Compute precision (tp)/(tp + fp)
        precision = np.divide(tp, tp + fp, out = storage.copy(), where = (tp + fp)!=0 )

        # Compute recall: tp / (tp + fn)
        recall = np.divide(tp, tp + fn, out = storage.copy(), where = (tp + fn)!=0 )


        # Compute f1 (2*p*r)/(p + r)
        f1 = np.divide(2 * precision * recall, precision + recall, out = storage.copy(), where = (precision + recall)!=0)

        # Compute IOU
        jaccard = np.divide(tp, tp + fp + fn,  out = storage.copy(), where = (tp + fp + fn)!=0)

        #print(f'(metrics) True Positives info:{tp}')
        #print(f'(metrics) False Positives info:{fp}')
        #print(f'(metrics) False Negatives info:{fn}')

        # Use mean reduction
        results = {k: round(float(v.mean()), 3)
                for k, v in {
                                "acc": acc, "precision": precision,
                                "recall": recall, "f1": f1,
                                "iou":jaccard}.items()}
        return results

    
    def save_colored_image(self, comps: np.ndarray, specific_folder: str) -> None:
        """
            Function aimed to save the colored image 
            created before

            Params:
                comps(np.ndarray):
                    The colored arrays (b, h, w, ch)
                specific_folder(str):
                    The target folder
        """
        # Ensure dir
        path = os.path.join(BASE_IMAGES, specific_folder)
        self.ensure_dir(path = path)


        # Store each image as BGR
        for i in range(len(comps)):
            cv.imwrite(f"{path}/img_{i:03d}.png", cv.cvtColor(comps[i], cv.COLOR_RGB2BGR))
    
    
    def save_csv(self, result: dict[str, float], name: str) -> None:
        """  
            Function aimed to save results as csvs
            
            Params:
                result(dict(str, float)):
                    The dictionary of results
                name(str):
                    The config name
            Returns:
                None:
                    No value is returned
        
        """ 
        # Ensure  dir 
        self.ensure_dir(path = BASE_CSV)

        # Work with csv
        with open(BASE_CSV + 'metrics.csv', "a+") as f:
            # Locate pointer in row one
            f.seek(0)
            # Check emptyness
            if f.read() == "":
                # Write colnnames
                f.write("config," + ",".join(result.keys()) + "\n")
            # Write instances
            f.write(name + "," + ",".join(str(v) for v in result.values()) + "\n")

    def evaluate(self, predictions: list[np.ndarray], masks:list[np.ndarray],info:bool = True , 
                 csv: str = None,  save_dir: str  = None) -> dict[str, float]:
        """  
            Function aimed to evaluate predictions

            Params:
                predictions(list(np.ndarray)):
                    The list of predictions (n, h, w)
                masks(list(np.ndarray)):
                    The list of masks (n, h, w, c)
                info(bool):
                    The info prints
                csv(str):
                    The name of the configuration
                save_dir(str):
                    The path to save data at
                    Default value is None
            Returns:
                A tuple of:
                    - comps(np.ndarray):
                        The stacked colored images
                    - result(dict):
                        The dictionary of metrics
 
        """

        predictions = np.asarray(predictions)
        masks = np.asarray(masks)

        # Add the batch dimension to a single grayscale prediction.
        if predictions.ndim == 2:
            predictions = predictions[None, ...]

        # Accept single grayscale masks, grayscale batches and color masks.
        if masks.ndim == 2:
            masks = masks[None, ...]
        elif (
            masks.ndim == 3
            and predictions.ndim == 3
            and predictions.shape[0] == 1
            and masks.shape != predictions.shape
            and masks.shape[:2] == predictions.shape[1:]
            and masks.shape[-1] in (1, 3, 4)
        ):
            masks = masks[None, ...]

        preds = self.normalize(predictions)
        gts = self.normalize(masks)

        if preds.ndim != 3 or gts.ndim != 3 or preds.shape != gts.shape:
            raise ValueError(
                f"Incompatible mask shapes: {preds.shape} and {gts.shape}"
            )

        if preds.shape[0] == 0:
            raise ValueError("Cannot evaluate an empty batch")

    
        # Info prints
        if info:
            print(f'  (metrics) Aspect of predicted masks:({preds.shape})')
            print(f'  (metrics) Aspect of gt masks:({gts.shape})')

        # Get counts
        counts, comps = self.compare(preds, gts)
        result = self.scores(**counts)    
        if info:    
            print(f'  (metrics) Aspect of counts:({result})')

        # Store scores in csv
        if csv:
            # Get path and name
            self.save_csv(result = result, name = csv)
        # Store colored images
        if save_dir:
            self.save_colored_image(comps, specific_folder = save_dir)

    
        return comps, result

