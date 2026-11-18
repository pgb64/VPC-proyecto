import cv2 as cv
import numpy as np

MASK_DIR = "dataset/masks"

GREEN = [0, 255, 0]
RED = [255, 0, 0]
BLUE = [0, 0, 255]


class Metrics:
    def normalize(self, imgs: np.ndarray) -> np.ndarray:
        if imgs.ndim == 4:
            imgs = imgs.max(axis=1)
        return (imgs > 0).astype(np.uint8)

    def load_masks(self, n: int) -> np.ndarray:
        return np.array([cv.imread(f"{MASK_DIR}/img_{i:03d}.png", cv.IMREAD_GRAYSCALE) for i in range(n)])

    def compare(self, preds: np.ndarray, gts: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        tp = (preds == 1) & (gts == 1)
        fp = (preds == 1) & (gts == 0)
        fn = (preds == 0) & (gts == 1)
        tn = (preds == 0) & (gts == 0)

        comps = np.zeros((*gts.shape, 3), dtype=np.uint8)
        comps[tp] = GREEN
        comps[fp] = RED
        comps[fn] = BLUE

        counts = {k: v.sum(axis=(1, 2)) for k, v in {"tp": tp, "tn": tn, "fp": fp, "fn": fn}.items()}
        return counts, comps

    def scores(self, tp: np.ndarray, tn: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, float]:
        zeros = np.zeros(len(tp))
        acc = (tp + tn) / (tp + tn + fp + fn)
        precision = np.divide(tp, tp + fp, out=zeros.copy(), where=tp + fp > 0)
        recall = np.divide(tp, tp + fn, out=zeros.copy(), where=tp + fn > 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=zeros.copy(), where=precision + recall > 0)
        return {k: round(float(v.mean()), 4)
                for k, v in {"acc": acc, "precision": precision, "recall": recall, "f1": f1}.items()}

    def save_comparisons(self, comps: np.ndarray, folder: str) -> None:
        for i in range(len(comps)):
            cv.imwrite(f"{folder}/img_{i:03d}.png", cv.cvtColor(comps[i], cv.COLOR_RGB2BGR))

    def save_csv(self, result: dict[str, float], name: str, csv_path: str) -> None:
        with open(csv_path, "a+") as f:
            f.seek(0)
            if f.read() == "":
                f.write("config," + ",".join(result.keys()) + "\n")
            f.write(name + "," + ",".join(str(v) for v in result.values()) + "\n")

    def evaluate(self, predictions: list[np.ndarray], csv: tuple[str, str] | None = None,
                 save_dir: str | None = None) -> dict[str, float]:
        preds = self.normalize(np.array(predictions))
        gts = self.normalize(self.load_masks(len(predictions)))

        counts, comps = self.compare(preds, gts)
        result = self.scores(**counts)
        print(result)

        if csv:
            csv_path, name = csv
            self.save_csv(result, name, csv_path)
        if save_dir:
            self.save_comparisons(comps, save_dir)

        return result

