# Define basic imports
import copy
import itertools
import contextlib
import yaml
import numpy as np

# Fs imports (silenced: only our progress line is printed)
with contextlib.redirect_stdout(None):
    from orchestrer import Orchestrer


# Segmentation methods per apple: name -> (color space, channel to select or None, sm_config)
GREEN = {
    "umbral-b187": ("COLOR_RGB2LAB", 2, {"thresholding": {"thresh": 187, "maxval": 255, "type": 0}}),
    "umbral-b191": ("COLOR_RGB2LAB", 2, {"thresholding": {"thresh": 191, "maxval": 255, "type": 0}}),
    "kmeans-b-k6": ("COLOR_RGB2LAB", None, {"kmeans": {"chs": [2], "k": 6, "select_ch": 2, "min_center": 190}}),
    "kmeans-b-k7": ("COLOR_RGB2LAB", None, {"kmeans": {"chs": [2], "k": 7, "select_ch": 2, "min_center": 190}}),
}
RED = {
    "umbral-cr150": ("COLOR_RGB2YCrCb", 1, {"thresholding": {"thresh": 150, "maxval": 255, "type": 0}}),
    "umbral-cr155": ("COLOR_RGB2YCrCb", 1, {"thresholding": {"thresh": 155, "maxval": 255, "type": 0}}),
    "kmeans-cr-k6": ("COLOR_RGB2YCrCb", None, {"kmeans": {"chs": [1], "k": 6, "select_ch": 1, "min_center": 150}}),
    "kmeans-cr-k7": ("COLOR_RGB2YCrCb", None, {"kmeans": {"chs": [1], "k": 7, "select_ch": 1, "min_center": 148}}),
}

# Noise filters and postprocessing: name -> config
FILTERS = {"ruido": {"noise_removal": {}}, "mediana5": {"median_filter": {"ksize": 5}}}
GREEN_POST = {"sinpost": {}, "cierre21": {"morfo": {"ksize": [21, 21], "op": "closing", "config": {}}}}
RED_POST = {"sinpost": {}, "dilatacion5": {"morfo": {"ksize": [5, 5], "op": "dilation", "config": {}}}}


def pipelines(methods:dict, posts:dict)->dict:
    """
        Function designed to build every
        method x filter x postpro pipeline

        Params:
            methods(dict):
                The segmentation methods
            posts(dict):
                The postprocessing options
        Returns:
            pipes(dict):
                Human name -> pipeline config
    """
    pipes = {}
    for (m, (space, ch, sm)), (f, filt), (p, post) in itertools.product(methods.items(), FILTERS.items(), posts.items()):
        # Prepro: filter -> color space -> (channel)
        prepro = {**copy.deepcopy(filt), "color_conversion": {"name": space}}
        if ch is not None:
            prepro["channel_selection"] = {"ch": ch}
        pipes[f"{m}_{f}_{p}"] = {"prepro_config": prepro, "sm_config": sm, "postpro_config": post}
    return pipes


# 1. Build all pipelines and configs (every green with every red)
greens, reds = pipelines(methods = GREEN, posts = GREEN_POST), pipelines(methods = RED, posts = RED_POST)
data = {"img_config": {"size": 95, "config": {"flags": 256}}}
configs = {f"verde_{g}__roja_{r}": {"green_apples": greens[g], "red_apples": reds[r]} for g, r in itertools.product(greens, reds)}

# 2. Save configs as yaml (folder configs/base must exist)
for name, pipes in configs.items():
    with open(f"configs/base/{name}.yaml", "w") as f:
        yaml.safe_dump({"config_name": name, "data": data, "pipelines": pipes}, f, sort_keys = False)

# 3. Run each pipeline once over train (masks packed to save memory)
with contextlib.redirect_stdout(None):
    och = Orchestrer(config = {"data": data, "mode": "train"})
pipes = {**{f"verde_{g}": p for g, p in greens.items()}, **{f"roja_{r}": p for r, p in reds.items()}}
masks = {}
for i, (name, pipe) in enumerate(pipes.items(), 1):
    print(f"\rPipeline {i}/{len(pipes)}: {name}\033[K", end = "", flush = True)
    with contextlib.redirect_stdout(None):
        masks[name] = [np.packbits(m > 0) for m in och.run_pipeline(pipe)]

# 4. Evaluate every config (green OR red) and append its metrics to results/base.csv
shape = och.images[0].shape[:2]
gts = [m.max(axis = -1) for m in och.masks]
unpack = lambda packed: [np.unpackbits(p)[:shape[0] * shape[1]].reshape(shape) for p in packed]
for i, name in enumerate(configs, 1):
    print(f"\rConfig {i}/{len(configs)}: {name}\033[K", end = "", flush = True)
    g, r = name.split("__")
    merged = och.merge_predictions({"green": unpack(masks[g]), "red": unpack(masks[r])})
    _, metrics = och.metrics.evaluate(predictions = merged, masks = gts, info = False)
    with open("results/base.csv", "a") as f:
        f.write(name + "," + ",".join(str(v) for v in metrics.values()) + "\n")
