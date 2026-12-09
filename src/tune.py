import copy

import optuna
import yaml

# Fs imports
from orchestrer import Orchestrer
from data_loading import DataLoading


class Optuna:
    """
        Class aimed to enable parameter
        tuning using Optuna
   """

    def __init__(self, params: dict):

        # Retrieve params    
        self.config = params.get("config").copy()
        self.config["mode"] = "train"

        # Define optuna config
        self.tcfg  = DataLoading.load_yaml(path = params.get("optuna_config", "configs/tune/optuna_space.yaml"))

        
        # Retrieve params
        self.ntrials = self.tcfg .get("trials")
        self.seed = self.tcfg .get("seed", 42)
        self.ratio = self.tcfg.get("ratio", 0.2)
        self.metric = self.tcfg.get("metric", "f1")
        self.direction = self.tcfg.get("direction", "maximize")
        self.out_path = self.tcfg.get("out_path", "configs/config_optuna{i}.yaml")
        self.space = self.tcfg["space"]

        # Initialize the orchestrer
        self.och = Orchestrer(config=self.config)
    

    @staticmethod
    def set_path(cfg: dict, path: str, value):
        """
            Function aimed to write a given 
            config using dot notation 
            
            Params:
                cfg(dict):
                    The base config
                path(str):

        
        """
        # Build path
        keys = path.split(".")
        node = cfg
        # Investigate tree until last level
        for k in keys[:-1]:
            if isinstance(node, list):
                node = node[int(k)]
            else:
                # Allows new writing
                node = node.setdefault(k, {})
        # Deposit new value
        last = keys[-1]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value

   

    @staticmethod
    def suggest(trial: optuna.trial.Trial, spec: dict):
        """
            Function aimed to require optuna
            suggestions based on the alg 
            associated with the trial and based
            on previously reported values

            Params:
                trial(optuna.trial.Trial):  
                    The optuna trial 
                spec(dict):
                    The specification to 
                    check
            Returns:
                suggestion(object):
                    The optuna suggestion  
        """
        # Retrieve name and type
        name, kind = spec["name"], spec["type"]

        # Switch types
        match(kind):
            case "cte":
                return spec["value"]
            case  "int":
                return trial.suggest_int(
                name = name, low = spec["low"], high = spec["high"],
                step = spec.get("step", 1)
            )
            case "float":
                return trial.suggest_float(
                name = name, low = spec["low"], high = spec["high"],
                step = spec.get("step")
            )

            case "categorical":
                return trial.suggest_categorical(name, spec["choices"])


    @staticmethod
    def valid(spec: dict, chosen: dict) -> bool:
        """
            A whened params will only be choosed
            if the specified params meets
            the required condition

            Params: 
                spec(dict):
                    The selecte specification
                choosen(dict):
                    The choosen storage
            Returns:
                flag(bool):
                    validation mark
      """

        # Check when
        when = spec.get("when")
        if not when:
            # Is ok
            return True
        # Needs extra check
        for dep, allowed in when.items():
            # Check reqs
            allowed = allowed if isinstance(allowed, list) else [allowed]
            # Existent key or valid config
            if dep not in chosen or chosen[dep] not in allowed:
                return False
        return True


    def build(self, trial: optuna.trial.Trial) -> dict:
        """
            Function aimed to build a running config
            using the values suggested by Optuna

            Params:
                trial(optuna.trial.Trial): 
                    Built trial

            Returns:
                cfg(dict): 
                    The modified config
        """
        # Copy base config
        cfg = copy.deepcopy(self.config)
        chosen = {}

        # Iterate over specs
        for spec in self.space:
            # Check validity
            if not self.valid(spec, chosen):
                continue

            # Get suggested value per spec
            value = self.suggest(trial = trial, spec = spec)
            chosen[spec["name"]] = value

            # Check possible extra requirements
            on_choice = spec.get("on_choice")
            extra = on_choice.get(value) if on_choice else None
            if extra is not None:
                for item in extra:
                    self.set_path(cfg = cfg, path = item["path"], value = copy.deepcopy(item["value"]))
                continue

            # Kernel definition (n, n) o n-ary params
            out = [value] * spec["repeat"] if "repeat" in spec else value

            # Writing mod config
            self.set_path(cfg = cfg, path = spec["path"], value = out)

        return cfg

  
    def run_och(self, cfg: dict, idx: list[int]) -> dict:
        """
            Function aimed to run the built config
            using the och framework

            Params:
                cfg(dict):
                    The created config
                idx(list[int]):
                    The list of indices to test on

            Returns:
                res(dict):
                    The dictionary of metrics

        """
        # Set up images, masks and config -> main_like
        self.och.images = [self.imgs[i] for i in idx]
        self.och.masks = [self.masks[i] for i in idx]
        self.och.config = cfg
        #Retrieve results
        _, res = self.och.run() 
        return res               


    def objective(self, trial: optuna.trial.Trial) -> float:
        """
            Function to evaluate. Defines config, evals
            on train and returns metric

            Params:
                trials(optuna.trial.Trial):
                    The optuna trial
            Returns:
                res(float):
                    Float representing the 
                    selected metric  
        """
        # Build config
        cfg = self.build(trial)
        print(cfg["pipelines"]["green_apples"]["postpro_config"])
        # Run config
        res = self.run_och(cfg, self.tr_idx)

        # Store trial metrics -> optuna only keeps opt target
        for k, v in res.items():
            trial.set_user_attr(k, v)

        # Append trial (metrics + params) to results/optuna.csv
        with open("results/optuna.csv", "a") as f:
            f.write(",".join(str(v) for v in [trial.number, *res.values(), *trial.params.values()]) + "\n")

        return res[self.metric]

  


    def select_sampler(self)->optuna.samplers:
        """  
            Function aimed to select the 
            parameter sampler

            Params:
                None
            Returns:
                sampler(optuna.sampler):
                    The selected sampler

        """
        # Retrive from cfg
        name = self.tcfg.get("sampler", "tpe")

        # Switch between names
        match(name):
            case "tpe":
                return optuna.samplers.TPESampler(seed = self.seed)
            case "random":
                return optuna.samplers.RandomSampler(seed = self.seed)

    def tune(self) -> optuna.study.Study:
        """
            Function aimed to work as the 
            entrypoint

            Params:
                None
            Returns:
                study(optuna.study.Study): 
                    The oztuna study
        """

        # Load images and masks
        self.imgs, self.masks = self.och.retrieve_data()

        # Evitar que se guarde inferencia durante el tuning
        self.och.metrics_config = {"info": False}

        # Generate splits
        self.tr_idx, val_idx = DataLoading.generate_splits(
            size = len(self.imgs), ratio = self.ratio, seed = self.seed)

        # Create optuna study
        sampler = self.select_sampler()
        study = optuna.create_study(direction = self.direction, sampler = sampler)

        # Call the optimizer -> n_trials
        study.optimize(self.objective, n_trials = self.ntrials)


        # Build best config and test on val split
        best_cfg = self.build(trial = optuna.trial.FixedTrial(study.best_params))
        print("\n(tune) Best Params:", study.best_params)
        print(f"(tune) {self.metric} train: {study.best_value:.3f}")

        val = self.run_och(cfg = best_cfg, idx = val_idx)
        print(f"(tune) Validation -> F1: {val['f1']:.3f} | IoU: {val['iou']:.3f}")

        # Store as  yaml config
        best_cfg["config_name"] = "config_optuna"
        best_cfg["mode"] = None

        # Get yaml name
        idx = 0


        with open(self.out_path.format(i = idx), "w") as file:
            yaml.safe_dump(best_cfg, file, sort_keys=False)
        
        print(f"(tune) Stored  in {self.out_path}")

        return study