from data_loading import DataLoading
import argparse
import os


# Define fs imports 
from tune import Optuna
from orchestrer import Orchestrer


# Define the path for the yaml
base_path = 'configs'

# ARG PARSING
# 1. Create the parser
parser = argparse.ArgumentParser()

# 2. Define the arguments
parser.add_argument(
        "--config", 
        help = 'Config selection',
        default = '0'
        )

parser.add_argument(
        "--mode", 
        help = 'Mode Selection',
        default = "train",
        choices=["train", "test", "tune"]

        )


parser.add_argument(
    "--trials",
    type=int,
    default=None,
    help="Override the number of trials defined in the Optuna YAML",
)
parser.add_argument(
        "--optuna_config",
        help = 'Optuna Search Config',
        default = 'configs/tune/optuna_space.yaml'
        )

# 3. Get the arguments
args = parser.parse_args()
config = args.config
mode = args.mode
optuna_config = args.optuna_config


#  CONDUCTING PROCESS
# 1. Build the YAML path
composed_name = f'config_{config}.yaml'
path = config if config.endswith('.yaml') else DataLoading.create_path(c_name = [base_path, composed_name])

# 2. Load confing
loaded_config = DataLoading.load_yaml(path = path)

# 2.1 Consider tuning override
if mode == "tune":
    tuner = Optuna(
        params = {
            "optuna_config": optuna_config,
            "trials": args.trials,
            "config": loaded_config            
        }

    ).tune()
    # Define exit 
    exit()


# 2.2 Define little overrides
#  Override mode
loaded_config["mode"] = mode


# Override metrics and csv name
cf_name = loaded_config["config_name"]

loaded_config["metrics_config"] = {
    "csv": f"{cf_name}_{mode}",
    "save_dir": os.path.join(f"{cf_name}", mode),
}


# 3. Call the orchestrer
print(f'(main_file) Entering orchestrer')
och = Orchestrer(config = loaded_config)

# 4. Run orchestre
och.run()

