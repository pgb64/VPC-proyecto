from data_loading import DataLoading
import argparse
import os


# Define fs imports 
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
        choices=["train", "test"]

        )
        
# 3. Get the arguments
args = parser.parse_args()
config = args.config
mode = args.mode


#  CONDUCTING PROCESS
# 1. Build the YAML path
composed_name = f'config_{config}.yaml'
path = DataLoading.create_path(c_name = [base_path, composed_name])

# 2. Load confing
loaded_config = DataLoading.load_yaml(path = path)

# 2.1 Define little overrides
#  Override mode
loaded_config["mode"] = mode


# Override metrics and csv name
loaded_config["metrics_config"] = {
    "csv": f"config_{config}_{mode}",
    "save_dir": os.path.join(f"config_{config}", mode),
}


# 3. Call the orchestrer
print(f'(main_file) Entering orchestrer')
och = Orchestrer(config = loaded_config)

# 4. Run orchestre
och.run()

