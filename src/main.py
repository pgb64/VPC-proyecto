from data_loading import DataLoading
import argparse
import os

# Define the path for the yaml
base_path = 'configs'
print('MAIN FILE')

# ARG PARSING
# 1. Create the parser
parser = argparse.ArgumentParser()

# 2. Define the arguments
parser.add_argument(
        "--config", 
        help = 'Config selection',
        default = '0' \
        ''
        )
        
# 3. Get the arguments
args = parser.parse_args()
config = args.config


#  CONDUCTING PROCESS
# 1. Build the YAML path
composed_name = f'config_{config}_yaml'
path = DataLoading.create_path(c_name = [base_path, composed_name])

# 2. Load confing
config = DataLoading.load_yaml(path = path)

# 2. Call the orchestrer
och = Orchestrer(config = config)









