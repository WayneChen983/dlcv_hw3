#!/bin/bash
# Usage: bash hw3_1.sh <annotation_json> <image_folder> <llava_weight_path> <output_json>

python3 ./src/p1_1_infer.py $1 $2 $3 $4

# bash hw3_1.sh \
#   ./hw3_data/p1_data/val.json \
#   ./hw3_data/p1_data/images/val \
#   ./llava-v1.5-7b \
#   ./output_p1_1/pred.json   
  
#!/bin/bash

# TA will run your code as shown below:
python3 ./src/p1_2_infer.py $1 $2 $3 $4

# bash hw3_2.sh \
#   ./hw3_data/p1_data/val.json \
#   ./hw3_data/p1_data/images/val \
#   ./llava-v1.5-7b \
#   ./output_p1_2/pred.json
