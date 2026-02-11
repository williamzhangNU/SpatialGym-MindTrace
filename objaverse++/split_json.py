import json
import os

with open('annotated_800k.json', 'r') as f:
    data = json.load(f)

print(len(data))
save_dir = 'annotated_800k_split'
os.makedirs(save_dir, exist_ok=True)
for i in range(len(data)):
    split_size = 2000   
    if i % split_size == 0:
        print(i)
        with open(f'{save_dir}/annotated_800k_{i}.json', 'w') as f:
            json.dump(data[i:min(i+split_size, len(data))], f)