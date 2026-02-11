import json
import os

with open('annotated_800k.json', 'r') as f:
    data = json.load(f)

print(len(data))
select_data = []

for i in range(len(data)):
    item = data[i]
    style = item['style']
    score = item['score']
    is_multi_object = item['is_multi_object']
    is_scene = item['is_scene']
    is_figure = item['is_figure']
    is_transparent = item['is_transparent']
    is_single_color = item['is_single_color']
    density = item['density']
    
    if is_scene == 'false' and score>2 and is_multi_object == 'false':
        select_data.append(item)

print(len(select_data))
with open('select_data_800k.json', 'w') as f:
    json.dump(select_data, f)
