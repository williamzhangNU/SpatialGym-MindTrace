#!/bin/bash

export OMNI_KIT_ALLOW_ROOT=1

# 获取脚本所在目录的绝对路径
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ISAACSIM_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 切换到isaacsim根目录
cd "$ISAACSIM_DIR"

# 运行脚本（使用isaac-sim.sh运行standalone脚本）
./python.sh SpatialGym/Mental_Rotation/mental_rotation.py --mode objaverse_plus

# 运行随机形状
# ./python.sh SpatialGym/Mental_Rotation/run_random_shape.py