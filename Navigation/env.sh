cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-py310_23.10.0-1-Linux-x86_64.sh
bash Miniconda3-py310_23.10.0-1-Linux-x86_64.sh
source /root/miniconda3/etc/profile.d/conda.sh
conda activate base

conda create -n spatial_gym python=3.11
conda activate spatial_gym
pip install -r /home/user/jingwen/SpatialGym/Navigation/requirements.txt
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu118
pip install isaacsim==4.1.0 isaacsim-extscache-physics==4.1.0 isaacsim-extscache-kit==4.1.0 isaacsim-extscache-kit-sdk==4.1.0 --extra-index-url https://pypi.nvidia.com

mkdir /home/user/jingwen/Data
cd /home/user/jingwen/Data
hf auth login  # enter token (write)

hf download bibabooo/SpatialGym-Nav \
  --repo-type dataset \
  --local-dir . \
  --include "test_subset.tar.gz"

cd /home/user/jingwen/Data
mkdir test_subset
tar -xzf test_subset.tar.gz --strip-components=1 -C test_subset

# pack tar.gz and upload test_subset.tar.gz
tar -czf test_subset.tar.gz test_subset/
hf upload bibabooo/SpatialGym-Nav test_subset.tar.gz --repo-type dataset

# check disk space
du -h --max-depth=1 /home/user | sort -hr  # user
du -h --max-depth=1 /root | sort -hr  # root

-------
#!/bin/bash
# sync_to_pr.sh — 把 jingwen 的框架改动同步到 jingwen-clean 并推送
# 用法: bash sync_to_pr.sh "你的commit message"

set -e
MSG="${1:-sync from jingwen}"
# 记住当前分支
CURRENT_BRANCH=$(git branch --show-current)
# 切到 jingwen-clean
git checkout jingwen-clean
# 从 jingwen 拿最新的框架文件
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/camera_relocalization/
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/__init__.py
git checkout jingwen -- SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/
# commit + push
git commit -m "$MSG"
git push origin jingwen-clean
# 切回原来的分支
git checkout "$CURRENT_BRANCH"
echo "Done! PR already updated."

-----------
如果是merge之前发现有错误，需要同步到jingwen-clean，然后继续开发
# 1. 切到 jingwen-clean
git checkout jingwen-clean
# 2. 从 jingwen 拿最新的两个文件
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/camera_relocalization/precompute_difficulty.py
git checkout jingwen -- SpatialGym_IsaacLab/assets/utils/camera_relocalization/walkable_grid.py
# 3. commit + push
git commit -m "fix: curtain handling in walkable grid"
git push origin jingwen-clean
# 4. 切回 jingwen 继续开发
git checkout jingwen

-----------
python -m http.server 8777

# 跑测试的task看效果
# Step 1: 重新渲染所有场景 × d1/d2/d3（需要一段时间）
cd /home/user/jingwen/SpatialGym
bash Navigation/camera_relocalization/analysis/run_tests.sh

# Step 2: 重新生成website
conda activate spatialgym
python Navigation/camera_relocalization/analysis/generate_website2.py \
  --data-dir /home/user/jingwen/Data/test_subset \
  --out-dir /home/user/jingwen/Data/website

http://localhost:8889/jingwen/Data/website/index.html
