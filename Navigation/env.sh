cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-py310_23.10.0-1-Linux-x86_64.sh
bash Miniconda3-py310_23.10.0-1-Linux-x86_64.sh
source /root/miniconda3/etc/profile.d/conda.sh
conda activate base

conda create -n spatialgym python=3.10
conda activate spatialgym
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