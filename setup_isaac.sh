#!/usr/bin/env bash
# setup_isaac.sh — Isaac Sim / Lab setup (run as root or user; auto-drops privileges)
#
# Installs (all under ~/):
#   - Miniconda            → ~/miniconda3/  (+ ToS acceptance for main & r channels)
#   - Conda env            → ~/miniconda3/envs/spatial_gym/  (python 3.11)
#   - PyTorch + torchvision → inside conda env (pip, cu128)
#   - Isaac Sim binary     → ~/isaacsim/  (+ post_install.sh)
#   - Isaac Sim pip pkg    → inside conda env (isaacsim[all,extscache])
#   - Isaac Lab            → ~/IsaacLab/  (git clone + ./isaaclab.sh --install)
#   - objaverse, hf_hub    → inside conda env
#
# Log: ./setup_isaac.log
set -euo pipefail

LOG_FILE="$(pwd)/setup_isaac.log"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
_log() { echo -e "$*" | tee -a "$LOG_FILE"; }
log_info()  { _log "${BLUE}[INFO]${NC} $*"; }
log_ok()    { _log "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { _log "${YELLOW}[WARN]${NC} $*"; }
log_err()   { _log "${RED}[ERR ]${NC} $*"; }

ISAACSIM_VER="${ISAACSIM_VER:-5.1.0}"
PYTHON_VER="${PYTHON_VER:-3.11}"
TORCH_VER="${TORCH_VER:-2.7.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.22.0}"
CUDA_CHANNEL="${CUDA_CHANNEL:-cu128}"
CONDA_ENV="${CONDA_ENV:-spatial_gym}"

_real_user="${SUDO_USER:-$(whoami)}"
_real_home="$(getent passwd "$_real_user" | cut -d: -f6)"
SCRIPT_PATH="$(readlink -f "$0")"

ISAACLAB_DIR="${ISAACLAB_DIR:-${_real_home}/IsaacLab}"
ISAACSIM_INSTALL_DIR="${ISAACSIM_INSTALL_DIR:-${_real_home}/isaacsim}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${_real_home}/Downloads}"
CONDA_INSTALL_DIR="${_real_home}/miniconda3"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a

# Run a subcommand as the real user (drops root if needed)
ensure_user() {
  if [[ $EUID -eq 0 && -n "${SUDO_USER-}" ]]; then
    sudo -H -u "$_real_user" bash "$SCRIPT_PATH" "$1"
    return 1
  fi
  return 0
}

_load_conda() {
  declare -f conda > /dev/null && return
  if [[ -f "${CONDA_INSTALL_DIR}/bin/conda" ]]; then
    eval "$("${CONDA_INSTALL_DIR}/bin/conda" shell.bash hook)"
  elif command -v conda > /dev/null; then
    eval "$(conda shell.bash hook)"
  else
    log_err "Conda not found. Run: bash $0 install-conda"; exit 1
  fi
}

_activate_env() {
  _load_conda
  conda activate "${CONDA_ENV}"
}

############################################################
# 1. Install Conda
############################################################
cmd_install_conda() {
  ensure_user "install-conda" || return 0

  if [[ -f "${CONDA_INSTALL_DIR}/bin/conda" ]]; then
    log_ok "Conda found at ${CONDA_INSTALL_DIR}"; return
  fi

  log_info "Installing Miniconda to ${CONDA_INSTALL_DIR}"
  mkdir -p "${DOWNLOAD_DIR}"
  local installer="${DOWNLOAD_DIR}/miniconda.sh"
  wget -qO "${installer}" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
  bash "${installer}" -b -p "${CONDA_INSTALL_DIR}" && rm -f "${installer}"

  eval "$("${CONDA_INSTALL_DIR}/bin/conda" shell.bash hook)"
  conda init --all
  conda config --set auto_activate_base false
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

  log_ok "Miniconda installed. Restart shell or: source ~/.bashrc"
}

############################################################
# 2. Isaac Sim binary
############################################################
cmd_isaacsim_binary() {
  ensure_user "binary" || return 0

  if [[ -d "${ISAACSIM_INSTALL_DIR}/kit" ]]; then
    log_ok "Isaac Sim binary already installed"; return
  fi

  local zip="isaac-sim-standalone-${ISAACSIM_VER}-linux-x86_64.zip"
  local url="https://download.isaacsim.omniverse.nvidia.com/${zip}"
  mkdir -p "${ISAACSIM_INSTALL_DIR}" "${DOWNLOAD_DIR}"

  log_info "Downloading Isaac Sim ${ISAACSIM_VER}"
  [[ -f "${DOWNLOAD_DIR}/${zip}" ]] || wget -q -P "${DOWNLOAD_DIR}" "${url}"

  log_info "Extracting to ${ISAACSIM_INSTALL_DIR}"
  unzip -qo "${DOWNLOAD_DIR}/${zip}" -d "${ISAACSIM_INSTALL_DIR}"

  if [[ -x "${ISAACSIM_INSTALL_DIR}/post_install.sh" ]]; then
    "${ISAACSIM_INSTALL_DIR}/post_install.sh"
  fi
  log_ok "Isaac Sim binary installed at ${ISAACSIM_INSTALL_DIR}"
}

############################################################
# 3. Conda env + Isaac Sim pip
############################################################
cmd_isaacsim_pip() {
  ensure_user "isaacsim-pip" || return 0
  _load_conda

  if conda env list | grep -qw "${CONDA_ENV}"; then
    log_ok "Conda env '${CONDA_ENV}' exists"
  else
    log_info "Creating conda env '${CONDA_ENV}' (python ${PYTHON_VER})"
    conda create -y -n "${CONDA_ENV}" python="${PYTHON_VER}"
  fi

  conda activate "${CONDA_ENV}"
  pip install -q --upgrade pip

  log_info "Installing PyTorch ${TORCH_VER} (${CUDA_CHANNEL})"
  pip install -U "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" \
    --index-url "https://download.pytorch.org/whl/${CUDA_CHANNEL}"

  log_info "Installing Isaac Sim ${ISAACSIM_VER} (pip)"
  pip install "isaacsim[all,extscache]==${ISAACSIM_VER}" \
    --extra-index-url https://pypi.nvidia.com
  log_ok "Isaac Sim ${ISAACSIM_VER} pip installed in env '${CONDA_ENV}'"
}

############################################################
# 4. Isaac Lab
############################################################
cmd_isaaclab() {
  ensure_user "isaaclab" || return 0
  _activate_env

  if [[ -d "${ISAACLAB_DIR}" ]]; then
    log_warn "Isaac Lab exists, pulling latest"
    git -C "${ISAACLAB_DIR}" pull --ff-only || true
  else
    git clone https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
  fi

  cd "${ISAACLAB_DIR}" && chmod +x isaaclab.sh
  yes | ./isaaclab.sh --install
  log_ok "Isaac Lab installed at ${ISAACLAB_DIR}"
}

############################################################
# 5. Extras (objaverse, huggingface_hub)
############################################################
cmd_extras() {
  ensure_user "extras" || return 0
  _activate_env
  log_info "Installing objaverse & huggingface_hub"
  pip install -q -U objaverse huggingface_hub
  log_ok "objaverse & huggingface_hub installed"
}

############################################################
# 6. Assets (download + extract + generate manifests)
############################################################
cmd_assets() {
  ensure_user "assets" || return 0
  _activate_env

  local repo_root
  repo_root="$(cd "$(dirname "$0")" && pwd)"
  local asset_dir="${repo_root}/SpatialGym_IsaacLab/assets/data/figural"

  mkdir -p "${asset_dir}"
  cd "${asset_dir}"

  log_info "Downloading figural assets from HuggingFace"
  huggingface-cli download spatialgym/assets --repo-type dataset --local-dir .
  [[ -d assets ]] && mv assets/* . && rmdir assets

  for archive in random_shapes_usd.tar.gz select_objects.tar.gz; do
    if [[ -f "${archive}" ]]; then
      log_info "Extracting ${archive}"
      tar xzf "${archive}"
    fi
  done

  log_info "Generating manifests"
  local gen_script="${repo_root}/SpatialGym_IsaacLab/assets/utils/generate_manifest.py"
  local dirs=()
  for d in "${asset_dir}"/*/; do
    [[ -d "$d" ]] && dirs+=("$d")
  done
  python "${gen_script}" "${dirs[@]}" --output "${asset_dir}/manifest.json"

  log_ok "Assets ready at ${asset_dir}"
}

############################################################
# 7. Verify
############################################################
cmd_verify() {
  ensure_user "verify" || return 0
  _activate_env
  python -c "from importlib.metadata import version; print(f'Isaac Sim {version(\"isaacsim\")}')" && log_ok "Isaac Sim OK" || log_err "Isaac Sim import failed"
  python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')" && log_ok "PyTorch OK" || log_err "PyTorch import failed"
  log_info "Activate with: conda activate ${CONDA_ENV}"
}

############################################################
# Main
############################################################
usage() { cat <<EOF
Usage: bash $0 <command>

Commands:
  install-conda  Install Miniconda
  binary         Install Isaac Sim binary
  isaacsim-pip   Conda env + Isaac Sim pip
  isaaclab       Install Isaac Lab
  extras         Install objaverse & huggingface_hub
  assets         Download & prepare figural assets
  verify         Verify imports
  all            Full setup
EOF
}

case "${1:-all}" in
  install-conda) cmd_install_conda ;;
  binary)        cmd_isaacsim_binary ;;
  isaacsim-pip)  cmd_isaacsim_pip ;;
  isaaclab)      cmd_isaaclab ;;
  extras)        cmd_extras ;;
  assets)        cmd_assets ;;
  verify)        cmd_verify ;;
  all)
    cmd_install_conda
    cmd_isaacsim_binary
    cmd_isaacsim_pip
    cmd_isaaclab
    cmd_extras
    cmd_assets
    cmd_verify
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac

############################################################
# from nvidia.sh
# 安装isaac sim
# !/usr/bin/env bash

set -e

### 配置项
ISAACSIM_VERSION="5.0.0"
INSTALL_DIR="/home/user/isaacsim"
DOWNLOAD_DIR="/home/user/Downloads"
ZIP_NAME="isaac-sim-standalone-${ISAACSIM_VERSION}-linux-x86_64.zip"
ZIP_URL="https://download.isaacsim.omniverse.nvidia.com/${ZIP_NAME}"

GREEN='\033[32m'
RED='\033[31m'
NC='\033[0m'

echo -e "${GREEN}==> 创建安装与下载目录${NC}"
mkdir -p "${INSTALL_DIR}"
mkdir -p "${DOWNLOAD_DIR}"

cd "${DOWNLOAD_DIR}"

echo -e "${GREEN}==> 下载 Isaac Sim ${ISAACSIM_VERSION}${NC}"
echo -e "${GREEN}URL: ${ZIP_URL}${NC}"

if [ -f "${ZIP_NAME}" ]; then
    echo -e "${GREEN}ZIP 文件已存在，跳过下载${NC}"
else
    wget "${ZIP_URL}"
fi

echo -e "${GREEN}==> 解压 Isaac Sim 到 ${INSTALL_DIR}${NC}"
unzip -o "${ZIP_NAME}" -d "${INSTALL_DIR}"

echo -e "${GREEN}==> 执行 post_install.sh${NC}"
cd "${INSTALL_DIR}"

if [ -f "post_install.sh" ]; then
    chmod +x post_install.sh
    ./post_install.sh
else
    echo -e "${RED}未找到 post_install.sh，跳过该步骤${NC}"
fi

echo -e "${GREEN}==> 安装完成${NC}"
echo -e "${GREEN}安装目录: ${INSTALL_DIR}${NC}"
echo -e "${GREEN}启动方式:${NC}"
echo -e "${GREEN}  cd ${INSTALL_DIR}${NC}"
echo -e "${GREEN}  ./isaac-sim.selector.sh${NC}"