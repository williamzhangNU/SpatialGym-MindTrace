#安装anydesk
#!/usr/bin/env bash

set -e

# Variables
TMPDIR=$(mktemp -d)
DEB_URL="https://download.anydesk.com/linux/anydesk_7.1.2-1_amd64.deb"  # 示例版本
DEB_FILE="$TMPDIR/anydesk.deb"

RED='\033[31m'
NC='\033[0m'   # No Color

echo -e "${RED}==> 更新软件包列表${NC}"
sudo apt update

# 安装依赖
echo -e "${RED}==> 安装依赖包${NC}"
sudo apt install -y wget apt-transport-https ca-certificates

# 下载 AnyDesk 最新 deb 包
echo -e "${RED}==> 下载 AnyDesk 安装包${NC}"
wget -O "$DEB_FILE" "$DEB_URL"

# 安装 AnyDesk
echo -e "${RED}==> 安装 AnyDesk${NC}"
sudo apt install -y "$DEB_FILE"

echo -e "${RED}==> 清理临时文件${NC}"
rm -rf "$TMPDIR"

echo -e "${RED}==> 安装完成！你现在可以运行: anydesk${NC}"

#安装isaac sim
#!/usr/bin/env bash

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

#如果驱动存在问题：
#!/usr/bin/env bash
set -euo pipefail

############################
# 全局配置
############################
DRIVER_VERSION="580.105.08"
DRIVER_RUN="NVIDIA-Linux-x86_64-${DRIVER_VERSION}.run"
DOWNLOAD_DIR="/home/user/Downloads"
DRIVER_URL="https://us.download.nvidia.com/XFree86/Linux-x86_64/${DRIVER_VERSION}/${DRIVER_RUN}"

############################
# 颜色定义
############################
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok()      { echo -e "${GREEN}[OK]${NC}   $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error()   { echo -e "${RED}[ERR]${NC}  $*"; }

############################
# 非交互 & needrestart
############################
export DEBIAN_FRONTEND=noninteractive
export NEEDRESTART_MODE=a

############################
# Root 检查
############################
if [[ $EUID -ne 0 ]]; then
  log_error "请使用 root 运行：sudo bash $0"
  exit 1
fi

############################
# 基本信息
############################
log_info "Kernel: $(uname -r)"
log_info "OS:"
lsb_release -a || true

############################
# 创建下载目录
############################
log_info "确保下载目录存在：${DOWNLOAD_DIR}"
mkdir -p "${DOWNLOAD_DIR}"
cd "${DOWNLOAD_DIR}"

############################
# 下载 NVIDIA 驱动
############################
if [[ ! -f "${DRIVER_RUN}" ]]; then
  log_info "下载 NVIDIA 驱动：${DRIVER_RUN}"
  wget -c "${DRIVER_URL}"
else
  log_ok "驱动已存在，跳过下载"
fi

chmod +x "${DRIVER_RUN}"

############################
# 清理旧 NVIDIA / CUDA
############################
log_info "清理已有 NVIDIA / CUDA 包"

apt purge -y '^nvidia-.*' '^libnvidia-.*' '^cuda-.*' || true
apt autoremove -y --purge || true
apt autoclean -y || true

log_ok "旧驱动清理完成"

############################
# 禁用 nouveau
############################
log_info "禁用 nouveau"

cat <<EOF >/etc/modprobe.d/blacklist-nouveau.conf
blacklist nouveau
options nouveau modeset=0
EOF

update-initramfs -u

log_ok "nouveau 已禁用并更新 initramfs"

############################
# 安装依赖
############################
log_info "安装构建依赖"

apt update -y
apt install -y \
  build-essential \
  dkms \
  pkg-config \
  linux-headers-$(uname -r)

log_ok "依赖安装完成"

############################
# 人工步骤提示
############################
echo
echo -e "${RED}============================================================${NC}"
echo -e "${RED}⚠️  关键人工步骤（必须照做）${NC}"
echo -e "${RED}------------------------------------------------------------${NC}"
echo -e "${YELLOW}1️⃣  系统即将重启${NC}"
echo -e "${YELLOW}2️⃣  重启后请操作：${NC}"
echo -e "${YELLOW}   - 按 Ctrl + Alt + F3 进入 TTY${NC}"
echo -e "${YELLOW}   - 登录后执行：${NC}"
echo
echo -e "${GREEN}   sudo systemctl stop gdm || sudo systemctl stop lightdm || sudo systemctl stop sddm${NC}"
echo -e "${GREEN}   sudo ${DOWNLOAD_DIR}/${DRIVER_RUN} \\${NC}"
echo -e "${GREEN}     --dkms \\${NC}"
echo -e "${GREEN}     --disable-nouveau \\${NC}"
echo -e "${GREEN}     --no-cc-version-check${NC}"
echo
echo -e "${YELLOW}3️⃣  安装过程中：${NC}"
echo -e "${YELLOW}   - rebuild initramfs → Yes${NC}"
echo -e "${YELLOW}   - 32-bit libs → Yes${NC}"
echo -e "${YELLOW}   - nvidia-xconfig → Yes${NC}"
echo -e "${RED}============================================================${NC}"
echo


read -p "按 Enter 现在重启系统..." _
reboot

# 安装objaverse和huggingface_hub
pip install -U objaverse huggingface_hub

wget https://huggingface.co/datasets/cindyxl/ObjaversePlusPlus/resolve/main/annotated_800k.json
mv annotated_800k.json /home/user/isaacsim/SpatialGym/objaverse++/annotated_800k.json