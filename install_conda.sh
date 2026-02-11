#!/usr/bin/env bash
set -euo pipefail

# Detect real user if running via sudo
_real_user="${SUDO_USER:-$(whoami)}"
_real_home="$(getent passwd "$_real_user" | cut -d: -f6)"
SCRIPT_PATH="$(readlink -f "$0")"

# Install Miniconda for current user (non-root)
INSTALL_DIR="${_real_home}/miniconda3"

# Drop privileges if running as root with sudo
if [[ $EUID -eq 0 && -n "${SUDO_USER-}" ]]; then
  echo "[INFO] Dropping root privileges to install for user $_real_user..."
  sudo -H -u "$_real_user" bash "$SCRIPT_PATH" "$@"
  exit $?
fi

# Ensure we are not root (unless user intended root install, but unlikely)
if [[ $EUID -eq 0 ]]; then
   echo "[WARN] Running as root! Installing to /root/miniconda3. Are you sure? (Ctrl+C to abort)"
   sleep 3
fi

if command -v conda &>/dev/null; then
  echo "[OK] Conda already installed: $(conda --version)"; exit 0
fi

echo "[INFO] Installing Miniconda to ${INSTALL_DIR}"
wget -qO /tmp/miniconda.sh "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
bash /tmp/miniconda.sh -b -p "${INSTALL_DIR}" && rm -f /tmp/miniconda.sh
eval "$("${INSTALL_DIR}/bin/conda" shell.bash hook)"
conda init --all
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
echo "[OK] Miniconda installed. Restart your shell or run: source ~/.bashrc"
