#!/usr/bin/env bash
# ==============================================================================
# KRunner Semantic Search - Universal Linux Installer
# 100% Local, Privacy-First Semantic File Search for KDE Plasma 6
# ==============================================================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}====================================================================${NC}"
echo -e "${BLUE}          KRunner Semantic Search - Installer                      ${NC}"
echo -e "${BLUE}====================================================================${NC}"

# Detect Directories
INSTALL_DIR="${HOME}/.local/share/krunner-semantic"
VENV_DIR="${INSTALL_DIR}/venv"
BIN_DIR="${HOME}/.local/bin"
DBUS_PLUGINS_DIR="${HOME}/.local/share/krunner/dbusplugins"
APPLICATIONS_DIR="${HOME}/.local/share/applications"
SYSTEMD_USER_DIR="${HOME}/.config/systemd/user"
DBUS_SERVICES_DIR="${HOME}/.local/share/dbus-1/services"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "${INSTALL_DIR}/models" "${BIN_DIR}" "${DBUS_PLUGINS_DIR}" "${APPLICATIONS_DIR}" "${SYSTEMD_USER_DIR}" "${DBUS_SERVICES_DIR}"

# 1. Check Python 3
echo -e "\n${YELLOW}[1/6] Checking Python runtime...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 is required but not installed.${NC}"
    exit 1
fi
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo -e "Found Python ${GREEN}${PYTHON_VERSION}${NC}"

# 2. Setup Virtual Environment
echo -e "\n${YELLOW}[2/6] Setting up virtual environment in ${VENV_DIR}...${NC}"
if command -v uv &> /dev/null; then
    echo "Using fast package installer 'uv'..."
    uv venv "${VENV_DIR}" --python python3
    uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_DIR}"
else
    echo "Using standard python venv and pip..."
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip
    "${VENV_DIR}/bin/pip" install -e "${REPO_DIR}"
fi

# 3. Create CLI Symlinks in ~/.local/bin
echo -e "\n${YELLOW}[3/6] Linking executables to ${BIN_DIR}...${NC}"
for script in krunner-semantic-daemon krunner-semantic-indexer krunner-semantic-config krunner-semantic-launcher krunner-semantic-search; do
    ln -sf "${VENV_DIR}/bin/${script}" "${BIN_DIR}/${script}"
    echo -e "  Linked ${GREEN}${BIN_DIR}/${script}${NC}"
done
ln -sf "${BIN_DIR}/krunner-semantic-search" "${BIN_DIR}/semantic-search"
echo -e "  Linked ${GREEN}${BIN_DIR}/semantic-search${NC}"

# 4. Install Desktop Files & KRunner D-Bus Runner
echo -e "\n${YELLOW}[4/6] Registering KRunner D-Bus Runner, Activation & Launchers...${NC}"
# KRunner runner registration
cp "${REPO_DIR}/desktop/plasma-runner-semantic.desktop" "${DBUS_PLUGINS_DIR}/plasma-runner-semantic.desktop"
echo -e "  Installed ${GREEN}${DBUS_PLUGINS_DIR}/plasma-runner-semantic.desktop${NC}"

# D-Bus service auto-activation file
sed "s|Exec=/usr/bin/krunner-semantic-daemon|Exec=${BIN_DIR}/krunner-semantic-daemon|g" \
    "${REPO_DIR}/dbus-1/services/org.kde.krunner_semantic.service" > "${DBUS_SERVICES_DIR}/org.kde.krunner_semantic.service"
echo -e "  Installed ${GREEN}${DBUS_SERVICES_DIR}/org.kde.krunner_semantic.service${NC}"

# Application launcher for settings dialog
sed "s|Exec=krunner-semantic-config|Exec=${BIN_DIR}/krunner-semantic-config|g" \
    "${REPO_DIR}/desktop/krunner-semantic-config.desktop" > "${APPLICATIONS_DIR}/krunner-semantic-config.desktop"
chmod +x "${APPLICATIONS_DIR}/krunner-semantic-config.desktop"
echo -e "  Installed ${GREEN}${APPLICATIONS_DIR}/krunner-semantic-config.desktop${NC}"

# Application launcher for global shortcut (KRunner with pre-filled semantic prefix)
sed "s|Exec=krunner-semantic-launcher|Exec=${BIN_DIR}/krunner-semantic-launcher|g" \
    "${REPO_DIR}/desktop/krunner-semantic-launcher.desktop" > "${APPLICATIONS_DIR}/krunner-semantic-launcher.desktop"
chmod +x "${APPLICATIONS_DIR}/krunner-semantic-launcher.desktop"
echo -e "  Installed ${GREEN}${APPLICATIONS_DIR}/krunner-semantic-launcher.desktop${NC}"
kbuildsycoca6 --noincremental 2>/dev/null || update-desktop-database "${APPLICATIONS_DIR}" 2>/dev/null || true

# 4b. Optional Vicinae Launcher Extension Integration
VICINAE_EXT_DIR="${HOME}/.local/share/vicinae/extensions"
if command -v vicinae &> /dev/null || [ -d "${HOME}/.local/share/vicinae" ]; then
    echo -e "\n${YELLOW}[+] Vicinae launcher detected! Installing Vicinae extension...${NC}"
    mkdir -p "${VICINAE_EXT_DIR}"
    if [ -f "${REPO_DIR}/extensions/vicinae/index.js" ]; then
        mkdir -p "${VICINAE_EXT_DIR}/krunner-semantic-search"
        cp -r "${REPO_DIR}/extensions/vicinae/package.json" "${VICINAE_EXT_DIR}/krunner-semantic-search/"
        cp -r "${REPO_DIR}/extensions/vicinae/plugin.json" "${VICINAE_EXT_DIR}/krunner-semantic-search/"
        cp -r "${REPO_DIR}/extensions/vicinae/index.js" "${VICINAE_EXT_DIR}/krunner-semantic-search/"
        [ -f "${REPO_DIR}/extensions/vicinae/command-icon.png" ] && cp "${REPO_DIR}/extensions/vicinae/command-icon.png" "${VICINAE_EXT_DIR}/krunner-semantic-search/"
        echo -e "  Installed Vicinae extension to ${GREEN}${VICINAE_EXT_DIR}/krunner-semantic-search${NC}"
    else
        echo -e "  ${YELLOW}Extension not yet built. Run 'npm run build' inside extensions/vicinae.${NC}"
    fi
fi

# Ensure systemd user session includes BIN_DIR in PATH for desktop launchers
mkdir -p "${HOME}/.config/environment.d"
echo "PATH=\"${BIN_DIR}:\${PATH}\"" > "${HOME}/.config/environment.d/10-krunner-semantic-path.conf"
systemctl --user import-environment PATH 2>/dev/null || true

# 5. Setup Systemd User Service
echo -e "\n${YELLOW}[5/6] Configuring systemd background daemon...${NC}"
systemctl --user stop krunner-semantic.service 2>/dev/null || true
sed "s|ExecStart=/usr/bin/krunner-semantic-daemon|ExecStart=${BIN_DIR}/krunner-semantic-daemon|g" \
    "${REPO_DIR}/systemd/user/krunner-semantic.service" > "${SYSTEMD_USER_DIR}/krunner-semantic.service"
systemctl --user daemon-reload
systemctl --user enable --now krunner-semantic.service
echo -e "  Enabled and started ${GREEN}krunner-semantic.service${NC}"

# 6. Refresh KRunner
echo -e "\n${YELLOW}[6/6] Reloading KRunner...${NC}"
kquitapp6 krunner 2>/dev/null || true
krunner & disown 2>/dev/null || true

echo -e "\n${GREEN}====================================================================${NC}"
echo -e "${GREEN}✓ Installation complete successfully!                               ${NC}"
echo -e "${GREEN}====================================================================${NC}"
echo -e "You can now:"
echo -e "  1. Open KRunner (${YELLOW}Alt + Space${NC}) and type: ${YELLOW}sem: <your query>${NC}"
echo -e "  2. Search from CLI: ${YELLOW}krunner-semantic-search --query \"<your query>\"${NC}"
if command -v vicinae &> /dev/null; then
    echo -e "  3. Open Vicinae (${YELLOW}Super + Ctrl + Space${NC}) and run: ${YELLOW}Semantic File Search${NC}"
fi
echo -e "  4. Open GUI Settings by typing ${YELLOW}sem: settings${NC} in KRunner, or running:"
echo -e "     ${YELLOW}krunner-semantic-config${NC}"
echo -e "  5. Download the official EmbeddingGemma model directly from the Settings GUI."
