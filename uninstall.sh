#!/usr/bin/env bash
# ==============================================================================
# KRunner Semantic Search - Universal Linux Uninstaller
# Thoroughly removes all service files, launchers, binaries, and user data.
# ==============================================================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

PURGE=false
for arg in "$@"; do
    if [[ "$arg" == "--purge" || "$arg" == "-p" || "$arg" == "--all" ]]; then
        PURGE=true
    fi
done

echo -e "${BLUE}====================================================================${NC}"
echo -e "${BLUE}       KRunner Semantic Search - Complete Uninstaller               ${NC}"
echo -e "${BLUE}====================================================================${NC}"

# 1. Stop and disable systemd user service
echo -e "\n${YELLOW}[1/5] Stopping and disabling background systemd service...${NC}"
systemctl --user stop krunner-semantic.service 2>/dev/null || true
systemctl --user disable krunner-semantic.service 2>/dev/null || true
pkill -f "krunner-semantic-daemon" 2>/dev/null || true

# 2. Remove desktop integration, D-Bus service and systemd units
echo -e "${YELLOW}[2/5] Removing system integrations, launchers, and binaries...${NC}"
rm -f "${HOME}/.local/share/krunner/dbusplugins/plasma-runner-semantic.desktop"
rm -f "${HOME}/.local/share/applications/krunner-semantic-config.desktop"
rm -f "${HOME}/.local/share/applications/krunner-semantic-launcher.desktop"
rm -f "${HOME}/.local/share/dbus-1/services/org.kde.krunner_semantic.service"
rm -f "${HOME}/.config/systemd/user/krunner-semantic.service"
rm -f "${HOME}/.config/systemd/user/graphical-session.target.wants/krunner-semantic.service"
rm -f "${HOME}/.config/systemd/user/default.target.wants/krunner-semantic.service"

rm -f "${HOME}/.local/bin/krunner-semantic-daemon"
rm -f "${HOME}/.local/bin/krunner-semantic-indexer"
rm -f "${HOME}/.local/bin/krunner-semantic-config"
rm -f "${HOME}/.local/bin/krunner-semantic-launcher"
rm -f "${HOME}/.local/bin/krunner-semantic-search"
rm -f "${HOME}/.local/bin/semantic-search"
rm -f "${HOME}/.config/environment.d/10-krunner-semantic-path.conf"
rm -rf "${HOME}/.local/share/vicinae/extensions/krunner-semantic-search"

# Clean up empty parent directories if applicable
rmdir "${HOME}/.local/share/krunner/dbusplugins" 2>/dev/null || true
rmdir "${HOME}/.local/share/krunner" 2>/dev/null || true

# 3. Reload systemd user daemon
echo -e "${YELLOW}[3/5] Reloading systemd user daemon...${NC}"
systemctl --user daemon-reload
systemctl --user reset-failed krunner-semantic.service 2>/dev/null || true

# 4. Handle data directories (Venv, AI models, SQLite vector index, configs)
echo -e "${YELLOW}[4/5] Checking data directories and models...${NC}"
REMOVE_DATA=false
if [ "$PURGE" = true ]; then
    REMOVE_DATA=true
else
    echo -e "User data locations:"
    echo -e "  • Storage & Models: ${BLUE}${HOME}/.local/share/krunner-semantic${NC}"
    echo -e "  • Configurations:   ${BLUE}${HOME}/.config/krunner-semantic${NC}"
    read -p "Do you want to completely remove all data, models, and index databases? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        REMOVE_DATA=true
    fi
fi

if [ "$REMOVE_DATA" = true ]; then
    echo -e "  Removing ${RED}${HOME}/.local/share/krunner-semantic${NC}..."
    rm -rf "${HOME}/.local/share/krunner-semantic"
    echo -e "  Removing ${RED}${HOME}/.config/krunner-semantic${NC}..."
    rm -rf "${HOME}/.config/krunner-semantic"
    echo -e "${GREEN}✓ All application data and models purged.${NC}"
else
    echo -e "${YELLOW}Kept data directories for future use.${NC}"
fi

# 5. Refresh KDE KRunner and application database
echo -e "${YELLOW}[5/5] Refreshing KDE Plasma and KRunner cache...${NC}"
update-desktop-database "${HOME}/.local/share/applications" 2>/dev/null || true
kbuildsycoca6 2>/dev/null || true
kquitapp6 krunner 2>/dev/null || true
krunner & disown 2>/dev/null || true

echo -e "\n${GREEN}====================================================================${NC}"
echo -e "${GREEN}✓ KRunner Semantic Search successfully and cleanly uninstalled!     ${NC}"
echo -e "${GREEN}====================================================================${NC}"
