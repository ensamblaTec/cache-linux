#!/bin/sh
# ==============================================================================
#  CACHE-LINUX | INSTALADOR UNIVERSAL AUTÓNOMO (Linux & macOS)
#  https://github.com/ensamblatec/cache-linux
# ==============================================================================
set -e

COLOR_RESET="\033[0m"
COLOR_CYAN="\033[1;36m"
COLOR_GREEN="\033[1;32m"
COLOR_YELLOW="\033[1;33m"
COLOR_RED="\033[1;31m"
COLOR_WHITE="\033[1;37m"

printf '%b\n' "${COLOR_CYAN}==========================================================================================${COLOR_RESET}"
printf '%b\n' "${COLOR_WHITE}  🦀 CACHE-LINUX | INSTALADOR UNIVERSAL AUTÓNOMO DE OPTIMIZACIÓN DE MEMORIA${COLOR_RESET}"
printf '%b\n' "${COLOR_CYAN}==========================================================================================${COLOR_RESET}"

OS="$(uname -s)"
ARCH="$(uname -m)"
UID_NUM="$(id -u)"

printf '%b\n' "  🔍 Plataforma Detectada: ${COLOR_YELLOW}${OS} (${ARCH})${COLOR_RESET}"

if ! command -v cargo >/dev/null 2>&1; then
    printf '%b\n' "${COLOR_RED}  ✗ Rust/Cargo no encontrado. Por favor instala Rust: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh${COLOR_RESET}"
    exit 1
fi

if [ "${OS}" = "Linux" ] && [ "${UID_NUM}" -eq 0 ]; then
    INSTALL_DIR="/usr/local/bin"
    DATA_DIR="/var/lib/cache-linux"
else
    if [ -z "${HOME:-}" ]; then
        printf '%b\n' "${COLOR_RED}  ✗ Variable HOME no definida para instalación de usuario.${COLOR_RESET}"
        exit 1
    fi
    INSTALL_DIR="${HOME}/.local/bin"
    DATA_DIR="${HOME}/.local/share/cache-linux"
fi

mkdir -p "${INSTALL_DIR}"
mkdir -p "${DATA_DIR}/telemetry"

printf '%b\n' "  ⚙️  Compilando binario de alto rendimiento con Rust y LTO..."
cargo build --release
cp target/release/cache-linux "${INSTALL_DIR}/cache-linux"
chmod 0755 "${INSTALL_DIR}/cache-linux"

if [ -f "memory_tcn_model.json" ] && [ ! -f "${DATA_DIR}/memory_tcn_model.json" ]; then
    cp memory_tcn_model.json "${DATA_DIR}/memory_tcn_model.json"
fi

printf '%b\n' "  ${COLOR_GREEN}✓ Binario instalado en: ${INSTALL_DIR}/cache-linux${COLOR_RESET}"

# Setup Systemd on Linux
if [ "${OS}" = "Linux" ]; then
    if [ "${UID_NUM}" -eq 0 ]; then
        printf '%b\n' "  🛠️  Configurando servicio de sistema hardened (/etc/systemd/system/cache-linux.service)..."
        SYSTEMD_SYS_DIR="/etc/systemd/system"
        mkdir -p "${SYSTEMD_SYS_DIR}"

        cat <<EOF > "${SYSTEMD_SYS_DIR}/cache-linux.service"
[Unit]
Description=Cache-Linux: Autonomous Memory & Page Cache Optimizer
After=network.target

[Service]
Type=simple
WorkingDirectory="${DATA_DIR}"
StateDirectory=cache-linux
ExecStart="${INSTALL_DIR}/cache-linux" --daemon --auto-tune --storage-dir "${DATA_DIR}/telemetry" --model-path "${DATA_DIR}/memory_tcn_model.json"
Restart=always
RestartSec=5
LimitNOFILE=65535
StandardOutput=journal
StandardError=journal
CapabilityBoundingSet=CAP_SYS_ADMIN CAP_DAC_OVERRIDE
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
LockPersonality=yes
RestrictRealtime=yes
RestrictSUIDSGID=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
ReadWritePaths=/proc/sys/vm ${DATA_DIR}

[Install]
WantedBy=multi-user.target
EOF

        if systemctl daemon-reload && systemctl enable --now cache-linux.service; then
            printf '%b\n' "  ${COLOR_GREEN}✓ Servicio de sistema cache-linux.service (--auto-tune) iniciado exitosamente.${COLOR_RESET}"
        else
            printf '%b\n' "  ${COLOR_YELLOW}⚠ Archivo creado en ${SYSTEMD_SYS_DIR}/cache-linux.service, pero systemctl no pudo activarlo automáticamente.${COLOR_RESET}"
        fi
    else
        printf '%b\n' "  🛠️  Configurando servicio de usuario en modo sombra (systemd user service)..."
        SYSTEMD_USER_DIR="${HOME}/.config/systemd/user"
        mkdir -p "${SYSTEMD_USER_DIR}"

        cat <<EOF > "${SYSTEMD_USER_DIR}/cache-linux.service"
[Unit]
Description=Cache-Linux Autonomous Memory Optimizer Daemon (Shadow Mode)
After=network.target

[Service]
Type=simple
WorkingDirectory="${DATA_DIR}"
ExecStart="${INSTALL_DIR}/cache-linux" --daemon --dry-run --storage-dir "${DATA_DIR}/telemetry" --model-path "${DATA_DIR}/memory_tcn_model.json"
Restart=always
RestartSec=5
LimitNOFILE=65535
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
EOF

        if systemctl --user daemon-reload && systemctl --user enable --now cache-linux.service; then
            printf '%b\n' "  ${COLOR_GREEN}✓ Servicio de usuario cache-linux.service (--dry-run) iniciado exitosamente.${COLOR_RESET}"
        else
            printf '%b\n' "  ${COLOR_YELLOW}⚠ Archivo creado en ${SYSTEMD_USER_DIR}/cache-linux.service, pero systemctl --user no pudo activarlo (¿sin sesión D-Bus de usuario?).${COLOR_RESET}"
        fi
        printf '%b\n' "  ${COLOR_YELLOW}ℹ Modo usuario sin privilegios ejecuta --dry-run. Para auto-ajuste del kernel ejecuta: sudo ./install.sh o sudo cache-linux service install${COLOR_RESET}"
    fi
fi

printf '\n%b\n' "${COLOR_CYAN}==========================================================================================${COLOR_RESET}"
printf '%b\n' "${COLOR_GREEN}  🎉 ¡INSTALACIÓN COMPLETADA CON ÉXITO!${COLOR_RESET}"
printf '%b\n' "${COLOR_CYAN}==========================================================================================${COLOR_RESET}"
printf '%b\n' "  💡 Comandos rápidos disponibles:"
printf '%b\n' "     ${COLOR_YELLOW}cache-linux status${COLOR_RESET}                    (Consulta telemetría y salud de RAM en vivo)"
printf '%b\n' "     ${COLOR_YELLOW}cache-linux simulate rust-build 4096${COLOR_RESET}  (Simula ráfagas de memoria con IA)"
printf '%b\n' "     ${COLOR_YELLOW}cache-linux calibrate${COLOR_RESET}                 (Calibra latencia y parámetros óptimos de kernel)"
printf '%b\n' "     ${COLOR_YELLOW}cache-linux conf auto-tune=true${COLOR_RESET}       (Habilita auto-ajuste autónomo en caliente si tiene privilegios)"
printf '%b\n' "     ${COLOR_YELLOW}cache-linux swap-reclaim${COLOR_RESET}              (Evacúa Swap a RAM física instantáneamente)"
printf '%b\n' "     ${COLOR_WHITE}Panel Web en vivo: ${COLOR_CYAN}http://127.0.0.1:9190${COLOR_RESET}"
printf '%b\n\n' "${COLOR_CYAN}==========================================================================================${COLOR_RESET}"
