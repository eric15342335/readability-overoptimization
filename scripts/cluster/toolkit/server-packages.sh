#!/usr/bin/env bash
# Install the admin and debugging tools the server scripts rely on (dsctl.sh and glmctl.sh need
# curl), on Ubuntu 22.04 or 24.04. Does nothing when all are installed. Refuses removals and
# MACA/MetaX/KMD changes; installs the dependency upgrades apt needs and records versions before
# and after under APT_EVIDENCE_DIR. Points Ubuntu sources at APT_MIRROR, keeping a backup.
# Both bootstraps run it as root.
set -euo pipefail
APT_MIRROR=${APT_MIRROR:-https://mirrors.huaweicloud.com/ubuntu}
APT_MIRROR=${APT_MIRROR%/}
PACKAGES=(curl jq iproute2 procps psmisc lsof strace tmux rsync less vim-tiny htop btop nvtop ffmpeg
    git cmake ninja-build build-essential libncurses-dev libncursesw5-dev libdrm-dev libsystemd-dev libssl-dev)
. /etc/os-release
case ${VERSION_CODENAME:-} in
    jammy)
        f=/etc/apt/sources.list
        if grep -Eq '^deb .*https?://[^/]+/ubuntu/? ' "$f" && ! grep -Fq "deb $APT_MIRROR/ " "$f"; then
            backup=/root/apt-backup-$(date +%Y%m%d-%H%M%S)
            mkdir -p "$backup"
            cp -a "$f" "$backup/"
            sed -i -E "s|https?://[^/]+/ubuntu/? |$APT_MIRROR/ |g" "$f"
            echo "Pointed $f at $APT_MIRROR; original in $backup"
        fi
        ;;
    noble)
        f=/etc/apt/sources.list.d/ubuntu.sources
        grep -q '^Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg$' "$f"
        if grep '^URIs:' "$f" | grep -vqFx "URIs: $APT_MIRROR/"; then
            backup=/root/apt-backup-$(date +%Y%m%d-%H%M%S)
            mkdir -p "$backup"
            cp -a "$f" "$backup/"
            sed -i "s|^URIs:.*|URIs: $APT_MIRROR/|" "$f"
            echo "Pointed $f at $APT_MIRROR; original in $backup"
        fi
        ;;
    *)
        echo "Requires Ubuntu 22.04 or 24.04, found ${PRETTY_NAME:-unknown}" >&2
        exit 1
        ;;
esac
if dpkg -s "${PACKAGES[@]}" > /dev/null 2>&1; then
    echo "Server packages already installed"
    exit 0
fi
# Direct, not through a proxy; APT_MIRROR selects the apt mirror.
apt=(env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY DEBIAN_FRONTEND=noninteractive
    apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30)
"${apt[@]}" update
# --no-upgrade skips listed installed packages, but dependencies can still be upgraded.
plan=$(LC_ALL=C "${apt[@]}" -s install --no-install-recommends --no-upgrade --no-remove "${PACKAGES[@]}")
mapfile -t changed_packages < <(awk '/^Inst / {print $2}' <<< "$plan")
record_versions() {
    local package
    for package in "${changed_packages[@]}"; do
        dpkg-query -W -f='${Package}=${Version}\n' "$package" 2>/dev/null ||
            printf '%s=<not-installed>\n' "$package"
    done
}
APT_EVIDENCE_DIR=${APT_EVIDENCE_DIR:-/root/apt-evidence-$(date +%Y%m%d-%H%M%S)}
case $APT_EVIDENCE_DIR in /root/*) ;; *) echo 'APT_EVIDENCE_DIR must be under /root' >&2; exit 1 ;; esac
mkdir -p "$APT_EVIDENCE_DIR"
grep '^Inst ' <<< "$plan" > "$APT_EVIDENCE_DIR/apt-changes.txt" || true
record_versions > "$APT_EVIDENCE_DIR/apt-pins-before.txt"
trap 'record_versions > "$APT_EVIDENCE_DIR/apt-pins-after.txt"' EXIT
if printf '%s\n' "${changed_packages[@]}" | grep -qiE 'maca|metax|kmd|^mx'; then
    echo "$plan" >&2
    echo 'Protected MACA/MetaX/mx/KMD package change proposed; refusing installation' >&2
    exit 1
fi
"${apt[@]}" install -y --no-install-recommends --no-upgrade --no-remove "${PACKAGES[@]}"
echo "Server packages installed: ${PACKAGES[*]}"
