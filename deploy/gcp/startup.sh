#!/usr/bin/env bash
# First-boot host setup; safe to repeat on every boot.
set -euo pipefail
[ -e /var/lib/ticker-change-ready ] && exit 0
export DEBIAN_FRONTEND=noninteractive
# Ubuntu mirrors sometimes stall mid-download: give up quickly and resume.
printf 'Acquire::Retries "10";\nAcquire::http::Timeout "15";\n' > /etc/apt/apt.conf.d/80-retries
apt-get update -q
apt-get install -yq docker.io nginx certbot python3-certbot-nginx
if [ ! -e /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
swapon -a
install -d /srv/ticker-change/releases
install -d -o 1000 -g 1000 /srv/ticker-change/data   # container runs as 1000:1000
install -d -m 700 /etc/ticker-change
touch /var/lib/ticker-change-ready
