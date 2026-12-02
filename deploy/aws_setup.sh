#!/usr/bin/env bash
# ==============================================================================
# Emotix AI - Automated AWS EC2 Provisioning Script
# Target OS: Ubuntu 22.04 LTS (t3.medium or g4dn.xlarge)
# Usage: curl -sSL <script-url> | bash
# ==============================================================================

set -euo pipefail

echo "=========================================================="
echo " Starting Emotix AI AWS EC2 Production Deployment"
echo "=========================================================="

# 1. Update system packages
sudo apt-get update -y
sudo apt-get upgrade -y

# 2. Install prerequisites
sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    git \
    ufw

# 3. Install Docker Engine
if ! command -v docker &> /dev/null; then
    echo "[1/5] Installing Docker Engine..."
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg

    echo \
      "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
      $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

    sudo apt-get update -y
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    
    # Add current user to docker group
    sudo usermod -aG docker "$USER"
    echo "Docker installed successfully."
fi

# 4. Configure Firewall (UFW)
echo "[2/5] Configuring AWS instance firewall..."
sudo ufw allow 22/tcp comment 'SSH'
sudo ufw allow 80/tcp comment 'HTTP (NGINX)'
sudo ufw allow 443/tcp comment 'HTTPS (NGINX)'
sudo ufw --force enable

# 5. Launch Application with Docker Compose
echo "[3/5] Starting Emotix AI Docker Compose stack..."
cd "$(dirname "$0")"
docker compose up -d --build

echo "=========================================================="
echo " Emotix AI is now live!"
echo " Access your system at: http://$(curl -s http://checkip.amazonaws.com)"
echo " API OpenAPI Documentation: http://$(curl -s http://checkip.amazonaws.com)/docs"
echo "=========================================================="
