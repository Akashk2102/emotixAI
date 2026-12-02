# Emotix AI – AWS EC2 & NGINX Production Deployment Guide

## 1. Cloud Infrastructure Architecture

```
                    Internet Traffic (Clients)
                                |
                                v
               +----------------------------------+
               |      AWS VPC / Security Group    |
               |      - Port 22:  SSH (Admin)     |
               |      - Port 80:  HTTP            |
               |      - Port 443: HTTPS           |
               +----------------+-----------------+
                                |
                                v
               +----------------------------------+
               |        AWS EC2 Instance          |
               |  (Ubuntu 22.04 LTS / t3.medium)  |
               |                                  |
               |   +--------------------------+   |
               |   |   Docker Container 1     |   |
               |   |   NGINX Reverse Proxy    |   |
               |   |   (Port 80/443 -> 8000)  |   |
               |   +------------+-------------+   |
               |                |                 |
               |                v                 |
               |   +--------------------------+   |
               |   |   Docker Container 2     |   |
               |   |   FastAPI + ResNet-18    |   |
               |   |   (Port 8000)            |   |
               |   +--------------------------+   |
               +----------------------------------+
```

---

## 2. Recommended AWS EC2 Instance Sizing

| Instance Type | vCPUs | RAM | Typical Inference Latency | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| **t3.medium** | 2 | 4 GB | ~70 – 90 ms | Cost-effective CPU production (< $0.04/hr) |
| **c5.large** | 2 | 4 GB | ~45 – 65 ms | Compute-optimized CPU inference |
| **g4dn.xlarge** | 4 | 16 GB + T4 GPU | ~15 – 25 ms | High-traffic GPU acceleration |

---

## 3. Step-by-Step EC2 Setup

### Step 1: Launch EC2 Instance
1. In the AWS Management Console, navigate to **EC2** > **Launch Instance**.
2. **Name**: `emotix-ai-production`
3. **AMI**: Ubuntu Server 22.04 LTS (HVM), SSD Volume Type.
4. **Instance Type**: `t3.medium` (or `g4dn.xlarge` if GPU).
5. **Key Pair**: Select or create an SSH key pair.
6. **Network Settings (Security Group)**:
   - Allow SSH (Port 22) from your IP.
   - Allow HTTP (Port 80) from Anywhere (0.0.0.0/0).
   - Allow HTTPS (Port 443) from Anywhere (0.0.0.0/0).

### Step 2: Connect and Run Provisioning
```bash
# Connect to your instance via SSH
ssh -i your-key.pem ubuntu@<your-ec2-public-ip>

# Clone repository or copy project files
git clone https://github.com/your-username/emotix-ai.git
cd emotix-ai

# Execute automated deployment script
chmod +x deploy/aws_setup.sh
./deploy/aws_setup.sh
```

### Step 3: Verify Running Services
```bash
# Check Docker container status
docker ps

# Check NGINX access logs
docker logs -f emotix-nginx

# Check FastAPI application logs
docker logs -f emotix-api
```
