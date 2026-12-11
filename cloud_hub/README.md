# Lecture2Tex 云主机 (0) 讲义分发中心部署说明

`cloud_hub/server.py` 为零第三方依赖的纯 Python 3.10+ 服务，可直接部署到北大 Ubuntu 云主机（如内网 `10.129.80.196`）。

## 1. 部署步骤（Ubuntu 云主机）

```bash
sudo mkdir -p /opt/lecture2tex_hub /srv/lecture2tex_hub
sudo cp server.py /opt/lecture2tex_hub/server.py
sudo chown -R $USER:$USER /opt/lecture2tex_hub /srv/lecture2tex_hub

# 生成强随机双令牌
READ_TOK=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')
ADMIN_TOK=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
echo "READ_TOKEN=$READ_TOK"
echo "ADMIN_TOKEN=$ADMIN_TOK"
```

### 方式 A：systemd 托管（推荐）

复制 `lecture2tex-hub.service.example` 到 `/etc/systemd/system/lecture2tex-hub.service`，填入 `User`、`HUB_READ_TOKEN`、`HUB_ADMIN_TOKEN`（如无反代直接内网验收，可将 `HUB_HOST` 设为 `0.0.0.0`），然后启动：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now lecture2tex-hub
sudo systemctl status lecture2tex-hub
```

### 方式 B：前置 HTTPS 反向代理（Nginx / Caddy）

若配置了域名与 HTTPS（推荐），`server.py` 监听 `127.0.0.1:8780`，Nginx 反代样例：

```nginx
server {
    listen 443 ssl http2;
    server_name notes.example.edu.cn;
    client_max_body_size 512m;

    location / {
        proxy_pass http://127.0.0.1:8780;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_request_buffering off;
        proxy_buffering off;
    }
}
```

## 2. 客户端配置

- **生产机**：在客户端「设置 → 云端讲义中心」填入云主机地址（如 `http://10.129.80.196:8780` 或 HTTPS 域名）、`read_token` 与 `admin_token`。
- **其他电脑客户端**：只需填入云主机地址与 `read_token`（只读），打开教学网首页或课程页即可自动匹配并获取对应课程讲义 PDF。
