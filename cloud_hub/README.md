# Lecture2Tex 云主机 (0) 讲义分发中心部署说明

`cloud_hub/server.py` 为零第三方依赖的纯 Python 3.10+ 服务，可直接部署到北大 Ubuntu 云主机（如内网 `10.129.80.196`）。

云端仅分发单讲 PDF。客户端按教学网实录绑定筛选讲次并增量上传，服务端要求单讲提供 X-Video-Id。原整课 PDF 上传和下载接口返回 HTTP 410。合订本可在本地生成。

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
- **令牌优先级**（`client/app/cloud_sync.py`）：目录/健康检查/下载等读请求**优先发只读令牌**，仅当未配置 `read_token` 时用 `admin_token` 读（兼容「仅管理员」配置）；发布/删除**只发 `admin_token`**，未配置时直接报错，绝不降级为只读令牌。

## 3. 权限语义（令牌组合）

| `HUB_READ_TOKEN` | `HUB_ADMIN_TOKEN` | GET 目录/PDF | PUT / DELETE |
|---|---|---|---|
| 已配置 | 已配置（且与读令牌**不同**） | 需读/管理员令牌 | 仅管理员令牌 |
| 已配置 | 空 | 需读令牌 | **全部拒绝**（无管理员令牌） |
| 空 | 已配置 | **公开读**（无需令牌） | 仅管理员令牌 |
| 空 | 空 | **公开读**（无需令牌） | **匿名管理已禁用**，一律 403 |

- 读写令牌相同会在启动时 **ValueError 拒绝启动**：否则只读令牌等于管理员令牌，任何只读客户端都能上传/删除。
- 双空令牌只开放公开读，不再授予匿名管理员权限；确需发布请配置 `HUB_ADMIN_TOKEN`。

## 4. 资源防护（并发上限与空闲超时）

`create_server(..., max_workers=..., idle_timeout=...)` 使用 `LimitedThreadingHTTPServer`：

| 参数 / 环境变量 / 命令行 | 默认 | 说明 |
|---|---|---|
| `max_workers` / `HUB_MAX_WORKERS` / `--max-workers` | `64` | 并发连接（线程）上限，必须为正整数 |
| `idle_timeout` / `HUB_IDLE_TIMEOUT` / `--idle-timeout` | `30` | 单连接空闲超时（秒），必须为正的**有限**数（拒绝 `nan` / `inf`） |

- **非阻塞获取**：accept 后先 `BoundedSemaphore.acquire(blocking=False)`，抢不到即认为满载，**立刻关闭新连接**且不创建线程（不排队，避免连接洪泛耗尽线程/内存）。
- **可靠释放**：许可在线程入口 `process_request_thread` 的 `finally` 中归还，覆盖正常结束、处理异常与线程启动失败；`settimeout` 等建线程前的异常也在 `process_request` 中对称归还，不会泄漏或误减其他连接的计数。
- **空闲超时**：每连接 `settimeout(idle_timeout)`，HTTP keep-alive 空闲超过该时长后由 `BaseHTTPRequestHandler` 关闭连接并释放许可；慢连接不会长期占用名额。
- 满载丢弃与超时关闭都只影响新建/空闲连接，**已建立的上传、下载与 Range 续传语义不变**。

自检（本地回环 + 临时目录，不触碰线上与正式数据）：

```bash
cd cloud_hub && python3 -m unittest test_server      # 并发上限/许可释放/空闲超时/权限矩阵
cd client && python3 -m unittest tests.test_cloud_sync   # 客户端令牌优先级与发布鉴权
```
