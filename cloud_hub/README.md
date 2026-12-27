# Lecture2Tex 云主机 (0) 讲义分发中心部署说明

`cloud_hub/server.py` 运行在 Python 3.10+。启用云端合订本时，在 Hub 的运行环境安装 PyMuPDF。

生成服务按教学网实录绑定增量发布单讲 PDF，Hub 以已发布的单讲 PDF 自动生成整课合订本。合订本也可以在本地生成。

同一门课以实录 ID 稳定识别单讲。管理员在另一台设备上换目录发布时沿用原下载地址，同名的不同实录分别保存。旧目录中同一实录、同一摘要的重复记录只合订一次，各下载地址仍然保留。合订会校验单讲顺序、摘要和书签标题，重复提交相同内容会直接清除待合订标记。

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

讲义由学生本机客户端生成。受信任的发布进程可使用 `L2T_GENERATED_HUB_URL` 和 `L2T_GENERATED_HUB_TOKEN` 按课程和实录发布成品 PDF。Hub 使用相同的专用凭据 `HUB_GENERATED_TOKEN`，并监听受保护的地址。云端已有同一实录时会保留现有版本，新增单讲后可根据已保存的单讲更新整课 PDF。该凭据只允许发布和合订。

客户端发行时预置 `L2T_GATEWAY_URL`。教学网同步和本地生成完成后，桌面客户端检查本课已绑定实录的成品 PDF，通过统一入口补传缺失单讲，再触发一次合订。网关持有 Hub 凭据，学生无需登录云端。详见[统一入口配置](../client/SERVICE.md#云端讲义阅读入口)。

- **旧版生产机**：在客户端「设置 → 云端讲义中心」填入讲义服务地址、`read_token` 与 `admin_token`。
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
