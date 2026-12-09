# 8GB-Pascal-box 网络共享配置（由 NetworkManager 自动完成）

## 现状（已验证工作）

```
my-pc                              8GB-Pascal-box
┌─────────────────────┐  网线   ┌─────────────────────┐
│ enx00e04c2b5b88     │────────│ enp4s0               │
│ 192.168.1.X/24        │        │ 192.168.1.X/24 (DHCP)│
│ ipv4.method=shared  │        │ 默认路由 → 192.168.1.X  │
│ ip_forward=1        │        │ ip_forward=0（客户端）│
│ nftables masquerade │        │                      │
│      ↓              │        │                      │
│ enp6s0 (实验室网络)  │        │                      │
└─────────────────────┘        └─────────────────────┘
```

- **不需要额外配置**：NetworkManager 检测到"这个网口没有 DHCP 服务器"后自动建了 `ipv4.method=shared` 的连接（名称"有线连接 3"，UUID `3f1d4610-ca54-3715-9188-932b84997560`），并自动装好 NAT 规则。
- XPS 通过 DHCP 拿到地址和默认路由，开箱即用。
- 两边都 `autoconnect: 是` → **重启后自动恢复**。

## 验证命令

```bash
# 在 my-pc 上
nmcli connection show "有线连接 3" | grep -E "ipv4.method|connection.autoconnect"
cat /proc/sys/net/ipv4/ip_forward        # 应为 1
ip -4 addr show enx00e04c2b5b88          # 应为 192.168.1.X/24

# 在 XPS 上
ip route get 8.8.8.8                     # 应显示 via 192.168.1.X dev enp4s0
ping -c2 192.168.1.X                       # 应通（<1ms）
curl -s -o /dev/null -w '%{http_code}\n' https://www.baidu.com
```

## 实测速度

| 场景 | 速度 |
|---|---|
| WiFi（共享前） | 0.4–3 MiB/s |
| 单流（共享后） | 1–11 MB/s |
| 8 流聚合 | 5.6–28 MiB/s（峰值 48） |
| LAN 直连（scp） | 33 MiB/s |

## 万一没恢复

XPS 上手动重连：
```bash
nmcli device disconnect enp4s0 && nmcli device connect enp4s0
# 或
sudo dhclient enp4s0   # 需要 sudo
```

my-pc 上重建共享连接：
```bash
nmcli connection add type ethernet ifname enx00e04c2b5b88 con-name xps-share \
  ipv4.method shared ipv6.method ignore
nmcli connection up xps-share
```
