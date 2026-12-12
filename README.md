# 试车振动记录仪 — 数据区原地后移迁移

升级后记录盘开头要留给索引：每块 4 KiB 的 RAW 镜像需要把数据区**原地后移 N 块**
（N = 原盘尾空闲块数），迁移可中断、可续搬；搬移/改写过程中还能按**原块号**读写；
完成后下载等长镜像，前 N 块全零、其余各块按原顺序保留最新内容。全程只允许镜像之外
64 KiB 的辅助空间。

## 快速开始（Docker Compose）

```bash
docker compose up --build -d
# 浏览器打开 http://localhost:8080
```

数据卷 `recorder-data` 持久化镜像、进度和日志；`restart: unless-stopped` 保证
进程被强停/断电后自动拉起并续搬。

非 Docker 运行：

```bash
python3 -m pip install -r requirements.txt
RECORDER_DATA=./data uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 使用流程

1. **导入**：填镜像标识、选择 RAW 文件（大小须为 4096 的整数倍）、填盘尾空闲块数 N。
   上传内容直接流式写入 `disk.img`，不会在镜像外生成整份副本。
2. **迁移**：点“开始/继续”，服务后台按窗口批量搬移；进度条实时显示已搬/未搬块数。
   可随时“暂停/继续”，或“单步搬移”。
3. **原地读写**：在“按原块号读写”里输入原块号 `b`，可读出并整块改写。
   搬移中的块会写到它**当前的真实位置**（未搬在 `b`，已搬在 `b+N`）。
4. **模拟掉电**：勾选“半块强停时直接杀掉服务进程”，在改写时填“写半块字节数”，
   操作只会写入前半块然后进程被 SIGKILL。Docker 自动重启后，该块要么整块是旧值、
   要么整块是新值。
5. **下载**：迁移完成后按钮可用，得到与原盘等长的镜像：前 N 块全零，其余按原序。

## 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET  | `/api/images` | 列出镜像及状态 |
| PUT  | `/api/images/{id}?tail_blocks=N` | 导入，请求体为 RAW 字节流 |
| GET  | `/api/images/{id}` | 进度、`moved_blocks`/`remaining_blocks`、`aux_bytes` 等 |
| POST | `/api/images/{id}/migrate/start` | 启动/恢复后台搬移 |
| POST | `/api/images/{id}/migrate/step?budget=&fault_bytes=&hard_stop=` | 单步搬移（可注入半块强停） |
| POST | `/api/images/{id}/migrate/pause` / `resume` | 暂停 / 继续 |
| GET  | `/api/images/{id}/blocks/{b}` | 按原块号读 4 KiB |
| PUT  | `/api/images/{id}/blocks/{b}?fault_bytes=&hard_stop=` | 按原块号原子改写 |
| GET  | `/api/images/{id}/download` | 下载迁移后的等长镜像 |
| DELETE | `/api/images/{id}` | 删除镜像 |

`hard_stop=true` 时进程在写完半块后立即 `_exit(75)`，用于真实模拟断电（返回连接
中断）；默认 `false` 时返回 `503 {stopped:true}` 但保留磁盘上的半写状态。

## 设计要点

**几何**：总块数 `B`，尾空闲 `N`，数据块 `M = B - N`。原块 `b` 最终位于槽 `b+N`，
前 `N` 槽留给索引（完成后清零）。

**搬移窗口**：已搬 `k` 块总是数据区顶部 `[M-k, M-1]`。每步搬
`w = min(N, M-k)` 块：源 `[M-k-w, M-k-1]` → 目标 `[M-k-w+N, M-k-1+N]`。
因为 `w ≤ N`，目标下界 `≥ M-k`，严格高于所有未搬源；批内降序拷贝。因此任意时刻都能
在字节级中断并安全重放，且不需要额外暂存盘。

**进度提交**：整批 `fsync` 后才把新 `k` 写入 `aux/progress`（双 32 字节 CRC 槽，
交替写入 + fsync）。崩溃在提交前 → 重放本批；提交后 → 永不重读已被后续步骤覆盖的
数据，已确认进度不丢。

**原块号寻址**：`b ≥ M-k` 在槽 `b`，否则在槽 `b+N`；切换点严格取自已提交的 `k`。

**原子改写（日志）**：先把旧块存入 `aux/wip`（4 KiB）并 fsync → 写 `aux/journal`
（目标槽、代号、旧块 CRC）并 fsync → 写新块并 fsync → 删除 journal 并 fsync 目录
（提交点）。重启时若仍有 journal，说明改写可能被撕裂，用 wip 回滚。故中断的改写
**要么整块生效、要么整块撤销**，而“已确认的写入”（journal 已删）绝不丢失。

**辅助空间**：镜像外文件仅有 `plan.json`（约 100 B）、`aux/progress`（64 B）、
`aux/journal`（64 B）、`aux/wip`（4 KiB），峰值约 4.4 KiB，远低于 64 KiB。导入不做
镜像副本，下载为流式，不会临时落盘整份镜像。

## 测试

```bash
python3 -m pytest tests -q
```

- `tests/test_migration.py`：几何、分步/读回、重启续搬、前后/边界改写、半块回滚、
  暂停、下载、HTTP 全流程、辅助空间上限。
- `tests/test_crash_process.py`：真实子进程 `SIGKILL`（迁移中 / 改写中 / 反复杀），
  重启后验证整块一致与最终镜像逐字节正确。
