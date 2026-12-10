> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# h2_tube_thermal — 高压氢气管束车充装绝热温升微批梯度累积引擎

高压氢气管束车（20–45 MPa 多气瓶组管束）在快充过程中受绝热压缩与焦耳-汤姆逊负效应叠加影响，瓶内气体温升显著且各气瓶组（Bottle Bank）间存在流量与散热差异。本项目基于 Python 3.11 纯标准库实现多气瓶组绝热温升回归模型的微批梯度累积、跨分片重排等价归约、过温气瓶组仲裁隔离与 SQLite WAL 充装曲线版本管控。

## 本机纯 Python 快速验证与 CLI 探测

项目零第三方依赖，可直接使用本机 Python 3.11+ 运行全量单元测试与 CLI 探测命令：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

如果本机已安装 `pytest`，也可直接运行：

```bash
PYTHONPATH=src pytest -q
```

CLI 核心探测命令（覆盖端到端演示、五路重排等价与流式压测、并发锁与回滚故障回放、以及 HTTP 服务启动）：

```bash
PYTHONPATH=src python3 -m h2_tube_thermal.cli demo
PYTHONPATH=src python3 -m h2_tube_thermal.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m h2_tube_thermal.cli fault-replay
PYTHONPATH=src python3 -m h2_tube_thermal.cli serve --host 127.0.0.1 --port 18485
```

## 领域模型与系统架构

系统按严格分层有向无环依赖（DAG）组织为 8 个物理独立的业务子包，跨子包仅通过公开契约（`contracts`）与服务门面（`service`）交互：

| 子包 | 核心职责 |
| --- | --- |
| `bottle_stream` | 管束车气瓶组微批切分、空瓶位（`is_blank_cylinder`）掩码标记、充装时间窗截断过滤与按组物理分片 |
| `gas_scale` | 绑定充装曲线版本的入口压力/预冷温度/环境开尔文温度平移不变归一化、热敏电阻哨兵隔离与零方差特征保护 |
| `manifold_agg` | 基于规范气瓶键排序与精确有理数累加的多气瓶组归约器，保证单瓶/微批/整车/乱序/按组分片五路比特级数值等价 |
| `thermal_veto` | 跨气瓶组稳健残差偏离检测、过温安全上限（如 358.15 K 复合内胆限值）仲裁降权与超限气瓶组隔离判定 |
| `ramp_accum` | 绝热温升岭回归微批梯度累积调度、全局 L2 范数裁剪与逆时间步长衰减更新 |
| `trailer_db` | SQLite WAL 持久化（`fill_curve_versions` / `thermal_checkpoints` / `trailer_commit_log` / `vetoed_banks` / `store_meta`）、乐观锁、`commit_epoch` fencing 令牌、幂等提交、回滚重提裁决、晚到气瓶组撤回墓碑与回滚隔离 |
| `fill_reconcile` | 充装前后温升对齐核对、参数偏移监控与异常充装批次阻断（Hold） |
| `gas_bench` | 五路重排等价性回放校验、fencing 晚到请求拦截、回滚重提裁决、撤回墓碑与曲线回滚脏态隔离回放、`tracemalloc` 有界内存流式压测 |

完整契约与数值规范参见 [SPEC.md](docs/SPEC.md) 与 [DESIGN.md](docs/DESIGN.md)。

## HTTP API 端点

通过 `ThreadingHTTPServer` 暴露标准库 JSON 接口（默认监听端口 `18485`）：

- `GET /healthz`：服务健康检查与当前激活充装曲线版本
- `GET /routes`：列出已注册路由清单
- `POST /api/h2/fills`：提交一批管束车气瓶充装采样，执行截断、归一化、过温仲裁、微批梯度累积与对账落盘
- `GET /api/h2/curves`：查询充装曲线版本列表、最新温升模型检查点与当前隔离气瓶组
- `POST /api/h2/rollback`：按目标版本号回滚充装曲线并清理后续脏权重及失效过温隔离记录
- `GET /api/h2/reconcile`：查看最近批次充装前后数值核对摘要与留置（Hold）记录

## 可选容器运行方式

如需在隔离容器中以单服务方式运行 HTTP API，可在项目根目录执行：

```bash
docker compose up -d --build
```

容器默认映射宿主端口 `18485`，无需任何外部数据库容器或第三方 Python 包下载。
