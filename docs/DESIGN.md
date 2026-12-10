# 系统架构与数值设计（h2_tube_thermal）

## 1. 工程目标与物理背景

高压氢气管束车（20 MPa / 30 MPa / 45 MPa 多组管束）充装阶段存在显著的绝热压缩生热与氢气负焦耳-汤姆逊节流温升。现场加氢机采集各气瓶组（`bottle_bank`）的入口压力、环境开尔文温度、预冷温度、升压速率、初始荷电状态（SoC）与目标压力，并持续微批更新绝热温升回归模型，用于预测各组充装末温并触发安全压温保护。

生产现场常遇到五类工程难题：
1. 不同站控网关上报粒度不同（单瓶逐条、微批缓冲、整车合批、乱序到达、按气瓶组分片并发汇总），若采用普通浮点在线累加，结合律破坏会引起模型权重与残差偏移。
2. 传感器基线漂移或采用高位绝对温标偏移时，直接套用一趟平方和公式计算方差会发生灾难性消去；而整车同一目标压力段还会出现零方差常量特征。
3. 管束车常存在关闭阀门的空瓶位（`is_blank_cylinder=True`）、断线热敏电阻哨兵值以及晚于当前充装窗口截止时刻的采样，若未在归约前彻底掩码剥离，会稀释梯度均值并污染模型。
4. 局部支管节流异常引起单组气瓶过温跳变时，无边界梯度更新会导致权重发散；同时并发提交、重放重复批次、晚到气瓶组撤回与曲线版本回滚必须保持事务一致性。

## 2. 分层子包拓扑（严格 DAG）

```text
Layer 0 (基础流与存储) : bottle_stream              trailer_db
                              \                        /
Layer 1 (版本特征缩放) :             gas_scale
                                     /       \
Layer 2 (归约与过温仲裁):   manifold_agg    thermal_veto
                                     \       /
Layer 3 (微批梯度更新) :             ramp_accum
                                         |
Layer 4 (端到端对账落盘):          fill_reconcile
                                         |
Layer 5 (等价与故障回放):            gas_bench
```

所有跨子包引用均限定在对方子包的 `__init__`、`contracts` 与 `service` 门面，禁止跨层回指或穿透内部实现。

## 3. 关键数值与状态一致性机制

### 3.1 精确有理数规范归约（五路重排等价）
- IEEE-754 有限浮点数的精确数学值为 $m \cdot 2^{-e}$。`manifold_agg` 在计算每条有效气瓶记录的预测残差、梯度向量与平方误差后，将有效贡献映射为精确 `fractions.Fraction` 并在按 `(trailer_id, bottle_bank, cylinder_slot, sample_epoch)` 规范排序后执行分片归约。
- 由于有限浮点转换得到的分母恒为 2 的幂，加法合并不会引发分母膨胀，且严格满足交换律与结合律：单瓶流式、任意微批切分、整车合批、随机乱序与按气瓶组分片合并后的最终梯度、损失与权重保持比特级一致。
- 所有 `is_blank_cylinder=True` 或被热敏电阻哨兵过滤的槽位在归约阶段显式赋零权重，不参与分母计数，贡献恒为精确零。

### 3.2 平移不变开尔文归一化与零方差回退
- `gas_scale` 采用锚点中心化两趟算法：先取首个有效采样作为平移锚点 $a$，计算差值 $d_i = x_i - a$ 的精确均值 $\bar{d}$ 与样本方差 $\frac{1}{n}\sum (d_i - \bar{d})^2$。对任意大幅平移 $x_i + C$（例如 $C = 10^8\text{ K}$），锚点差值 $d_i$ 完全不变，消除有效数字抵消。
- 当某特征在当前窗口的标准差 $\sigma \le 10^{-12}$（如全车固定目标压力 `35.0 MPa`）时，自动启用安全缩放因子 `1.0` 并将中心化值置 `0.0`，杜绝除零与 `NaN`/`Inf` 传播。

### 3.3 过温安全仲裁与有界微批更新
- `thermal_veto` 结合复合内胆热上限（默认 358.15 K / 85 °C 或最大允许温升阈值）与跨气瓶组排序中位数-MAD（Median Absolute Deviation）稳健残差，对温和偏移气瓶组施加平滑降权，对触碰热安全红线或极端离群气瓶组执行硬隔离（权重置 `0.0` 并生成隔离记录写入 `vetoed_banks`）。
- `ramp_accum` 将多微批精确梯度累积至同一更新步后再施加 L2 岭正则、全局梯度 L2 范数裁剪与逆时间学习率衰减 $\eta_t = \eta_0 / (1 + \gamma t)$，抑制突发残差造成的步长发散。

### 3.4 SQLite WAL 版本锁定、幂等提交与回滚隔离
- `trailer_db` 启用 `PRAGMA journal_mode=WAL` 与外键约束，维护五张核心表：`fill_curve_versions`、`thermal_checkpoints`、`trailer_commit_log`、`vetoed_banks` 与存放单调 fencing 令牌的 `store_meta`。所有写操作在进程内 `RLock` 与 `BEGIN IMMEDIATE` 单事务内串行化，回滚与提交并发时由 SQLite 写锁与应用层双重保证只有一方生效，状态始终自洽。
- 每次提交校验 `expected_version`（乐观锁防写竞争）并按 `(batch_id, payload_digest)` 去重（相同摘要幂等返回历史结果，不同摘要同 ID 拒绝冲突）。
- **fencing epoch 防晚到旧请求**：`store_meta.commit_epoch` 初始为 1，仅在回滚事务内 +1。请求若携带 `expected_commit_epoch`，编排层在任何幂等短路之前先比对令牌；令牌过期即抛 `StaleFencingRequestError`（`OptimisticLockError` 子类）。这样即使回滚复用了旧的 `state_version` 数字，回滚前产生的晚到请求也无法把旧时间线的温升预测写回当前状态。
- **回滚重提裁决**：回滚把目标时间线之外的提交标记为 `rolled_back`（同时按 `curve_version` 与 `state_version` 判定，覆盖版本号与锚点相同但属于更新曲线的提交）。`rolled_back` 批次号不封死，允许现场以**相同 payload 摘要**补传：旧回执不再回放，而是针对当前检查点完整重算并在原审计行上更新（记录 `resubmitted_at`）；不同摘要仍按幂等冲突拒绝。重算结果与从同一锚点出发的干净重跑比特级一致，对账与活跃隔离清单随新预测联动。
- 晚到气瓶组撤回（`retract_bank_batch`）通过事务标记撤销、写入 `is_retracted=1` 永久墓碑并重算当前版本状态；曲线版本回滚（`rollback_curve_version`）在单一事务内停用目标版本之后的所有检查点、提交记录与失效隔离气瓶组，恢复目标时间线隔离时显式 `WHERE is_retracted = 0`，因此连续回滚或再次回滚都不会复活已撤销的隔离，防止回滚后残留脏权重或失效隔离态。
- 旧版数据库（缺少 `is_retracted`、`resubmitted_at` 列或 `store_meta` 表）在打开时通过 `PRAGMA table_info` 幂等迁移：`ALTER TABLE ... ADD COLUMN` 补列并播种 `commit_epoch=1`，历史数据平滑升级。

## 4. 后续演进边界（Phase-2 Seams）

1. **多车型热力学先验接入缝**：当前 `gas_scale` 从 `trailer_db.fill_curve_versions` 读取通用 6 维特征参数；后续可在 `FillCurveVersion` 契约中扩展气瓶材质（III 型铝内胆 / IV 型塑料内胆）导热系数先验表，在不改动 `manifold_agg` 与 `ramp_accum` 的前提下实现分车型分曲线建模。
2. **分布式站控快照同步缝**：`manifold_agg` 的 `BankPartialAccum` 已使用精确分数分子/分母可序列化结构，后续可直接通过消息总线在多座加氢站之间异步传输分片中间态并在中心站完成等价合并。
3. **在线硬件在环（HIL）保护联动缝**：`fill_reconcile` 输出的结构化 `ReconcileReport` 与 `thermal_veto` 隔离清单预留了独立回调钩子位置，后续可对接 PLC 阀门限流指令而无需侵入数值核心。
