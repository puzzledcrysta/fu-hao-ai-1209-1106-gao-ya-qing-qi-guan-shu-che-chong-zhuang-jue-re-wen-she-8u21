# 数据契约与接口规范（SPEC）

## 1. 核心业务数据对象

### 1.1 气瓶充装采样记录（`CylinderFillSample`）

| 字段名 | 类型 | 单位 / 约束 | 业务含义 |
| --- | --- | --- | --- |
| `trailer_id` | `str` | 非空标识，如 `"TR-H2-041"` | 高压氢气管束车编号 |
| `bottle_bank` | `str` | 非空标识，如 `"bank_a"` | 管束车气瓶组（支管分区） |
| `cylinder_slot` | `str` | 组内唯一，如 `"A-03"` | 单支高压储氢瓶槽位编号 |
| `inlet_pressure_mpa` | `float` | `>= 0.0` MPa | 充装入口实时压力 |
| `ambient_temp_k` | `float` | `> 0.0` K（支持大基线平移） | 充装区环境开尔文温度 |
| `pre_cool_temp_k` | `float` | `> 0.0` K（支持大基线平移） | 加氢机预冷出口开尔文温度 |
| `ramp_rate_mpa_min` | `float` | `>= 0.0` MPa/min | 当前充装升压速率 |
| `initial_soc_pct` | `float` | `[0.0, 100.0]` % | 气瓶初始荷电状态（SoC） |
| `target_pressure_mpa` | `float` | `>= 0.0` MPa | 目标充装终止压力 |
| `measured_temp_rise_k` | `float` | 有限实数 K | 实测绝热与节流综合温升 |
| `fill_mass_kg` | `float` | `>= 0.0` kg | 本周期单瓶加注氢气质量 |
| `is_blank_cylinder` | `bool` | `True` 表示空瓶/关阀槽位 | 空槽位掩码标记，数值贡献恒为 0 |
| `sample_epoch` | `int` | Unix 秒级整数 | 采样时间戳 |

### 1.2 数值特征顺序

模型权重向量固定为 6 维，严格对应以下顺序：
1. `inlet_pressure_mpa`
2. `ambient_temp_k`
3. `pre_cool_temp_k`
4. `ramp_rate_mpa_min`
5. `initial_soc_pct`
6. `target_pressure_mpa`

### 1.3 哨兵值与异常隔离规则

以下采样在 `gas_scale` 阶段被自动标记为热敏电阻或传感器故障并隔离（不参与均值方差估计、梯度与损失统计）：
- 任意数值字段为 `NaN` 或 `±Inf`；
- 命中已知仪表故障哨兵码：`{-999.0, -9999.0, 9999.0, 99999.0, -32768.0, 32767.0}`；
- 违反物理边界：`inlet_pressure_mpa < 0`、`target_pressure_mpa < 0`、`ramp_rate_mpa_min < 0`、`fill_mass_kg < 0`、`initial_soc_pct < 0` 或 `> 100`、`ambient_temp_k <= 0` 或 `pre_cool_temp_k <= 0`。

## 2. SQLite WAL 持久化表结构（`trailer_db`）

1. `fill_curve_versions`：充装曲线版本元数据（`curve_version`, `curve_name`, `max_temp_ceiling_k`, `max_temp_rise_k`, `feature_means_json`, `feature_stds_json`, `is_active`, `created_at`）。
2. `thermal_checkpoints`：模型参数版本检查点（`checkpoint_id`, `curve_version`, `state_version`, `step`, `weights_json`, `bias`, `last_loss`, `batch_id`, `is_active`, `created_at`）。
3. `trailer_commit_log`：微批提交幂等与撤回审计日志（`batch_id`, `curve_version`, `state_version`, `payload_digest`, `status`, `active_cylinders`, `blank_cylinders`, `vetoed_count`, `reconcile_diff`, `retracted_bank`, `response_json`, `created_at`, `resubmitted_at`）。`status` 取值为 `committed` / `held` / `retracted` / `rolled_back`；只有 `rolled_back` 的批次号允许以**相同摘要**重新提交并被重新仲裁，其余状态严格幂等。
4. `vetoed_banks`：过温或离群气瓶组隔离表（`veto_id`, `curve_version`, `state_version`, `batch_id`, `trailer_id`, `bottle_bank`, `reason`, `peak_temp_k`, `residual_z`, `is_active`, `is_retracted`, `created_at`）。`is_retracted=1` 为撤回永久墓碑，任何回滚都不得将其重新置为活跃。
5. `store_meta`：单调递增的 fencing 令牌表（`meta_key` 主键, `meta_value`）。其中 `commit_epoch` 初始为 1，每次曲线/状态回滚在同一事务内 +1，用于裁决晚到旧请求。

## 3. CLI 与 HTTP API 规范

### 3.1 CLI 子命令 (`python3 -m h2_tube_thermal.cli`)
- `demo`：初始化默认充装曲线版本，运行一组多气瓶组管束车微批充装更新并打印核对结果 JSON。
- `bench --items N --batches B`：执行五路等价性验证及流式有界内存基准测试（`tracemalloc`），输出最大数值偏差与峰值内存指标。
- `fault-replay`：回放乐观锁版本冲突、重复批次幂等重放、晚到气瓶组撤回与曲线版本回滚脏态隔离校验。
- `serve --host H --port P`：启动标准库多线程 HTTP API 服务。

### 3.2 HTTP API 契约

| 方法与路径 | 说明 | 关键请求/响应字段 |
| --- | --- | --- |
| `GET /healthz` | 服务探活 | `{"status": "ok", "active_curve_version": int, "state_version": int, "commit_epoch": int}` |
| `GET /routes` | 路由清单 | `{"routes": [...]}` |
| `POST /api/h2/fills` | 提交充装采样批次 | 请求含 `batch_id`, `expected_version`, `expected_commit_epoch`（可选 fencing 令牌）, `cutoff_epoch`, `micro_batch_size`, `samples`；响应含 `status`, `state_version`, `reconcile`, `checkpoint`。回滚后以相同摘要重提 `rolled_back` 批次会重新仲裁并返回 201；携带过期 `expected_commit_epoch` 的晚到请求返回 409 `StaleFencingRequestError` |
| `GET /api/h2/curves` | 查询曲线与检查点 | 返回 `curves`, `active_checkpoint`, `active_vetoed_banks` |
| `POST /api/h2/rollback` | 回滚充装曲线版本 | 请求含 `target_curve_version` 或 `target_state_version`；返回回滚后活跃检查点、清理计数与新的 `commit_epoch` |
| `GET /api/h2/reconcile` | 查询对账与留置日志 | 返回最近批次的 `commits`（含 `resubmitted_at`）、汇总指标与当前 `commit_epoch` |

### 3.3 回滚重提裁决（Resubmission Adjudication）

系统不封死任何历史批次号（保留现场补传能力），但通过三道闸门决定哪些重提可以生效：

1. **fencing epoch 闸门**：`commit_epoch` 仅在回滚事务内递增。请求携带的 `expected_commit_epoch` 与当前值不一致时直接拒绝（`StaleFencingRequestError`，HTTP 409），即使其 `expected_version` 数字恰好等于回滚后复用的 `state_version`，晚到旧请求也无法改变当前温升预测。
2. **批次状态闸门**：`committed`/`held`/`retracted` 状态的批次号维持严格幂等——相同摘要回放历史回执，不同摘要抛 `IdempotencyConflictError`；仅 `rolled_back` 状态的批次号开放重提。
3. **摘要一致性闸门**：开放重提的批次号必须携带与作废前**完全相同的 payload 摘要**，否则仍按冲突拒绝。通过全部闸门的重提走完整 ingestion→缩放→过温仲裁→梯度更新→对账流水线，针对当前检查点重新计算，其结果与从同一锚点出发的干净重跑比特级一致。
