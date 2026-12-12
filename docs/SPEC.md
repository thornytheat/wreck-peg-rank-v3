# 数据契约与接口规范

## 1. 领域实体与字段约束

### 1.1 舱木样件与 PEG 候选方案 (`TimberPlanRecord`)

| 字段 | 类型 | 物理含义与边界 |
| :--- | :--- | :--- |
| `specimen_id` | `str` | 沉船舱木样件唯一编号（空字符串视为填充空槽） |
| `plan_code` | `str` | PEG 加固方案编码（如 `PEG-400-A`、`PEG-1500-B`） |
| `tank_slot` | `str` | 文保浸泡槽位号（如 `TANK-01-S03`） |
| `desalt_hours` | `float` | 脱盐后进入浸泡时间点（小时），裁剪窗口默认 `[24.0, 720.0)` |
| `max_moisture_pct` | `float \| None` | 最大含水率（%），合法区间 `[40.0, 750.0]` |
| `basic_density_g_cm3` | `float \| None` | 基本密度（g/cm³），合法区间 `[0.06, 1.15]` |
| `peg_molecular_weight` | `float \| None` | PEG 平均分子量（Da），常见 `400 / 1500 / 4000` |
| `bath_temp_c` | `float \| None` | 浴液温度（°C），安全区间 `[15.0, 75.0]` |
| `bath_conc_pct` | `float \| None` | 浴液浓度（%），安全区间 `[2.0, 70.0]` |
| `soak_duration_h` | `float \| None` | 预计浸泡周期（小时） |
| `chloride_ppm` | `float \| None` | 残留氯离子浓度（ppm），上限 `1200.0` |
| `volume_dm3` | `float` | 样件体积（dm³），`<= 0` 视为无效空槽 |
| `thickness_mm` | `float` | 舱木截面厚度（mm），`>= 180.0` 触发龙骨厚材识别 |
| `is_keel_hardwood` | `bool` | 是否古船龙骨硬木珍贵样件 |
| `is_padding` | `bool` | 是否微批补齐占位记录（不参与统计、梯度与排名） |
| `target_retention` | `float` | 实验观测尺寸稳定率标签（范围 `[0.0, 1.0]`） |
| `rule_epoch` | `str` | 绑定的加固规则代次标识（如 `peg-v2.1`） |

### 1.2 数值与等价不变量

1. **空槽零污染**：向任意批次插入任意数量的 `is_padding=True` 或空编号占位项后，归一化统计量、有效样本计数、累积梯度、更新后权重与排序清单必须完全一致。
2. **五态执行等价**：同一有效样件集合分别以单条逐一提交、固定微批切分、整批一次提交、随机乱序排列、多槽分片独立归约后再合并五种方式执行，最终累积梯度、更新后权重及重排结果最大残差不超过 `1e-11`，且方案排序完全一致。
3. **极端数值稳健性**：特征输入含缺失哨兵（`-999.0`、`-9999.0`、`NaN`、`Inf`、`None`）、极大/极小尺度（`1e120`、`1e-120`）或零方差列时，标准化输出保持有限浮点数；大偏移量（`1e9 + delta`）二阶矩归约无有效位抵消失真。
4. **规则代次隔离**：不同 `rule_epoch` 的批次不得混入同一梯度累加器；切换至新代次时自动清零未落盘旧累加器并记录换代计数。
5. **同分稳定排序**：候选方案得分差在 `1e-12` 以内时，按 `(plan_code ASC, specimen_id ASC, tank_slot ASC)` 确定性打破平局。
6. **硬准入闸门（不得入榜或计入权重）**：进入归约前，以下三类实测违规方案一律隔离为 `quarantined`、样本权重置零，既不进入精排榜单也不参与梯度与权重；缺失测量（`None` / `NaN` / `Inf` / 缺失哨兵）不触发硬门，缺测方案仍可送评：
   - 槽液结冰：`bath_temp_c <= bath_freezing_temp_c`（默认 `0.0°C`），原因码 `bath_liquor_frozen`；
   - PEG 分子量违规：`peg_molecular_weight` 越出 `[peg_molecular_weight_min_da, peg_molecular_weight_max_da]`（默认 `[200, 20000] Da`），原因码 `peg_molecular_weight_violation`；
   - 零或负时长：`soak_duration_h <= min_soak_duration_h`（默认 `0.0`），原因码 `zero_or_negative_soak_duration`。
7. **乱序重传与一次性重试**：相同 `batch_id` 且载荷摘要相同的重放走幂等回执，不消耗重试预算；相同 `batch_id` 但换序/异载荷的重传默认拒收（HTTP 409 `BatchConflictError`），仅当请求显式声明 `allow_retry=true` 时受理**且仅一次**，第二次重试抛出 `RetryExhaustedError`（HTTP 409）。每个 `batch_id` 的重试账本持久化于 `batch_retry_ledger`。
8. **修订分批与整批等价**：每个浸泡槽把自身候选归约为顺序无关的定点 `ShardReduction` 并持久化；代次权重通过可结合整数合并所有有效槽归约后只做一次梯度步进得到。因此同一有效集合无论拆成多少分批提交，还是整批一次提交，更新后权重与精排榜单完全一致；撤回某槽等价于该槽从未摄入。
9. **代次围栏与榜单有效性裁定**：每个规则代次维护单调递增的 `epoch_fences.fence_revision`。批次响应携带发布时的 `board_fence_revision`；当修订与换版并发产生矛盾时，可推进围栏使所有旧围栏榜单失效。`adjudicate_board` 据此裁定：榜单围栏号等于当前围栏则仍可用，落后则判定为 `superseded_by_newer_revision_board_stale`。围栏、重试账本与检查点均落 SQLite，进程重启后可完整对账。

## 2. SQLite WAL 持久化契约 (`hull_archive`)

- 开启 `PRAGMA journal_mode=WAL`、`PRAGMA busy_timeout=5000` 与 `PRAGMA foreign_keys=ON`。
- **批次幂等**：相同 `batch_id` 且载荷摘要相同直接返回既有回执，不重复步进权重；相同 `batch_id` 但摘要不同默认抛出冲突错误，显式 `allow_retry` 时仅允许一次乱序重试（`batch_retry_ledger` 记账，再次重试抛 `RetryExhaustedError`）。
- **乐观锁**：权重检查点以 `revision` 递增版本控制，陈旧修订号更新抛出乐观锁冲突异常。
- **槽位归约持久化**：`shard_ledger.reduction_json` 保存每槽顺序无关的定点 `ShardReduction`（含整数梯度和、权重和、损失和与平移二阶矩），代次合并据此在 O(槽数×特征维度) 内完成，支撑分批/整批等价与低成本撤回重算。
- **代次围栏**：`epoch_fences` 表按规则代次保存单调 `fence_revision` 与最新检查点修订号，重启后仍可裁定历史榜单是否可用。
- **迟到槽位撤回**：按 `shard_id` 原子标记撤回并回滚至基线检查点，仅合并剩余有效槽位的持久化归约，输出权重与从未摄入该槽位时等价。

## 3. HTTP JSON API 契约

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /healthz` | 返回服务存活状态与当前档案统计摘要 |
| `GET /routes` | 返回所有可用 API 路由定义 |
| `POST /wreck/peg/rank` | 提交舱木与 PEG 候选方案批次，返回精排清单、更新后权重、批次幂等回执与残差对账结果 |
| `GET /wreck/archive` | 查询规则代次、最新检查点修订号、已归档批次与有效/撤回槽位状态 |
| `POST /wreck/shards/retract` | 按 `shard_id` 撤回故障或污染浸泡槽并回滚重算排序权重 |
| `POST /wreck/rules` | 注册或切换加固规则代次配置 |
| `POST /wreck/fence/supersede` | 推进规则代次围栏，使该代次既有旧围栏榜单失效 |
| `POST /wreck/board/adjudicate` | 依据榜单发布时的围栏号裁定其当前是否仍可用 |

> `POST /wreck/peg/rank` 支持可选布尔字段 `allow_retry`：对已存在 `batch_id` 的换序/异载荷重传，默认拒收（409），置 `true` 时受理唯一一次乱序重试。响应额外包含 `retry`（`is_retry`/`retry_count`）、`board_fence_revision` 与 `decay_gate.hard_gate_rejected_count`。

## 4. 二期契约演进预留

- `TimberPlanRecord` 预留阶段序列标识与遗址编号扩展位，便于后续接入多阶段 PEG 阶梯升温曲线与跨馆联邦档案同步。
- `hull_archive` 检查点快照结构已采用 JSON 序列化权重与元数据扩展槽，可在不破坏既有 SQLite 表结构的前提下兼容后续新增特征维度与在线探头漂移基线。
