# 外生特征 USEP 尖峰预测与滚动 MPC 评估（2026-12-16）

## 一句话结论

加入因果可得的外生特征（净需求 `demand_mw`、光伏 `solar_mw`、需求响应削减负荷 `tcl_mw`、事故备用价 `CONRESA` 与日类型）并接入专用逻辑回归尖峰分类器后，**验证期（2026 Q1）**尖峰分类 ROC-AUC 从纯价格的 0.818 升至 **0.900**，选出的最优方案 **`spike_uplift_1p5`**（按尖峰概率将预测 USEP 上调 $\alpha=1.5$ 倍条件尖峰溢价）把相对完全预知 MPC 的成本差距收回 **60.2%**（`qr_median` 为 39.0%），相对 `qr_median` 配对差 −0.020 S$/端口/天（3 周块 bootstrap 95% 区间 `[−0.026, −0.006]`，显著）；但在**测试期（22 周）**点预测尖峰命中率虽从 `qr_median` 的 11.6%（误报率 FPR 0.7%）升至 **28.0%**（FPR 3.7%），净成本仅收回 **20.1%**（6.287 vs `qr_median` 6.289 S$/端口/天）：它在前 15 周（4 月至 7 月中旬）连续 15/15 周、全期 17/22 周优于 `qr_median`，却在 8 月下旬两周极端供给冲击中被误报吞掉收益，相对 `qr_median` 全期平均差 **−0.002**（3 周块区间 **`[−0.038, +0.027]`，含 0，不显著**；相对 `profile7` 为 −0.044，区间 `[−0.098, −0.027]`）。在**真实场景期（2026-09-04..10-25，均价 404、TPC 触发约 7 天、尖峰占比 17.8%）**，`spike_uplift_1p5` 尖峰命中率升至 55.2%，但假阳性误报率飙升至 **25.5%**（USEP MAE 从 193 恶化到 435），导致 MPC 因惧怕虚高预测尖峰而在当前高价时段提前抢充，净成本 **11.287**，反而显著差于 `qr_median`（**+0.397**，区间 `[+0.285, +0.620]`）和 `profile7`（**+0.359**，区间 `[+0.211, +0.623]`）。根本原因是 2026 年 8–10 月的巨型尖峰由机组停运与报价栈上移等**供给侧冲击**驱动（30.2% 的尖峰发生在净需求低于 7 天均值的非峰时段），市场表中任何 `now` 之前的需求/光伏特征都无法提前观测供给冲击；EMC 虽在公开网页实时发布未来 36 小时（STS/PDS）和 7 天（MOS）预测电价，但**公开历史下载没有预测电价存档**（付费订阅也只保留过去 1 周），无法用于历史回测，仅能在未来在线运行中每 30 分钟抓取建库。

---

## 1. 数据审计与 EMC 公开预测电价调研

### 1.1 `market_halfhourly.parquet` 全列因果可得性审计

合并市场表共 31,824 行 × 41 列（2025-01-01 至 2026-10-25，每半小时一行，`timestamp` 为时段结束时刻，仿真第 $t$ 步决策时刻 `now` 对应时段开始时刻 `interval_start = timestamp - 30 min`）。在 NEMS 机制下，每个半小时交易时段开始前约 5 分钟运行**实时调度出清（Real-Time Dispatch Schedule / Dispatch Run, DPR）**，并在 NEMS 实时价格页面即时公布当期临时出清结果；事后结算与计量数据则在交易日 $D$ 之后 6 个或 10 个工作日（或由 EMA 按周）发布。

逐列完整机器可读审计表见 `tables/market_column_audit.csv`，按信息源与决策时刻 `now` 的合法性归纳如下：

| 列名（共 41 列） | 原始数据源与发布机制 | 决策时刻 `now` 能否合法获得 | 本次模型处理决定 |
| --- | --- | --- | --- |
| `timestamp`, `date`, `period`, `day_of_week`, `is_weekend`, `hour_of_day`（6 列） | 时间网格与日历属性（SGT） | **全部时段可得**（含 `> now` 的未来步，确定性日历） | 使用时间网格与周末标志（直接由 `interval_start` 推算周末/工作日） |
| `usep_price`, `lcp_price`, `demand_mw`, `solar_mw`, `tcl_mw`, `rusep_price`（6 列） | EMC `USEP` 表：DPR 于时段开始前约 5 分钟出清并在 `Real-time Energy Prices and Demand` 实时展示；最终结算 CSV 于 **D + 6 个工作日**开放下载 | **仅 `s <= now` 合法可得**；`s > now` 时尚未进行实时出清，严禁读取 | 使用 `<= now` 的 `usep_price`、`demand_mw`（已扣嵌入式光伏的净出清需求）、`solar_mw`、`tcl_mw`（需求响应计划削减负荷）；`lcp_price` 与 `tcl_mw` 高度共线，`rusep_price` 含 10 个缺失值，不重复入模 |
| `demand_gross_mw`（1 列） | 衍生列 `= demand_mw + solar_mw`（近似总市场需求） | **仅 `s <= now` 合法可得** | 已被 `demand_mw` 与 `solar_mw` 线性张成，不重复入模 |
| `regulation_price`, `regulation_ref_price`（2 列） | EMC `MFP` 调频价格表：DPR 实时出清（`t - 5 min`），最终 CSV 为 D + 6 工作日；`regulation_ref_price` 仅自 2026-06-23 19:00 起发布（此前 81% 为 NaN） | `regulation_price` 仅 `s <= now` 可得；`regulation_ref_price` 早期缺失不可用 | `regulation_price` 在 2025 内部交叉验证中对尖峰无增益甚至引入噪声，不入模；`regulation_ref_price` 因历史缺失排除 |
| `reserve_price_CONRESA..E`, `reserve_price_PRIRESA..E`（10 列） | EMC `MRP` 备用价格表：DPR 实时出清（`t - 5 min`），最终 CSV 为 D + 6 工作日。官方 *Guide to Prices* 规定 B/C/D/E 组支付系数固定为 A 组的 0.85 / 0.75 / 0.60 / 0.25（表中最大舍入差 $\le 0.009$ S$/MWh） | **仅 `s <= now` 合法可得**（实际独立自由度仅 `CONRESA` 与 `PRIRESA` 两列） | 使用 `<= now` 的 `reserve_price_CONRESA`（经自身过去 7 天均值归一并随预测步长衰减）；其余 8 列为常数倍冗余列，`PRIRESA` 跨期体制漂移明显，不重复入模 |
| `nodal_price_mean`, `nodal_price_min`, `nodal_price_max`（3 列） | EMC `MEP` 发电节点电价聚合：DPR 实时出清（`t - 5 min`），最终 CSV 为 D + 6 工作日 | **仅 `s <= now` 合法可得** | `mean` 与 USEP 共线，极差在 2025 内部验证中降低样本外 AUC，不入模 |
| `wep_price`, `afp_price`, `heur_price`（3 列） | EMC `WEP` 批发结算总价表：含分摊调频费 `AFP` 与每小时能量不平衡返还 `HEUR`，依赖零售商与电厂**事后实测计量电量**，仅在 **D + 10 个工作日**发布（实时门户无 WEP） | **`now` 时刻不可得**（滞后约 2 周的事后结算量） | **严禁使用**（单元测试验证将其置为 `NaN`/`-1e9` 不影响任何输出） |
| `gen_ccgt_cogen_trigen_mwh`, `gen_ess_mwh`, `gen_gt_mwh`, `gen_igs_mwh`, `gen_import_mwh`, `gen_others_mwh`, `gen_st_mwh`（7 列） | EMC `MG` 分设施类型**实测净上网电量**（Metered Generation）：事后电表结算数据，仅在 **D + 10 个工作日**（滞后约 2 周）发布 | **`now` 时刻不可得**（当期半小时尚未结束，且发布滞后约 14 天；2025 内部验证显示 14 天滞后项无助于半小时尖峰预测） | **严禁使用**（单元测试验证隔离） |
| `system_demand_actual_mw`, `nem_demand_actual_mw`, `nem_demand_forecast_mw`（3 列） | EMA 统计门户按周事后发布的 Excel 表（*Half-hourly System Demand Data*） | **`now` 时刻不可得未来值，且周表本身滞后 1–8 天发布**（详下 1.2 节） | **严禁使用**（实时负荷信息已由合法可得的 `demand_mw` 与 `solar_mw` 完整提供） |

### 1.2 重点核查：`nem_demand_forecast_mw` 是提前发布的预测吗？

**不是提前数小时/日前发布的预测，在决策时刻 `now` 不能用于 `now` 之后的任何未来时段。** 证据有三：

1. **数据源与发布延迟**：`nem_demand_forecast_mw` 并非来自 EMC 预调度快照，而是来自新加坡能源市场管理局（EMA）每周事后汇总发布的周度历史统计表 *Half-hourly System Demand Data*（官方页面：<https://www.ema.gov.sg/resources/statistics/half-hourly-system-demand-data>）。EMA 官方定义该列为 *"the forecast demand used for the scheduling of Generation Registered Facilities"*，未声明其为日前或数小时前快照，且该周度文件本身在交易周结束后才公开。
2. **实证误差量级直接证明其为实时出清前 5 分钟（DPR）预测**：在全表 31,824 个半小时上，`nem_demand_forecast_mw` 与事后实测 `nem_demand_actual_mw` 的平均绝对误差（MAE）仅 **42.38 MW**，平均绝对百分比误差（MAPE）仅 **0.609%**，且与 EMC `USEP` 实时出清表中的 `demand_gross_mw = demand_mw + solar_mw` 相关系数高达 **0.9963**（MAE 54.0 MW）。0.61% 的负荷预测误差是典型的 **时段开始前 5 分钟实时出清（DPR）短期负荷预测**精度，绝非提前 12–24 小时的预调度负荷预测。
3. **因果结论**：在决策时刻 `now`（时段 $n$），未来时段 $n+h\ (h \ge 1)$ 的 DPR 尚未运行，其 `nem_demand_forecast_mw` 尚未生成；若在 `now` 读取 $n+h$ 的 `nem_demand_forecast_mw`，等价于偷看未来时段的准实时实际负荷。同时，对于 `<= now` 的历史时段，EMC 实时门户已经即时发布了同口径的 `demand_mw` 与 `solar_mw`，因此模型完全剔除 EMA 的三列数据。

### 1.3 EMC 是否公开发布未来时段的预测电价？历史存档能否下载？

1. **市场前瞻调度机制**：NEMS 市场出清引擎（MCE）由近及远运行四层调度（参见 EMC 规则修订咨询文件 CP106：<https://www.home.emcsg.com/-/media/Market-Administration/Rule-Changes/Proposals-Pending-Industry-Comments/Considered-by-RCP/CP106--Enhancing-Publication-Frequency-of-Predispatch-Schedule-from-120-Min-to-60-Min--For-Consult-F.pdf> 及术语指南 <https://www.nems.emcsg.com/Guide-To-Prices>）：
   - **Real-Time Dispatch Schedule (RTS / DPR)**：每 30 分钟在时段开始前约 5 分钟运行，产生结算价格；
   - **Short-Term Schedule (STS)**：每 30 分钟滚动更新，覆盖未来 **6 小时（12 个时段）**；
   - **Pre-Dispatch Schedule (PDS)**：每 2 小时更新（CP106 拟加密至每小时），覆盖未来 **12–36 小时**；
   - **Market Outlook Schedule (MOS)**：每日更新，覆盖未来 **6–7 天**。
2. **实时公开获取方式（有免费公开预测价）**：
   - EMC 在公开门户 **NEMS Prices**（<https://www.nems.emcsg.com/nems-prices>）**免费实时展示**未来时段的预测电价、需求与光伏，包括：
     - `72-period Energy Prices and Demand`（代码 `value=12`，覆盖约 36 小时的已出清 `past`、当期 `current` 与未来 `future` 的 STS/PDS 预测 USEP、LCP、DEMAND、SOLAR、TCL、RUSEP）；
     - `72-period Ancillary Service Prices`（`value=13`，未来备用与调频预测价）；
     - `7-day Energy Prices and Demand (Period-based)`（`value=14`）、`7-day Ancillary Service Prices`（`value=15`）及 `7-day Solar Forecast`（`value=19`）。
   - 页面前端通过公开 HTTP GET JSON 接口直接拉取当前滚动窗口：
     `https://www.nems.emcsg.com/api/DataSync/TableChart?value=12&fromDate=&toDate=&tpcValue=1`（其中 `runDate` 留空即返回服务器当前时刻的最新滚动预测表，每行带 `past` / `current` / `future` 标签）。在线实盘控制器每 30 分钟轮询一次 `value=12` 和 `value=13` 即可合法获得官方未来 36 小时预测价。
3. **历史存档能否下载？（结论：公开渠道无历史预测存档；付费订阅也仅保留过去 1 周）**：
   - 公开页面底部的 `Market Data Download`（接口 `/api/sitecore/DataSync/DataDownload` 与 `DataDownloadByYear`，提供 5 年滚动 CSV 下载）明确注明仅提供 **Final Prices and Information**：其中 `USEP and Demand Forecast (D + 6)`、`Nodal/Reserve/Regulation Prices (D + 6)`、`WEP / Metered Generation (D + 10)` 全部是各时段事后最终出清/结算记录，**不包含任何历史时刻发出的 STS/PDS 预测电价快照（vintage pre-dispatch archive）**。
   - EMC 商业数据订阅服务（Package A: Power Market Information，官方说明：<https://www.home.emcsg.com/services/nems-services/data-subscription>，4 个月期月费 S$1,199.00，12 个月期月费 S$1,035.50）同样明确规定：订户可访问过去 16 个月的实时数据（real-time data），但**预测数据仅保留过去 1 周（past 1 week of forecast data）**（另提供滞后 $D+28$ 天的报价栈 Delayed Offer Stack，保留 16 个月）。
   - 因此，2025-01 至 2026-10 的回测期**无法补下载官方 STS/PDS 历史预测电价**；若后续研究或实盘需要使用官方预调度电价，应从现在起通过定时任务每 30 分钟保存 `/api/DataSync/TableChart?value=12,13` 快照自行建库。

---

## 2. 预测模型与接入 MPC 的方法

所有新代码位于 `src/sg_ev_rl/forecast/spike.py`，评估流水线位于 `src/sg_ev_rl/experiments/spike_forecast.py`，完全复用 `reports/8_forecast_mpc` 的 300 端口 episode、聚合控制接口（`FleetCore.step_energy`，智能充电 + IL）与按时期前数据重拟合规则（验证期仅用 2025 年；测试期用到 2026-03-31；真实场景期用到 2026-09-03）。

### 2.1 无量纲因果外生特征（7 个基准特征 + 12 个外生/体制特征 = 19 维）

为应对 2025 → 2026 负荷增长（+18%）、光伏扩容（+200%）与电价水平跳升（均值 117 → 404 S$/MWh），所有外生特征均以决策时刻 $n$（`now`）已知的**过去 7 天（336 步，$[n-335, n]$）或 14 天同槽滚动统计量**做无量纲化（特征筛选仅在 2025 年内部上/下半年划分上完成，不接触 2026 数据）：

- **继承 `quantile.py` 的 7 维价格特征**：截距、`prof7 / L`、`ewma / L`、`last_day / L`、`y[n] / L`、过去 3 小时均价 `/ L`、过去 24 小时均价 `/ L`（$L$ 为过去 7 天均价）。
- **日类型匹配特征（2 维）**：目标槽位 $m=n+h$ 在过去 14 天内**同为工作日或同为周末**的平均价格 `/ L`；目标步与 `last_day` 参考步的周末标志差 `is_weekend[m] - is_weekend[m - k*48]`（修正周一早高峰引用周日、周六引用周五的偏差）。
- **净需求紧度与爬坡特征（4 维，基于扣除光伏后的 `demand_mw`）**：
  1. `dem_slot_z`：目标槽位 14 天同日类型平均净需求相对过去 7 天净需求均值/标准差的 z 分数；
  2. `dem_surp_decay`：最近 3 小时实际净需求相对过去 7 天同槽位净需求的异常偏高量（z 分数），按 $\exp(-h/12)$ 随预测步数衰减；
  3. `dem_hinge`：将目标槽位日类型净需求加上衰减后的当日负荷异常得到预测净需求，取其超过过去 7 天峰值净需求 90% 部分的铰链函数 $\max(0, (\hat{d}_m - 0.90\,d_{\max,7\text{d}})/\sigma_{d,7\text{d}})$，刻画供给曲线在峰值附近的凸性陡升；
  4. `dem_ramp`：目标槽位相对前 1 小时（2 步）的过去 7 天同日净需求爬坡量 $/\sigma_{d,7\text{d}}$（刻画早高峰起荷与傍晚光伏退坡）。
- **光伏骤降、备用稀缺与需求响应信号（3 维）**：
  5. `sol_def_decay`：最近 3 小时实际光伏相对过去 7 天同槽位光伏的缺口除以过去 7 天最大光伏（刻画阴雨云层导致的净负荷突增），按 $\exp(-h/8)$ 衰减；
  6. `conres_short`：$\ln(1 + \text{CONRESA}_n / \overline{\text{CONRESA}}_{7\text{d}}) \exp(-h/12)$（实时协同优化下的事故备用稀缺信号，自身 7 天均值归一以消除备用价跨期水平漂移）；
  7. `tcl_24h`：过去 24 小时内触发需求响应负荷削减（`tcl_mw > 0`）的时段占比。
- **近期价格尾部波动与峰荷交互项（3 维）**：
  8. `tail_vol`：$\ln(1 + \max(0, Q_{0.90,7\text{d}}(\text{USEP})/\text{med7}_n - 1))$（过去 7 天上尾偏度）；
  9. $\max(0, \text{dem\_slot\_z}) \times \ln(1 + \max(0, \overline{\text{USEP}}_{3\text{h}}/\text{med7}_n - 0.8))$（当日电价偏紧与未来净需求高峰槽位的交互：系统偏紧在晚高峰而非凌晨触发尖峰）；
  10. $\max(0, \text{dem\_slot\_z}) \times \text{tail\_vol}$（波动体制与净需求高峰槽位交互）。

### 2.2 模型与 MPC 接入变体

1. **外生线性分位数回归（`ExogenousQuantileForecast`）**：沿用 `quantile.py` 的 7 个步数桶（1 / 2–3 / 4–7 / 8–15 / 16–31 / 32–63 / 64+）与 7 个分位数 $\tau \in \{0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98\}$，用 HiGHS 解 LP。导出中位数点预测 **`exqr_median`** 与分布均值点预测 **`exqr_mean`** 接入 `RollingMPC`。
2. **专用逻辑回归尖峰分类器（`SpikeClassifier`）**：用 `scipy.optimize.minimize(..., method="L-BFGS-B")`（解析梯度 + 标准化特征 L2 正则 $\lambda=20$）按 7 个步数桶分别拟合二分类概率
   $$p_h = P\!\left(\text{USEP}_{n+h} \ge 2 \times \text{med7}_n \;\middle|\; X_{\le n}\right)$$
   同时在 `< fit_end` 的训练样本上按步数桶统计尖峰发生时的条件价格倍数 $\gamma_b = \mathbb{E}[\text{USEP}/\text{med7} \mid \text{spike}, b]$（约 3.0–3.6 倍）及 90% 分位倍数 $\gamma_{90,b}$（约 4.5–6.0 倍）。为单独量化外生特征的贡献，另拟合一个只用 7 维价格特征的对照分类器 `clf_price`（仅用于预测诊断表，不参与选型）。
   - **关于是否值得安装 `sklearn` / `lightgbm`**：自写 L2 逻辑回归每个时期拟合仅需 **0.06–0.11 秒**，在需求驱动体制（验证期）样本外 ROC-AUC 已达 **0.900**；而在 2026 年 8–10 月失效的根源是**缺少供给侧实时可观测量**（机组故障停运、报价栈变化、燃气受限），并非线性模型表达力不足。在不增加供给侧数据的前提下，引入高容量树模型反而更容易过拟合 2025/Q1 的历史交互关系，因此当前**不值得**为该任务改动环境安装 `lightgbm`/`sklearn`。
3. **把尖峰概率接进 MPC 的两种方式**：
   - **尖峰期望上调点预测 + 滚动 MPC（`spike_uplift_0p5`、`spike_uplift_1`、`spike_uplift_1p5`）**：对未来步 $h \ge 1$ 的预测 USEP 按全期望公式平滑上调：
     $$\hat{y}_{n+h} = \hat{q}_{0.50}(h) + \alpha \, p_h \, \max\!\Big(\max\big(\hat{q}_{0.98}(h),\, \gamma_{b(h)}\,\text{med7}_n\big) - \hat{q}_{0.50}(h),\; 0\Big)$$
     其中 $\alpha \in \{0.5, 1.0, 1.5\}$ 调节对尖峰风险的规避强度（$\alpha=1.0$ 对应风险中性全期望近似）；`CONRESA` 仍用 `exqr_median`。
   - **尖峰尾部混合情景 MPC（`spike_scen8`）**：沿用高斯 copula 的时间 AR(1) 抽样 $u_{k,h}=\Phi(z_{k,h})\in(0,1)$（K=8 对偶情景），当 $u_{k,h} > 1 - p_h$（边际概率恰为 $p_h$，且沿时间成簇）时把 USEP 映射到尖峰区间 $[\max(2\,\text{med7}_n, \hat{q}_{0.90}),\, \max(\hat{q}_{0.98}, \gamma_{90,b}\,\text{med7}_n)]$，送入两阶段随机规划 `ScenarioMPC`。

---

## 3. 实验结果

### 3.1 验证期（2026 Q1，12 周，唯一选型依据）

净成本单位 S$/端口/天；"收回" = `(profile7 − 变体) / (profile7 − 完全预知)`；区间均为 **3 周移动块 bootstrap 95% 区间**（10,000 次，seed 0）。所有变体未满足电量均为 0。

| 变体 | 净成本 | 与完全预知的差 | 收回比例 | 相对 `profile7` 配对差 [95% 块区间] | 相对 `qr_median` 配对差 [95% 块区间] | 胜过 `qr_median` 周数 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 完全预知 MPC | 3.611 | 0.000 | 100.0% | −0.093 [−0.113, −0.063] | −0.056 [−0.080, −0.030] | 12/12 |
| **`spike_uplift_1p5`（验证期选定）** | **3.648** | **0.037** | **60.2%** | **−0.056 [−0.067, −0.032]** | **−0.020 [−0.026, −0.006]** | **10/12** |
| `spike_uplift_1` | 3.651 | 0.040 | 57.2% | −0.053 [−0.064, −0.030] | −0.017 [−0.023, −0.003] | 9/12 |
| `spike_uplift_0p5` | 3.654 | 0.042 | 54.3% | −0.050 [−0.061, −0.028] | −0.014 [−0.022, +0.001] | 9/12 |
| `spike_scen8` | 3.667 | 0.055 | 40.2% | −0.037 [−0.047, −0.016] | −0.001 [−0.010, +0.014] | 6/12 |
| `qr_median`（纯价格最优基线） | 3.668 | 0.056 | 39.0% | −0.036 [−0.050, −0.011] | 0 | — |
| `exqr_mean` | 3.675 | 0.064 | 30.8% | −0.029 [−0.043, +0.007] | +0.008 [−0.011, +0.042] | 6/12 |
| `exqr_median` | 3.676 | 0.065 | 30.0% | −0.028 [−0.044, +0.007] | +0.008 [−0.010, +0.043] | 6/12 |
| `qr_mean` | 3.680 | 0.068 | 26.0% | −0.024 [−0.035, −0.004] | +0.012 [+0.002, +0.027] | 3/12 |
| `profile7`（基线） | 3.704 | 0.093 | 0.0% | 0 | +0.036 [+0.011, +0.050] | 4/12 |

验证期上，`spike_uplift_1p5` 净成本最低（3.6481），被 `select` 规则锁定为唯一选定方案写入 `tables/selected.json`。注意单纯给分位数回归加外生特征但仍取中位数（`exqr_median`）虽然降低了 pinball 损失和 MAE，却因中位数忽略发生率 $<50\%$ 的尾部事件而不能改善 MPC 成本；必须把尖峰概率显式上调进目标价格（`spike_uplift_*`），MPC 才会在晚高峰尖峰前主动提前充电。

### 3.2 测试期（2026-04-01..09-03，22 周，只报告不选型）

| 变体 | 净成本 | 与完全预知的差 | 收回比例 | 相对 `profile7` 配对差 [95% 块区间] | 相对 `qr_median` 配对差 [95% 块区间] | 胜过 `qr_median` 周数 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 完全预知 MPC | 6.111 | 0.000 | 100.0% | −0.221 [−0.326, −0.124] | −0.179 [−0.228, −0.118] | 22/22 |
| `qr_mean`（纯价格参照） | 6.283 | 0.172 | 21.8% | −0.048 [−0.112, −0.009] | −0.006 [−0.014, +0.009] | 15/22 |
| **`spike_uplift_1p5`（验证期选定）** | **6.287** | **0.176** | **20.1%** | **−0.044 [−0.098, −0.027]** | **−0.002 [−0.038, +0.027]** | **17/22** |
| `qr_median`（纯价格最优基线） | 6.289 | 0.179 | 19.1% | −0.042 [−0.106, −0.002] | 0 | — |
| `spike_uplift_1` | 6.292 | 0.181 | 17.8% | −0.039 [−0.091, −0.025] | +0.003 [−0.035, +0.036] | 16/22 |
| `exqr_median` | 6.298 | 0.188 | 15.0% | −0.033 [−0.073, −0.020] | +0.009 [−0.024, +0.042] | 14/22 |
| `spike_uplift_0p5` | 6.299 | 0.188 | 14.9% | −0.033 [−0.079, −0.021] | +0.009 [−0.031, +0.046] | 16/22 |
| `exqr_mean` | 6.310 | 0.199 | 9.8% | −0.022 [−0.051, −0.013] | +0.020 [−0.027, +0.072] | 13/22 |
| `profile7`（基线） | 6.332 | 0.221 | 0.0% | 0 | +0.042 [+0.002, +0.106] | 11/22 |
| `spike_scen8` | 6.336 | 0.225 | −1.9% | +0.004 [−0.039, +0.015] | +0.046 [−0.005, +0.095] | 9/22 |

同一测试期表上 `B2_p0.9_il` 为 6.362，`B1_il` 为 6.598，`LP_il_per_ev` 为 6.040（与 `reports/8_forecast_mpc` 完全一致）。

**测试期逐周拆解发现强烈的体制分化**：
- 在前 **15 个测试周（2026-04-01 至 2026-07-14）**，`spike_uplift_1p5` **连续 15/15 周全部比 `qr_median` 便宜**（平均每周多省 0.033 S$/端口/天，最大单周 `2026-05-13` 多省 0.099）；全 22 周中有 **17 周（77.3%）** 比 `qr_median` 便宜（Wilcoxon 符号秩检验 $p = 0.0501$）。
- 但在最后两周（`2026-08-19` 与 `2026-08-26`，恰逢 8 月尖峰暴增并触发 48 个时段 TPC 限价），`spike_uplift_1p5` 分别比 `qr_median` 贵 **+0.252** 和 **+0.166** S$/端口/天，两周的亏损几乎抵消了前 17 个胜出周的全部累积超额收益，使 22 周均值差仅剩 −0.0022，3 周块区间 `[−0.038, +0.027]` 含 0。

### 3.3 真实场景期（2026-09-04..10-25，7 周，只跑选定版本一次）

| 变体 | 净成本 | 与完全预知的差 | 收回比例 | 相对 `profile7` 配对差 [95% 块区间] | 相对 `qr_median` 配对差 [95% 块区间] | 胜过 `qr_median` 周数 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 完全预知 MPC | 10.360 | 0.000 | 100.0% | −0.569 [−0.784, −0.406] | −0.531 [−0.709, −0.406] | 7/7 |
| `qr_median` | 10.891 | 0.531 | 6.7% | −0.038 [−0.074, +0.037] | 0 | — |
| `profile7` | 10.929 | 0.569 | 0.0% | 0 | +0.038 [−0.037, +0.074] | 3/7 |
| **`spike_uplift_1p5`（验证期选定）** | **11.287** | **0.928** | **−63.0%** | **+0.359 [+0.211, +0.623]** | **+0.397 [+0.285, +0.620]** | **1/7** |

同一表上 `B2_p0.9_il` 为 11.143，`B1_il` 为 12.235。在 9–10 月极端高价与高频尖峰体制下，验证期选出的激进上调系数 $\alpha=1.5$ 遭遇严重反噬（7 周里仅第 1 周 `2026-09-04` 微胜 −0.004，随后在 TPC 密集触发的 `2026-09-11` 与 `2026-09-25` 两周分别比 `qr_median` 贵 +0.936 和 +0.781）。

### 3.4 预测误差、尖峰命中率与误报率

为避免"误报率"口径歧义，表中同时报告：**假阳性率 FPR** = $P(\text{预测}\ge\text{阈值} \mid \text{实际非尖峰})$，以及**误报占比 FDR** = $P(\text{实际非尖峰} \mid \text{预测}\ge\text{阈值}) = 1 - \text{Precision}$。"尖峰命中率"（Recall）= $P(\text{预测}\ge\text{阈值} \mid \text{实际尖峰})$，尖峰定义为未来步实际 $\text{USEP} \ge 2\times \text{now}$ 时刻已知的过去 7 天中位数。

#### （1）点预测与分位数警报（三个时期对比）

| 预测方法 | 验证期 MAE (USEP) | 验证期 命中率 / FPR (FDR) | 测试期 MAE (USEP) | 测试期 命中率 / FPR (FDR) | 真实场景期 MAE (USEP) | 真实场景期 命中率 / FPR (FDR) |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `profile7` | 24.1 | 18.5% / 1.4% (54.8%) | 59.8 | 15.6% / 1.1% (57.3%) | 211.0 | 22.0% / 11.6% (70.8%) |
| `qr_median` | 23.1 | 9.7% / 0.4% (42.6%) | 55.3 | 11.6% / 0.7% (53.5%) | 193.4 | 19.0% / 6.6% (61.6%) |
| `qr_mean` | 22.6 | 14.3% / 0.7% (44.6%) | 56.9 | 14.9% / 1.0% (54.5%) | — | — |
| `exqr_median` | 22.5 | 3.9% / 0.2% (41.7%) | 55.5 | 4.2% / 0.3% (53.9%) | — | — |
| `exqr_mean` | **21.9** | 16.9% / 0.7% (40.1%) | 57.8 | 9.6% / 0.6% (52.8%) | — | — |
| `spike_uplift_0p5` | 22.7 | 31.2% / 1.6% (45.9%) | 58.1 | 15.0% / 1.1% (58.6%) | — | — |
| `spike_uplift_1` | 27.1 | 43.6% / 3.5% (57.2%) | 64.1 | 23.3% / 2.4% (65.8%) | — | — |
| **`spike_uplift_1p5`** | 33.3 | **53.1% / 5.3%** (62.4%) | 71.9 | **28.0% / 3.7%** (70.9%) | 434.5 | **55.2% / 25.5%** (68.1%) |
| `qr_q90_alarm` | — | 46.3% / 6.0% (68.3%) | — | 41.7% / 4.9% (68.9%) | — | 51.9% / 24.5% (68.5%) |
| `exqr_q90_alarm` | — | 67.0% / 10.8% (72.8%) | — | 48.4% / 7.3% (73.7%) | — | 72.2% / 42.8% (73.3%) |

分位数分布质量（USEP pinball 损失 / 80% 区间覆盖率）：
- **验证期**：`qr_quantiles` 为 7.09 / 84.9%，外生 `exqr_quantiles` 改善至 **6.66 / 84.1%**（备用价 pinball 从 4.23 降至 3.93）；
- **测试期**：`qr_quantiles` 为 18.35 / 73.9%，外生 `exqr_quantiles` 改善至 **17.80 / 72.5%**；
- **真实场景期**：`qr_quantiles` 严重失准（66.71 / 覆盖率仅 36.8%），外生 `exqr_quantiles` 将 USEP pinball 降至 **57.90**、**80% 覆盖率恢复至 76.7%**（说明外生分位数模型本身的概率分布校准在极端体制下显著优于纯价格模型；崩盘出在固定 $\alpha=1.5$ 的点预测硬上调）。

#### （2）专用尖峰分类器对比：纯价格 `clf_price` vs 带外生特征 `clf_exog`

| 时期（实际尖峰占比） | 分类器 | ROC-AUC | PR-AUC | Brier | $p\ge 0.15$ 命中 / FPR | $p\ge 0.20$ 命中 / FPR | $p\ge 0.30$ 命中 / FPR |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| 验证期（5.71%） | `clf_price`（纯价格） | 0.818 | 0.294 | 0.0498 | 11.2% / 0.5% | 6.0% / 0.2% | 3.3% / 0.1% |
| 验证期（5.71%） | **`clf_exog`（加外生）** | **0.900** | **0.412** | **0.0418** | **55.4% / 6.3%** | **43.9% / 3.8%** | **30.5% / 1.7%** |
| 测试期（5.09%） | `clf_price`（纯价格） | 0.759 | 0.265 | 0.0437 | 22.7% / 1.7% | 16.8% / 1.1% | 10.7% / 0.6% |
| 测试期（5.09%） | **`clf_exog`（加外生）** | **0.760** | 0.215 | 0.0446 | **28.4% / 4.8%** | **22.6% / 3.0%** | **14.3% / 1.3%** |
| 真实场景期（17.80%） | `clf_price`（纯价格） | 0.678 | 0.300 | 0.1554 | 21.5% / 8.4% | 15.0% / 5.7% | 9.5% / 3.1% |
| 真实场景期（17.80%） | **`clf_exog`（加外生）** | **0.683** | **0.306** | **0.1539** | **53.8% / 26.4%** | **47.5% / 21.4%** | **36.3% / 14.9%** |

完整分类指标（含 $p\ge 0.50$ 及 FDR）见 `tables/spike_{validation,test,real_validation}_classifier_metrics.csv`。

### 3.5 每步计算时间（前两个测试周串行，空闲 Apple M5 CPU）

| 变体 | 总耗时（ms/决策） | 其中 LP（ms/次） | 预测与特征开销（ms/决策） | LP 占比 |
| --- | ---: | ---: | ---: | ---: |
| `profile7` | 8.79 | 7.04 | 1.74 | 80.2% |
| 完全预知 MPC | 8.37 | 7.85 | 0.51 | 93.9% |
| `qr_median` / `qr_mean` | 8.52 / 9.98 | 7.59 / 7.53 | 0.93 / 2.46 | 89.0% / 75.4% |
| `exqr_median` / `exqr_mean` | 8.79 / 10.16 | 7.64 / 7.48 | 1.15 / 2.68 | 86.9% / 73.7% |
| **`spike_uplift_0p5` / `1` / `1p5`** | **8.55 / 8.51 / 8.42** | **7.34 / 7.30 / 7.23** | **1.20 / 1.20 / 1.20** | **85.8%–85.9%** |
| `spike_scen8`（K=8 情景） | 63.63 | 61.27 | 2.36 | 96.3% |

因果外生表预计算滚动统计量并由分位数回归与尖峰分类器共享特征矩阵后，`spike_uplift_*` 的在线预测开销仅 **1.20 ms/步**，总耗时 **8.4–8.5 ms/决策**，与 `qr_median`（8.5 ms）和 `profile7`（8.8 ms）完全同级。每个时期的离线拟合约 72–130 秒（外生分位数 LP）+ **0.06–0.11 秒**（逻辑回归尖峰分类器）。

---

## 4. 解读：为什么外生特征在验证期和前 15 个测试周有效，在 8 月下旬和 9–10 月失效？

1. **尖峰成因发生了从"需求峰荷驱动"到"供给冲击驱动"的结构性转变**：
   - 在训练期（2025）和验证期（2026 Q1），相对尖峰（$\ge 2\times \text{med7}$）高度集中在净需求高峰时段：**验证期 99.1% 的尖峰发生在净需求高于 7 天均值的时段**（训练期为 94.3%）。此时，目标槽位的日类型净需求高度、当日净需求异常与光伏缺口能准确锁定高危时段，使 `clf_exog` 的样本外 ROC-AUC 达 0.900，并在 2026 Q1 和 2026-04 至 07 月中旬连续 27 周中的 **25 周**击败 `qr_median`。
   - 从 **2026 年 8 月下旬至 10 月**（测试期末尾两周 + 真实场景期），尖峰占比从 ~5% 暴增至 **16.9%–17.8%**，临时价格上限（TPC）在 8 月触发 48 个时段、9 月触发 328 个时段；在真实场景期，**高达 30.2% 的尖峰发生在净需求低于过去 7 天均值的非峰时段**！这证明 8–10 月的价格爆发并非负荷或光伏波动所致，而是由机组非计划停运、燃气/燃料扰动或发电报价栈整体上移等**供给侧冲击**引起。由于公开历史市场表在 `now` 时刻没有任何机组可用容量或实时报价栈列，`clf_exog` 在测试期和真实场景期的 ROC-AUC 回落至 0.760 和 0.683，相对纯价格 `clf_price`（0.759 和 0.678）不再有区分度优势。
2. **高误报率在持续高价体制下会对滚动 MPC 造成不对称惩罚**：
   - 滚动 MPC 的第 0 步（`now`）使用已知真实价格 $p_0$，第 $1..H$ 步使用预测价格 $\hat{p}_h$。在正常体制（$p_0 \approx 130$ S$/MWh，误报率 3%–5%）下，把可疑晚高峰从 140 上调到 260 只会让车队提前在下午 130 S$/MWh 充电，即使尖峰未发生，代价也仅几 S$/MWh，而一旦命中真尖峰就能省下数百 S$/MWh，因此验证期选出了偏激进的 $\alpha=1.5$。
   - 但在 9–10 月体制下，过去 7 天尾部波动 `tail_vol` 长期处于高位，`spike_uplift_1p5` 在 25.5% 的非尖峰时段发出误报，把未来大片白天/傍晚预测价推高到 700–1,200 S$/MWh（MAE 高达 434.5）。结果当 `now` 实际价格已经处于 450–600 S$/MWh 的高位时，LP 误以为后面更贵而被迫**立刻在当前高价抢充**，错失了随后回落至 250–300 S$/MWh 的真实低谷。
3. **情景 MPC（`spike_scen8`）依然没有胜过点预测**：验证期收回 40.2%（略优于前期 `scen8` 的 31.3%），测试期为 −1.9%，耗时 63.6 ms/步（点预测的 7.5 倍）。两阶段模型第二步起假设各情景拥有完全信息（recourse 乐观偏差），对尖峰防御不如直接调整第一阶段期望边际价格。

---

## 5. 用了哪些假设

| 项 | 值 |
| --- | --- |
| 时段划分 | `train` = 2025；`validation` = 2026-01-01..03-31（12 周，唯一选型集）；`test` = 2026-04-01..09-03（22 周，只报告）；`real_validation` = 2026-09-04..10-25（7 周，只跑选定版本一次） |
| 决策时刻 `now` 可得信息集 | 仅 `s <= now` 的 DPR 实时出清列（`usep_price`, `reserve_price_CONRESA`, `demand_mw`, `solar_mw`, `tcl_mw`）及确定性日历；完全排除 EMA 周表（`nem_demand_*`, `system_demand_*`）与 D+10 工作日结算/计量列（`gen_*_mwh`, `wep_price`, `afp_price`, `heur_price`） |
| 尖峰定义 | 未来步实际 $\text{USEP}_{n+h} \ge 2.0 \times \text{med7}_n$（$\text{med7}_n$ 为 `now` 时刻已知的过去 336 个半小时 USEP 中位数） |
| 外生分位数回归 | 7 个步数桶 × 7 个分位数；19 维特征；每桶最多 12,000 行，起点步距 4，seed 0 |
| 逻辑回归尖峰分类器 | 7 个步数桶独立拟合；标准化特征 L2 正则系数 `l2 = 20.0`；每桶最多 16,000 行，起点步距 4，seed 0 |
| 仿真与控制器口径 | 300 端口、7 天 episode、智能充电 + IL、聚合动作接口、IL 激活概率 0，与 `reports/4_final` 和 `reports/8_forecast_mpc` 完全一致 |

---

## 6. 复现记录

- **代码分支与提交**：分支 `yx-yan/usep-spike-forecast`，基于 `006d681`（`yx-yan/forecast-mpc-scenarios`，PR #18）。本报告对应本次提交的代码（无未提交补丁）。
- **数据**：`/Users/yyx/Library/CloudStorage/OneDrive-NanyangTechnologicalUniversity/Research/datasets/interim/market_halfhourly.parquet`（只读），SHA-256 `ca4b1c89909d25bbdd0c23e284d6865f56734507dd41bfdf97ed969ea117c738`（31,824 行 × 41 列）。
- **命令**（仓库根目录，Python 为 `/opt/miniconda3/envs/sgev/bin/python`，`PYTHONPATH=src`）：
  1. `python -m sg_ev_rl.experiments.spike_forecast audit`
  2. `python -m sg_ev_rl.experiments.spike_forecast run --split validation`（9 进程，约 4 分钟，含模型拟合）
  3. `python -m sg_ev_rl.experiments.spike_forecast select`（锁定 `spike_uplift_1p5` 写入 `tables/selected.json`）
  4. `python -m sg_ev_rl.experiments.spike_forecast run --split test`（9 进程，约 7 分钟）
  5. `python -m sg_ev_rl.experiments.spike_forecast run --split real_validation`（9 进程，约 3.8 分钟，含重拟合）
  6. `python -m sg_ev_rl.experiments.spike_forecast timing`（空闲机器单线程串行）
- **Seed**：episode 生成与 `reports/4_final` 一致（`seed_for("rl_eval", split, k)`）；分位数抽样、尖峰分类器抽样、情景抽样与 10,000 次 3 周块 bootstrap 均为 `seed = 0`。
- **环境与测试**：Python 3.12.16，numpy 2.5.4，scipy 1.18.1，pandas 3.1.1；Apple M5 CPU。`pytest -q` **155 passed**（含新增 `tests/forecast/test_spike.py` 7 项防未来信息泄露、事后列隔离与功能测试），`ruff check src tests` 通过。
- **缓存与输出**：模型缓存于本 worktree `runs/spike_forecast/models_{validation,test,real_validation}.pkl`（git 忽略，未改动原仓库 `runs/`）；结果表位于 `reports/10_spike_forecast/tables/`（`market_column_audit.csv`、`market_audit_meta.json`、`selected.json`、`spike_timing.csv`、`spike_{validation,test,real_validation}_{episodes,summary,paired,forecast_errors,classifier_metrics,meta}.{csv,json}`）。

---

## 7. 没完成什么

1. **未使用 EMC 官方 STS/PDS 预调度预测电价**：公开下载与常规订阅均无 2025–2026 历史预调度预测存档，无法对历史时期做回测。
2. **未引入自适应上调系数 $\alpha_t$**：当前 $\alpha=1.5$ 由平稳的 2026 Q1 选定并固定不变；当市场进入持续高频尖峰体制（如 9–10 月基础尖峰率接近 18% 时），没有按近期误报率或在线残差自动收缩 $\alpha_t \to 0$。
3. **未接入外部气象预报或机组检修计划**：市场表不含未来天气预报（温度/辐照度）及电厂计划/非计划停运公告（后者仅在付费订阅的 Market Trading Reports 中提供）。

---

## 8. 需要用户决定什么

1. **论文主线与补充结论的取舍**：鉴于历史公开外生特征（净需求、光伏、备用、DR）在测试期（差 −0.002，块区间含 0）和真实场景期（+0.397，显著变差）**未能稳健击败纯价格 `qr_median` / `profile7`**，建议保留 `profile7`（或 `qr_median`）作为论文主线 MPC 基线，将本实验作为"仅靠历史需求与电价无法预测供给侧冲击尖峰，解释了滚动 MPC 与完全预知之间剩余差距的不可压缩性"的诊断证据（本任务未改动任何论文文件）。
2. **是否部署 EMC 实时预调度快照采集脚本**：若后续实盘演示或未来章节需要测试官方预调度电价的价值，是否需要启动一个轻量级每 30 分钟定时任务抓取公开接口 `https://www.nems.emcsg.com/api/DataSync/TableChart?value=12,13` 积累未来数周的真实 STS/PDS 预测存档。
