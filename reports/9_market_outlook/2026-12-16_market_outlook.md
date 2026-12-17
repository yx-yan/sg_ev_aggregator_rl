# 政策价值瀑布、2030 全岛规模与 V2G 商业模式（2026-12-16，修订版）

**一句话结论：从今天合规的"智能充电 + IL"出发，单独放开调频几乎不赚钱（现实 MPC +0.003 S$/端口/天），V2G 是解锁调频的开关（+0.111），DR 再加 +0.038，削峰电价对运营商净成本约 −0.01 但把峰值压低约 18%；全栈后每端口每天比"智能充电 + IL"省 0.14（现实版 MPC），按 LTA 2030 年 4 万个公共端口的中档情景折合每年约 S$210 万（相对不控制的全部价值约 S$1,390 万/年）。**

**主口径（修订）**：瀑布的主控制器是与 `reports/6_services` 主表同一配置的 profile7 预测滚动 MPC（`MPC (profile7 forecast)`，现实可用）；用已实现价格重规划的 MPC（`MPC (realised prices)`）和完全预知 LP（`Perfect-foresight LP`）作参照。2030 全岛外推和商业模式同样以 profile7 版为主口径，另两版在括号或附表中。

**情景研究**：调频、V2G、削峰电价目前不在新加坡现行规则内，DR 的事件过程和所有服务请求均为假设过程（`reports/6_services/2026-12-08_full_services.md`，`scenarios/requests.py`）。本文不训练新模型、不调参；瀑布图的组合顺序和削峰电价开关与既有叠加实验不同（`reports/6_services` 的叠加分析中削峰电价全程开启、顺序为 IL→DR→调频→V2G），故用现有 MPC/LP 代码补跑新组合，测试期只报告。

## 1. 政策价值瀑布（测试期，22 周，300 端口）

起点是现行规则下可做的组合"智能充电 + IL"，然后依次放开调频、V2G、DR、削峰电价。表：`tables/waterfall_test_summary.csv`、`tables/waterfall_test_summary_profile7only.csv`（逐周 `*_episodes*.csv`）；图：`figures/policy_waterfall.png`（三版并排的横向瀑布：起点与全栈为相对"不控制"（B1）的总量柱，中间四步为增量柱，口径为对聚合商的价值，S$/端口/天，正值 = 增加价值，负值为橙色；幻灯片版 `figures/policy_waterfall_slide.png/.svg`）。

| 步骤 | MPC (profile7) 净成本 | 步进 | MPC (realised) 步进 | LP 步进 |
| --- | --- | --- | --- | --- |
| 智能充电 + IL（今天） | 6.703 | — | — | — |
| + 调频 | 6.700 | **+0.003** | −0.003 | −0.031 |
| + V2G | 6.590 | **+0.111** | +0.157 | +0.104 |
| + DR | 6.552 | **+0.038** | +0.035 | +0.039 |
| + 削峰电价（全栈） | 6.562 | −0.010 | −0.019 | −0.018 |

单位：S$/端口/天，正值表示该步省钱。损耗成本基准 0.06 S$/kWh（放电侧）。参照版净成本：realised-price MPC 6.489→6.319，LP 6.415→6.321。全栈时 profile7 MPC 的 IL 收入 0.430、调频收入 0.104、DR 价值 0.045、损耗 0.071、削峰电价支出 0.006。

- **调频单独放开≈不赚钱**：只充电的车队能提供的调频容量有限，且报调频会挤占 IL 待命（profile7 下 IL 收入 0.414→0.401，调频收入 0.031）。用已实现价格的 MPC 为 −0.003，LP 为 −0.031；验证期 profile7 为 +0.035。三版符号不一致本身就是结论：单独放开调频的价值在零附近，不值得为它单独改政策。
- **V2G 是开关**：放开 V2G 后调频收入从 0.031 升到 0.103（profile7），步进价值 +0.111，是瀑布里最大的一步；realised 版 +0.157、LP +0.104。这和 `reports/6_services` 的观察 5 一致（V2G 与调频互补）。
- **DR 是小额正值**：+0.038（profile7）/ +0.035（realised）/ +0.039（LP）。注意 DR 今天已允许 EV 充电站参加（见第 2 节），只是事件数据不公开。
- **削峰电价是成本项、不是收入项**：引入后运营商净成本升约 0.01（profile7），换来峰值从放开 DR 后的约 963 kW（表中 `+DR` 行 962.96）压到约 793 kW（`+peak` 行 793.22；进线上限 750 kW），即约 −18%（−17.6%；相对起点"智能充电 + IL"的 973 kW 为 −18.5%）。它的价值在电网侧（延缓扩容），不在运营商账上；和"不控制"相比全栈仍占优（B1 峰值 836 kW、削峰费 0.010；全栈 profile7 峰值 793 kW、削峰费 0.006）。
- **与既有结果对得上**：profile7 全栈 6.562 ≈ `reports/6_services` 主表 MPC_profile7（6.561）；realised 版与 LP 全栈 6.319 / 6.321 与既有叠加分析全栈行一致。差别只在中间步骤顺序与削峰电价开关。
- **验证期（12 周，profile7）同方向**：调频 +0.035、V2G +0.118、DR +0.063、削峰 −0.005，合计 +0.211。表：`tables/waterfall_validation_summary*.csv`。
- **可靠性**：三版各步 IL 和调频可靠性均为 1.00，离开前未满足电量为 0。V2G 放电量 profile7 约 1.08 kWh/端口/天，每个 V2G session 0.044 个等效满循环。

## 2. 2030 年全岛规模

### 官方数字（访问日期 2026-12-16；逐条核实记录见文末）

| 数字 | 值 | 出处 |
| --- | --- | --- |
| 2030 年充电桩目标 | 60,000 个（公共停车场 40,000 + 私人场所 20,000） | LTA 事实表（2021-03-04）[1]；2026-05-06 国会辩论记录重申 [2] |
| 已注册充电桩 | 约 13,800 个（2024-08） | LTA 事实表（2024-08-05）[3] |
| 已部署充电桩 | 超过 30,500 个（2026-05）[2]；约 34,700 个（2026-09）[5，二手来源] | [2]、[5] |
| 电动车保有量 | 纯电动汽车 49,110 辆（2025-12-31）；80,323 辆（2026-11-30）；汽车总量 657,744 → 648,481 辆 | LTA 月度车辆统计 M09 [4] |
| 新车电动化速度 | 2024 年电动汽车约占新注册汽车的三分之一（2023 年为 18%） | LTA 新闻稿（2025-03-05）[6] |
| DR 准入 | EMA 已扩大 DR 计划，允许铭牌容量低于 10 MW 的 EV 充电站和电池储能参加；IL 每次激活时长计划缩短到 30 分钟 | EMA 新闻稿（2025-10-29）[7] |
| IL/DR 最小规模与付费 | 直接参与 NEMS 至少 0.1 MW；DR 按市场电价节省的三分之一付费（上限 S$4,500/MWh）；IL 按应急备用出清价付待命费 | EMA 事实表（2022-11-03）[8]，另见 `reports/2_env_services/2026-11-11_sg_service_eligibility.md` |
| 聚合参与辅助服务 | 目前没有允许 DER 聚合提供能量和辅助服务的框架；VPP 沙盒要求聚合后注册为单个发电设施（GRF），总容量 100 MW、为期一年 | EMA 咨询文件（2024-10-21）[9] |
| V2G 试点 | EMA–SIT 资助 Strides 在榜鹅做测试平台：15 辆商用厢式车 + 10 个 V2G 充电桩，2023-11 起；2021 年 SP Group 有 4 个 V2G 桩点试验（2022-06 结束） | EMA 新闻稿（2023-10-25）[10]；SP Group 新闻稿（2021-07-08）[11] |

### 三档情景（端口数为官方目标或假设，EV 保有量为假设）

| 情景 | 公共端口 2030 | 全部端口 2030 | EV 汽车 2030（假设） | 说明 |
| --- | --- | --- | --- | --- |
| 低 | 30,000 | 45,000 | 约 165,000（约占汽车总量 25%） | 端口低于官方目标；EV 占比假设 |
| 中 | 40,000 | 60,000 | 约 265,000（约 40%） | 官方 60,000 目标；EV 占比假设 |
| 高 | 55,000 | 75,000 | 约 365,000（约 55%） | 端口高于目标；EV 占比假设 |

EV 情景的锚点：2026-11-30 纯电动汽车 80,323 辆、汽车总量 648,481 辆（官方 [4]）；2024 年新注册汽车约三分之一为电动（官方 [6]）。2030 年的占比是本文假设，没有官方预测值，不凭记忆引用。

把测试期每端口每天的瀑布价值线性外推（主口径 profile7 MPC）：

| 情景 | 全栈相对"智能充电 + IL"（公共端口） | 全部端口 | 全栈相对"不控制"（公共端口） |
| --- | --- | --- | --- |
| 低 | S$160 万/年 | S$230 万/年 | S$1,040 万/年 |
| 中 | S$210 万/年 | S$310 万/年 | S$1,390 万/年 |
| 高 | S$280 万/年 | S$390 万/年 | S$1,910 万/年 |

表：`tables/outlook_scenarios.csv`；图：`figures/island_2030_scenarios.png`。参照口径（括号）：同为中档公共端口，realised-price MPC 的全栈增量为 S$250 万/年、相对不控制 S$1,740 万/年；LP 为 S$140 万/年与 S$1,740 万/年。两个口径的区别：前两列是"再放开服务"的增量价值（瀑布），第三列含智能充电 + IL 本身相对不控制的价值（profile7 测试期约 0.81 S$/端口/天）。

外推的保留意见：单端口价值在规模放大后不会不变——IL 和调频的价格会随参与量下降，100 个端口的 IL 申报量只有约 0.07–0.08 MW、达不到 0.1 MW 直接门槛（`reports/2_env_services/2026-11-11_service_values.md`），全岛聚合的门槛问题不大但价格效应未建模；私人端口（中档 20,000 个）的会话结构与公共桩不同，用同一单值是乐观近似。故表中"公共端口"一列是主口径，"全部端口"只是上限参照。

## 3. 商业模式：V2G 车主补贴盈亏平衡与分成敏感性

口径：V2G 步进价值已扣除假设损耗成本（0.06 S$/kWh，按电池侧放电量计）。把步进价值加回已付损耗得到毛边际，再除以放电量。主口径 profile7，另两版为参照：

| | MPC (profile7，主) | MPC (realised prices) | LP |
| --- | --- | --- | --- |
| V2G 步进价值（扣损耗后） | S$0.111/端口/天 | S$0.157/端口/天 | S$0.104/端口/天 |
| 毛边际（损耗前） | S$0.181/端口/天 | S$0.230/端口/天 | S$0.171/端口/天 |
| 放电量 | 1.08 kWh/端口/天 | 1.12 kWh/端口/天 | 1.03 kWh/端口/天 |
| 毛边际/放电 kWh | **S$0.17/kWh** | S$0.21/kWh | S$0.17/kWh |
| 车主盈亏平衡补偿（=损耗成本/放电量） | S$0.065/kWh | S$0.065/kWh | S$0.065/kWh |
| 损耗成本盈亏平衡（线性近似） | 约 S$0.15/kWh | 约 S$0.19/kWh | 约 S$0.15/kWh |
| 每个 V2G session 的盈亏平衡补偿 | 约 S$0.17（每次放电约 2.6 kWh） | 约 S$0.18 | 约 S$0.17 |

表：`tables/business_model.csv`。损耗敏感性（全栈相对"智能充电 + IL"的总节省，profile7）：损耗 0.03 / 0.06 / 0.10 S$/kWh 时为 0.176 / 0.142 / 0.103；参照版 realised 为 0.215 / 0.170 / 0.120，LP 为 0.141 / 0.094 / 0.042。

分成敏感性（profile7 的 S$0.111/端口/天"池子"先付车主盈亏平衡补偿，剩余在聚合商与充电运营商/车主加成之间分）：

| 聚合商份额 | 聚合商 S$/端口/天 | 剩余给运营商/车主加成 | 若全给车主，加成 S$/kWh |
| --- | --- | --- | --- |
| 0% | 0.000 | 0.111 | 0.102 |
| 25% | 0.028 | 0.083 | 0.077 |
| 50% | 0.055 | 0.055 | 0.051 |
| 75% | 0.083 | 0.028 | 0.026 |
| 100% | 0.111 | 0.000 | 0.000 |

表：`tables/business_model_split.csv`（realised 版池子 0.157、LP 0.104，形状相同）。

三点判断：

1. **车主门槛很低、但也别指望车主靠它赚钱**：盈亏平衡补偿只有约 S$0.065/kWh、每次 V2G 会话约 S$0.17；即使聚合商一分不拿、池子全给车主，每次会话也只有约 S$0.43（0.065+0.102，每 kWh 计）。V2G throughput 太小（0.044 EFC/session），补贴叙事要靠"顺手"，不是"收入"。
2. **分成空间存在但绝对额小**：聚合商拿 50% 池子是 S$0.055/端口/天，折合每年每端口约 S$20；中档 4 万公共端口全岛约 S$80 万/年（需假设全部端口都参与且单值不变，实际要打折）。
3. **损耗成本是决定性参数**：毛边际上限约 S$0.17/kWh（profile7/LP）到 S$0.21/kWh（realised）。真实损耗若高于约 0.15 S$/kWh，V2G 步进价值转负（线性近似；控制器会减少放电，实际转折点更高）。电池厂商对 V2G 循环的保修口径会直接决定这个数。

## 假设与局限

- 服务请求过程（IL 调用概率、调频信号、DR 事件）、DR 深度 0.3 与付费 0.5 S$/kWh、削峰电价 0.3 S$/kWh（超过进线上限 2.5 kW/端口的部分）、未交付罚款 1 S$/kWh、零售价 0.6 S$/kWh 均为假设，见 `ServiceEnvConfig` 默认值；测试期不调参。
- profile7 MPC 用过去 7 天同半小时的价格剖面做预测（与 `reports/6_services` 主表同一配置）；realised 版和 LP 用已实现价格，只作参照上界附近的对照。
- V2G 比例 50% 的 AC session、放电效率 0.92、SoC 下限 0.2 为假设；价值主要来自 8 月尖峰周（`reports/5_v2g`）。
- 全岛外推是单端口价值 × 端口数 × 365，假设利用率与价格不变；没有建模 IL/调频价格随规模下降、0.1 MW 门槛的整数约束、私人端口的会话差异。
- EV 2030 保有量三档为本文假设（锚点为官方保有量与新注册占比），不是官方预测。
- 来源 [5] 为二手来源，[2] 的 2026 年数字引自国会辩论记录镜像（见核实记录），使用时请注意。

## 来源核实记录（2026-12-16 逐条打开核对）

| 编号 | 核实结果 | 说明 |
| --- | --- | --- |
| [1] | ✓ 已核实 | LTA 事实表原文：60,000（公共 40,000 + 私人 20,000），日期 2021-03-04 一致 |
| [2] | ✗ 已改正 | 初版链接指向 MOT 2022-04-04 答复页，只有 60,000 目标、无 30,500。已改引 2026-05-06 国会辩论记录（SG Parliament 汉萨德镜像页，原文含"30,500 EV charging points deployed"与"60,000…40,000 public…20,000 private"）。该镜像非 gov.sg，MOT 同场次书面答复页未找到，**标为二手镜像来源** |
| [3] | ✓ 已核实 | LTA 事实表原文："around 13,800 registered EV charging points islandwide"，日期 2024-08-05 一致 |
| [4] | ✓ 已核实 | LTA M09 表：纯电动汽车 49,110（2025-12-31）、80,323（2026-11-30），汽车总量 657,744 / 648,481，一致 |
| [5] | ⚠ 二手来源 | 未找到 LTA 原文页（站内搜索无结果）。34,700（2026-09，World EV Day 宣布）来自 AsiaOne 经 TopInAsia 转载，并与 2026-10 国会议员发言（Workers' Party 页面）中的同一数字一致，**保留但标二手来源** |
| [6] | ✓ 已核实 | LTA 新闻稿原文："electric vehicles accounted for about one-third of all new cars registered [in 2024], up from 18% in 2023"，日期 2025-03-05 一致 |
| [7] | ✓ 已核实 | EMA 新闻稿 PDF 原文：DR 扩大到铭牌 <10 MW 的 EV 充电站；IL 激活计划缩短到 30 分钟，日期 2025-10-29 一致 |
| [8] | ✗ URL 已改正 | 初版 URL 返回 404，已换为正确路径（`our-energy-story/energy-demand/…`）。数字核实无误：直接参与至少 0.1 MW、DR 付节省的三分之一（上限 S$4,500/MWh）、IL 按应急备用出清价付待命费 |
| [9] | ✓ 已核实 | EMA 咨询文件 PDF 原文含"There is currently no regulatory framework allowing the aggregation of DERs…"、沙盒总容量 100 MW、期限一年、注册为 GRF，日期 2024-10-21 一致 |
| [10] | ✓ 已核实 | EMA 新闻稿 PDF 原文：15 辆商用厢式车 + 10 个 V2G 充电桩、榜鹅、2023-11 起，日期 2023-10-25 一致 |
| [11] | ✓ 已核实 | SP Group 新闻稿原文：4 个 V2G 桩点、2022-06 完成，日期 2021-07-08 一致 |

## 复现记录

```bash
PYTHONPATH=src python -m sg_ev_rl.experiments.market_outlook --out reports/9_market_outlook --workers 6
PYTHONPATH=src python -m sg_ev_rl.experiments.market_outlook --out reports/9_market_outlook --workers 6 --controllers MPC_profile7
PYTHONPATH=src python reports/9_market_outlook/compute_outlook.py
PYTHONPATH=src python reports/9_market_outlook/make_figures.py
```

环境 `conda activate sgev`（`/opt/miniconda3/envs/sgev/bin/python`），Apple M 系列 CPU，6 进程：第一条（MPC realised + LP，双时期）测试约 312 秒、验证约 345 秒；第二条（仅 profile7，双时期）测试约 654 秒、验证约 367 秒。市场与场次数据走既有只读路径（见 `src/sg_ev_rl/market/paths.py`，OneDrive 研究根目录）；`runs/market/v2g_grid.parquet` 只读引用原仓库缓存，未向原目录写入任何文件。新代码 `src/sg_ev_rl/experiments/market_outlook.py`（补跑，含 `--controllers` 子集参数）、`reports/9_market_outlook/compute_outlook.py`（情景与商业模式）、`reports/9_market_outlook/make_figures.py`（图，配色沿用 `src/sg_ev_rl/experiments/style.py` 并换 PPT 主色 `#1B365D` / `#0F6CBD`，Arial）。仓库根目录没有 AGENTS.md，按既有 reports 格式写。

## 来源

[1] LTA, *Factsheet: Accelerating Nationwide Deployment of Electric Vehicle Charging Points*, 2021-03-04. https://www.lta.gov.sg/content/ltagov/en/newsroom/2021/3/news-release/Accelerating_nationwide_deployment_of_electric_vehicle_charging_points.html
[2] 新加坡国会辩论记录（Hansard，经 SG Parliament 镜像），*Inter-agency Coordination to Support Timely Deployment of EV Charging Infrastructure…*, 2026-05-06（答复含已部署逾 30,500 与 2030 年 60,000 目标）。https://www.sgparliament.com/debate/32530 （二手镜像；数字已在原文逐字核对）
[3] LTA, *Factsheet: Expanding Singapore's Electric Vehicle Charging Infrastructure*, 2024-08-05. https://www.lta.gov.sg/content/ltagov/en/newsroom/2024/8/news-releases/expanding_Singapore_ev_charging_infra.html
[4] LTA, *Monthly Vehicle Statistics: Motor Vehicle Population by Type of Fuel Used (M09)*. https://www.lta.gov.sg/content/dam/ltagov/who_we_are/statistics_and_publications/statistics/pdf/M09-Vehs_by_Fuel_Type.pdf
[5] AsiaOne 经 TopInAsia 转载：*34,700 EV charging points now available in Singapore as EV population hits 82,100: LTA*, 2026-09-09 前后. https://topinasia.com/34700-ev-charging-points-now-available-in-singapore-as-ev-population-hits-82100-lta/ （二手来源：LTA 原文页未找到；同一数字见 2026-10 国会议员发言 https://www.wp.sg/mp/abdul-muhaimin-bin-abdul-malik ）
[6] LTA, *Strengthening Singapore's Electric Vehicle Ecosystem…*, 2025-03-05. https://www.lta.gov.sg/content/ltagov/en/newsroom/2025/3/news-releases/Strengthening_Singapore_EV_ecosystem.html
[7] EMA, *New Initiatives to Bolster Power Grid's Reliability Through Flexible Electricity Demand*, 2025-10-29. https://www.ema.gov.sg/content/dam/corporate/news/media-releases/2025/20251029-Media-Release-New-Initiatives-to-Bolster-Power-Grid-Reliability.pdf.coredownload.pdf
[8] EMA, *Factsheet: Enhancing the DR and IL Programmes…*, 2022-11-03. https://www.ema.gov.sg/content/dam/corporate/our-energy-story/energy-demand/factsheet-demand-response-interruptible-load_20221103.pdf
[9] EMA, *Harnessing Distributed Energy Resources via Virtual Power Plants… Consultation Paper and Call for Regulatory Sandbox Proposals*, 2024-10-21. https://www.ema.gov.sg/content/dam/corporate/partnerships/consultations/harnessing-ders-via-vpps-to-provide-energy-and-ancillary-services/consultation/EMA-Consultations-Consultation-Harnessing-DERSs-via-VPPs-to-provide-energy-and-ancillary-services-20241021.pdf.coredownload.pdf
[10] EMA, *Singapore's Largest Vehicle-to-Grid Test-bed…*, 2023-10-25. https://www.ema.gov.sg/content/dam/corporate/news/media-releases/2023/20231025-EMA-Media-Release-Singapore-Largest-Vehicle-to-Grid-Test-bed-to-Assess-Potential-of-Providing-GridServices.pdf.coredownload.pdf
[11] SP Group, *SP Group starts trial of vehicle-to-grid integration…*, 2021-07-08. https://www.spgroup.com.sg/about-us/media-resources/news-and-media-releases/SP-Group-starts-trial-of-vehicle-to-grid-integration-to-pave-the-way-for-greater-EV-adoption
