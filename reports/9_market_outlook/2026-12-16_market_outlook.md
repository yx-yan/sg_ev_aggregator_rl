# 政策价值瀑布、2030 全岛规模与 V2G 商业模式（2026-12-16）

**一句话结论：从今天合规的"智能充电 + IL"出发，单独放开调频几乎不赚钱（MPC −0.003、LP −0.031 S$/端口/天），V2G 是解锁调频的开关（+0.157 / +0.104），DR 再加 +0.035 / +0.039，削峰电价对运营商净成本约 −0.02 但把峰值压低约 19%；全栈后每端口每天比"智能充电 + IL"省 0.17（MPC）/ 0.09（LP），按 LTA 2030 年 4 万个公共端口的中档情景折合每年约 S$250 万（相对不控制的全部价值约 S$1,740 万/年）。**

**情景研究**：调频、V2G、削峰电价目前不在新加坡现行规则内，DR 的事件过程和所有服务请求均为假设过程（`reports/6_services/2026-12-08_full_services.md` 第 2–3 行，`scenarios/requests.py`）。本文不训练新模型、不调参；瀑布图的组合顺序和削峰电价开关与既有叠加实验不同（`reports/6_services` 的叠加分析中削峰电价全程开启、顺序为 IL→DR→调频→V2G），故用现有 MPC/LP 代码补跑了新组合，测试期只报告。

## 1. 政策价值瀑布（测试期，22 周，300 端口）

起点是现行规则下可做的组合"智能充电 + IL"，然后依次放开调频、V2G、DR、削峰电价。两个控制器：用已实现价格每步重规划的滚动 MPC（MPC_perfect），和完全预知 LP 开环回放（LP_open），episode 与请求与 `reports/6_services` 相同。表：`tables/waterfall_test_summary.csv`（逐周 `waterfall_test_episodes.csv`）；图：`figures/policy_waterfall.png`。

| 步骤 | MPC 净成本 | MPC 步进价值 | LP 净成本 | LP 步进价值 |
| --- | --- | --- | --- | --- |
| 智能充电 + IL（今天） | 6.489 | — | 6.415 | — |
| + 调频 | 6.492 | **−0.003** | 6.446 | **−0.031** |
| + V2G | 6.335 | **+0.157** | 6.342 | **+0.104** |
| + DR | 6.300 | +0.035 | 6.303 | +0.039 |
| + 削峰电价（全栈） | 6.319 | −0.019 | 6.321 | −0.018 |

单位：S$/端口/天，正值表示该步省钱。损耗成本基准 0.06 S$/kWh（放电侧）；全栈时 MPC 的 IL 收入 0.460、调频收入 0.132、DR 价值 0.043、损耗 0.073、削峰电价支出 0.010。

- **调频单独放开不赚钱**：只充电的车队能提供的调频容量有限，且报调频会挤占 IL 待命（MPC 下 IL 收入 0.457→0.436，调频收入 0.044，电费还升 0.017）。LP 下更明显（IL 0.440→0.420，调频收入只有 0.042）。
- **V2G 是开关**：放开 V2G 后调频收入从 0.044 升到 0.132（MPC），步进价值 +0.157，是瀑布里最大的一步；LP 为 +0.104。这和 `reports/6_services` 的观察 5 一致（V2G 与调频互补）。
- **DR 是小额正值**：+0.035（MPC）/ +0.039（LP），即便 DR 按假设的事件过程和 0.5 S$/kWh 付费（`ServiceEnvConfig` 默认值）也只有这个量级。注意 DR 今天已允许 EV 充电站参加（见第 2 节），只是事件数据不公开。
- **削峰电价是成本项、不是收入项**：引入后运营商多付约 0.01–0.02 S$/端口/天（净步进 −0.019 / −0.018），换来峰值从约 990 kW 压到约 803 kW（进线上限 750 kW），即约 −19%。它的价值在电网侧（延缓扩容），不在运营商账上；和"不控制"相比，全栈时仍少付削峰费（B1 峰值 836 kW、削峰费 0.010，而全栈 MPC 峰值 803 kW）。
- **全栈与既有结果对得上**：全栈 MPC 6.319、LP 6.321，与 `reports/6_services` 主表（MPC 6.561 是 profile7 预测版，LP 6.321）和叠加分析全栈行（MPC_perfect 6.319、LP_open 6.321）一致，差别只在中间步骤的顺序与削峰电价的开关。
- **验证期（12 周）同方向**：MPC 步进为调频 +0.013、V2G +0.119、DR +0.061、削峰 −0.008；LP 为 −0.026、+0.064、+0.059、−0.008。表：`tables/waterfall_validation_summary.csv`。
- **可靠性**：各步 IL 和调频可靠性均为 1.00，离开前未满足电量为 0（MPC/LP 均按申报离开时间规划，提前离开的缺口记在零售损失里）。V2G 放电量约 1.12 kWh/端口/天（MPC），每个 V2G session 0.045 个等效满循环。

## 2. 2030 年全岛规模

### 官方数字（访问日期 2026-12-16）

| 数字 | 值 | 出处 |
| --- | --- | --- |
| 2030 年充电桩目标 | 60,000 个（公共停车场 40,000 + 私人场所 20,000） | LTA 事实表（2021-03-04）[1]；2026-05-06 国会答复重申仍为 60,000 [2] |
| 已注册充电桩 | 约 13,800 个（2024-08） | LTA 事实表（2024-08-05）[3] |
| 已部署充电桩 | 超过 30,500 个（2026-05）；约 34,700 个（2026-09，LTA 在 World EV Day 的宣布，见新闻报道 [5]） | MOT 国会答复 [2]；报道 [5] |
| 电动车保有量 | 纯电动汽车 49,110 辆（2025-12-31）；80,323 辆（2026-11-30）；汽车总量 657,744 → 648,481 辆 | LTA 月度车辆统计 M09 [4] |
| 新车电动化速度 | 2024 年电动汽车约占新注册汽车的三分之一（2023 年为 18%） | LTA 新闻稿（2025-03）[6] |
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

把测试期每端口每天的瀑布价值线性外推（MPC）：

| 情景 | 全栈相对"智能充电 + IL"（公共端口） | 全部端口 | 全栈相对"不控制"（公共端口，智能充电+IL 本身也算价值） |
| --- | --- | --- | --- |
| 低 | S$190 万/年 | S$280 万/年 | S$1,310 万/年 |
| 中 | S$250 万/年 | S$370 万/年 | S$1,740 万/年 |
| 高 | S$340 万/年 | S$460 万/年 | S$2,390 万/年 |

表：`tables/outlook_scenarios.csv`；图：`figures/island_2030_scenarios.png`（LP 版约只有 MPC 的一半：中档公共端口 S$140 万/年）。注意两个口径的区别：左两列是"再放开服务"的增量价值（瀑布），右列含智能充电 + IL 本身相对不控制的价值（MPC 测试期约 1.02 S$/端口/天）。

外推的保留意见：单端口价值在规模放大后不会不变——IL 和调频的价格会随参与量下降，100 个端口的 IL 申报量只有约 0.07–0.08 MW、达不到 0.1 MW 直接门槛（`reports/2_env_services/2026-11-11_service_values.md`），全岛聚合的门槛问题不大但价格效应未建模；私人端口（中档 20,000 个）的会话结构与公共桩不同，用同一单值是乐观近似。故表中"公共端口"一列是主口径，"全部端口"只是上限参照。

## 3. 商业模式：V2G 车主补贴盈亏平衡与分成敏感性

口径：V2G 步进价值已扣除假设损耗成本（0.06 S$/kWh，按电池侧放电量计）。把步进价值加回已付损耗得到毛边际，再除以放电量：

| | MPC | LP |
| --- | --- | --- |
| V2G 步进价值（扣损耗后） | S$0.157/端口/天 | S$0.104/端口/天 |
| 毛边际（损耗前） | S$0.230/端口/天 | S$0.171/端口/天 |
| 放电量 | 1.12 kWh/端口/天 | 1.03 kWh/端口/天 |
| 毛边际/放电 kWh | **S$0.21/kWh** | **S$0.17/kWh** |
| 车主盈亏平衡补偿（=损耗成本/放电量） | S$0.065/kWh | S$0.065/kWh |
| 损耗成本盈亏平衡（线性近似） | 约 S$0.19/kWh | 约 S$0.15/kWh |
| 每个 V2G session 的盈亏平衡补偿 | 约 S$0.18（每次放电约 2.7 kWh） | 约 S$0.17 |

表：`tables/business_model.csv`。损耗敏感性（全栈相对"智能充电 + IL"的总节省）：损耗 0.03 / 0.06 / 0.10 S$/kWh 时 MPC 为 0.215 / 0.170 / 0.120，LP 为 0.141 / 0.094 / 0.042——损耗翻倍到 0.10 时仍为正，但 LP 已很薄。

分成敏感性（把 MPC 的 S$0.157/端口/天"池子"先付车主盈亏平衡补偿，剩余在聚合商与充电运营商/车主加成之间分）：

| 聚合商份额 | 聚合商 S$/端口/天 | 剩余给运营商/车主加成 | 若全给车主，加成 S$/kWh |
| --- | --- | --- | --- |
| 0% | 0.000 | 0.157 | 0.140 |
| 25% | 0.039 | 0.118 | 0.105 |
| 50% | 0.079 | 0.079 | 0.070 |
| 75% | 0.118 | 0.039 | 0.035 |
| 100% | 0.157 | 0.000 | 0.000 |

表：`tables/business_model_split.csv`（LP 的池子为 0.104，形状相同、金额约三分之二）。

三点判断：

1. **车主门槛很低、但也别指望车主靠它赚钱**：盈亏平衡补偿只有约 S$0.065/kWh、每次 V2G 会话约 S$0.18；即使聚合商一分不拿、池子全给车主，每次会话也只有约 S$0.56（0.065+0.140，每 kWh 计）。V2G throughput 太小（0.045 EFC/session），补贴叙事要靠"顺手"，不是"收入"。
2. **分成空间存在但绝对额小**：聚合商拿 50% 池子是 S$0.079/端口/天，折合每年每端口约 S$29；中档 4 万公共端口全岛约 S$110 万/年（需假设全部端口都参与且单值不变，实际要打折）。
3. **损耗成本是决定性参数**：毛边际上限约 S$0.17–0.21/kWh。真实损耗若高于约 0.15–0.19 S$/kWh，V2G 步进价值转负（线性近似；控制器会减少放电，实际转折点更高）。电池厂商对 V2G 循环的保修口径会直接决定这个数。

## 假设与局限

- 服务请求过程（IL 调用概率、调频信号、DR 事件）、DR 深度 0.3 与付费 0.5 S$/kWh、削峰电价 0.3 S$/kWh（超过进线上限 2.5 kW/端口的部分）、未交付罚款 1 S$/kWh、零售价 0.6 S$/kWh 均为假设，见 `ServiceEnvConfig` 默认值；测试期不调参。
- MPC 用已实现价格重规划（MPC_perfect），不是 profile7 预测版；其全栈值 6.319 与 `reports/6_services` 的预测版 MPC（6.561）不可直接比，瀑布内部用同一控制器才可比。
- V2G 比例 50% 的 AC session、放电效率 0.92、SoC 下限 0.2 为假设；价值主要来自 8 月尖峰周（`reports/5_v2g`）。
- 全岛外推是单端口价值 × 端口数 × 365，假设利用率与价格不变；没有建模 IL/调频价格随规模下降、0.1 MW 门槛的整数约束、私人端口的会话差异。
- EV 2030 保有量三档为本文假设（锚点为官方保有量与新注册占比），不是官方预测。

## 复现记录

```bash
PYTHONPATH=src python -m sg_ev_rl.experiments.market_outlook --out reports/9_market_outlook --workers 6
PYTHONPATH=src python reports/9_market_outlook/compute_outlook.py
PYTHONPATH=src python reports/9_market_outlook/make_figures.py
```

环境 `conda activate sgev`（`/opt/miniconda3/envs/sgev/bin/python`），Apple M 系列 CPU，6 进程：测试期约 312 秒、验证期约 345 秒。市场与场次数据走既有只读路径（见 `src/sg_ev_rl/market/paths.py`，OneDrive 研究根目录）；`runs/market/v2g_grid.parquet` 只读引用原仓库缓存，未向原目录写入任何文件。新代码 `src/sg_ev_rl/experiments/market_outlook.py`（补跑）、`reports/9_market_outlook/compute_outlook.py`（情景与商业模式）、`reports/9_market_outlook/make_figures.py`（图，配色沿用 `src/sg_ev_rl/experiments/style.py` 并换 PPT 主色 `#1B365D` / `#0F6CBD`，Arial）。仓库根目录没有 AGENTS.md，按既有 reports 格式写。

## 来源

[1] LTA, *Factsheet: Accelerating Nationwide Deployment of Electric Vehicle Charging Points*, 2021-03-04. https://www.lta.gov.sg/content/ltagov/en/newsroom/2021/3/news-release/Accelerating_nationwide_deployment_of_electric_vehicle_charging_points.html
[2] MOT, *Written Reply to Parliamentary Question on the Projected Average Ratio of EV Charging Points*（含 30,500+ 与 60,000 目标重申）. https://www.mot.gov.sg/news-resources/newsroom/written-reply-to-parliamentary-question-on-the-projected-average-ratio-of-electric-vehicle--ev--charging-points/
[3] LTA, *Factsheet: Expanding Singapore's Electric Vehicle Charging Infrastructure*, 2024-08-05. https://www.lta.gov.sg/content/ltagov/en/newsroom/2024/8/news-releases/expanding_Singapore_ev_charging_infra.html
[4] LTA, *Monthly Vehicle Statistics: Motor Vehicle Population by Type of Fuel Used (M09)*. https://www.lta.gov.sg/content/dam/ltagov/who_we_are/statistics_and_publications/statistics/pdf/M09-Vehs_by_Fuel_Type.pdf
[5] AsiaOne 经 TopInAsia 转载：*34,700 EV charging points now available as EV population hits 82,100: LTA*, 2026-09-09 前后. https://topinasia.com/34700-ev-charging-points-now-available-in-singapore-as-ev-population-hits-82100-lta/ （LTA 宣布的新闻报道，非 LTA 原文页）
[6] LTA, *Strengthening Singapore's Electric Vehicle Ecosystem…*, 2025-03. https://www.lta.gov.sg/content/ltagov/en/newsroom/2025/3/news-releases/Strengthening_Singapore_EV_ecosystem.html
[7] EMA, *New Initiatives to Bolster Power Grid's Reliability Through Flexible Electricity Demand*, 2025-10-29. https://www.ema.gov.sg/content/dam/corporate/news/media-releases/2025/20251029-Media-Release-New-Initiatives-to-Bolster-Power-Grid-Reliability.pdf.coredownload.pdf
[8] EMA, *Factsheet: Enhancing the DR and IL Programmes…*, 2022-11-03. https://www.ema.gov.sg/content/dam/corporate/energy-demand/factsheet-demand-response-interruptible-load_20221103.pdf
[9] EMA, *Harnessing Distributed Energy Resources via Virtual Power Plants… Consultation Paper and Call for Regulatory Sandbox Proposals*, 2024-10-21. https://ema.gov.sg/content/dam/corporate/partnerships/consultations/harnessing-ders-via-vpps-to-provide-energy-and-ancillary-services/consultation/EMA-Consultations-Consultation-Harnessing-DERSs-via-VPPs-to-provide-energy-and-ancillary-services-20241021.pdf.coredownload.pdf
[10] EMA, *Singapore's Largest Vehicle-to-Grid Test-bed…*, 2023-10-25. https://www.ema.gov.sg/content/dam/corporate/news/media-releases/2023/20231025-EMA-Media-Release-Singapore-Largest-Vehicle-to-Grid-Test-bed-to-Assess-Potential-of-Providing-GridServices.pdf.coredownload.pdf
[11] SP Group, *SP Group starts trial of vehicle-to-grid integration…*, 2021-07-08. https://www.spgroup.com.sg/about-us/media-resources/news-and-media-releases/SP-Group-starts-trial-of-vehicle-to-grid-integration-to-pave-the-way-for-greater-EV-adoption
