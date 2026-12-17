# 防尖峰的稳健 MPC：设计说明（2026-12-17，动手前写）

## 要回答的问题

reports/8、10 的结论：测试期 profile7 MPC 比完全预知贵 0.221 S$/端口/天，88% 来自 USEP 尖峰，尖峰又预测不到。
方法线 B 不预测尖峰，而是**给尖峰留余量**：计划里假设尖峰可能出现，用"提前充、分散充"换取尖峰来时仍有剩余灵活性可以停充。
问题是这笔保险费（平时多花的钱）是否小于尖峰时省下的钱，以及在真实场景期（2026-09-04..10-25，USEP 均值 404）里是否成立。

## 控制器接口不变

沿用 reports/8：300 端口，7 天 episode，只充电 + IL，聚合接口（`FleetCore.step_energy`），每步重解、只执行第一步。
价格输入沿用 `forecast/quantile.py` 的 `QuantileForecast`（验证期只用 2025 拟合，测试期用到 2026-03-31，真实场景期用到 2026-09-03）。

## 两种稳健 MPC

**A. CVaR 情景 MPC（`scheduling/scenario_mpc.py` 里扩展 LP，`scheduling/robust_mpc.py` 里包控制器）**

- 在 `solve_scenario_lp` 的两阶段 LP 上，目标改为 `(1−λ)·E[C] + λ·CVaR_α[C]`，C_k 为情景 k 在整个规划窗口内的净成本（USEP 成本 − 备用价收入）。
  用 Rockafellar–Uryasev 线性化：加变量 η（自由）、z_k ≥ 0，约束 `z_k ≥ C_k − η`，`CVaR = η + Σ z_k / ((1−α)K)`。第一步共享、之后各情景有追索，与 reports/8 一致。
  λ=0 就是原情景 MPC（单元测试验证）。
- **情景里加尖峰**：QR 情景在 2%/98% 处截平，尖峰尾部被削掉。所以在 QR 情景上叠加从训练期历史尖峰重采样的事件（`forecast/spike_scenarios.py`）：
  事件 = USEP ≥ 2×该时刻已知的过去 7 天中位数的连续段，记录相对起点水平的倍数序列和起点时段；
  每条情景的事件数 ~ Poisson(历史频率 × `rate_scale` × 窗口天数)，倍数序列乘到"now 时已知的过去 7 天中位数"上，与情景价格取 max。
  这样尖峰幅度跟随当前价格水平，不依赖训练期的绝对水平。事件池只用 `fit_end` 之前的数据。
- 超参：λ ∈ {0.3, 0.6, 1.0}，α ∈ {0.75, 0.875}（K=16，尾部 4 / 2 条情景），尖峰频率倍数 `rate_scale` ∈ {0, 1, 2}。
  另跑 λ=0 + 尖峰叠加作消融：区分"加了尖峰情景"和"CVaR 加权"各贡献多少。

**B. 预算型最坏情况 MPC（Bertsimas–Sim）**

- 名义价格 = QR 中位数 p̂；不确定集 `p_t ∈ [p̂_t, p̂_t + δ_t]`，`Σ_t (p_t − p̂_t)/δ_t ≤ Γ`（最多 Γ 个半小时同时涨到上界）；`δ_t = max(q_hi,t − p̂_t, 0)`，q_hi 取 QR 的 q90 或 q98；第 0 步价格已知，δ_0 = 0。
- 单阶段 LP，只在 USEP 上稳健；对偶后多 1 个变量 θ 和每步 1 个变量 w_t：`min … + Γθ + Σ w_t/…`，`w_t ≥ δ_t X_t/1000 − θ`，`X_t` 为该步全车队充电量。几乎不增加计算量。
  效果：惩罚把电量集中在"不确定性大"的时段，鼓励分散。备用价不做稳健（IL 收入只占小头，且 reports/8 显示备用价预测几乎不花钱）。
- 超参：Γ ∈ {2, 4, 8, 16}，q_hi ∈ {q90, q98}。Γ=0 就是 qr_median。

## 选超参（只看验证期，2026 Q1，12 周 / 84 天）

两条事先定好的规则，每个家族各选一个，结果写入 `selected.json` 后冻结：

1. `mean`：稳健配置（λ>0 或 Γ>0）里验证期平均净成本最低者；
2. `tail`：稳健配置里验证期"最差 5% 天"平均净成本最低者。

不用 λ=0 / Γ=0 当候选（它们就是 reports/8 里已有的版本）。验证期尖峰少、价格水平低，选出来的配置可能偏保守或偏不保守，这本身是要如实报告的限制。

## 评估（测试期、真实场景期只报告）

- 对比：profile7 MPC、qr_median MPC、完全预知上界、B1+IL（不控制 + IL）；情景消融 scen16（reports/8 的版本）和 λ=0+尖峰叠加。
- 平均净成本（S$/端口/天）、相对 profile7 与 qr_median 的配对差（沿用 `paired_ci.paired`，3 周块 bootstrap + i.i.d. + Wilcoxon，格式同 reports/8）。
- 尾部指标（按日统计，日 = SGT 日历日，日成本 = 当天各半小时的净成本之和 / 端口数）：
  - 最差 5% 天：把全部日成本排序，取最高的 5%（向上取整天数）的平均；
  - 尖峰天：当天至少有 1 个半小时 USEP ≥ 3×该时刻已知的过去 7 天中位数（训练/验证/测试期约 15–22% 的天，真实场景期约 67%），取这些天的平均日成本；
  - 配对显著性：对"周"做 3 周块 bootstrap，每次重抽后重新计算两个控制器的尾部统计再取差（10,000 次，seed 0），报 95% 区间。
- 计算时间：每步 ms，和 reports/8 同一做法。

## 如实报告的承诺

稳健版本没用或更差就写没用，并分析原因：先验证是否因为"充电灵活性不足以躲开尖峰"（看尖峰日车队的剩余 laxity、尖峰时段的充电量占比），再看是否因为"验证期选出的保守度不适用于另一个体制"。
没有 LightGBM（环境里没有）、没有改环境。

## 文件

- `src/sg_ev_rl/forecast/spike_scenarios.py`：事件池与叠加
- `src/sg_ev_rl/scheduling/scenario_mpc.py`：LP 扩展（CVaR、预算），默认参数下 LP 不变
- `src/sg_ev_rl/scheduling/robust_mpc.py`：`CVaRMPC`、`BudgetMPC`
- `src/sg_ev_rl/experiments/robust_mpc.py`：阶段 `run --split / select / timing / diagnose`、尾部指标与配对
- `tests/forecast/test_spike_scenarios.py`、`tests/sim/test_robust_mpc.py`
- 本仓库的实验脚本放在 `src/sg_ev_rl/experiments/`（没有顶层 `experiments/` 目录），沿用此约定。
