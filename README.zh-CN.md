# WadaL

本包对应《Adaptive Whitened L-Statistic Tests for High-Dimensional Factor Pricing Models》（第二版论文），包含供研究者在自己数据上调用的R检验函数，以及模拟、滚动实证和数值补充的复现程序。

在源码目录运行 `R CMD INSTALL .`。R中可用 `?WadaL::wadal_test` 查看参数与返回对象，或用 `?WadaL::reproduce_simulation` 查看两套复现入口。收益矩阵每行是一期，每列是一项资产；因子矩阵采用同一期次顺序，无需添加截距。对超额收益建模。R方法接口可直接计算白化与未白化两种检验；模拟和实证的生产工作流还需要Python科学计算环境。

| 目的 | 函数 |
|---|---|
| 对自己的超额收益矩阵检验联合零截距 | `wadal_test(returns, factors, B = 999, seed = 123)` |
| 查看候选阶 | `wadal_orders(100)` |
| 从已保存的模拟汇总重建图表 | `reproduce_simulation("~/wadal-work/sim", "published")` |
| 从种子重跑完整模拟 | `reproduce_simulation("~/wadal-work/sim-full", "full", workers = 8)` |
| 计算模型 1、3 在不同支持集大小下的白化和边际信号能量 | `wadal_signal_energy(model = c(1, 3), N = 200, support = c(1, 200))` |
| 复现表 5 的分歧窗口、附表 S18 的 GRS 对照及因子回归（先完成 prepare） | `reproduce_empirical("~/wadal-work/market", "comparisons", workers = 4)` |
| 按论文的精度要求复核两个排序的 434 个白化窗口 | `reproduce_empirical("~/wadal-work/market", "solver", workers = 4)` |
| 用合成数据检查实证工作流 | `reproduce_empirical("~/wadal-work/emp-smoke", "smoke")` |
| 在完成 prepare 后单独重算一个论文窗口 | `reproduce_empirical("~/wadal-work/market", "market", case = "SizeInv100_EW_FF5_T180_200712")` |
| 从下载的研究组合与因子重建实证及拟合实验 | `reproduce_empirical("~/wadal-work/market", "all", raw_dir = "~/french-data", workers = 8)` |

[逐表逐图复现索引](REPRODUCTION.md)列出正文全部表1–5、图1–6、补充表S1–S18及图S1–S6的对应程序。市场数据由使用者从[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)获取，保存在仓库外的目录。主分析以2026年9月来源版本中的1993年1月至2025年12月为样本。模拟使用199次完整重拟合，实证主分析使用999次，各候选阶共用同一组日期符号。

[软件 v0.1.0](https://github.com/chxzhao/WadaL/releases/tag/v0.1.0) 对应第一版论文。
