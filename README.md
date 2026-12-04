# Daily Investment

本项目从截至 2026 年 11 月 5 日的历史行情计算五股投资组合，再使用一个梯度提升树模型分析所选股票的次日风险。

## 项目结构

```text
code/
  ai_risk.py                  # 运行入口，特征构建、AI 训练和风险解释
  daily_experiment.py         # 历史风险筛选及约束组合搜索
reports/
  AI_Selection.ipynb          # 已执行的算法说明与结果
  results/                   # 五股风险贡献与验证指标
data/
  close_history.csv.gz        # 离线历史 Close 行情
  universe.csv               # 公司、行业、成交额及拆股筛选信息
requirements.txt
```

## 运行

在仓库根目录运行，使用 Python 3.11 或以上版本。

```sh
pip install -r requirements.txt
python code/ai_risk.py
jupyter notebook reports/AI_Selection.ipynb
```

数据随仓库提供。程序输出至 reports/results。

## 方法

历史选股按 60 日波动、252 日波动和 60 日下行波动的百分位排名，分别赋予 40%、30%、30% 权重，筛出 20 只候选。枚举 15,504 种五股组合，按逆波动配权，单股最多 30%，同一行业最多两只。使用 60 日样本协方差和 30% 对角收缩计算组合风险。该数据快照上的结果为 L、SNA、FE、FRT、LIN。

AI 使用 HistGradientBoostingRegressor，输入过去 5、20、60 日的波动、下行波动和均线偏离，预测下一交易日收益平方。最后 40 个有标签日期用于时序验证，随后使用所有已知标签重新训练，输出所选五股的预测风险及原权重下的方差贡献。选股计算独立完成后再进行 AI 风险分析，存档持仓不参与筛选。

## 数据与复现

数据来自原项目归档的 Yahoo Finance Chart 普通 Close。股票池为原项目在 2026 年 11 月 7 日保存的 503 股名单，行情为 2025 年 9 月 2 日至 2026 年 11 月 5 日的 298 个交易日，保留原始空值。股票池源为 datasets/s-and-p-500-companies。

程序会打乱候选股票顺序并核对计算所得股票和权重一致。验证指标表示截止日候选池上的条件预测表现。Notebook 保存实际输出。代码包含早期分析函数，当前实验入口为 code/ai_risk.py。
