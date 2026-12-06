# Daily Investment Graph Transformer

本项目训练一个持仓条件下的图 Transformer，学习候选股票加入组合后的最低可达风险，随后引导精确组合搜索。

## 运行

安装 CUDA 版 PyTorch 后，在仓库根目录运行。

```powershell
python -m pip install -r requirements.txt
python code/graph_portfolio.py --epochs 150 --budget 2700
jupyter notebook reports/Graph_Transformer.ipynb
```

详细训练方法与环境安装见 GRAPH_README.md。模型为四层、四头图注意力网络，隐藏维度 64，边特征包含短期相关性、长期相关性和同行业关系。

## 结构

- code 保存训练、标签生成和精确搜索代码，graph_portfolio.py 为运行入口。
- reports 保存 Notebook、验证指标、SNA 第五席选择图和搜索轨迹。
- data 保存截至 2026 年 11 月 5 日的离线行情和股票信息。
- models 保存已训练权重与归一化参数。

原始风险规则通过 20 股候选池、逆波动配权、单股 30% 上限和行业限制定义搜索目标。网络预测每个候选加入当前持仓后，补足五股所能达到的最低年化波动率。标签由历史窗口的精确枚举产生，验证按日期划分。精确搜索使用网络评分安排探索顺序，并以保守的特征值下界验证最优性。

股票池、成交额和拆股筛选使用归档元数据，历史窗口重建风险排名。验证指标衡量对该风险公式的学习能力。决策日最优组合为 L、SNA、FE、FRT、LIN，结果以程序实际运行的 reports/graph_transformer 为准。

数据来自原项目归档的 Yahoo Finance Chart 普通 Close，包含 2025 年 9 月 2 日至 2026 年 11 月 5 日的 298 个交易日。早期小网络与梯度提升树文件作为既有项目记录保留，本实验运行入口使用图 Transformer。

## 文件完整性核验

在仓库根目录运行以下命令，核对归档 SHA-256、模型加载、PNG 解码及搜索轨迹与指标的一致性。

    python code/verify_artifacts.py

归档检查值保存在 artifact_checksums.sha256。该文件与模型和结果图属于同一批实验产物，重新训练后须同步更新检查值。
