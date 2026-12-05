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
- models orch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python code/graph_portfolio.py --epochs 150 --budget 2700
jupyter notebook reports/Erds. Results include the actual elapsed time.

The network has four graph-attention blocks, four heads, hidden width 64 and feed-forward width 128. Edge features modify attention scores. Portfolio pooling conditions each candidate on held positions. Huber loss fits annualized portfolio volatility in percentage points. AdamW, chronological validation, seed 42 and 20-epoch patienceth 30% diagonal shrinkage. Dates rebuild risk-based candidates while membership, turnover and split filters use archived metadata. Overlapping historical windows provide conditional risk-formuzed five-stock weights have squared norm at least one fifth. This conservative bound may leave every feasible combination to evaluate. Search results report this behavior explicitly.

Outpuuted solution. The checkpoint contains the state dictionary and training-only normalization statistics.

On this Anaconda host, training uses ../.venv-graph/Scripts/python.exe from the repository root. The project virtual environment supplies NumPy 1.26.4 from pip to avoid duplicate Intel OpenMP runtimes. PyTorch 2.5.1+cu121 uses the RTX 4070 Ti SUPER.
