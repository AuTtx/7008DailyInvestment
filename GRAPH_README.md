# Graph Transformer portfolio experiment

Run from the repository root with Python 3.11 and CUDA-enabled PyTorch.

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python code/graph_portfolio.py --epochs 150 --budget 2700
jupyter notebook reports/Graph_Transformer.ipynb
```

The timer starts after dependencies are installed. The budget limits data generation plus training, checked after each epoch. Search and verification run afterwards. Results include the actual elapsed time.

The network has four graph-attention blocks, four heads, hidden width 64 and feed-forward width 128. Edge features modify attention scores. Portfolio pooling conditions each candidate on held positions. Huber loss fits annualized portfolio volatility in percentage points. AdamW, chronological validation, seed 42 and 20-epoch patience select the checkpoint.

Historical labels enumerate feasible completions under the original inverse-volatility weights, 30% stock cap, maximum two stocks per sector and 60-day covariance with 30% diagonal shrinkage. Dates rebuild risk-based candidates while membership, turnover and split filters use archived metadata. Overlapping historical windows provide conditional risk-formula imitation samples.

The model prioritizes exact search. A full-covariance minimum-eigenvalue bound divided by five is a valid lower bound on portfolio variance because nonnegative normalized five-stock weights have squared norm at least one fifth. This conservative bound may leave every feasible combination to evaluate. Search results report this behavior explicitly.

Outputs are under reports/graph_transformer and models/graph_transformer.pt. The stock tickers appear in the acceptance check only after the search has finished. The SNA case is built from the computed solution. The checkpoint contains the state dictionary and training-only normalization statistics.

On this Anaconda host, training uses ../.venv-graph/Scripts/python.exe from the repository root. The project virtual environment supplies NumPy 1.26.4 from pip to avoid duplicate Intel OpenMP runtimes. PyTorch 2.5.1+cu121 uses the RTX 4070 Ti SUPER.
