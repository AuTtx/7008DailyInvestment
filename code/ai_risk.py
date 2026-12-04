"""Independent historical selection followed by one gradient-boosted risk model."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance
import daily_experiment as lab


def run():
    data = Path(__file__).resolve().parent.parent / 'data'
    prices, meta = lab.read_history(data)
    returns, candidates, _, _ = lab.screen(prices, meta)
    weights = lab.reproduce(returns, candidates, data)
    # Each feature row uses prices through t, its label uses return t+1.
    rows = []
    for symbol in sorted(candidates.index):
        price = prices[symbol]
        r = price.pct_change(fill_method=None)
        frame = pd.DataFrame(index=price.index)
        for window in (5, 20, 60):
            frame[f'vol{window}'] = r.rolling(window).std()
            frame[f'down{window}'] = r.clip(upper=0).pow(2).rolling(window).mean().pow(.5)
            frame[f'trend{window}'] = price / price.rolling(window).mean() - 1
        frame['target'] = r.shift(-1).pow(2) * 10000
        frame['symbol'] = symbol
        rows.append(frame)
    samples = pd.concat(rows).rename_axis('date').reset_index()
    features = [c for c in samples if c not in ('date', 'symbol', 'target')]
    labelled = samples.dropna()
    dates = sorted(labelled.date.unique())
    train = labelled[labelled.date < dates[-40]]
    test = labelled[labelled.date >= dates[-40]]
    model = HistGradientBoostingRegressor(loss='poisson', learning_rate=.05,
        max_iter=200, max_leaf_nodes=15, min_samples_leaf=100,
        l2_regularization=1, early_stopping=False, random_state=42)
    model.fit(train[features], train.target)
    score = mean_poisson_deviance(test.target, model.predict(test[features]))
    model.fit(labelled[features], labelled.target)
    latest = samples[samples.date == lab.CUTOFF].set_index('symbol').loc[weights.index]
    sd = np.sqrt(model.predict(latest[features]) / 10000)
    correlation = returns[weights.index].tail(60).corr().to_numpy()
    covariance = correlation * np.outer(sd, sd)
    w = weights.to_numpy()
    evidence = pd.DataFrame({'weight':weights, 'predicted_annual_vol':sd*np.sqrt(252),
        'ai_variance_share':w*(covariance@w)/(w@covariance@w)})
    out = data.parent / 'reports' / 'results'
    out.mkdir(exist_ok=True)
    evidence.to_csv(out/'five_stock_risk.csv')
    pd.DataFrame([{'test_days':40,'test_poisson_deviance':score}]).to_csv(out/'validation.csv',index=False)
    # Selection must survive a reordered input and does not read archived holdings.
    shuffled = returns.sample(frac=1, axis=1, random_state=9)
    repeat = lab.reproduce(shuffled, candidates.sample(frac=1, random_state=9), data)
    pd.testing.assert_series_equal(weights, repeat)
    print(evidence.to_string())
    print('Held-out Poisson deviance:',score)
    return evidence


if __name__ == '__main__':
    run()
