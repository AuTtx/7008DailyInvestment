"""Verify the published experiment artifacts from the repository root."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent


def verify():
    checksums = ROOT / "artifact_checksums.sha256"
    for line in checksums.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        content = (ROOT / name).read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        print(f"SHA-256 OK  {name}")

    from PIL import Image
    import torch
    import numpy as np
    import pandas as pd
    import graph_portfolio as experiment

    checkpoint_path = ROOT / "models/graph_transformer.pt"
    with ZipFile(checkpoint_path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Model ZIP CRC failure: {bad_member}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = experiment.PortfolioTransformer().eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if not all(torch.isfinite(value).all() for value in checkpoint["state_dict"].values()):
        raise ValueError("Model contains non-finite weights")

    folder = ROOT / "reports/graph_transformer"
    for filename in ("fifth_seat.png", "search_trace.png", "training_curve.png"):
        with Image.open(folder / filename) as picture:
            picture.load()
            print(f"PNG decode OK  {filename} {picture.size}")

    for relative in ("README.md", "reports/graph_transformer/search_trace.csv"):
        content = (ROOT / relative).read_bytes()
        content.decode("utf8", errors="strict")
        if b"\x00" in content:
            raise ValueError(f"NUL bytes in {relative}")

    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    trace = pd.read_csv(folder / "search_trace.csv")
    selected = pd.read_csv(folder / "selected_stocks.csv")
    if not trace.evaluated.is_monotonic_increasing or not (trace.risk.diff().dropna() < 0).all():
        raise ValueError("Search trace is not a sequence of incumbent improvements")
    np.testing.assert_allclose(trace.risk.iloc[-1], metrics["exact_risk"], atol=1e-12)
    if int(trace.evaluated.iloc[-1]) != metrics["first_optimum_evaluation"]:
        raise ValueError("Search trace evaluation count differs from metrics")
    if set(trace.stocks.iloc[-1].split(",")) != set(selected.symbol):
        raise ValueError("Search trace holdings differ from selected_stocks")

    prices, metadata = experiment.lab.read_history(ROOT / "data")
    names, features, edges, *_ = experiment.graph(prices, metadata)
    features = ((features - np.array(checkpoint["center"])) /
                np.array(checkpoint["scale"])).astype("float32")
    held = np.zeros((1, len(names)), dtype="float32")
    case = pd.read_csv(folder / "fifth_seat.csv")
    fixed_holdings = set(selected.symbol) - {"SNA"}
    held[0, [names.index(symbol) for symbol in fixed_holdings]] = 1
    predictions = experiment.predict(model, features, edges.astype("float32"), held, "cpu")[0]
    indices = [names.index(symbol) for symbol in case.symbol]
    np.testing.assert_allclose(predictions[indices], case.predicted_risk, atol=1e-6, rtol=0)
    print(f"Model OK  {len(checkpoint['state_dict'])} tensors, epoch {checkpoint['epoch']}")
    print(f"Search trace OK  {len(trace)} records, final visit {trace.evaluated.iloc[-1]}")
    print("Archived CPU inference matches fifth_seat.csv within 1e-6.")
    print("All artifact checks passed.")


if __name__ == "__main__":
    verify()
