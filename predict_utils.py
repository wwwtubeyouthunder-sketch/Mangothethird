"""Helpers shared by the Streamlit app (kept free of Streamlit code so they can be tested)."""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

FEATURES = ["company", "fuel", "horsepower", "top_speed_kmh", "accel_0_100_s", "seats", "engine_cc", "battery_kwh"]


def build_row(spec):
    """spec: dict of the 8 features. Missing/None values become NaN (the pipeline imputes them)."""
    return pd.DataFrame([{k: (np.nan if spec.get(k) is None else spec.get(k)) for k in FEATURES}])


def predict_price(model, spec):
    return float(np.expm1(model.predict(build_row(spec))[0]))


def hp_curve(model, spec, hp_min=40, hp_max=750, n=60):
    """Predicted price as horsepower varies, holding every other input fixed.
    Capped at 750 hp: above that the data is sparse and tree models just go flat."""
    hps = np.linspace(hp_min, hp_max, n)
    rows = pd.concat([build_row({**spec, "horsepower": h}) for h in hps], ignore_index=True)
    return hps, np.expm1(model.predict(rows))


def _dollars(x, _pos):
    if x >= 1e6:
        return f"${x/1e6:g}M"
    if x >= 1e3:
        return f"${x/1e3:g}K"
    return f"${x:g}"


def price_vs_hp_figure(model, data, spec, price, label="Your car"):
    """Scatter of the dataset + model curve + the user's car."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(data["horsepower"], data["price"], s=10, alpha=0.25, color="#8899aa", label="Cars in dataset")
    hps, preds = hp_curve(model, spec)
    ax.plot(hps, preds, color="#1f77b4", lw=2, label=f"Model: {label}, other specs fixed")
    ax.scatter([spec["horsepower"]], [price], s=90, color="#d62728", zorder=5, label=f"{label}: ${price:,.0f}")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.set_xlabel("Horsepower")
    ax.set_ylabel("Price (log scale)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def compare_figure(model, data, spec_a, price_a, spec_b, price_b):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(data["horsepower"], data["price"], s=10, alpha=0.2, color="#8899aa")
    for spec, price, color, name in [(spec_a, price_a, "#1f77b4", "Car A"), (spec_b, price_b, "#ff7f0e", "Car B")]:
        hps, preds = hp_curve(model, spec)
        ax.plot(hps, preds, color=color, lw=2, alpha=0.8)
        ax.scatter([spec["horsepower"]], [price], s=90, color=color, edgecolor="black", zorder=5, label=f"{name}: ${price:,.0f}")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.set_xlabel("Horsepower")
    ax.set_ylabel("Price (log scale)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig
