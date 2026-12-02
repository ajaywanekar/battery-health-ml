"""Build results/dashboard.html: one self-contained page with health trends, predictions and RUL."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EOL = 70
COLORS = {"XGBoost": "#d62728", "Random Forest": "#2ca02c", "Linear Regression": "#9467bd", "Gaussian Process": "#1f77b4"}


def battery_figure(p, b, rul):
    g = p[p.battery == b]
    gp = g[g.model == "Gaussian Process"].sort_values("cycle")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(gp.cycle) + list(gp.cycle[::-1]),
                             y=list(100 * (gp.soh_pred + 1.96 * gp.soh_std)) + list(100 * (gp.soh_pred - 1.96 * gp.soh_std))[::-1],
                             fill="toself", fillcolor="rgba(31,119,180,0.12)", line=dict(width=0),
                             name="Gaussian Process 95% band", hoverinfo="skip"))
    t = g[g.model == "XGBoost"].sort_values("cycle")
    fig.add_trace(go.Scatter(x=t.cycle, y=100 * t.soh_true, mode="lines", name="Measured SOH",
                             line=dict(color="black", width=3)))
    for m, c in COLORS.items():
        s = g[g.model == m].sort_values("cycle")
        fig.add_trace(go.Scatter(x=s.cycle, y=100 * s.soh_pred, mode="lines", name=m,
                                 line=dict(color=c, width=1.5, dash="dot"), visible=True if m == "XGBoost" else "legendonly"))
    fig.add_hline(y=EOL, line=dict(color="#e67e22", dash="dash"), annotation_text="End of life (70%)")
    r = rul[(rul.battery == b) & rul.predict_at_cycle.notna()]
    for _, row in r.iterrows():
        fig.add_vline(x=row.predict_at_cycle, line=dict(color="#888", dash="dot", width=1),
                      annotation_text=f"RUL pred {row.pred_rul:.0f} / true {row.true_rul:.0f}", annotation_position="top left",
                      annotation_font_size=10)
    fig.update_layout(title=f"{b}: State of Health over cycles (tested as an unseen battery)", template="plotly_white",
                      xaxis_title="Discharge cycle", yaxis_title="State of Health (%)", height=430, yaxis_range=[40, 115],
                      margin=dict(l=50, r=20, t=50, b=40), legend=dict(orientation="h", y=-0.2))
    return fig.to_html(full_html=False, include_plotlyjs=False)


def main():
    p = pd.read_csv(RES / "predictions.csv")
    summary = pd.read_csv(RES / "metrics_summary.csv")
    per = pd.read_csv(RES / "metrics_by_battery.csv").pivot(index="model", columns="test_battery", values="rmse_pct").round(2)
    rul = pd.read_csv(RES / "rul.csv")
    rul["predict_at_cycle"] = pd.to_numeric(rul.predict_at_cycle, errors="coerce")
    figs = "".join(battery_figure(p, b, rul) for b in sorted(p.battery.unique()))
    err = pd.to_numeric(rul.rul_error_cycles, errors="coerce").abs().mean()
    best = summary.iloc[0]
    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Battery Health Dashboard</title><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#222;background:#fff}}
h1{{margin-bottom:4px}} .kpis{{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}}
.k{{border:1px solid #ddd;border-radius:10px;padding:12px 16px;min-width:180px}} .k b{{font-size:1.6em;display:block}}
table{{border-collapse:collapse;margin:8px 0 24px;font-size:14px}} td,th{{border:1px solid #ddd;padding:6px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}} .note{{color:#555;font-size:14px}}</style></head><body>
<h1>Lithium-Ion Battery Health Dashboard</h1>
<p class="note">NASA Ames battery ageing data (18650 cells B0005, B0006, B0007, B0018, 24&nbsp;°C). Every prediction below is for a battery
the model never saw in training (leave-one-battery-out).</p>
<div class="kpis"><div class="k"><b>{best.rmse_pct:.1f} pts</b>SOH error (RMSE), best model: {best.model}</div>
<div class="k"><b>{best.r2:.2f}</b>R² on unseen batteries</div><div class="k"><b>{err:.0f} cycles</b>mean RUL error (at 50% and 75% of life)</div>
<div class="k"><b>636</b>discharge cycles, 4 cells</div></div>
<h2>Model comparison (SOH error, percentage points)</h2>{summary.round(3).to_html(index=False)}
<h3>Error per test battery (RMSE)</h3>{per.to_html()}
<h2>Health trend per battery</h2><p class="note">Black: measured. Dotted: predicted (click legend items to show other models).
Shaded: calibrated Gaussian Process 95% band, which is wide because only four cells are available to learn from.</p>{figs}
<h2>Remaining Useful Life</h2>{rul.to_html(index=False, na_rep="")}
<p class="note">Code and method: github.com/ajaywanekar/battery-health-ml</p></body></html>"""
    (RES / "dashboard.html").write_text(html, encoding="utf-8")
    print("wrote", RES / "dashboard.html")


if __name__ == "__main__":
    main()
