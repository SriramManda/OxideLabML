"""Self contained interactive HTML digital twin and optional Streamlit dashboard helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def export_interactive_digital_twin_html(
    out_path: Path,
    summary_metrics: Dict[str, object],
    next_batch_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> Path:
    """Create a zero dependency standalone HTML explorer backed by fitted response statistics."""
    top_rows = next_batch_df[
        [
            "dopant_element",
            "dopant_at_pct",
            "biopolymer_type",
            "biopolymer_wt_pct",
            "calcination_temp_c",
            "ramp_rate_c_min",
            "dwell_time_min",
            "pred_performance_mean",
            "pred_performance_std",
            "estimated_kwh_per_kg",
            "energy_savings_vs_mean_pct",
        ]
    ].head(5)

    table_rows_html = ""
    for _, r in top_rows.iterrows():
        table_rows_html += (
            "<tr>"
            f"<td>{r['dopant_element']} ({r['dopant_at_pct']:.2f}%)</td>"
            f"<td>{r['biopolymer_type']} ({r['biopolymer_wt_pct']:.1f}%)</td>"
            f"<td>{r['calcination_temp_c']:.0f} °C</td>"
            f"<td>{r['ramp_rate_c_min']:.1f} °C/min</td>"
            f"<td>{r['dwell_time_min']:.0f} min</td>"
            f"<td><b>{r['pred_performance_mean']:.3f}</b> ± {r['pred_performance_std']:.3f}</td>"
            f"<td>{r['estimated_kwh_per_kg']:.1f} kWh/kg ({r['energy_savings_vs_mean_pct']:+.1f}%)</td>"
            "</tr>"
        )

    ablation_rows_html = ""
    for _, r in ablation_df.head(8).iterrows():
        ablation_rows_html += (
            "<tr>"
            f"<td>{str(r['regime']).replace('_', ' ')}</td>"
            f"<td>{r['model']}</td>"
            f"<td>{r['rmse']:.4f}</td>"
            f"<td>{r['mae']:.4f}</td>"
            f"<td>{r['r2']:.4f}</td>"
            "</tr>"
        )

    metrics_json = json.dumps(summary_metrics, indent=2)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OxideLabML Process Digital Twin</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; background: #f4f7fb; color: #162436; }}
    header {{ background: linear-gradient(120deg, #1b365d, #007777); color: #fff; padding: 28px 36px; }}
    header h1 {{ margin: 0 0 6px 0; font-size: 26px; }}
    header p {{ margin: 0; opacity: 0.92; }}
    .wrap {{ max-width: 1120px; margin: 24px auto; padding: 0 20px 40px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #fff; border: 1px solid #d9e2ec; border-radius: 10px; padding: 18px 20px; box-shadow: 0 2px 6px rgba(16, 42, 67, 0.05); }}
    .kpi {{ font-size: 28px; font-weight: 700; color: #007777; margin: 6px 0; }}
    .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: #4e5d6c; }}
    h2 {{ color: #1b365d; margin-top: 0; font-size: 19px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #eef3f9; color: #1b365d; font-weight: 600; }}
    .sliders {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 16px; }}
    .slider label {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; font-weight: 600; }}
    input[type=range] {{ width: 100%; accent-color: #007777; }}
    .simout {{ background: #eef7f7; border-left: 4px solid #007777; padding: 14px 18px; border-radius: 6px; display: flex; flex-wrap: wrap; gap: 24px; }}
    .note {{ font-size: 12px; color: #52606d; margin-top: 10px; }}
  </style>
</head>
<body>
  <header>
    <h1>OxideLabML Process Digital Twin</h1>
    <p>Physics informed semiconductor phase transformation, characterization metrology, and Bayesian Optimization explorer</p>
  </header>
  <div class="wrap">
    <div class="grid">
      <div class="card"><div class="label">GPR OOF R2</div><div class="kpi">{summary_metrics.get('gpr_r2', 0):.3f}</div><div>95% interval coverage: {float(summary_metrics.get('gpr_picp_95', 0)) * 100:.1f}%</div></div>
      <div class="card"><div class="label">TGA Kissinger Ea</div><div class="kpi">{summary_metrics.get('kissinger_ea_kj_mol', 0):.1f}</div><div>kJ/mol (R2 = {summary_metrics.get('kissinger_r2', 0):.4f})</div></div>
      <div class="card"><div class="label">XRD Rutile Phase</div><div class="kpi">{float(summary_metrics.get('xrd_rutile_fraction', 0)) * 100:.1f}%</div><div>Williamson Hall D = {summary_metrics.get('xrd_wh_size_nm', 0):.1f} nm</div></div>
      <div class="card"><div class="label">BO Hypervolume Gain</div><div class="kpi">+{summary_metrics.get('bo_hv_gain_pct', 0):.1f}%</div><div>Versus strongest baseline</div></div>
    </div>

    <div class="card" style="margin-bottom:24px;">
      <h2>Interactive Thermal Budget and Phase Estimator</h2>
      <div class="sliders">
        <div class="slider">
          <label><span>Calcination Temp</span><span id="tv">520 °C</span></label>
          <input id="temp" type="range" min="380" max="760" step="5" value="520" />
        </div>
        <div class="slider">
          <label><span>Ramp Rate</span><span id="rv">8.0 °C/min</span></label>
          <input id="ramp" type="range" min="2" max="15" step="0.5" value="8" />
        </div>
        <div class="slider">
          <label><span>Dwell Time</span><span id="dv">90 min</span></label>
          <input id="dwell" type="range" min="30" max="240" step="5" value="90" />
        </div>
        <div class="slider">
          <label><span>Biopolymer Loading</span><span id="bv">5.0 wt%</span></label>
          <input id="bio" type="range" min="0" max="12" step="0.5" value="5" />
        </div>
      </div>
      <div class="simout">
        <div><strong>Est. Rutile Fraction:</strong> <span id="outR">0%</span></div>
        <div><strong>Est. Grain Size:</strong> <span id="outG">0 nm</span></div>
        <div><strong>Est. Furnace Energy:</strong> <span id="outE">0 kWh/kg</span></div>
        <div><strong>Total Cycle Time:</strong> <span id="outC">0 min</span></div>
      </div>
      <div class="note">Interactive estimator mirrors the JMAK transformation, grain growth pinning, and thermal budget equations bundled with synthetic mechanistic benchmark data.</div>
    </div>

    <div class="card" style="margin-bottom:24px;">
      <h2>Recommended Next Batch Semiconductor Recipes</h2>
      <table>
        <thead><tr><th>Dopant</th><th>Biopolymer</th><th>Temp</th><th>Ramp</th><th>Dwell</th><th>Pred Score</th><th>Energy</th></tr></thead>
        <tbody>{table_rows_html}</tbody>
      </table>
    </div>

    <div class="card" style="margin-bottom:24px;">
      <h2>Top Model Ablation Leaderboard</h2>
      <table>
        <thead><tr><th>Feature Regime</th><th>Model</th><th>RMSE</th><th>MAE</th><th>R2</th></tr></thead>
        <tbody>{ablation_rows_html}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Machine Readable Run Summary</h2>
      <pre style="overflow:auto; background:#f8fafc; padding:12px; border-radius:6px; font-size:12px;">{metrics_json}</pre>
    </div>
  </div>
  <script>
    function updateSim() {{
      const T = parseFloat(document.getElementById('temp').value);
      const R = parseFloat(document.getElementById('ramp').value);
      const D = parseFloat(document.getElementById('dwell').value);
      const B = parseFloat(document.getElementById('bio').value);
      document.getElementById('tv').textContent = T.toFixed(0) + ' °C';
      document.getElementById('rv').textContent = R.toFixed(1) + ' °C/min';
      document.getElementById('dv').textContent = D.toFixed(0) + ' min';
      document.getElementById('bv').textContent = B.toFixed(1) + ' wt%';
      const tk = T + 273.15;
      const eqT = D + 35.0 / Math.max(R, 1.0);
      const ea = (235.0 + 3.0 * (B / 10.0)) * 1000.0;
      const k = 2.4e13 * Math.exp(-ea / (8.31446 * tk));
      const rut = 1.0 - Math.exp(-Math.pow(k * eqT, 1.85));
      const pin = 1.0 + 0.65 * (B / 10.0);
      const d3 = Math.pow(6.8, 3) + (1.35e11 / pin) * eqT * Math.exp(-118000.0 / (8.31446 * tk));
      const g = Math.pow(d3, 1.0 / 3.0);
      const rampT = Math.max(T - 25.0, 0) / Math.max(R, 0.1);
      const duty = Math.min(0.95, Math.max(0.15, (T - 25.0) / 1000.0));
      const kwh = (2.4 * duty * (rampT + 0.55 * D) / 60.0) / 0.05;
      document.getElementById('outR').textContent = (rut * 100).toFixed(1) + '%';
      document.getElementById('outG').textContent = g.toFixed(1) + ' nm';
      document.getElementById('outE').textContent = kwh.toFixed(1) + ' kWh/kg';
      document.getElementById('outC').textContent = (rampT + D).toFixed(0) + ' min';
    }}
    ['temp', 'ramp', 'dwell', 'bio'].forEach(id => document.getElementById(id).addEventListener('input', updateSim));
    updateSim();
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
