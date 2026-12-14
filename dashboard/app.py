"""
CFSS Web Dashboard — Flask Backend
====================================

REST API serving the CFSS pipeline results for the web dashboard.
Endpoints:
  POST /api/analyze  — Upload CSV, run pipeline, return results
  GET  /api/demo     — Run demo on synthetic data
  GET  /             — Serve the dashboard UI
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import io
import traceback

import numpy as np
import pandas as pd
import networkx as nx
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

from cfss import CausalFeatureSelector

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)


def dag_to_json(dag: nx.DiGraph, selected_features=None, target="target"):
    """Convert DAG to D3.js-friendly JSON format."""
    nodes = []
    for node in dag.nodes():
        node_type = "target" if node == target else \
                    "selected" if selected_features and node in selected_features else \
                    "feature"
        nodes.append({"id": node, "type": node_type})

    links = [{"source": u, "target": v} for u, v in dag.edges()]
    return {"nodes": nodes, "links": links}


def ranking_to_json(ranking):
    """Convert RankingResult to JSON-serializable dict."""
    return {
        "selected": [
            {
                "feature": e.feature, "effect": round(e.effect_size, 4),
                "ci_lower": round(e.ci_lower, 4), "ci_upper": round(e.ci_upper, 4),
                "strategy": e.strategy_used, "p_value": round(e.p_value, 4),
                "significant": e.significant,
            }
            for e in ranking.rankings
        ],
        "rejected": [
            {
                "feature": e.feature, "effect": round(e.effect_size, 4),
                "ci_lower": round(e.ci_lower, 4), "ci_upper": round(e.ci_upper, 4),
                "strategy": e.strategy_used, "significant": e.significant,
            }
            for e in ranking.rejected_features
        ],
        "non_identifiable": [
            {"feature": r.feature, "explanation": r.explanation}
            for r in ranking.non_identifiable_features
        ],
    }


def run_cfss_pipeline(X, y):
    """Run the CFSS pipeline and return JSON-serializable results."""
    selector = CausalFeatureSelector(
        method="pc", n_bootstrap=200, cache_graph=False,
    )
    selector.fit(X, y)

    target_name = y.name if y.name else "target"
    return {
        "graph": dag_to_json(selector.causal_graph_, selector.selected_features_, target_name),
        "ranking": ranking_to_json(selector.ranking_),
        "selected_features": selector.selected_features_,
        "report": selector.get_report_text(),
        "stats": {
            "total_features": X.shape[1],
            "identifiable": sum(1 for r in selector.identifiability_.values() if r.identifiable),
            "selected": len(selector.selected_features_),
            "samples": X.shape[0],
        },
        "identifiability": {
            name: {
                "identifiable": r.identifiable, "strategy": r.strategy,
                "explanation": r.explanation,
            }
            for name, r in selector.identifiability_.items()
        },
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/demo", methods=["GET"])
def demo():
    """Run CFSS on synthetic demo data."""
    try:
        rng = np.random.RandomState(42)
        n = 1000
        Z1 = rng.normal(0, 1, n)
        Z2 = rng.normal(0, 1, n)
        X1 = 0.7 * Z1 + rng.normal(0, 0.5, n)
        X2 = rng.normal(0, 1, n)
        M = 0.6 * X2 + rng.normal(0, 0.3, n)
        Y = 0.8 * X1 + 0.5 * M + 0.4 * Z1 + 0.6 * Z2 + rng.normal(0, 0.5, n)
        X3 = 0.5 * Y + rng.normal(0, 0.3, n)
        X4 = rng.normal(0, 1, n)
        X5 = 0.8 * Z2 + rng.normal(0, 0.3, n)

        X = pd.DataFrame({
            "X1_cause": X1, "X2_cause": X2, "X3_reverse": X3,
            "X4_noise": X4, "X5_spurious": X5,
            "Z1_conf": Z1, "Z2_conf": Z2, "M_mediator": M,
        })
        y = pd.Series(Y, name="Y")

        results = run_cfss_pipeline(X, y)
        return jsonify({"status": "success", "data": results})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e),
                        "traceback": traceback.format_exc()}), 500


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Upload CSV and run CFSS pipeline."""
    try:
        if "file" not in request.files:
            return jsonify({"status": "error", "message": "No file uploaded"}), 400

        file = request.files["file"]
        target_col = request.form.get("target", None)

        df = pd.read_csv(io.StringIO(file.read().decode("utf-8")))

        if target_col and target_col in df.columns:
            y = df[target_col]
            X = df.drop(columns=[target_col])
        else:
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]
            target_col = y.name

        y.name = target_col
        results = run_cfss_pipeline(X, y)
        return jsonify({"status": "success", "data": results})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e),
                        "traceback": traceback.format_exc()}), 500


if __name__ == "__main__":
    print("\n🚀 CFSS Dashboard running at http://localhost:5000\n")
    app.run(debug=True, port=5000)
