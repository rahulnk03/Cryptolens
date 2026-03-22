"""
crypto_predictor/app.py  —  Live Edition
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import os, urllib.request, json
from datetime import datetime, timedelta
import model as m

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "static"))
CORS(app)

_state = {"model": None, "scaler": None, "df": None, "trained": False, "ticker": None}

COINGECKO_IDS = {
    "BTC-USD": "bitcoin", "ETH-USD": "ethereum", "SOL-USD": "solana",
    "BNB-USD": "binancecoin", "XRP-USD": "ripple", "ADA-USD": "cardano",
}

def safe_start(start_str):
    """
    Ensure start date is never less than 365 days before yesterday.
    End date is always yesterday (yfinance has a 1-day delay).
    """
    yesterday = datetime.utcnow().date() - timedelta(days=1)
    min_start = yesterday - timedelta(days=365 * 4)   # 4 years max lookback

    try:
        start_dt = datetime.strptime(start_str, "%Y-%m-%d").date()
    except Exception:
        start_dt = min_start

    # If start is too recent (within 180 days of yesterday), force 2 years back
    if (yesterday - start_dt).days < 180:
        start_dt = yesterday - timedelta(days=365 * 2)

    # Never go further back than 4 years
    if start_dt < min_start:
        start_dt = min_start

    return str(start_dt), str(yesterday)


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/live")
def api_live():
    ticker  = request.args.get("ticker", "BTC-USD")
    coin_id = COINGECKO_IDS.get(ticker, "bitcoin")
    try:
        url = (f"https://api.coingecko.com/api/v3/simple/price"
               f"?ids={coin_id}&vs_currencies=usd"
               f"&include_24hr_change=true&include_24hr_vol=true&include_market_cap=true")
        req = urllib.request.Request(url, headers={"User-Agent": "CryptoLens/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
        coin = data[coin_id]
        return jsonify({
            "ok": True, "ticker": ticker,
            "price":      round(coin["usd"], 2),
            "change_24h": round(coin.get("usd_24h_change", 0), 2),
            "volume_24h": round(coin.get("usd_24h_vol", 0), 2),
            "market_cap": round(coin.get("usd_market_cap", 0), 2),
            "timestamp":  datetime.utcnow().strftime("%H:%M:%S UTC"),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/history")
def api_history():
    ticker    = request.args.get("ticker", "BTC-USD")
    raw_start = request.args.get("start", "2022-01-01")
    start, end = safe_start(raw_start)   # always yields a safe range

    try:
        df = m.fetch_data(ticker, start, end)
        _state.update(df=df, ticker=ticker, trained=False)
        prices = [{"date": d.strftime("%Y-%m-%d"), "price": round(float(p), 2)}
                  for d, p in zip(df.index, df["Close"])]
        return jsonify({"ok": True, "ticker": ticker,
                        "prices": prices, "start": start, "end": end})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/train", methods=["POST"])
def api_train():
    if _state["df"] is None:
        return jsonify({"ok": False, "error": "Fetch data first."}), 400
    body     = request.get_json(silent=True) or {}
    lookback = int(body.get("lookback", m.LOOKBACK))
    epochs   = int(body.get("epochs",   m.EPOCHS))
    try:
        df = _state["df"]
        X_train, X_test, y_train, y_test, scaler, split = m.preprocess(df, lookback)
        model = m.build_model(lookback)
        m.train(model, X_train, y_train, epochs=epochs)
        actual, predicted, metrics = m.evaluate(model, X_test, y_test, scaler)
        _state.update(model=model, scaler=scaler, trained=True)
        test_start = split + lookback
        test_dates = df.index[test_start:test_start + len(actual)]
        chart = [{"date": d.strftime("%Y-%m-%d"),
                  "actual": round(float(a), 2), "predicted": round(float(p), 2)}
                 for d, a, p in zip(test_dates, actual, predicted)]
        return jsonify({"ok": True, "metrics": metrics, "chart": chart})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/forecast")
def api_forecast():
    if not _state["trained"]:
        return jsonify({"ok": False, "error": "Train the model first."}), 400
    days = int(request.args.get("days", m.FORECAST_DAYS))
    try:
        future = m.forecast(_state["model"], _state["df"], _state["scaler"], days)
        return jsonify({"ok": True, "forecast": future})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/status")
def api_status():
    return jsonify({"ok": True, "trained": _state["trained"],
                    "ticker": _state["ticker"],
                    "rows": len(_state["df"]) if _state["df"] is not None else 0})


if __name__ == "__main__":
    os.makedirs(app.static_folder, exist_ok=True)
    print("\n  Crypto Predictor API  (Live Edition)")
    print("  ──────────────────────────────────────")
    print("  Running at  →  http://127.0.0.1:5000")
    print("  Live prices →  CoinGecko (every 30s)")
    print("  Press CTRL+C to stop\n")
    app.run(debug=True, port=5000)
