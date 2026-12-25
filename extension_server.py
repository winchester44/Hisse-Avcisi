"""Chrome eklentisi için yerel köprü: fiyat alır, emir taslağı kuyruğunu tutar.

Güvenlik kuralları (gerçek hesaba bağlı bir tarayıcıyla konuştuğu için gevşetilmemeli):
- /api/status dışındaki her istek X-Token başlığı ister. Anahtar ilk çalıştırmada üretilir,
  .extension_token dosyasında durur ve eklenti penceresine bir kez elle girilir.
- Web sayfalarından gelen istekler (http/https Origin) ve yabancı Host başlıkları reddedilir.
- Emirler doğrulanır ve 10 dakika sonra zaman aşımına uğrar.
- Eklenti formu yalnızca doldurur; "Emir ver" düğmesine her zaman kullanıcı basar.
"""
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid

from flask import Flask, jsonify, request

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "extension_data.json")
ORDERS_FILE = os.path.join(BASE, "pending_orders.json")
TOKEN_FILE = os.path.join(BASE, ".extension_token")
ORDER_TTL = 600  # saniye
MAX_QUANTITY = 100_000
STATUSES = {"prepared", "failed", "cancelled"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
_lock = threading.Lock()


def load_token() -> str:
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as f:
            token = f.read().strip()
        if len(token) >= 32:
            return token
    token = secrets.token_urlsafe(32)
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(token)
    return token


def _write(path, data):
    """Yarım dosya kalmasın diye önce geçici dosyaya yazar."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    os.replace(tmp, path)


def load_orders() -> list:
    """Emir listesi. Dosya bozuksa hata verir; boş saymak eski emirlerin üstüne yazdırırdı."""
    if not os.path.exists(ORDERS_FILE):
        return []
    with open(ORDERS_FILE, encoding="utf-8") as f:
        return json.load(f)


def _error(message, code):
    return jsonify({"status": "error", "message": message}), code


@app.before_request
def guard():
    if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
        return _error("Geçersiz sunucu adı", 403)
    origin = request.headers.get("Origin", "")
    if origin and not origin.startswith("chrome-extension://"):
        return _error("Web sayfalarından istek kabul edilmez", 403)
    if request.path != "/api/status" and not hmac.compare_digest(
            request.headers.get("X-Token", "").encode(), load_token().encode()):
        return _error("Anahtar yok ya da yanlış", 401)


@app.errorhandler(Exception)
def on_error(exc):
    code = getattr(exc, "code", 500)
    return _error(getattr(exc, "description", None) or f"Sunucu hatası: {type(exc).__name__}", code)


@app.get("/api/status")
def get_status():
    return jsonify({"status": "active"})


@app.get("/api/last_price")
def last_price():
    if not os.path.exists(DATA_FILE):
        return jsonify({"data": None})
    with open(DATA_FILE, encoding="utf-8") as f:
        return jsonify({"data": json.load(f)})


@app.post("/api/update")
def update_data():
    data = request.get_json()
    if not isinstance(data, dict) or not data.get("ticker"):
        return _error("Boş veri gönderildi", 400)
    with _lock:
        _write(DATA_FILE, data)
    return jsonify({"status": "success"})


@app.post("/api/send_order")
def send_order():
    """Kuyruğa emir taslağı ekler: ticker, action (BUY/SELL), quantity, isteğe bağlı price."""
    order = request.get_json()
    if not isinstance(order, dict):
        return _error("Geçersiz istek", 400)
    ticker = str(order.get("ticker", "")).upper().removesuffix(".IS")
    action = str(order.get("action", "")).upper()
    quantity, price = order.get("quantity"), order.get("price")
    if not re.fullmatch(r"[A-Z0-9]{1,8}", ticker):
        return _error("Geçersiz hisse kodu", 400)
    if action not in ("BUY", "SELL"):
        return _error("action BUY ya da SELL olmalı", 400)
    if type(quantity) is not int or not 1 <= quantity <= MAX_QUANTITY:
        return _error(f"quantity 1 ile {MAX_QUANTITY} arasında tam sayı olmalı", 400)
    if price is not None and (type(price) not in (int, float) or not 0 < price < 1e7):
        return _error("price pozitif sayı olmalı", 400)
    with _lock:
        orders = load_orders()
        if any(_is_live(o) and (o["ticker"], o["action"]) == (ticker, action) for o in orders):
            return _error("Bu hisse için aynı yönde bekleyen bir emir zaten var", 409)
        new = {"id": uuid.uuid4().hex, "ticker": ticker, "action": action, "quantity": quantity,
               "price": price, "status": "pending", "created": time.time()}
        _write(ORDERS_FILE, orders + [new])
    return jsonify({"status": "success", "order": new})


def _is_live(order) -> bool:
    age = time.time() - order.get("created", 0)
    return order.get("status") == "pending" and 0 <= age <= ORDER_TTL


@app.get("/api/pending_orders")
def get_pending_orders():
    with _lock:
        return jsonify([o for o in load_orders() if _is_live(o)])


@app.post("/api/update_order_status")
def update_order_status():
    data = request.get_json()
    if not isinstance(data, dict) or data.get("status") not in STATUSES:
        return _error("Geçersiz durum", 400)
    with _lock:
        orders = load_orders()
        for o in orders:
            if o["id"] == data.get("id"):
                if not _is_live(o):
                    return _error("Emir artık beklemede değil", 409)
                o["status"] = data["status"]
                _write(ORDERS_FILE, orders)
                return jsonify({"status": "success"})
    return _error("Emir bulunamadı", 404)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_token()
    print("Eklenti köprüsü: http://127.0.0.1:5000")
    print(f"Eklenti penceresine girilecek anahtar şu dosyada: {TOKEN_FILE}")
    app.run(host="127.0.0.1", port=5000, debug=False)
