import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Chrome eklentisinden gelen istekleri kabul etmek için CORS aktif

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extension_data.json")
ORDERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pending_orders.json")

# Bekleyen emirleri dosyaya yazma/okuma yardımcı fonksiyonları
def load_orders():
    if os.path.exists(ORDERS_FILE):
        try:
            with open(ORDERS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return []
    return []

def save_orders(orders):
    with open(ORDERS_FILE, "w", encoding="utf-8") as f:
        json.dump(orders, f, ensure_ascii=False, indent=4)

@app.route('/api/update', methods=['POST'])
def update_data():
    try:
        data = request.json
        if not data:
            return jsonify({"status": "error", "message": "Boş veri gönderildi"}), 400
        
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
            
        print(f"[*] Eklentiden yeni veri alındı: {data.get('ticker')} - Fiyat: {data.get('price')}")
        return jsonify({"status": "success", "message": "Veri başarıyla güncellendi"}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/status', methods=['GET'])
def get_status():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return jsonify({"status": "active", "data": data})
        except:
            pass
    return jsonify({"status": "active", "message": "Sunucu hazır, veri bekleniyor"})

# ── EMİR YÖNETİM ENDPOINT'LERİ (RPA İÇİN) ─────────────────────────────────────

@app.route('/api/send_order', methods=['POST'])
def send_order():
    """Yapay Zeka veya Streamlit üzerinden eklentiye emir göndermek için kullanılır"""
    try:
        order = request.json
        if not order or 'ticker' not in order or 'action' not in order:
            return jsonify({"status": "error", "message": "Eksik parametreler (ticker, action gereklidir)"}), 400
            
        orders = load_orders()
        new_order = {
            "id": len(orders) + 1,
            "ticker": order['ticker'].replace(".IS", ""), # Midas için .IS takısını kaldırıyoruz
            "action": order['action'].upper(),           # "BUY" veya "SELL"
            "quantity": order.get('quantity', 1),        # Varsayılan 1 adet
            "price": order.get('price', None),           # Opsiyonel limit fiyat
            "status": "pending",
            "timestamp": order.get('timestamp', "")
        }
        orders.append(new_order)
        save_orders(orders)
        
        print(f"[+] Eklentiye yeni emir eklendi: {new_order['action']} {new_order['ticker']} - Adet: {new_order['quantity']}")
        return jsonify({"status": "success", "order": new_order}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/pending_orders', methods=['GET'])
def get_pending_orders():
    """Chrome eklentisi periyodik olarak bu endpoint'i sorgulayarak yeni emir var mı bakar"""
    orders = load_orders()
    pending = [o for o in orders if o['status'] == 'pending']
    return jsonify(pending)

@app.route('/api/update_order_status', methods=['POST'])
def update_order_status():
    """Chrome eklentisi emri tamamladığında durumu günceller"""
    try:
        data = request.json
        order_id = data.get('id')
        new_status = data.get('status') # "executed", "failed", "cancelled"
        
        orders = load_orders()
        updated = False
        for o in orders:
            if o['id'] == order_id:
                o['status'] = new_status
                updated = True
                break
                
        if updated:
            save_orders(orders)
            print(f"[Order #{order_id}] Durum güncellendi: {new_status}")
            return jsonify({"status": "success", "message": f"Order #{order_id} güncellendi."}), 200
        return jsonify({"status": "error", "message": "Emir bulunamadı"}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    print("[+] Chrome Eklenti Dinleyici & Emir Sunucusu başlatılıyor...")
    print("[+] API URL: http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)
