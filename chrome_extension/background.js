// Yerel sunucuyla konuşan tek yer. Anahtar burada kalır, sayfaya hiç verilmez.
const SERVER = "http://127.0.0.1:5000";
const ROUTES = {
    status: ["GET", "/api/status"],
    last_price: ["GET", "/api/last_price"],
    pending_orders: ["GET", "/api/pending_orders"],
    update: ["POST", "/api/update"],
    update_order_status: ["POST", "/api/update_order_status"]
};

async function call(route, data) {
    const [method, path] = ROUTES[route];
    const { token = "" } = await chrome.storage.local.get("token");
    const options = { method, headers: { "X-Token": token } };
    if (method === "POST") {
        options.headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(data);
    }
    const res = await fetch(SERVER + path, options);
    return { ok: res.ok, code: res.status, body: await res.json() };
}

chrome.runtime.onMessage.addListener((req, sender, sendResponse) => {
    if (sender.id !== chrome.runtime.id || !Object.hasOwn(ROUTES, req.route)) return;
    call(req.route, req.data).then(sendResponse).catch(() => sendResponse({ ok: false, code: 0 }));
    return true; // yanıt eşzamansız gelecek
});
