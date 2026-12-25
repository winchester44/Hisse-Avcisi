// Hisse Avcısı: Midas yardımcısı.
// Kullanıcı hisse sayfasını açar, "Formu doldur"a basar; eklenti Al/Sat ekranını açıp adedi yazar.
// "Emir ver" düğmesine ASLA basmaz: gerçek emri her zaman kullanıcı kontrol edip gönderir.

const FORM_TIMEOUT_MS = 10000;
let currentOrder = null;
let busy = false;

const sleep = ms => new Promise(r => setTimeout(r, ms));
const api = (route, data) => chrome.runtime.sendMessage({ route, data });
const visible = el => el.offsetParent !== null;
const label = el => (el.innerText || "").trim().toLocaleLowerCase("tr");

function make(tag, css, text = "") {
    const el = document.createElement(tag);
    el.style.cssText = css;
    el.textContent = text; // innerHTML kullanılmaz: sunucudan gelen metin kod olarak çalışamaz
    return el;
}

const panel = make("div", "position:fixed;bottom:20px;right:20px;z-index:2147483647;background:#161A22;color:#D1D4DC;" +
    "border:1px solid #D9A441;border-radius:8px;padding:12px 14px;font:13px 'Segoe UI',sans-serif;width:270px");
panel.id = "ha-panel";
const statusEl = make("div", "color:#8B93A1", "Sunucu bekleniyor...");
const orderEl = make("div", "font-weight:600;margin-top:8px");
const buttons = make("div", "display:none;gap:8px;margin-top:10px");
const fillBtn = make("button", "flex:1;padding:8px;border:0;border-radius:6px;cursor:pointer;background:#D9A441;color:#0E1117;font-weight:600", "Formu doldur");
const cancelBtn = make("button", "flex:1;padding:8px;border:1px solid #8B93A1;border-radius:6px;cursor:pointer;background:none;color:#D1D4DC", "İptal");
buttons.append(fillBtn, cancelBtn);
panel.append(make("div", "color:#D9A441;font-weight:700;margin-bottom:6px", "Hisse Avcısı"), statusEl, orderEl, buttons);
document.body.appendChild(panel);

const setStatus = text => { statusEl.textContent = text; };

function showOrder(order) {
    currentOrder = order;
    buttons.style.display = order ? "flex" : "none";
    orderEl.textContent = order
        ? `${order.ticker} | ${order.action === "BUY" ? "AL" : "SAT"} | ${order.quantity} adet` +
          (order.price ? ` | planlanan fiyat ${order.price}` : "")
        : "";
}

async function poll() {
    if (busy) return;
    const res = await api("pending_orders").catch(() => null);
    if (busy) return;
    if (!res || !res.ok) {
        showOrder(null);
        setStatus(res && res.code === 401 ? "Anahtar yanlış: eklenti penceresinden girin." : "Sunucu kapalı.");
        return;
    }
    const order = res.body[0] || null;
    if (!order) {
        if (currentOrder) setStatus("Bekleyen emrin süresi doldu.");
        else if (!orderEl.textContent) setStatus("Bağlı, bekleyen emir yok.");
        if (currentOrder) showOrder(null);
    } else if (!currentOrder || currentOrder.id !== order.id) {
        showOrder(order);
        setStatus(`Midas'ta ${order.ticker} sayfasını açın, sonra "Formu doldur"a basın.`);
    }
}

async function finish(order, status, message) {
    const res = await api("update_order_status", { id: order.id, status }).catch(() => null);
    showOrder(null);
    setStatus(message + (res && res.ok ? "" : " (Durum sunucuya yazılamadı.)"));
    orderEl.textContent = "Emir gönderilmedi.";
    busy = false;
    fillBtn.disabled = cancelBtn.disabled = false;
}

// Sayfa başlığında ya da adresinde tam hisse kodu aranır; listede geçmesi yeterli değildir.
function onStockPage(ticker) {
    const exact = new RegExp(`(^|[^A-Z0-9])${ticker}([^A-Z0-9]|$)`);
    const headings = Array.from(document.querySelectorAll("h1,h2")).filter(el => visible(el) && !panel.contains(el));
    return exact.test(decodeURIComponent(location.pathname).toUpperCase()) || exact.test(document.title.toUpperCase()) ||
        headings.some(h => exact.test(h.innerText.toUpperCase()));
}

async function fillForm(order) {
    if (!onStockPage(order.ticker)) {
        setStatus(`Bu sayfa ${order.ticker} sayfası olarak doğrulanamadı. Hiçbir şeye basılmadı.`);
        return;
    }
    const wanted = order.action === "BUY" ? "al" : "sat";
    const candidates = Array.from(document.querySelectorAll("button"))
        .filter(b => visible(b) && !panel.contains(b) && label(b) === wanted);
    if (candidates.length !== 1) {
        setStatus(`"${wanted === "al" ? "Al" : "Sat"}" düğmesi tek değil (${candidates.length}). ` +
            "Hiçbir şeye basılmadı; emri elle girin.");
        return;
    }
    busy = true;
    fillBtn.disabled = cancelBtn.disabled = true;
    candidates[0].click();
    const isQuantity = i => visible(i) && /adet/i.test(`${i.placeholder} ${i.getAttribute("aria-label") || ""} ${i.name}`);
    let input = null;
    for (let t = 0; t < FORM_TIMEOUT_MS && !input; t += 250) {
        await sleep(250);
        const found = Array.from(document.querySelectorAll("input")).filter(isQuantity);
        if (found.length === 1) input = found[0];
    }
    if (!input) {
        await finish(order, "failed", `Adet kutusu bulunamadı. ${order.quantity} adedi elle girin.`);
        return;
    }
    input.focus();
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, String(order.quantity));
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await sleep(500);
    if (input.value.replace(/\D/g, "") !== String(order.quantity)) {
        await finish(order, "failed", "Adet doğru yazılamadı. Elle girin.");
        return;
    }
    await finish(order, "prepared", `${order.quantity} adet yazıldı. Hisse, yön, fiyat ve adedi kontrol edip ` +
        `"Emir ver"e siz basın.`);
}

fillBtn.onclick = () => { if (currentOrder && !busy) fillForm(currentOrder); };
cancelBtn.onclick = () => { if (currentOrder && !busy) { busy = true; finish(currentOrder, "cancelled", "Emir iptal edildi."); } };

// Görünen hisse fiyatını yerel sunucuya aktarır.
function sendPrice() {
    for (const el of document.querySelectorAll("div,span,h1,h2,h3")) {
        const text = (el.innerText || "").trim();
        if (!/^[A-Z]{4,6}$/.test(text)) continue;
        const m = (el.parentElement?.innerText || "").match(/(\d{1,3}(?:\.\d{3})*,\d{2})/);
        if (!m) continue;
        const price = parseFloat(m[1].replace(/\./g, "").replace(",", "."));
        api("update", { ticker: text + ".IS", price, source: "Midas", timestamp: new Date().toISOString() }).catch(() => {});
        return;
    }
}

poll();
setInterval(poll, 4000);
setInterval(sendPrice, 6000);
