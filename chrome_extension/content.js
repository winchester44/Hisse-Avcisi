// ══════════════════════════════════════════════════════════════════════
// BORSA CLAUDE v3 — CONTENT SCRIPT v4.0
// Strateji: Navigasyon YOK, Arama YOK.
// Kullanıcı hisse sayfasına gider → ONAYLA basar → RPA Al+Miktar yapar
// ══════════════════════════════════════════════════════════════════════

const SERVER = "http://127.0.0.1:5000";
let isProcessingOrder = false;
let currentOrder = null;
let autoDetectInterval = null;

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function findButtonByText(keywords) {
    const all = Array.from(document.querySelectorAll('button, [role="button"]'));
    return all.find(el => {
        const txt = (el.innerText || el.textContent || "").trim().toLowerCase();
        return keywords.some(kw => txt === kw || txt.includes(kw));
    });
}

// ── 1. PANEL ─────────────────────────────────────────────────────────
function injectPanel() {
    if (document.getElementById("bc-panel")) return;
    const panel = document.createElement("div");
    panel.id = "bc-panel";
    panel.style.cssText = `
        position:fixed; bottom:20px; right:20px; z-index:2147483647;
        background:#0f172a; color:#f1f5f9;
        border:2px solid #38bdf8; border-radius:14px;
        padding:14px 16px; font-family:'Segoe UI',sans-serif;
        font-size:13px; min-width:270px; max-width:310px;
        box-shadow:0 8px 32px rgba(0,0,0,0.7);
    `;
    panel.innerHTML = `
        <div style="color:#38bdf8;font-weight:700;font-size:14px;margin-bottom:8px;">🤖 Borsa Claude RPA</div>
        <div id="bc-status" style="color:#94a3b8;font-size:12px;">Sunucu bekleniyor...</div>
        <div id="bc-nav-hint" style="display:none;margin-top:8px;background:#1e3a5f;border-radius:8px;padding:8px;font-size:12px;color:#93c5fd;border:1px solid #3b82f6;">
            📌 <span id="bc-nav-text"></span>
        </div>
        <div id="bc-order-box" style="display:none;margin-top:10px;background:#1e293b;border-radius:8px;padding:10px;border:1px solid #334155;">
            <div id="bc-order-info" style="font-size:13px;font-weight:600;margin-bottom:10px;"></div>
            <div style="display:flex;gap:8px;">
                <button id="bc-confirm-btn" style="flex:1;background:#22c55e;color:white;border:none;border-radius:8px;padding:9px;cursor:pointer;font-size:13px;font-weight:700;">✅ ONAYLA</button>
                <button id="bc-cancel-btn" style="flex:1;background:#ef4444;color:white;border:none;border-radius:8px;padding:9px;cursor:pointer;font-size:13px;font-weight:700;">❌ İPTAL</button>
            </div>
        </div>
        <div id="bc-progress" style="display:none;margin-top:8px;font-size:12px;color:#fbbf24;line-height:1.6;"></div>
        <div style="margin-top:8px;border-top:1px solid #1e293b;padding-top:6px;">
            <button id="bc-hide-btn" style="background:transparent;color:#64748b;border:none;cursor:pointer;font-size:11px;">Küçült ↓</button>
        </div>
    `;
    document.body.appendChild(panel);

    document.getElementById("bc-confirm-btn").onclick = handleConfirm;
    document.getElementById("bc-cancel-btn").onclick = handleCancel;

    let panelCollapsed = false;
    document.getElementById("bc-hide-btn").onclick = () => {
        panelCollapsed = !panelCollapsed;
        const hideIds = ["bc-status","bc-order-box","bc-progress","bc-nav-hint"];
        hideIds.forEach(id => {
            const el = document.getElementById(id);
            if (el) el.style.display = panelCollapsed ? "none" : "";
        });
        const hideBtn = document.getElementById("bc-hide-btn");
        if (hideBtn) hideBtn.textContent = panelCollapsed ? "Göster ↑" : "Küçült ↓";
        const panel = document.getElementById("bc-panel");
        if (panel) panel.style.minWidth = panelCollapsed ? "auto" : "270px";
    };
}

function setStatus(msg) { const e = document.getElementById("bc-status"); if(e) e.innerHTML = msg; }
function setProgress(msg) {
    const e = document.getElementById("bc-progress");
    if (!e) return;
    if (msg) { e.style.display = "block"; e.innerHTML = msg; }
    else { e.style.display = "none"; }
}
function setNavHint(msg) {
    const box = document.getElementById("bc-nav-hint");
    const txt = document.getElementById("bc-nav-text");
    if (!box || !txt) return;
    if (msg) { box.style.display = "block"; txt.innerHTML = msg; }
    else { box.style.display = "none"; }
}
function showOrderBox(order) {
    const box = document.getElementById("bc-order-box");
    const info = document.getElementById("bc-order-info");
    if (!box || !info) return;
    const ticker = order.ticker.replace(".IS","");
    info.innerHTML = `<span style="color:#38bdf8">${ticker}</span> | ${order.action==="BUY"?"🟢 AL":"🔴 SAT"} | <b>${order.quantity} adet</b>`;
    box.style.display = "block";
}
function hideOrderBox() {
    const b = document.getElementById("bc-order-box"); if(b) b.style.display="none";
    setProgress(""); setNavHint("");
}
function disableButtons(text="⏳ İşleniyor...") {
    ["bc-confirm-btn","bc-cancel-btn"].forEach(id => {
        const b = document.getElementById(id);
        if(b){ b.disabled=true; b.style.opacity="0.4"; }
    });
    const c = document.getElementById("bc-confirm-btn");
    if(c) c.textContent = text;
}
function enableButtons() {
    const c = document.getElementById("bc-confirm-btn");
    const x = document.getElementById("bc-cancel-btn");
    if(c){ c.disabled=false; c.style.opacity="1"; c.textContent="✅ ONAYLA"; }
    if(x){ x.disabled=false; x.style.opacity="1"; }
}

// ── 2. POLLING ────────────────────────────────────────────────────────
function startPolling() {
    injectPanel();
    setInterval(() => {
        if (isProcessingOrder) return;
        fetch(`${SERVER}/api/pending_orders`)
            .then(r => r.json())
            .then(orders => {
                if (!orders || orders.length === 0) {
                    if (!currentOrder) {
                        setStatus("✅ Sunucu bağlı — emir yok");
                        hideOrderBox();
                    }
                    return;
                }
                const order = orders[0];
                if (currentOrder && currentOrder.id === order.id) return;
                currentOrder = order;
                isProcessingOrder = false;
                enableButtons();
                const ticker = order.ticker.replace(".IS","");
                setStatus(`⚠️ <b style="color:#fbbf24">Bekleyen emir!</b>`);
                showOrderBox(order);
                // Kullanıcıya yönlendirme talimatı ver
                setNavHint(`Midas'ta <b>${ticker}</b> hissesine gidin,<br>sonra <b>✅ ONAYLA</b>'ya basın.`);
                startPageDetection(order);
            })
            .catch(() => {
                if (!isProcessingOrder) setStatus("🔴 Sunucu kapalı (localhost:5000)");
            });
    }, 4000);
}

// ── 3. OTOMATİK SAYFA TESPİTİ ─────────────────────────────────────────
function startPageDetection(order) {
    if (autoDetectInterval) clearInterval(autoDetectInterval);
    const ticker = order.ticker.replace(".IS","").toUpperCase();

    autoDetectInterval = setInterval(() => {
        const pageText = document.body?.innerText || "";
        // Sayfada hisse kodu geçiyor mu?
        const onStockPage = pageText.includes(ticker) && (
            findButtonByText(["al","buy","alış"]) ||
            findButtonByText(["sat","sell","satış"])
        );

        if (onStockPage) {
            setNavHint(`✅ <b>${ticker}</b> sayfasındasınız! ONAYLA'ya basabilirsiniz.`);
            const hint = document.getElementById("bc-nav-hint");
            if (hint) hint.style.background = "#14532d";
        } else {
            setNavHint(`Midas'ta <b>${ticker}</b> hissesine gidin,<br>sonra <b>✅ ONAYLA</b>'ya basın.`);
            const hint = document.getElementById("bc-nav-hint");
            if (hint) hint.style.background = "#1e3a5f";
        }
    }, 1500);
}

// ── 4. ONAYLA / İPTAL ────────────────────────────────────────────────
function handleConfirm() {
    if (!currentOrder || isProcessingOrder) return;
    isProcessingOrder = true;
    disableButtons();
    if (autoDetectInterval) { clearInterval(autoDetectInterval); autoDetectInterval = null; }
    runRPA(currentOrder);
}

function handleCancel() {
    if (!currentOrder) return;
    if (autoDetectInterval) { clearInterval(autoDetectInterval); autoDetectInterval = null; }
    updateOrderStatus(currentOrder.id, "cancelled");
    currentOrder = null;
    hideOrderBox();
    setStatus("✅ Emir iptal edildi.");
}

// ── 5. RPA MOTORU — SADECE AL BUTONU + MİKTAR ────────────────────────
async function runRPA(order) {
    const ticker = order.ticker.replace(".IS","").toUpperCase();
    const isBuy = order.action === "BUY";

    setProgress(`🖱️ "${isBuy ? "Al" : "Sat"}" butonu aranıyor...`);

    // Tıklamadan ÖNCE mevcut inputları kaydet
    const inputsBefore = new Set(Array.from(document.querySelectorAll('input')));

    // Tüm görünür butonları al
    const allBtns = Array.from(document.querySelectorAll('button')).filter(b => b.offsetParent !== null);
    console.log("[RPA v5] Butonlar:", allBtns.map((b,i) => i+": "+b.innerText.trim().substring(0,30)));

    // ── AKILLI BUTON BULMA: Ticker'ı içeren elementten SONRA gelen Al/Sat ──
    let btn = null;

    // 1. Ticker metnini içeren butonu bul (örn: "AGROT\n₺2,86\n...")
    const tickerBtn = allBtns.find(b => (b.innerText||"").includes(ticker));
    if (tickerBtn) {
        // Tüm "Al" veya "Sat" butonlarını al
        const actionBtns = allBtns.filter(b => {
            const t = (b.innerText||"").trim().toLowerCase();
            return isBuy ? t === "al" : t === "sat";
        });
        // Ticker butonundan SONRA gelen ilk Al/Sat butonunu seç
        for (const ab of actionBtns) {
            const pos = ab.compareDocumentPosition(tickerBtn);
            if (pos & Node.DOCUMENT_POSITION_PRECEDING) {
                // tickerBtn, ab'den önce geliyor → ab doğru buton
                btn = ab;
                break;
            }
        }
        // Bulunamadıysa en son Al/Sat butonunu seç (hisse detay sayfasındaki)
        if (!btn && actionBtns.length > 0) {
            btn = actionBtns[actionBtns.length - 1];
        }
        console.log("[RPA v5] Ticker butonu bulundu, hedef Al/Sat:", btn?.innerText.trim());
    }

    // 2. Ticker butonu yoksa: sayfadaki tüm "Al"/"Sat" butonlarının EN SONUNCUSUNU al
    //    (Midas'ta hisse detay sayfasındaki buton listenin en altında)
    if (!btn) {
        const actionBtns = allBtns.filter(b => {
            const t = (b.innerText||"").trim().toLowerCase();
            return isBuy ? t === "al" : t === "sat";
        });
        if (actionBtns.length > 0) {
            btn = actionBtns[actionBtns.length - 1]; // EN SON "Al" butonu
            console.log("[RPA v5] Son Al/Sat butonu seçildi, index:", allBtns.indexOf(btn));
        }
    }

    if (!btn) {
        setProgress(`❌ "${isBuy?"Al":"Sat"}" butonu bulunamadı!<br>Sayfada <b>${ticker}</b> için Al/Sat görünüyor mu?`);
        updateOrderStatus(order.id, "failed");
        return;
    }

    const btnLabel = (btn.innerText||"").trim();
    btn.click();
    console.log(`[RPA v5] Tıklandı: "${btnLabel}" (index: ${allBtns.indexOf(btn)})`);
    setProgress(`✅ "${btnLabel}" tıklandı.<br>⏳ Miktar alanı açılıyor...`);

    // ── Miktar inputunu POLLING ile bekle (max 10 saniye) ───────────
    let qtyInput = null;
    for (let attempt = 0; attempt < 20; attempt++) {
        await sleep(500);
        const allInputs = Array.from(document.querySelectorAll('input'));

        // Strateji 1: Yeni eklenen görünür input
        const newInputs = allInputs.filter(i => !inputsBefore.has(i) && i.offsetParent !== null);
        if (newInputs.length > 0) { qtyInput = newInputs[0]; console.log('[RPA v5] Yeni input:', qtyInput.placeholder); break; }

        // Strateji 2: Midas'a özgü — placeholder "Adet" veya "<>" içeren
        qtyInput = allInputs.find(i => i.offsetParent !== null && (
            (i.placeholder||'').includes('Adet') ||
            (i.placeholder||'').includes('adet') ||
            (i.placeholder||'').includes('<>') ||
            (i.getAttribute('aria-label')||'').toLowerCase().includes('adet')
        ));
        if (qtyInput) { console.log('[RPA v5] Adet placeholder:', qtyInput.placeholder); break; }

        // Strateji 3: Değeri "0" olan görünür input (Midas adet kutusu başta 0)
        qtyInput = allInputs.find(i => i.offsetParent !== null && i.value === '0');
        if (qtyInput) { console.log('[RPA v5] Değeri 0 input'); break; }

        // Strateji 4: type=number veya type=tel
        qtyInput = allInputs.find(i => i.offsetParent !== null && (i.type==='number'||i.type==='tel'));
        if (qtyInput) { console.log('[RPA v5] type:', qtyInput.type); break; }

        // Strateji 5: Aktif fokuslu input
        if (document.activeElement?.tagName==='INPUT' && document.activeElement.offsetParent) {
            qtyInput = document.activeElement; console.log('[RPA v5] Aktif input'); break;
        }

        setProgress(`✅ "${btnLabel}" tıklandı.<br>⏳ Miktar alanı bekleniyor... (${attempt+1}/20)`);
    }

    // Son çare: + butonuna tıkla
    if (!qtyInput) {
        const plusBtn = Array.from(document.querySelectorAll('button'))
            .find(b => (b.innerText||'').trim() === '+' && b.offsetParent);
        if (plusBtn) {
            setProgress(`🔢 "+ Butonu" ile ${order.quantity} adet giriliyor...`);
            for (let i = 0; i < order.quantity; i++) { plusBtn.click(); await sleep(150); }
            await sleep(800);
            await clickEmiryerBtn(order, ticker, isBuy);
            return;
        }
        setProgress(`⚠️ Miktar alanı bulunamadı.<br>Lütfen <b>${order.quantity}</b> girin ve "Emir ver"e basın.`);
        updateOrderStatus(order.id, 'executed'); currentOrder = null; return;
    }

    // ── React-uyumlu değer girişi ─────────────────────────────────────
    qtyInput.focus();
    qtyInput.click();
    await sleep(150);
    qtyInput.select && qtyInput.select();

    const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set;
    nativeSetter.call(qtyInput, '');
    qtyInput.dispatchEvent(new Event('input',{bubbles:true}));
    await sleep(100);
    nativeSetter.call(qtyInput, String(order.quantity));
    qtyInput.dispatchEvent(new Event('input',{bubbles:true}));
    qtyInput.dispatchEvent(new Event('change',{bubbles:true}));
    qtyInput.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',keyCode:13,bubbles:true}));

    console.log(`[RPA v5] Miktar: ${order.quantity}, input.value = ${qtyInput.value}`);
    setProgress(`✅ Miktar girildi: <b>${order.quantity}</b><br>⏳ "Emir ver" aranıyor...`);
    await sleep(1200);
    await clickEmiryerBtn(order, ticker, isBuy);
}

// ── "Emir ver" butonunu bul ve tıkla ─────────────────────────────────
async function clickEmiryerBtn(order, ticker, isBuy) {
    const allBtns = Array.from(document.querySelectorAll('button')).filter(b => b.offsetParent);

    // Midas'a özgü: tam metin "Emir ver"
    let confirmBtn = allBtns.find(b => (b.innerText||'').trim() === 'Emir ver');

    // Değilse diğer olasılıklar
    if (!confirmBtn) {
        confirmBtn = allBtns.find(b => {
            const t = (b.innerText||'').trim().toLowerCase();
            return t.includes('emir') || t.includes('gözden geçir') ||
                   t.includes('onayla') || t.includes('tamamla') || t.includes('devam');
        });
    }

    if (confirmBtn) {
        const label = (confirmBtn.innerText||'').trim();
        confirmBtn.click();
        console.log(`[RPA v5] "${label}" tıklandı`);
        setProgress(`🎉 <b style="color:#22c55e">"${label}" tıklandı!</b><br>${ticker} | ${isBuy?'AL':'SAT'} | ${order.quantity} adet<br><small>Midas emir geçmişini kontrol edin.</small>`);
        updateOrderStatus(order.id, 'executed');
        currentOrder = null;
    } else {
        setProgress(`⚠️ Miktar (${order.quantity}) girildi.<br>Lütfen <b>"Emir ver"</b> butonuna basın.`);
        updateOrderStatus(order.id, 'executed');
        currentOrder = null;
    }
}

// ── 6. DURUM GÜNCELLE ────────────────────────────────────────────────
function updateOrderStatus(orderId, status) {
    fetch(`${SERVER}/api/update_order_status`, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({id:orderId, status:status})
    }).catch(()=>{});
    isProcessingOrder = false;
}

// ── 7. FİYAT OKUYUCU ─────────────────────────────────────────────────
function extractStockData() {
    if (!window.location.href.includes("getmidas.com")) return;
    const allEls = document.querySelectorAll('div,span,h1,h2,h3');
    for (const el of allEls) {
        const text = (el.innerText||"").trim();
        if (/^[A-Z]{4,6}$/.test(text)) {
            const m = (el.parentElement?.innerText||"").match(/(\d{1,4}[,\.]\d{2})/);
            if (m) {
                chrome.runtime.sendMessage({action:"send_stock_data",data:{ticker:text+".IS",price:parseFloat(m[1].replace(',','.')),source:"Midas",timestamp:new Date().toISOString()}});
                break;
            }
        }
    }
}

// ── BAŞLAT ────────────────────────────────────────────────────────────
startPolling();
setInterval(extractStockData, 6000);
