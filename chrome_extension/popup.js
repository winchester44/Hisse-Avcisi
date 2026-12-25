const $ = id => document.getElementById(id);
const api = (route, data) => chrome.runtime.sendMessage({ route, data });

async function check() {
    $("server-status").textContent = "Kontrol ediliyor...";
    const res = await api("last_price").catch(() => null);
    const ok = Boolean(res && res.ok);
    $("server-status").textContent = ok ? "Bağlı" : res && res.code === 401 ? "Anahtar yanlış" : "Sunucu kapalı";
    $("server-status").style.color = ok ? "#26A69A" : "#EF5350";
    const d = (ok && res.body.data) || {};
    $("stock-ticker").textContent = d.ticker || "-";
    $("stock-price").textContent = d.price ? Number(d.price).toFixed(2) : "-";
    $("stock-source").textContent = d.source || "-";
}

$("check-btn").addEventListener("click", check);
$("token-btn").addEventListener("click", async () => {
    await chrome.storage.local.set({ token: $("token").value.trim() });
    $("token").value = "";
    check();
});
check();
