// background.js — Sadece veri yönlendirmesi yapar
// Content script doğrudan HTTP ile sunucuya bağlandığı için bu dosya minimal

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    // Veri aktarımı
    if (request.action === "send_stock_data") {
        fetch("http://127.0.0.1:5000/api/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request.data)
        }).catch(() => {});
    }

    // Emir durum güncellemesi (content.js zaten doğrudan gönderiyor, bu yedek)
    if (request.action === "update_order_status") {
        fetch("http://127.0.0.1:5000/api/update_order_status", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request.data)
        }).catch(() => {});
    }
});
