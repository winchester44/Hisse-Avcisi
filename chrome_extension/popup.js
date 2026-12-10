document.addEventListener('DOMContentLoaded', function() {
    checkServerStatus();
    
    document.getElementById('check-btn').addEventListener('click', checkServerStatus);
    
    // En son gelen veriyi lokal storage'dan alıp ekrana yazdırabiliriz
    chrome.storage.local.get(['last_stock'], function(result) {
        if (result.last_stock) {
            updateUI(result.last_stock);
        }
    });
});

function checkServerStatus() {
    const statusEl = document.getElementById('server-status');
    statusEl.innerText = "Kontrol ediliyor...";
    statusEl.style.color = "#f59e0b";
    
    fetch('http://127.0.0.1:5000/api/status')
        .then(res => res.json())
        .then(data => {
            if (data.status === "active" || data.status === "idle") {
                statusEl.innerText = "Aktif (Bağlı)";
                statusEl.style.color = "#4ade80";
                
                if (data.data) {
                    updateUI(data.data);
                    // Local storage'a kaydet
                    chrome.storage.local.set({last_stock: data.data});
                }
            } else {
                statusEl.innerText = "Pasif (Bağlantı Yok)";
                statusEl.style.color = "#ef4444";
            }
        })
        .catch(err => {
            statusEl.innerText = "Pasif (Sunucu Kapalı)";
            statusEl.style.color = "#ef4444";
        });
}

function updateUI(data) {
    document.getElementById('stock-ticker').innerText = data.ticker || "-";
    document.getElementById('stock-price').innerText = data.price ? parseFloat(data.price).toFixed(2) : "-";
    document.getElementById('stock-source').innerText = data.source || "-";
}
