
async function scanEmail() {
    const email = document.getElementById("emailText").value.trim();
    const result = document.getElementById("result");
    const button = document.getElementById("scanBtn");

    if (!email) {
        result.className = "result-box";
        result.textContent = "Please enter an email message first.";
        return;
    }

    button.disabled = true;
    button.textContent = "Analyzing...";
    result.textContent = "Analyzing your email...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({email: email})
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        const confidence = Number(data.confidence).toFixed(2);

        if (data.prediction === "Spam") {
            result.className = "result-box spam-result";
            result.textContent =
                `⚠ Spam Email Detected | Confidence: ${confidence}%`;
        } else {
            result.className = "result-box ham-result";
            result.textContent =
                `✓ Legitimate Email (Ham) | Confidence: ${confidence}%`;
        }

        await loadDashboard();

    } catch (error) {
        result.className = "result-box";
        result.textContent = "Error: " + error.message;
    } finally {
        button.disabled = false;
        button.textContent = "Analyze Email →";
    }
}

async function loadDashboard() {
    try {
        const response = await fetch("/history");

        if (!response.ok) {
            throw new Error("History could not be loaded");
        }

        const records = await response.json();

        const spam = records.filter(x => x.Prediction === "Spam").length;
        const ham = records.filter(x => x.Prediction === "Ham").length;
        const total = records.length;

        document.getElementById("totalCount").textContent = total;
        document.getElementById("spamCount").textContent = spam;
        document.getElementById("hamCount").textContent = ham;

        const spamPct = total ? spam / total * 100 : 0;
        const hamPct = total ? ham / total * 100 : 0;

        document.getElementById("spamBar").style.width = spamPct + "%";
        document.getElementById("hamBar").style.width = hamPct + "%";

        document.getElementById("spamPercent").textContent =
            spamPct.toFixed(1) + "%";
        document.getElementById("hamPercent").textContent =
            hamPct.toFixed(1) + "%";

        const body = document.getElementById("historyBody");
        body.innerHTML = "";

        if (!records.length) {
            body.innerHTML =
                '<tr><td colspan="4" class="empty-row">No prediction history available yet.</td></tr>';
            return;
        }

        [...records].reverse().slice(0, 10).forEach(record => {
            const tr = document.createElement("tr");

            [
                record.Date || "-",
                record.Prediction || "-",
                record.Confidence !== undefined
                    ? record.Confidence + "%"
                    : "-",
                record.Email_Length || "0"
            ].forEach(value => {
                const td = document.createElement("td");
                td.textContent = value;
                tr.appendChild(td);
            });

            body.appendChild(tr);
        });

    } catch (error) {
        console.error("Dashboard error:", error);
    }
}

document.addEventListener("DOMContentLoaded", loadDashboard);
