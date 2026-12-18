(function () {
    "use strict";
    const config = window.APP_CONFIG || {};
    const API_BASE_URL = (
        config.API_BASE_URL || "http://127.0.0.1:8000"
    ).replace(/\/$/, "");
    function getApprovalContainer() {
        return document.getElementById("approvalPanel");
    }
    function getApiKey() {
        const input = document.getElementById("apiKey");
        return input ? input.value.trim() : "";
    }
    function showApprovalStatus(message) {
        let status = document.getElementById(
            "approval-status-message"
        );
        const container = getApprovalContainer();
        if (!status && container) {
            status = document.createElement("p");
            status.id = "approval-status-message";
            container.parentElement.insertBefore(
                status,
                container
            );
        }
        if (status) {
            status.textContent = message;
        }
    }
    function displayApproval(action) {
        const container = getApprovalContainer();
        if (!container || !action || !action.action_id) {
            return;
        }
        const actionId = String(action.action_id);
        if (
            Array.from(container.children).some(
                card => card.dataset.actionId === actionId
            )
        ) {
            return;
        }
        const empty = container.querySelector(".approval-empty");
        if (empty) {
            empty.remove();
        }
        const card = document.createElement("div");
        card.className = "approval-card";
        card.dataset.actionId = actionId;
        const title = document.createElement("h3");
        title.textContent = "Approval Required";
        const details = document.createElement("p");
        details.textContent =
            "Action: " + String(action.action || "Unknown") +
            "\nAction ID: " + actionId;
        const status = document.createElement("p");
        status.className = "approval-status";
        status.textContent = "Pending approval";
        const buttons = document.createElement("div");
        buttons.className = "approval-actions";
        const approve = document.createElement("button");
        approve.type = "button";
        approve.textContent = "Approve";
        approve.className = "approve-button";
        const reject = document.createElement("button");
        reject.type = "button";
        reject.textContent = "Reject";
        reject.className = "reject-button";
        approve.addEventListener("click", () => {
            submitApproval(actionId, true);
        });
        reject.addEventListener("click", () => {
            submitApproval(actionId, false);
        });
        buttons.appendChild(approve);
        buttons.appendChild(reject);
        card.appendChild(title);
        card.appendChild(details);
        card.appendChild(status);
        card.appendChild(buttons);
        container.appendChild(card);
    }
    async function loadPendingApprovals() {
        const container = getApprovalContainer();
        if (!container) {
            console.error("Approval panel not found.");
            return;
        }
        const apiKey = getApiKey();
        if (!apiKey) {
            container.textContent =
                "Enter your API key to load approval requests.";
            return;
        }
        try {
            const response = await fetch(
                `${API_BASE_URL}/agent/approvals/pending`,
                {
                    method: "GET",
                    headers: {
                        "x-api-key": apiKey
                    }
                }
            );
            const result = await response.json();
            if (!response.ok) {
                throw new Error(
                    result.detail || "Unable to load approvals."
                );
            }
            if (result.status !== "success") {
                throw new Error("Unexpected approval response.");
            }
            container.replaceChildren();
            const approvals = result.pending_approvals || [];
            if (approvals.length === 0) {
                const empty = document.createElement("p");
                empty.className = "approval-empty";
                empty.textContent = "No pending approval requests.";
                container.appendChild(empty);
                return;
            }
            approvals.forEach(displayApproval);
            showApprovalStatus(
                approvals.length + " pending approval request(s)."
            );
        } catch (error) {
            console.error("Loading approvals failed:", error);
            showApprovalStatus(error.message);
        }
    }
    async function submitApproval(actionId, approved) {
        const apiKey = getApiKey();
        const container = getApprovalContainer();
        if (!apiKey) {
            showApprovalStatus("Please enter your API key.");
            return;
        }
        const card = Array.from(container.children).find(
            item => item.dataset.actionId === actionId
        );
        if (!card) {
            showApprovalStatus("Approval request not found.");
            return;
        }
        const buttons = card.querySelectorAll("button");
        buttons.forEach(button => button.disabled = true);
        const status = card.querySelector(".approval-status");
        status.textContent = "Processing decision...";
        try {
            const response = await fetch(
                `${API_BASE_URL}/agent/approve/${encodeURIComponent(actionId)}`,
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                        "x-api-key": apiKey
                    },
                    body: JSON.stringify({
                        approved: approved
                    })
                }
            );
            const result = await response.json();
            if (!response.ok) {
                throw new Error(
                    result.detail || "Approval decision failed."
                );
            }
            status.textContent = approved
                ? "Approval recorded. Execution status: " +
                    (result.status || "unknown")
                : "Action rejected successfully.";
            buttons.forEach(button => button.remove());
            showApprovalStatus(result.message || "Decision submitted.");
        } catch (error) {
            console.error("Approval submission failed:", error);
            status.textContent = error.message;
            buttons.forEach(button => button.disabled = false);
        }
    }
    function initializeApprovalPanel() {
        const apiKeyInput = document.getElementById("apiKey");
        if (!apiKeyInput) {
            console.error("API key input not found.");
            return;
        }
        apiKeyInput.addEventListener(
            "change",
            loadPendingApprovals
        );
        apiKeyInput.addEventListener(
            "keydown",
            event => {
                if (event.key === "Enter") {
                    loadPendingApprovals();
                }
            }
        );
        loadPendingApprovals();
    }
    window.displayApproval = displayApproval;
    window.submitApproval = submitApproval;
    window.loadPendingApprovals = loadPendingApprovals;
    if (document.readyState === "loading") {
        document.addEventListener(
            "DOMContentLoaded",
            initializeApprovalPanel
        );
    } else {
        initializeApprovalPanel();
    }
})();
