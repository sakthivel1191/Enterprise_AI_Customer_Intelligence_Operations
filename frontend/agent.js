(function () {
    "use strict";
    const config = window.APP_CONFIG || {};
    const API_BASE_URL = (
        config.API_BASE_URL || "http://127.0.0.1:8000"
    ).replace(/\/$/, "");
    const AGENT_ENDPOINT = config.AGENT_ENDPOINT || "/agent/run";
    const SESSION_STORAGE_KEY = "enterprise_agent_session";
    let sessionId;
    try {
        sessionId = sessionStorage.getItem(SESSION_STORAGE_KEY);
        if (!sessionId) {
            sessionId = (
                window.crypto &&
                typeof window.crypto.randomUUID === "function"
            )
                ? window.crypto.randomUUID()
                : `session-${Date.now()}`;
            sessionStorage.setItem(
                SESSION_STORAGE_KEY,
                sessionId
            );
        }
    } catch (error) {
        console.warn("Session storage is unavailable.");
        sessionId = `session-${Date.now()}`;
    }
    const form = document.getElementById("agent-form");
    const input = document.getElementById("agent-input");
    const messages = document.getElementById("agent-messages");
    const runButton = document.getElementById("agent-run-button");
    const apiKeyInput = document.getElementById("apiKey");
    if (
        !form ||
        !input ||
        !messages ||
        !runButton ||
        !apiKeyInput
    ) {
        console.warn("Required agent interface elements are missing.");
        return;
    }
    input.maxLength = 5000;
    function addMessage(role, content) {
        const message = document.createElement("div");
        message.className = `agent-message agent-${role}`;
        const label = document.createElement("strong");
        label.textContent = role === "user"
            ? "You"
            : role === "error"
                ? "Error"
                : "AI Agent";
        const body = document.createElement("p");
        body.textContent = String(content || "");
        message.appendChild(label);
        message.appendChild(body);
        messages.appendChild(message);
        messages.scrollTop = messages.scrollHeight;
        return message;
    }
    function showStatus(message) {
        let status = document.getElementById("agent-status");
        if (!status) {
            status = document.createElement("p");
            status.id = "agent-status";
            status.setAttribute("role", "status");
            form.parentElement.appendChild(status);
        }
        status.textContent = message;
    }
    function clearStatus() {
        const status = document.getElementById("agent-status");
        if (status) {
            status.textContent = "";
        }
    }
    function setLoading(isLoading) {
        runButton.disabled = isLoading;
        input.disabled = isLoading;
        runButton.textContent = isLoading
            ? "Working..."
            : "Run Agent";
    }
    function displayExecutionDetails(result, messageElement) {
        const detailsData = {
            steps: result.steps ?? result.steps_used ?? null,
            tool_calls: result.tool_calls ?? null,
            execution: result.execution ?? null,
            usage: result.usage ?? null
        };
        if (
            Object.values(detailsData).every(
                value => value === null
            )
        ) {
            return;
        }
        const details = document.createElement("details");
        details.className = "agent-execution-details";
        const summary = document.createElement("summary");
        summary.textContent = "Execution details";
        const content = document.createElement("pre");
        content.textContent = JSON.stringify(
            detailsData,
            null,
            2
        );
        details.appendChild(summary);
        details.appendChild(content);
        messageElement.appendChild(details);
    }
    function extractAnswer(result) {
        if (typeof result === "string") {
            return result;
        }
        if (!result || typeof result !== "object") {
            return "The agent returned an unexpected response.";
        }
        const answer =
            result.answer ??
            result.response ??
            result.output ??
            result.message;
        if (typeof answer === "string" && answer.trim()) {
            return answer;
        }
        return "The agent completed the request but returned no answer.";
    }
    async function runAgent(messageText) {
        const apiKey = apiKeyInput.value.trim();
        if (!apiKey) {
            throw new Error("Please enter your API key.");
        }
        const response = await fetch(
            `${API_BASE_URL}${AGENT_ENDPOINT}`,
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "x-api-key": apiKey
                },
                body: JSON.stringify({
                    message: messageText,
                    session_id: sessionId
                })
            }
        );
        const responseText = await response.text();
        let result = {};
        if (responseText) {
            try {
                result = JSON.parse(responseText);
            } catch {
                throw new Error(
                    "The server returned an invalid response."
                );
            }
        }
        if (!response.ok) {
            if (response.status === 401 || response.status === 403) {
                throw new Error(
                    "Authentication failed. Check your API key."
                );
            }
            if (response.status === 429) {
                throw new Error(
                    "Too many requests. Please try again later."
                );
            }
            if (response.status >= 500) {
                throw new Error(
                    "The server encountered an error. Please try again later."
                );
            }
            throw new Error(
                `The request could not be completed (HTTP ${response.status}).`
            );
        }
        return result;
    }
    form.addEventListener("submit", async function (event) {
        event.preventDefault();
        const messageText = input.value.trim();
        if (!messageText) {
            showStatus("Please enter a message.");
            return;
        }
        if (messageText.length > 5000) {
            showStatus("Message cannot exceed 5000 characters.");
            return;
        }
        if (!apiKeyInput.value.trim()) {
            showStatus("Please enter your API key.");
            apiKeyInput.focus();
            return;
        }
        addMessage("user", messageText);
        input.value = "";
        clearStatus();
        setLoading(true);
        showStatus("The AI agent is processing your request...");
        try {
            const result = await runAgent(messageText);
            const answer = extractAnswer(result);
            const agentMessage = addMessage(
                "assistant",
                answer
            );
            displayExecutionDetails(
                result,
                agentMessage
            );
            if (
                result &&
                typeof result === "object" &&
                (
                    result.requires_approval ||
                    result.pending_approval
                )
            ) {
                showStatus(
                    "This action requires human approval. Check the approval panel."
                );
            } else {
                clearStatus();
            }
        } catch (error) {
            console.error("Agent request failed:", error);
            addMessage(
                "error",
                error.message || "Unable to contact the AI agent."
            );
            showStatus(
                "The request could not be completed."
            );
        } finally {
            setLoading(false);
            input.focus();
        }
    });
})();
