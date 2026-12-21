"use strict";

const boot = JSON.parse(document.getElementById("ui-state").textContent);
let conversationList = boot.conversations || [];
let currentConversation = boot.currentConversation ?? null;
let busy = false;
let ended = false;
const messagesDiv = document.getElementById("messages");
const questionInput = document.getElementById("question");
const form = document.getElementById("question-form");
const newConversationButton = document.getElementById("new-conversation");
const conversationListElement = document.getElementById("conversation-list");

function renderUsage(data) {
    if (!data || !document.getElementById("usage-status")) return;
    const money = value => value == null ? "brak wyceny" : `~${Number(value).toFixed(6)} USD`;
    const tokens = value => value ? `${value.input} wej. / ${value.output} wyj. / ${value.total} razem` : "brak danych usage";
    const demo = boot.preview ? "DEMO · " : "";
    document.getElementById("usage-status").textContent = demo + (data.storage_ok ? "Lokalnie" : "Błąd zapisu/odczytu");
    document.getElementById("usage-last").textContent = data.last
        ? `Ostatnie (${data.last.at}): ${tokens(data.last.tokens)}; ${money(data.last.cost_usd)}${data.last.failed ? "; błąd API" : ""}`
        : "Ostatnie zapytanie: brak danych od startu procesu.";
    for (const [period, label] of [["day", "Dziś"], ["month", "Miesiąc"]]) {
        const row = data[period];
        const measuredTokens = row.requests > row.unknown_usage ? tokens(row) : "brak danych usage";
        const measuredCost = row.requests > row.unpriced ? money(row.cost_usd) : "brak wyceny";
        document.getElementById(`usage-${period}`).textContent = `${demo}${label} (UTC): ${row.requests} prób; ${measuredTokens}; znana suma ${measuredCost}${row.unpriced ? " (niepełna)" : ""}; bez usage: ${row.unknown_usage}; bez wyceny: ${row.unpriced}.`;
    }
    const limits = data.last?.limits || {};
    document.getElementById("usage-limits").textContent = "Limity z ostatniej odpowiedzi API: " +
        [ ["requests", "zapytania"], ["tokens", "tokeny"] ].map(([key, label]) =>
            `${label}: pozostało ${limits[`remaining_${key}`] ?? "—"} / ${limits[`limit_${key}`] ?? "—"}, reset ${limits[`reset_${key}`] ?? "—"}`).join("; ");
    const warning = document.getElementById("usage-warning");
    warning.hidden = !data.warning && data.storage_ok && data.warning_usd == null;
    warning.textContent = (!data.storage_ok ? "Pomiar nie jest trwale zapisywany lub plik jest nieczytelny. Sumy mogą być niepełne. " : "") +
        (data.warning ? `Osiągnięto lokalny próg miesięczny ${money(data.warning_usd)}.` : data.warning_usd != null ? `Próg miesięczny: ${money(data.warning_usd)}.` : "");
}

async function refreshUsage() {
    if (boot.preview) { renderUsage(boot.usage); return; }
    try {
        const { response, data } = await requestJSON("/api/usage");
        if (!response.ok) throw new Error();
        renderUsage(data);
    } catch (_) {
        const status = document.getElementById("usage-status");
        if (status) status.textContent = "Brak aktualnych danych";
    }
}
document.getElementById("usage-refresh")?.addEventListener("click", refreshUsage);

function showNotice(message = "") {
    const notice = document.getElementById("notice");
    notice.textContent = message;
    notice.hidden = !message;
}

function setAIStatus(state, label, description) {
    document.getElementById("ai-status").dataset.state = state;
    document.getElementById("ai-status-label").textContent = label;
    document.getElementById("ai-status-description").textContent = description;
}

function refreshEmptyState() {
    document.getElementById("welcome").hidden = messagesDiv.children.length > 0;
    document.getElementById("conversation-title").textContent = currentConversation
        ? `Konwersacja ${currentConversation}` : "Zbudujmy coś razem.";
}

function scrollToLatest() {
    const chat = document.getElementById("chat");
    chat.scrollTop = chat.scrollHeight;
}

function setBusy(value, thinking = false) {
    busy = value;
    document.getElementById("thinking").hidden = !thinking;
    form.setAttribute("aria-busy", String(value));
    document.querySelectorAll("button[data-mutation], #new-conversation, #reset-button, #exit-button, #send-button").forEach(button => {
        button.disabled = value || ended;
    });
    questionInput.disabled = value || ended;
    document.getElementById("reset-button").disabled = value || ended || !currentConversation;
    if (thinking) scrollToLatest();
}

// Text from the API, history and user input is never parsed as HTML.
function appendTextWithBreaks(parent, text) {
    String(text ?? "").split("\n").forEach((line, index) => {
        if (index) parent.appendChild(document.createElement("br"));
        parent.appendChild(document.createTextNode(line));
    });
}

function highlightPython(code) {
    const text = code.textContent;
    code.replaceChildren();
    const tokens = /#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:and|as|assert|async|await|break|class|continue|def|del|elif|else|except|False|finally|for|from|global|if|import|in|is|lambda|None|nonlocal|not|or|pass|raise|return|True|try|while|with|yield)\b|\b\d+(?:\.\d+)?\b/g;
    let position = 0;
    for (const match of text.matchAll(tokens)) {
        code.appendChild(document.createTextNode(text.slice(position, match.index)));
        const span = document.createElement("span");
        span.className = match[0].startsWith("#") ? "syntax-comment"
            : /^["']/.test(match[0]) ? "syntax-string"
            : /^\d/.test(match[0]) ? "syntax-number" : "syntax-keyword";
        span.textContent = match[0];
        code.appendChild(span);
        position = match.index + match[0].length;
    }
    code.appendChild(document.createTextNode(text.slice(position)));
}

function makeMessage(kind, technical = false) {
    const message = document.createElement("div");
    message.className = `message ${kind}-message${technical ? " message-error" : ""}`;
    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.textContent = kind === "user" ? "TY" : technical ? "!" : "FL";
    avatar.setAttribute("aria-hidden", "true");
    const main = document.createElement("div");
    main.className = "message-main";
    const header = document.createElement("div");
    header.className = "message-header";
    const name = document.createElement("strong");
    name.textContent = kind === "user" ? "Ty" : technical ? "Problem z odpowiedzią" : "Frogger AI";
    header.appendChild(name);
    const label = document.createElement("span");
    label.className = "message-label";
    label.textContent = boot.preview ? "DEMO · przykład" : technical ? "Nie zapisano w historii" : "";
    header.appendChild(label);
    const body = document.createElement("div");
    body.className = "message-body";
    main.appendChild(header);
    main.appendChild(body);
    message.appendChild(avatar);
    message.appendChild(main);
    messagesDiv.appendChild(message);
    refreshEmptyState();
    return { message, body, label };
}

function appendUserMessage(text) {
    const result = makeMessage("user");
    appendTextWithBreaks(result.body, text);
    return result;
}

function appendBotMessage(text, technical = false) {
    const result = makeMessage("bot", technical);
    String(text ?? "").split(/```/).forEach((block, index) => {
        if (index % 2 === 0) {
            appendTextWithBreaks(result.body, block);
            return;
        }
        const source = block.replace(/^python\r?\n/, "");
        const wrapper = document.createElement("div");
        wrapper.className = "code-block";
        const toolbar = document.createElement("div");
        toolbar.className = "code-toolbar";
        const language = document.createElement("span");
        language.textContent = "Python";
        const copy = document.createElement("button");
        copy.type = "button";
        copy.className = "copy-code";
        copy.textContent = "Kopiuj kod";
        copy.setAttribute("aria-label", "Skopiuj kod Python");
        copy.addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(source);
                copy.textContent = "Skopiowano";
                showNotice("Kod został skopiowany do schowka.");
            } catch (_) {
                showNotice("Schowek jest niedostępny. Zaznacz kod i skopiuj go ręcznie.");
            }
        });
        toolbar.appendChild(language);
        toolbar.appendChild(copy);
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        code.className = "language-python";
        code.textContent = source;
        pre.appendChild(code);
        wrapper.appendChild(toolbar);
        wrapper.appendChild(pre);
        result.body.appendChild(wrapper);
        if (window.hljs) {
            window.hljs.highlightElement(code);
        } else {
            highlightPython(code);
        }
    });
    return result;
}

function renderConversations(ids) {
    conversationListElement.replaceChildren();
    document.getElementById("conversation-count").textContent = String(ids.length);
    document.getElementById("no-conversations").hidden = ids.length > 0;
    ids.forEach(id => {
        const item = document.createElement("li");
        item.className = "conversation-item" + (id === currentConversation ? " active" : "");
        const name = document.createElement("button");
        name.type = "button";
        name.className = "conversation-name";
        name.dataset.mutation = "true";
        name.setAttribute("aria-current", id === currentConversation ? "true" : "false");
        const icon = document.createElement("span");
        icon.textContent = "◷";
        icon.setAttribute("aria-hidden", "true");
        const text = document.createElement("span");
        text.textContent = `Konwersacja ${id}`;
        name.appendChild(icon);
        name.appendChild(text);
        name.addEventListener("click", () => loadConversation(id));
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "delete-button";
        remove.dataset.mutation = "true";
        remove.textContent = "×";
        remove.title = "Usuń rozmowę";
        remove.setAttribute("aria-label", `Usuń konwersację ${id}`);
        remove.addEventListener("click", () => deleteConversation(id));
        item.appendChild(name);
        item.appendChild(remove);
        conversationListElement.appendChild(item);
    });
}

async function requestJSON(url, options = {}) {
    const response = await fetch(url, options);
    let data;
    try { data = await response.json(); }
    catch (_) { throw new Error("Nieprawidłowa odpowiedź serwera. Spróbuj ponownie później."); }
    return { response, data };
}

function jsonOptions(data) {
    return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) };
}

function closeSidebar() {
    document.getElementById("sidebar").classList.remove("is-open");
    document.getElementById("sidebar-backdrop").hidden = true;
    document.getElementById("menu-button").setAttribute("aria-expanded", "false");
}

function operationError() { showNotice("Nie udało się wykonać operacji. Sprawdź połączenie z aplikacją i spróbuj ponownie."); }

async function loadConversation(id) {
    if (busy || ended) return;
    setBusy(true);
    showNotice();
    try {
        const { response, data } = await requestJSON("/load_conversation", jsonOptions({ conversation_id: id }));
        if (!response.ok || !Array.isArray(data.messages)) throw new Error("Invalid response");
        currentConversation = id;
        messagesDiv.replaceChildren();
        data.messages.forEach(message => { appendUserMessage(message.user); appendBotMessage(message.bot); });
        renderConversations(conversationList);
        refreshEmptyState();
        closeSidebar();
        scrollToLatest();
    } catch (_) { operationError(); }
    finally { setBusy(false); }
}

async function createConversation() {
    const { response, data } = await requestJSON("/new_conversation", { method: "POST" });
    if (!response.ok || !Array.isArray(data.conversations) || typeof data.conversation_id !== "string") throw new Error("Invalid response");
    conversationList = data.conversations;
    currentConversation = data.conversation_id;
    messagesDiv.replaceChildren();
    renderConversations(conversationList);
    refreshEmptyState();
    closeSidebar();
}

async function createNewConversation() {
    if (busy || ended) return;
    setBusy(true);
    showNotice();
    try { await createConversation(); }
    catch (_) { operationError(); }
    finally { setBusy(false); questionInput.focus(); }
}

async function deleteConversation(id) {
    if (busy || ended || !window.confirm("Usunąć tę rozmowę? Tej operacji nie można cofnąć.")) return;
    setBusy(true);
    showNotice();
    try {
        const { response, data } = await requestJSON("/delete_conversation", jsonOptions({ conversation_id: id }));
        if (!response.ok || !Array.isArray(data.conversations)) throw new Error("Invalid response");
        conversationList = data.conversations;
        if (id === currentConversation) { currentConversation = null; messagesDiv.replaceChildren(); }
        renderConversations(conversationList);
        refreshEmptyState();
    } catch (_) { operationError(); }
    finally { setBusy(false); }
}

form.addEventListener("submit", async event => {
    event.preventDefault();
    if (busy || ended) return;
    const question = questionInput.value;
    if (!question.trim()) { showNotice("Wpisz pytanie, zanim je wyślesz."); return; }
    setBusy(true, true);
    showNotice();
    let userMessage;
    try {
        if (!currentConversation) await createConversation();
        userMessage = appendUserMessage(question);
        const { response, data } = await requestJSON("/ask", {
            method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" },
            body: `question=${encodeURIComponent(question)}`,
        });
        if (typeof data.answer !== "string") throw new Error("Invalid response");
        appendBotMessage(data.answer, !response.ok);
        if (response.ok) {
            setAIStatus("available", "Dostępny", "Ostatnia odpowiedź została wygenerowana poprawnie.");
            document.getElementById("index-status").textContent = "Odczyt i wyszukiwanie FAISS potwierdzone podczas odpowiedzi.";
            questionInput.value = "";
        } else {
            userMessage.label.textContent = "Nie zapisano w historii";
            setAIStatus("problem", "Problem", data.answer);
        }
    } catch (_) {
        const message = "Nie udało się odebrać odpowiedzi. Sprawdź połączenie z aplikacją i spróbuj ponownie. Nie ponawiamy pytania automatycznie.";
        if (userMessage) userMessage.label.textContent = "Brak potwierdzenia zapisu";
        appendBotMessage(message, true);
        setAIStatus("problem", "Problem z połączeniem", message);
    } finally { if (boot.usage) await refreshUsage(); setBusy(false); questionInput.style.height = "auto"; questionInput.focus(); scrollToLatest(); }
});

newConversationButton.addEventListener("click", createNewConversation);
document.getElementById("reset-button").addEventListener("click", async () => {
    if (busy || ended || !currentConversation || !window.confirm("Wyczyścić wszystkie wiadomości w tej rozmowie?")) return;
    setBusy(true);
    try {
        const { response, data } = await requestJSON("/reset", { method: "POST" });
        if (!response.ok || data.status !== "reset") throw new Error("Invalid response");
        messagesDiv.replaceChildren(); showNotice(); refreshEmptyState();
    } catch (_) { operationError(); }
    finally { setBusy(false); }
});

document.getElementById("exit-button").addEventListener("click", async () => {
    if (busy || ended || !window.confirm("Zakończyć tę sesję? Twoja zapisana historia pozostanie dostępna.")) return;
    setBusy(true);
    try {
        const { response, data } = await requestJSON("/exit", { method: "POST" });
        if (!response.ok || typeof data.message !== "string") throw new Error("Invalid response");
        appendBotMessage(`${data.message}\nLiczba konwersacji: ${data.conversation_count}\nLiczba zadanych pytań: ${data.questions_asked}\nSaldo OpenAI: ${data.openai_balance}`);
        ended = true;
        showNotice("Sesja zakończona. Odśwież stronę, aby rozpocząć następną.");
    } catch (_) { operationError(); }
    finally { setBusy(false); scrollToLatest(); }
});

document.querySelectorAll("[data-question]").forEach(button => button.addEventListener("click", () => {
    if (busy || ended) return;
    questionInput.value = button.dataset.question;
    questionInput.focus();
}));
questionInput.addEventListener("input", () => { questionInput.style.height = "auto"; questionInput.style.height = `${Math.min(questionInput.scrollHeight, 160)}px`; });
questionInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); form.requestSubmit(); }
});
document.getElementById("menu-button").addEventListener("click", () => {
    const open = document.getElementById("sidebar").classList.toggle("is-open");
    document.getElementById("sidebar-backdrop").hidden = !open;
    document.getElementById("menu-button").setAttribute("aria-expanded", String(open));
});
document.getElementById("sidebar-backdrop").addEventListener("click", closeSidebar);
document.getElementById("info-button").addEventListener("click", () => {
    const open = document.getElementById("info-panel").classList.toggle("is-open");
    document.getElementById("info-button").setAttribute("aria-expanded", String(open));
});
document.addEventListener("keydown", event => {
    if (event.key === "Escape") {
        closeSidebar();
        document.getElementById("info-panel").classList.remove("is-open");
        document.getElementById("info-button").setAttribute("aria-expanded", "false");
    }
});

async function initialize() {
    renderUsage(boot.usage);
    const ai = boot.ai || {};
    setAIStatus(ai.state || "unavailable", ai.label || "Nieznany status", ai.description || "Brak informacji o konfiguracji AI.");
    document.getElementById("model-name").textContent = boot.model || "Nie udostępniono";
    document.getElementById("preview-banner").hidden = !boot.preview;
    renderConversations(conversationList);
    refreshEmptyState();
    setBusy(false);
    if (boot.preview && Array.isArray(boot.demoMessages)) {
        boot.demoMessages.forEach(message => { appendUserMessage(message.user); appendBotMessage(message.bot); });
        scrollToLatest();
    } else if (currentConversation) { await loadConversation(currentConversation); }
}
const uiReady = initialize();
