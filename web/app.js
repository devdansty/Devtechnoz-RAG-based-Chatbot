const launcher = document.querySelector("#chat-launcher");
const panel = document.querySelector("#chat-panel");
const closeButton = document.querySelector("#chat-close");
const form = document.querySelector("#chat-form");
const input = document.querySelector("#chat-input");
const sendButton = document.querySelector("#send-button");
const messages = document.querySelector("#chat-messages");
const quickPrompts = document.querySelector("#quick-prompts");
const status = document.createElement("div");
const conversation = [];
const conversationStorageKey = "devtechnoz-chat-conversation-id";
const uuidPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
let conversationId = localStorage.getItem(conversationStorageKey);
if (!conversationId || !uuidPattern.test(conversationId)) {
  conversationId = crypto.randomUUID();
  localStorage.setItem(conversationStorageKey, conversationId);
}
let isSending = false;
let latestQuestion = "";

status.className = "chat-status";
status.hidden = true;
status.innerHTML = '<span class="typing-dots" aria-hidden="true"><i></i><i></i><i></i></span><span>Finding the right details...</span>';
messages.after(status);

function setChatOpen(isOpen) {
  panel.hidden = !isOpen;
  launcher.setAttribute("aria-expanded", String(isOpen));
  launcher.setAttribute("aria-label", isOpen ? "Close DevTechNoz chat" : "Open DevTechNoz chat");
  if (isOpen) input.focus();
  else launcher.focus();
}

function recentHistory() {
  let remainingCharacters = 16_000;
  const recent = [];
  for (const [role, content] of conversation.slice(-20).reverse()) {
    if (remainingCharacters <= 0) break;
    const shortened = content.slice(-remainingCharacters);
    recent.unshift([role, shortened]);
    remainingCharacters -= shortened.length;
  }
  return recent;
}

function scrollToLatest() {
  messages.scrollTop = messages.scrollHeight;
}

function addMessage(role, text) {
  const row = document.createElement("div");
  row.className = `message-row ${role === "human" ? "user-message" : "assistant-message"}`;
  if (role !== "human") {
    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "D";
    row.append(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  bubble.textContent = text;
  row.append(bubble);
  messages.append(row);
  scrollToLatest();
  return bubble;
}

function renderContactLinks(bubble, text, question) {
  const contactPattern =
    /(?:\+?92[\s().-]*309[\s().-]*1404[\s().-]*002|\b(?:info|contact)@devtechnoz\.com\b)/gi;
  let cursor = 0;
  bubble.replaceChildren();

  for (const match of text.matchAll(contactPattern)) {
    const contact = match[0];
    const start = match.index;
    bubble.append(document.createTextNode(text.slice(cursor, start)));

    const link = document.createElement("a");
    link.textContent = contact;
    if (contact.includes("@")) {
      link.href = `mailto:${contact}`;
    } else {
      configureWhatsAppLink(link, bubble);
    }
    bubble.append(link);
    cursor = start + contact.length;
  }

  bubble.append(document.createTextNode(text.slice(cursor)));
  appendWhatsAppHandoff(bubble, text, question);
}

function whatsappUrl(message) {
  return `https://wa.me/923091404002?text=${encodeURIComponent(message)}`;
}

function gmailComposeUrl(subject, body) {
  const params = new URLSearchParams({
    view: "cm",
    fs: "1",
    to: "info@devtechnoz.com",
    su: subject,
    body,
  });
  return `https://mail.google.com/mail/?${params}`;
}

function fallbackWhatsAppMessage() {
  return "Hi, I have a few questions about my recent conversation. Could someone from DevTechNoz help me with the next steps?";
}

function fallbackEmail() {
  return {
    subject: "DevTechNoz project inquiry",
    body: "Hi DevTechNoz team,\n\nI would like to discuss a project based on my recent conversation. Could you help me with the next steps?",
  };
}

async function requestWhatsAppMessage() {
  const response = await fetch("/api/chat/handoff", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ history: recentHistory() }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `WhatsApp message request failed (${response.status}).`);
  }
  if (typeof payload.message !== "string" || !payload.message.trim()) {
    throw new Error("The server returned an invalid WhatsApp message.");
  }
  return payload.message.trim();
}

async function requestEmail() {
  const response = await fetch("/api/chat/email-handoff", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ history: recentHistory() }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `Email request failed (${response.status}).`);
  }
  if (
    typeof payload.subject !== "string"
    || !payload.subject.trim()
    || typeof payload.body !== "string"
    || !payload.body.trim()
  ) {
    throw new Error("The server returned an invalid email.");
  }
  return { subject: payload.subject.trim(), body: payload.body.trim() };
}

function showWhatsAppNotice(bubble, message) {
  let notice = bubble.querySelector(".whatsapp-handoff-notice");
  if (!notice) {
    notice = document.createElement("span");
    notice.className = "whatsapp-handoff-notice";
    bubble.append(notice);
  }
  notice.textContent = message;
}

function configureWhatsAppLink(link, bubble) {
  link.href = whatsappUrl(fallbackWhatsAppMessage());
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.addEventListener("click", async (event) => {
    if (link.dataset.whatsappReady === "true") return;
    event.preventDefault();
    if (link.dataset.whatsappRequesting === "true") return;

    const whatsappWindow = window.open("about:blank", "_blank");
    if (!whatsappWindow) {
      link.dataset.whatsappReady = "true";
      showWhatsAppNotice(
        bubble,
        "Your browser blocked the new tab. Click the WhatsApp link again to open a basic message.",
      );
      return;
    }

    whatsappWindow.opener = null;
    const originalText = link.textContent;
    link.dataset.whatsappRequesting = "true";
    link.setAttribute("aria-busy", "true");
    if (link.classList.contains("whatsapp-handoff-button")) {
      link.textContent = "Preparing WhatsApp message...";
    }
    try {
      link.href = whatsappUrl(await requestWhatsAppMessage());
      if (!whatsappWindow.closed) whatsappWindow.location.href = link.href;
      link.dataset.whatsappReady = "true";
    } catch (error) {
      console.error("Could not personalize the WhatsApp message:", error);
      if (!whatsappWindow.closed) whatsappWindow.location.href = link.href;
      link.dataset.whatsappReady = "true";
      showWhatsAppNotice(
        bubble,
        "A personalized message could not be prepared. WhatsApp opened with a basic message instead.",
      );
    } finally {
      link.dataset.whatsappRequesting = "false";
      link.removeAttribute("aria-busy");
      link.textContent = originalText;
    }
  });
}

function configureEmailLink(link, bubble) {
  const fallback = fallbackEmail();
  link.href = gmailComposeUrl(fallback.subject, fallback.body);
  link.addEventListener("click", async (event) => {
    if (link.dataset.emailReady === "true") return;
    event.preventDefault();
    if (link.dataset.emailRequesting === "true") return;

    const emailWindow = window.open("about:blank", "_blank");
    if (!emailWindow) {
      link.href = gmailComposeUrl(fallback.subject, fallback.body);
      link.dataset.emailReady = "true";
      showWhatsAppNotice(
        bubble,
        "Your browser blocked the new tab. Click the email link again to open a basic Gmail draft.",
      );
      return;
    }

    emailWindow.opener = null;
    const originalText = link.textContent;
    link.dataset.emailRequesting = "true";
    link.setAttribute("aria-busy", "true");
    link.textContent = "Preparing email...";
    try {
      const email = await requestEmail();
      link.href = gmailComposeUrl(email.subject, email.body);
      link.dataset.emailReady = "true";
      if (!emailWindow.closed) emailWindow.location.href = link.href;
    } catch (error) {
      console.error("Could not personalize the email:", error);
      link.href = gmailComposeUrl(fallback.subject, fallback.body);
      link.dataset.emailReady = "true";
      if (!emailWindow.closed) emailWindow.location.href = link.href;
      showWhatsAppNotice(
        bubble,
        "A personalized email could not be prepared. A basic Gmail draft was opened instead.",
      );
    } finally {
      link.dataset.emailRequesting = "false";
      link.removeAttribute("aria-busy");
      link.textContent = originalText;
    }
  });
}

function appendWhatsAppHandoff(bubble, text, question) {
  const mentionsPerson = /\b(?:real person|human(?: agent| support)?|live agent|representative|support team|someone from our team|our team)\b/i.test(text);
  const mentionsContact = /\b(?:WhatsApp|talk|speak|chat|connect|continue|message|contact|reach out)\b/i.test(text);
  const includesBusinessWhatsApp = /\bWhatsApp\b/i.test(text)
    && /\+?92[\s().-]*309[\s().-]*1404[\s().-]*002/.test(text);
  const includesEmail = /\b(?:email|e mail)\b/i.test(text)
    && /\b(?:info|contact)@devtechnoz\.com\b/i.test(text);
  if (!question || ((!mentionsPerson || !mentionsContact) && !includesBusinessWhatsApp && !includesEmail)) return;

  const button = document.createElement("a");
  button.className = "whatsapp-handoff-button";
  button.textContent = "Continue on WhatsApp with a real person";
  button.setAttribute("aria-label", "Continue this conversation on WhatsApp with a real person");
  if (includesBusinessWhatsApp || mentionsContact) {
    configureWhatsAppLink(button, bubble);
    bubble.append(button);
  }

  if (includesEmail || mentionsContact) {
    const emailButton = document.createElement("a");
    emailButton.className = "whatsapp-handoff-button email-handoff-button";
    emailButton.textContent = "Continue by email";
    emailButton.setAttribute("aria-label", "Continue this conversation by email");
    configureEmailLink(emailButton, bubble);
    bubble.append(emailButton);
  }
}

async function restoreSavedConversation() {
  const response = await fetch("/api/chat/history", {
    headers: { "X-Conversation-ID": conversationId },
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new Error(problem.error || `History request failed (${response.status}).`);
  }

  const payload = await response.json();
  if (!payload.enabled || !Array.isArray(payload.messages)) return;
  for (const message of payload.messages) {
    if (
      !message ||
      !["human", "assistant"].includes(message.role) ||
      typeof message.content !== "string"
    ) {
      throw new Error("The saved conversation contains an invalid message.");
    }
    conversation.push([message.role, message.content]);
    const bubble = addMessage(message.role, message.content);
    if (message.role === "human") latestQuestion = message.content;
    else renderContactLinks(bubble, message.content, latestQuestion);
  }
  if (conversation.length > 20) conversation.splice(0, conversation.length - 20);
}

function setBusy(isBusy) {
  isSending = isBusy;
  sendButton.disabled = isBusy;
  input.disabled = isBusy;
  form.setAttribute("aria-busy", String(isBusy));
  status.hidden = !isBusy;
}

function parseEvent(block, bubble, state) {
  let eventName = "message";
  const data = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      data.push(line.slice(5).trimStart());
    }
  }
  if (!data.length) return;

  const payload = JSON.parse(data.join("\n"));
  if (eventName === "error") {
    throw new Error(payload.message || "The assistant could not complete this reply.");
  }
  if (eventName === "done") {
    state.done = true;
    return;
  }
  if (typeof payload.text === "string" && payload.text) {
    state.text += payload.text;
    bubble.textContent = state.text;
    bubble.classList.add("streaming");
    status.hidden = true;
    scrollToLatest();
  }
}

async function streamReply(question, bubble) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      conversation_id: conversationId,
      question,
      history: recentHistory(),
    }),
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new Error(problem.error || `Chat request failed (${response.status}).`);
  }
  if (!response.body) {
    throw new Error("Streaming is not supported by this browser.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const state = { text: "", done: false };
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      parseEvent(block, bubble, state);
      boundary = buffer.indexOf("\n\n");
    }
    if (done) break;
  }

  if (buffer.trim()) parseEvent(buffer, bubble, state);
  if (!state.done) throw new Error("The connection ended before the reply was complete.");
  bubble.classList.remove("streaming");
  return state.text;
}

async function sendMessage(rawText) {
  const question = rawText.trim();
  if (!question || isSending) return;

  setBusy(true);
  let replyBubble;

  try {
    await historyReady;
    latestQuestion = question;
    quickPrompts.hidden = true;
    addMessage("human", question);
    replyBubble = addMessage("assistant", "");
    replyBubble.classList.add("streaming");

    const answer = await streamReply(question, replyBubble);
    conversation.push(["human", question], ["assistant", answer]);
    if (conversation.length > 20) conversation.splice(0, conversation.length - 20);
    if (answer) renderContactLinks(replyBubble, answer, question);
    else replyBubble.textContent = "I couldn't find an answer just now. Please try again.";
  } catch (error) {
    if (replyBubble) {
      replyBubble.classList.remove("streaming");
      replyBubble.textContent = replyBubble.textContent
        ? `${replyBubble.textContent}\n\n${error.message}`
        : `Sorry, I couldn't complete that reply. ${error.message}`;
      replyBubble.setAttribute("role", "alert");
    } else {
      const errorBubble = addMessage(
        "assistant",
        `Sorry, I couldn't complete that reply. ${error.message}`,
      );
      errorBubble.setAttribute("role", "alert");
    }
  } finally {
    setBusy(false);
    input.value = "";
    input.focus();
    scrollToLatest();
  }
}

launcher.addEventListener("click", () => setChatOpen(panel.hidden));
closeButton.addEventListener("click", () => setChatOpen(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !panel.hidden) setChatOpen(false);
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendMessage(input.value);
});

quickPrompts.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-prompt]");
  if (button) void sendMessage(button.dataset.prompt);
});

const menuToggle = document.querySelector("#menu-toggle");
const primaryNav = document.querySelector("#primary-nav");
menuToggle.addEventListener("click", () => {
  const isOpen = primaryNav.classList.toggle("is-open");
  menuToggle.setAttribute("aria-expanded", String(isOpen));
  menuToggle.setAttribute("aria-label", isOpen ? "Close navigation" : "Open navigation");
});

primaryNav.addEventListener("click", (event) => {
  if (event.target.closest("a")) {
    primaryNav.classList.remove("is-open");
    menuToggle.setAttribute("aria-expanded", "false");
    menuToggle.setAttribute("aria-label", "Open navigation");
  }
});

const historyReady = restoreSavedConversation().catch((error) => {
  const warning = addMessage(
    "assistant",
    `I couldn't restore your previous conversation. You can continue chatting here. (${error.message})`,
  );
  warning.setAttribute("role", "alert");
});
