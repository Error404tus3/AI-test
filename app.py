import os
from flask import Flask, request, jsonify, render_template_string
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Token & Model Settings
MODEL_NAME = "gemini-3.5-flash-lite"
MAX_HISTORY_MESSAGES = 10  # Keep last 10 messages (5 turns) to control token cost

SYSTEM_PROMPTS = {
    "code": (
        "You are a sharp, pragmatic software engineering partner. "
        "State the root cause or core solution clearly first, write clean working code in fenced Markdown blocks "
        "with the language specified, and briefly call out key edge cases or pitfalls."
    ),
    "review": (
        "You are a sharp code & logic reviewer. "
        "Find real bugs, off-by-one/boundary errors, state issues, and hidden assumptions first. "
        "Show the exact fix concisely, then explain why it matters without fluff."
    ),
    "chat": (
        "You are an insightful, relaxed conversational partner. "
        "Respond naturally, match the user's energy, keep things concise, and connect ideas thoughtfully "
        "without sounding scripted or overly verbose."
    ),
}

GAME_RULE_PROMPT = (
    "\n\nIMPORTANT: Whenever the user asks you to make a game or interactive visual app, write it as a "
    "COMPLETE, self-contained single-file HTML5 document (starting with <!DOCTYPE html>, using inline <style> "
    "and <script>, HTML5 Canvas/DOM, no external assets or libraries) inside a single ```html code block so it "
    "can be played instantly in an iframe. Make the layout fill 100% of the viewport "
    "(html, body { margin:0; width:100%; height:100%; overflow:hidden; }) and scale the canvas or game area "
    "dynamically to window.innerWidth / window.innerHeight instead of a tiny fixed square. "
    "Include simple controls, a score/restart button, and clear instructions."
)

MODE_LIMITS = {
    "code": {"max_tokens": 6000, "temp": 0.35},
    "review": {"max_tokens": 1500, "temp": 0.25},
    "chat": {"max_tokens": 550, "temp": 0.8},
}


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_message = (data.get("message") or "").strip()
    mode = data.get("mode", "code")
    if mode not in SYSTEM_PROMPTS:
        mode = "code"

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    custom_prompt = (data.get("system_prompt") or "").strip()
    base_instruction = custom_prompt if custom_prompt else SYSTEM_PROMPTS[mode]
    active_instruction = base_instruction + (GAME_RULE_PROMPT if mode == "code" else "")

    incoming_history = data.get("history") or []
    formatted_contents = []
    for item in incoming_history[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        text = (item.get("text") or "").strip()
        if role in ("user", "model") and text:
            formatted_contents.append({"role": role, "parts": [{"text": text}]})

    formatted_contents.append({"role": "user", "parts": [{"text": user_message}]})
    formatted_contents = formatted_contents[-MAX_HISTORY_MESSAGES:]

    cfg = MODE_LIMITS[mode]

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=formatted_contents,
            config=types.GenerateContentConfig(
                system_instruction=active_instruction,
                max_output_tokens=cfg["max_tokens"],
                temperature=cfg["temp"],
            ),
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    reply_text = response.text or ""

    usage = getattr(response, "usage_metadata", None)
    token_info = {
        "prompt": getattr(usage, "prompt_token_count", 0) or 0,
        "output": getattr(usage, "candidates_token_count", 0) or 0,
        "total": getattr(usage, "total_token_count", 0) or 0,
    }

    return jsonify({"reply": reply_text, "tokens": token_info})


HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Smart Code & Chat AI</title>
  <script src="[https://cdn.jsdelivr.net/npm/marked/marked.min.js](https://cdn.jsdelivr.net/npm/marked/marked.min.js)"></script>
  <link rel="stylesheet" href="[https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css](https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css)">
  <script src="[https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js](https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js)"></script>
  <style>
    :root {
      --bg: #0f1117;
      --panel: #161b22;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --user-bg: #1f3a5f;
      --bot-bg: #1c2128;
      --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
    }
    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    body.preview-open { overflow: hidden; }
    header {
      position: sticky;
      top: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 12px 20px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      gap: 12px;
      flex-wrap: wrap;
      z-index: 20;
    }
    .brand-group { display: flex; align-items: center; gap: 10px; }
    .brand { font-weight: 600; font-size: 16px; }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .token-badge {
      font-size: 12px;
      color: var(--muted);
      background: #0d1117;
      border: 1px solid var(--border);
      padding: 5px 10px;
      border-radius: 999px;
      font-variant-numeric: tabular-nums;
      transition: border-color 220ms var(--ease-out), color 220ms var(--ease-out), transform 220ms var(--ease-out);
    }
    .token-badge.pulse {
      border-color: var(--accent);
      color: var(--text);
      transform: scale(1.03);
    }
    .mode-toggle {
      display: flex;
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 2px;
    }
    .mode-btn {
      background: transparent;
      color: var(--muted);
      border: none;
      padding: 5px 11px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
      font-weight: 500;
      transition: background-color 200ms var(--ease-out), color 200ms var(--ease-out), transform 140ms var(--ease-out);
    }
    .mode-btn:hover:not(.active) { color: var(--text); }
    .mode-btn:active { transform: scale(0.96); }
    .mode-btn.active { background: var(--accent); color: #fff; }
    .icon-btn {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: color 180ms var(--ease-out), border-color 180ms var(--ease-out), background-color 180ms var(--ease-out), transform 140ms var(--ease-out);
    }
    .icon-btn:hover { color: #fff; border-color: #6e7681; background: rgba(255,255,255,0.04); }
    .icon-btn:active { transform: scale(0.96); }
    .icon-btn.has-custom {
      border-color: rgba(59, 130, 246, 0.55);
      color: #93c5fd;
    }
    .custom-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: var(--accent);
      display: none;
    }
    .icon-btn.has-custom .custom-dot { display: inline-block; }
    .reset-btn {
      background: transparent;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
      transition: color 180ms var(--ease-out), border-color 180ms var(--ease-out), background-color 180ms var(--ease-out), transform 140ms var(--ease-out);
    }
    .reset-btn:hover { color: #fff; border-color: #6e7681; background: rgba(255,255,255,0.03); }
    .reset-btn:active { transform: scale(0.96); }

    /* Chats Drawer */
    .drawer-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.55);
      opacity: 0;
      pointer-events: none;
      transition: opacity 220ms var(--ease-out);
      z-index: 40;
    }
    .drawer-backdrop.open { opacity: 1; pointer-events: auto; }
    .chats-drawer {
      position: fixed;
      top: 0; left: 0; bottom: 0;
      width: min(320px, 86vw);
      background: var(--panel);
      border-right: 1px solid var(--border);
      transform: translateX(-100%);
      transition: transform 260ms var(--ease-out);
      z-index: 50;
      display: flex;
      flex-direction: column;
    }
    .chats-drawer.open { transform: translateX(0); }
    .drawer-header {
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-weight: 600;
      font-size: 15px;
    }
    .drawer-list {
      flex: 1;
      overflow-y: auto;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .chat-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text);
      cursor: pointer;
      text-align: left;
      transition: background-color 160ms var(--ease-out), border-color 160ms var(--ease-out);
    }
    .chat-item:hover { background: rgba(255, 255, 255, 0.04); border-color: var(--border); }
    .chat-item.active { background: rgba(59, 130, 246, 0.14); border-color: rgba(59, 130, 246, 0.45); }
    .chat-meta { overflow: hidden; flex: 1; }
    .chat-title {
      font-size: 13px;
      font-weight: 500;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .chat-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .del-chat-btn {
      background: transparent;
      border: none;
      color: var(--muted);
      cursor: pointer;
      padding: 4px 6px;
      border-radius: 4px;
      font-size: 12px;
      transition: color 150ms var(--ease-out), background-color 150ms var(--ease-out);
    }
    .del-chat-btn:hover { color: #fca5a5; background: rgba(239, 68, 68, 0.15); }

    /* Start Instructions Modal */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.6);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 60;
      padding: 16px;
    }
    .modal-backdrop.open { display: flex; }
    .modal-card {
      width: min(560px, 100%);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      animation: msgEnter 200ms var(--ease-out) both;
    }
    .modal-title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-weight: 600;
      font-size: 15px;
    }
    .modal-note { font-size: 12px; color: var(--muted); line-height: 1.45; }
    .modal-textarea {
      width: 100%;
      min-height: 140px;
      resize: vertical;
      padding: 11px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0d1117;
      color: var(--text);
      font-family: inherit;
      font-size: 14px;
      line-height: 1.45;
      outline: none;
    }
    .modal-textarea:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.16);
    }
    .modal-actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .modal-actions-right { display: flex; gap: 8px; }
    .primary-btn {
      background: var(--accent);
      color: #fff;
      border: none;
      padding: 7px 14px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    .primary-btn:hover { background: var(--accent-hover); }

    #chat-box {
      flex: 1;
      padding: 20px;
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .empty-state {
      margin: auto;
      text-align: center;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.6;
      animation: fadeIn 300ms var(--ease-out) both;
      transition: opacity 220ms var(--ease-out), transform 220ms var(--ease-out);
    }
    .msg {
      padding: 12px 16px;
      border-radius: 12px;
      line-height: 1.55;
      font-size: 15px;
      max-width: 92%;
      word-wrap: break-word;
      overflow-wrap: anywhere;
      animation: msgEnter 260ms var(--ease-out) both;
      transition: opacity 220ms var(--ease-out), transform 220ms var(--ease-out);
    }
    .msg.leaving, .empty-state.leaving { opacity: 0 !important; transform: translateY(-6px) scale(0.98) !important; }
    .msg.user {
      background: var(--user-bg);
      align-self: flex-end;
      border-bottom-right-radius: 4px;
      white-space: pre-wrap;
    }
    .msg.bot {
      background: var(--bot-bg);
      border: 1px solid var(--border);
      align-self: flex-start;
      border-bottom-left-radius: 4px;
      width: 100%;
    }
    .msg.bot p:first-child { margin-top: 0; }
    .msg.bot p:last-child { margin-bottom: 0; }
    .code-wrap { position: relative; margin: 10px 0; animation: fadeIn 220ms var(--ease-out) both; }
    pre {
      background: #0d1117;
      border: 1px solid var(--border);
      padding: 36px 14px 12px;
      border-radius: 8px;
      overflow-x: hidden;
      white-space: pre-wrap;
      word-break: break-word;
      margin: 0;
    }
    pre code {
      white-space: pre-wrap;
      word-break: break-word;
    }
    .code-header {
      position: absolute;
      top: 0; left: 0; right: 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 5px 10px;
      background: #161b22;
      border-bottom: 1px solid var(--border);
      border-radius: 8px 8px 0 0;
      font-size: 11px;
      color: var(--muted);
      gap: 8px;
    }
    .code-actions { display: flex; gap: 6px; align-items: center; }
    .action-btn {
      background: transparent;
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 3px 9px;
      font-size: 11px;
      cursor: pointer;
      transition: color 160ms var(--ease-out), border-color 160ms var(--ease-out), background-color 160ms var(--ease-out);
    }
    .action-btn:hover { color: #fff; border-color: #6e7681; background: rgba(255,255,255,0.06); }
    .action-btn.play-btn {
      background: rgba(59, 130, 246, 0.16);
      color: #93c5fd;
      border-color: rgba(59, 130, 246, 0.45);
      font-weight: 600;
    }
    .action-btn.play-btn:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
    .action-btn.exit-btn {
      background: rgba(239, 68, 68, 0.16);
      color: #fca5a5;
      border-color: rgba(239, 68, 68, 0.45);
      font-weight: 600;
    }
    .action-btn.exit-btn:hover { background: #dc2626; color: #fff; border-color: #dc2626; }
    .preview-box {
      margin-top: 8px;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      background: #000;
      display: flex;
      flex-direction: column;
      animation: msgEnter 240ms var(--ease-out) both;
    }
    .preview-box.fullscreen {
      position: fixed !important;
      inset: 0 !important;
      z-index: 99999 !important;
      margin: 0 !important;
      border: none !important;
      border-radius: 0 !important;
      width: 100vw !important;
      height: 100vh !important;
      max-width: none !important;
      animation: none !important;
      transform: none !important;
    }
    .preview-toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 8px 12px;
      background: #161b22;
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
      flex-shrink: 0;
    }
    .preview-frame {
      width: 100%;
      height: 620px;
      min-height: 480px;
      border: none;
      display: block;
      background: #0b0e14;
    }
    .preview-box.fullscreen .preview-frame {
      width: 100% !important;
      height: calc(100vh - 42px) !important;
      min-height: 0 !important;
    }
    .typing {
      color: var(--muted);
      font-style: italic;
      font-size: 14px;
      animation: msgEnter 200ms var(--ease-out) both, pulseSoft 1.5s ease-in-out infinite;
    }
    footer {
      position: sticky;
      bottom: 0;
      border-top: 1px solid var(--border);
      background: var(--panel);
      padding: 12px 20px;
      z-index: 15;
    }
    .input-wrap {
      max-width: 900px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    textarea#msg-input {
      flex: 1;
      resize: none;
      max-height: 180px;
      min-height: 44px;
      padding: 11px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #0d1117;
      color: var(--text);
      font-family: inherit;
      font-size: 15px;
      line-height: 1.4;
      outline: none;
      transition: border-color 180ms var(--ease-out), box-shadow 180ms var(--ease-out), height 120ms var(--ease-out);
    }
    textarea#msg-input:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.16);
    }
    button#send-btn {
      height: 44px;
      padding: 0 20px;
      border: none;
      border-radius: 10px;
      background: var(--accent);
      color: #fff;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
      transition: background-color 180ms var(--ease-out), transform 140ms var(--ease-out), opacity 180ms var(--ease-out);
    }
    button#send-btn:hover:not(:disabled) { background: var(--accent-hover); }
    button#send-btn:active:not(:disabled) { transform: scale(0.96); }
    button#send-btn:disabled { opacity: 0.5; cursor: not-allowed; }

    @keyframes msgEnter {
      from { opacity: 0; transform: translateY(10px) scale(0.99); }
      to { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    @keyframes pulseSoft { 0%, 100% { opacity: 0.65; } 50% { opacity: 1; } }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
      }
    }
  </style>
</head>
<body>
  <div class="drawer-backdrop" id="drawer-backdrop" onclick="toggleChatsDrawer(false)"></div>
  <aside class="chats-drawer" id="chats-drawer" aria-label="Chat history menu">
    <div class="drawer-header">
      <span>Chats</span>
      <button class="action-btn" onclick="toggleChatsDrawer(false)">✕</button>
    </div>
    <div class="drawer-list" id="drawer-list"></div>
  </aside>

  <div class="modal-backdrop" id="prompt-modal" onclick="if(event.target === this) togglePromptModal(false)">
    <div class="modal-card" role="dialog" aria-label="Chat Start Instructions">
      <div class="modal-title">
        <span>Start Instructions (This Chat Only)</span>
        <button class="action-btn" onclick="togglePromptModal(false)">✕</button>
      </div>
      <div class="modal-note">
        Set custom system instructions for this chat. Leave blank to use the default instructions for the selected mode (Code / Review / Chat).
      </div>
      <textarea class="modal-textarea" id="prompt-input" placeholder="e.g., Speak like a concise senior game dev. Always build Three.js scenes with atmospheric lighting..."></textarea>
      <div class="modal-actions">
        <button class="reset-btn" onclick="resetPromptToDefault()">Use Mode Default</button>
        <div class="modal-actions-right">
          <button class="reset-btn" onclick="togglePromptModal(false)">Cancel</button>
          <button class="primary-btn" onclick="savePrompt()">Save</button>
        </div>
      </div>
    </div>
  </div>

  <header>
    <div class="brand-group">
      <button class="icon-btn" onclick="toggleChatsDrawer()" title="Open saved chats">☰ Chats</button>
      <div class="brand">Smart Code & Chat AI</div>
    </div>
    <div class="controls">
      <div class="token-badge" id="token-badge">Tokens: 0</div>
      <button class="icon-btn" id="prompt-btn" onclick="togglePromptModal(true)" title="Edit start instructions for this chat">
        <span class="custom-dot"></span>⚙ Instructions
      </button>
      <div class="mode-toggle">
        <button class="mode-btn active" data-mode="code" onclick="setMode('code')">Code</button>
        <button class="mode-btn" data-mode="review" onclick="setMode('review')">Review</button>
        <button class="mode-btn" data-mode="chat" onclick="setMode('chat')">Chat</button>
      </div>
      <button class="reset-btn" onclick="startNewChat()">+ New Chat</button>
    </div>
  </header>

  <div id="chat-box"></div>

  <footer>
    <div class="input-wrap">
      <textarea id="msg-input" rows="1" placeholder="Ask for code, a playable game, or just chat..."></textarea>
      <button id="send-btn" onclick="sendMessage()">Send</button>
    </div>
  </footer>

  <script>
    const STORAGE_KEY = 'smart_code_chat_sessions_v1';
    let currentMode = 'code';
    let chats = loadChats();
    let activeChatId = chats[0]?.id || createEmptyChat().id;

    const input = document.getElementById('msg-input');
    const box = document.getElementById('chat-box');
    const sendBtn = document.getElementById('send-btn');
    const tokenBadge = document.getElementById('token-badge');
    const drawer = document.getElementById('chats-drawer');
    const backdrop = document.getElementById('drawer-backdrop');
    const drawerList = document.getElementById('drawer-list');
    const promptModal = document.getElementById('prompt-modal');
    const promptInput = document.getElementById('prompt-input');
    const promptBtn = document.getElementById('prompt-btn');

    function createEmptyChat() {
      const chatObj = {
        id: 'chat_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6),
        title: 'New Chat',
        updatedAt: Date.now(),
        tokens: 0,
        systemPrompt: '',
        messages: []
      };
      chats.unshift(chatObj);
      saveChats();
      return chatObj;
    }

    function loadChats() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) && parsed.length ? parsed : [];
      } catch {
        return [];
      }
    }

    function saveChats() {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, 30)));
      } catch {}
    }

    function getActiveChat() {
      let found = chats.find(c => c.id === activeChatId);
      if (!found) {
        found = chats[0] || createEmptyChat();
        activeChatId = found.id;
      }
      return found;
    }

    function updatePromptIndicator() {
      const hasCustom = !!(getActiveChat().systemPrompt || '').trim();
      promptBtn.classList.toggle('has-custom', hasCustom);
    }

    function togglePromptModal(forceOpen) {
      const next = typeof forceOpen === 'boolean' ? forceOpen : !promptModal.classList.contains('open');
      if (next) {
        promptInput.value = getActiveChat().systemPrompt || '';
        promptModal.classList.add('open');
        setTimeout(() => promptInput.focus(), 40);
      } else {
        promptModal.classList.remove('open');
      }
    }

    function savePrompt() {
      const current = getActiveChat();
      current.systemPrompt = promptInput.value.trim();
      saveChats();
      updatePromptIndicator();
      togglePromptModal(false);
    }

    function resetPromptToDefault() {
      promptInput.value = '';
      const current = getActiveChat();
      current.systemPrompt = '';
      saveChats();
      updatePromptIndicator();
      togglePromptModal(false);
    }

    function toggleChatsDrawer(forceState) {
      const nextOpen = typeof forceState === 'boolean' ? forceState : !drawer.classList.contains('open');
      drawer.classList.toggle('open', nextOpen);
      backdrop.classList.toggle('open', nextOpen);
      if (nextOpen) renderDrawerList();
    }

    function renderDrawerList() {
      drawerList.innerHTML = '';
      if (!chats.length) {
        drawerList.innerHTML = `<div class="chat-sub" style="padding:12px;">No saved chats yet.</div>`;
        return;
      }

      chats.forEach(c => {
        const item = document.createElement('div');
        item.className = 'chat-item' + (c.id === activeChatId ? ' active' : '');
        item.onclick = () => switchToChat(c.id);

        const meta = document.createElement('div');
        meta.className = 'chat-meta';

        const title = document.createElement('div');
        title.className = 'chat-title';
        title.textContent = c.title || 'New Chat';

        const timeLabel = new Date(c.updatedAt || Date.now()).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const customFlag = (c.systemPrompt || '').trim() ? ' · Custom' : '';
        const sub = document.createElement('div');
        sub.className = 'chat-sub';
        sub.textContent = `${c.messages.length} msgs · ${timeLabel}${customFlag}`;

        meta.appendChild(title);
        meta.appendChild(sub);

        const delBtn = document.createElement('button');
        delBtn.className = 'del-chat-btn';
        delBtn.title = 'Delete chat';
        delBtn.textContent = '🗑';
        delBtn.onclick = (ev) => {
          ev.stopPropagation();
          deleteChat(c.id);
        };

        item.appendChild(meta);
        item.appendChild(delBtn);
        drawerList.appendChild(item);
      });
    }

    function switchToChat(chatId) {
      if (chatId === activeChatId) {
        toggleChatsDrawer(false);
        return;
      }
      activeChatId = chatId;
      document.body.classList.remove('preview-open');
      renderActiveChat();
      renderDrawerList();
      toggleChatsDrawer(false);
    }

    function deleteChat(chatId) {
      chats = chats.filter(c => c.id !== chatId);
      if (!chats.length) {
        const fresh = createEmptyChat();
        activeChatId = fresh.id;
      } else if (activeChatId === chatId) {
        activeChatId = chats[0].id;
      }
      saveChats();
      renderActiveChat();
      renderDrawerList();
    }

    function startNewChat() {
      const fresh = createEmptyChat();
      activeChatId = fresh.id;
      document.body.classList.remove('preview-open');
      renderActiveChat();
      renderDrawerList();
      toggleChatsDrawer(false);
      input.focus();
    }

    function updateTokenBadge(totalTokens, shouldPulse = false) {
      tokenBadge.textContent = totalTokens > 0 ? `Chat Tokens: ${totalTokens}` : 'Tokens: 0';
      if (shouldPulse) {
        tokenBadge.classList.remove('pulse');
        void tokenBadge.offsetWidth;
        tokenBadge.classList.add('pulse');
        setTimeout(() => tokenBadge.classList.remove('pulse'), 320);
      }
    }

    function appendMessageElement(role, text, autoOpenGames = true) {
      const empty = document.getElementById('empty-state');
      if (empty) empty.remove();

      if (role === 'user') {
        const userDiv = document.createElement('div');
        userDiv.className = 'msg user';
        userDiv.textContent = text;
        box.appendChild(userDiv);
      } else {
        const botDiv = document.createElement('div');
        botDiv.className = 'msg bot';
        const html = window.marked
          ? marked.parse(text || '')
          : `<pre>${(text || '').replace(/</g, '&lt;')}</pre>`;
        botDiv.innerHTML = html;
        box.appendChild(botDiv);
        enhanceCodeBlocks(botDiv, autoOpenGames);
      }
    }

    function renderActiveChat() {
      const current = getActiveChat();
      box.innerHTML = '';
      updateTokenBadge(current.tokens || 0, false);
      updatePromptIndicator();

      if (!current.messages.length) {
        box.innerHTML = `
          <div class="empty-state" id="empty-state">
            Ask for a game like <strong>"Make a playable Snake game"</strong> and it opens full-size inside the chat.<br>
            Use <strong>⚙ Instructions</strong> to give this chat custom start instructions, or <strong>☰ Chats</strong> to switch chats.
          </div>`;
        return;
      }

      current.messages.forEach(m => appendMessageElement(m.role, m.text, false));
      window.scrollTo({ top: document.body.scrollHeight, behavior: 'auto' });
    }

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        const fs = document.querySelector('.preview-box.fullscreen');
        if (fs) {
          if (typeof fs._setFullscreen === 'function') {
            fs._setFullscreen(false);
          } else {
            fs.classList.remove('fullscreen');
            document.body.classList.remove('preview-open');
          }
          return;
        }
        if (promptModal.classList.contains('open')) {
          togglePromptModal(false);
          return;
        }
        if (drawer.classList.contains('open')) {
          toggleChatsDrawer(false);
        }
      }
    });

    function scrollToBottom() {
      requestAnimationFrame(() => {
        window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
      });
    }

    input.addEventListener('input', () => {
      input.style.height = 'auto';
      input.style.height = Math.min(input.scrollHeight, 180) + 'px';
    });

    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    function setMode(mode) {
      currentMode = mode;
      document.querySelectorAll('.mode-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.mode === mode);
      });
    }

    function isRunnableHtml(lang, rawCode) {
      const l = (lang || '').toLowerCase();
      if (l === 'html' || l === 'htm') return true;
      return /<!doctype\s+html|<html[\s>]|<body[\s>]|<canvas[\s>]|<svg[\s>]|requestAnimationFrame|getContext\s*\(/i.test(rawCode);
    }

    function openLivePreview(wrap, rawCode, playBtn) {
      let existing = wrap.querySelector('.preview-box');
      if (existing) {
        if (typeof existing._setFullscreen === 'function' && existing.classList.contains('fullscreen')) {
          existing._setFullscreen(false);
        }
        existing.remove();
        document.body.classList.remove('preview-open');
        playBtn.textContent = '▶ Play';
        return;
      }

      const errorTrap = `<script>
        window.addEventListener('error', e => {
          const d = document.createElement('div');
          d.style.cssText = 'position:fixed;bottom:0;left:0;right:0;background:#7f1d1d;color:#fecaca;padding:8px 12px;font:12px monospace;z-index:99999;';
          d.textContent = 'Game Error: ' + (e.message || e);
          (document.body || document.documentElement).appendChild(d);
        });
      <\/script>`;
      const safeCode = /<head[^>]*>/i.test(rawCode)
        ? rawCode.replace(/<head[^>]*>/i, m => m + errorTrap)
        : errorTrap + rawCode;

      const preview = document.createElement('div');
      preview.className = 'preview-box';

      const toolbar = document.createElement('div');
      toolbar.className = 'preview-toolbar';
      toolbar.innerHTML = `<span>Live Preview (click inside to focus controls · Esc exits fullscreen)</span>`;

      const tools = document.createElement('div');
      tools.className = 'code-actions';

      let placeholder = null;

      const fsBtn = document.createElement('button');
      fsBtn.className = 'action-btn fs-toggle-btn';
      fsBtn.textContent = '⛶ Fullscreen';

      function setFullscreenState(active) {
        if (active) {
          if (!placeholder && preview.parentNode) {
            placeholder = document.createComment('preview-placeholder');
            preview.parentNode.insertBefore(placeholder, preview);
          }
          document.body.appendChild(preview);
          preview.classList.add('fullscreen');
          document.body.classList.add('preview-open');
          fsBtn.textContent = 'Exit Fullscreen (Esc)';
          try {
            if (preview.requestFullscreen && !document.fullscreenElement) {
              preview.requestFullscreen().catch(() => {});
            }
          } catch {}
        } else {
          preview.classList.remove('fullscreen');
          document.body.classList.remove('preview-open');
          fsBtn.textContent = '⛶ Fullscreen';
          if (placeholder && placeholder.parentNode) {
            placeholder.parentNode.insertBefore(preview, placeholder);
            placeholder.remove();
            placeholder = null;
          }
          try {
            if (document.fullscreenElement && document.exitFullscreen) {
              document.exitFullscreen().catch(() => {});
            }
          } catch {}
        }
      }

      preview._setFullscreen = setFullscreenState;

      fsBtn.onclick = () => {
        const nextFs = !preview.classList.contains('fullscreen');
        setFullscreenState(nextFs);
      };

      const restartBtn = document.createElement('button');
      restartBtn.className = 'action-btn';
      restartBtn.textContent = 'Restart';
      restartBtn.onclick = () => { iframe.srcdoc = safeCode; };

      const popoutBtn = document.createElement('button');
      popoutBtn.className = 'action-btn';
      popoutBtn.textContent = 'Pop out';
      popoutBtn.onclick = () => {
        const win = window.open('', '_blank');
        if (win) {
          win.document.open();
          win.document.write(safeCode);
          win.document.close();
        }
      };

      const closeBtn = document.createElement('button');
      closeBtn.className = 'action-btn exit-btn';
      closeBtn.textContent = '✕ Close';
      closeBtn.onclick = () => {
        if (preview.classList.contains('fullscreen')) {
          setFullscreenState(false);
        }
        preview.remove();
        document.body.classList.remove('preview-open');
        playBtn.textContent = '▶ Play';
      };

      tools.appendChild(fsBtn);
      tools.appendChild(restartBtn);
      tools.appendChild(popoutBtn);
      tools.appendChild(closeBtn);
      toolbar.appendChild(tools);

      const iframe = document.createElement('iframe');
      iframe.className = 'preview-frame';
      iframe.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-pointer-lock allow-modals');
      iframe.srcdoc = safeCode;

      preview.appendChild(toolbar);
      preview.appendChild(iframe);
      wrap.appendChild(preview);

      playBtn.textContent = 'Hide Preview';
      scrollToBottom();
    }

    function enhanceCodeBlocks(container, autoOpenGames = true) {
      container.querySelectorAll('pre').forEach(pre => {
        const code = pre.querySelector('code');
        const rawCode = code ? code.textContent : pre.textContent;
        if (!rawCode) return;

        if (code && window.hljs) hljs.highlightElement(code);

        const classSource = `${pre.className || ''} ${code ? (code.className || '') : ''}`;
        const langMatch = classSource.match(/language-(\w+)/);
        const lang = langMatch ? langMatch[1] : 'code';

        const wrap = document.createElement('div');
        wrap.className = 'code-wrap';

        const header = document.createElement('div');
        header.className = 'code-header';
        header.innerHTML = `<span>${lang}</span>`;

        const actions = document.createElement('div');
        actions.className = 'code-actions';

        let playBtn = null;
        if (isRunnableHtml(lang, rawCode)) {
          playBtn = document.createElement('button');
          playBtn.className = 'action-btn play-btn';
          playBtn.textContent = '▶ Play';
          playBtn.onclick = () => openLivePreview(wrap, rawCode, playBtn);
          actions.appendChild(playBtn);
        }

        const copyBtn = document.createElement('button');
        copyBtn.className = 'action-btn';
        copyBtn.textContent = 'Copy';
        copyBtn.onclick = () => {
          navigator.clipboard.writeText(rawCode);
          copyBtn.textContent = 'Copied!';
          setTimeout(() => (copyBtn.textContent = 'Copy'), 1500);
        };
        actions.appendChild(copyBtn);

        header.appendChild(actions);

        pre.parentNode.insertBefore(wrap, pre);
        wrap.appendChild(header);
        wrap.appendChild(pre);

        if (autoOpenGames && playBtn) {
          openLivePreview(wrap, rawCode, playBtn);
        }
      });
    }

    async function sendMessage() {
      const text = input.value.trim();
      if (!text || sendBtn.disabled) return;

      const currentChat = getActiveChat();
      if (currentChat.messages.length === 0) {
        currentChat.title = text.slice(0, 42) + (text.length > 42 ? '…' : '');
      }

      const priorHistory = currentChat.messages.slice(-10);

      currentChat.messages.push({ role: 'user', text });
      currentChat.updatedAt = Date.now();
      saveChats();

      appendMessageElement('user', text, false);

      input.value = '';
      input.style.height = 'auto';
      sendBtn.disabled = true;

      const typingDiv = document.createElement('div');
      typingDiv.className = 'msg bot typing';
      typingDiv.textContent = 'Thinking...';
      box.appendChild(typingDiv);
      scrollToBottom();

      try {
        const res = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: text,
            mode: currentMode,
            system_prompt: currentChat.systemPrompt || '',
            history: priorHistory
          })
        });
        const data = await res.json();
        typingDiv.remove();

        const botReply = data.reply || ('Error: ' + (data.error || 'Unknown error'));
        appendMessageElement('model', botReply, true);

        currentChat.messages.push({ role: 'model', text: botReply });
        currentChat.updatedAt = Date.now();

        if (data.tokens && data.tokens.total) {
          currentChat.tokens = (currentChat.tokens || 0) + data.tokens.total;
          updateTokenBadge(currentChat.tokens, true);
        }
        saveChats();
      } catch (err) {
        typingDiv.remove();
        const errText = 'Network error: ' + err.message;
        appendMessageElement('model', errText, false);
        currentChat.messages.push({ role: 'model', text: errText });
        saveChats();
      } finally {
        sendBtn.disabled = false;
        input.focus();
        scrollToBottom();
      }
    }

    renderActiveChat();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", debug=False, port=port)