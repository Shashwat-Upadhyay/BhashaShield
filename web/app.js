(() => {
  "use strict";

  const STORAGE_KEY = "bhashashield_timeline_v1";

  const state = {
    config: {
      embed_mode: "mock",
      top_k: 15,
      sender_alert_window: 10,
      sender_alert_threshold: 3,
      flagged_results: ["Likely hurtful"],
    },
    timeline: [],
  };

  const els = {
    form: document.getElementById("check-form"),
    messageInput: document.getElementById("message-input"),
    charCount: document.getElementById("char-count"),
    voiceControls: document.getElementById("voice-controls"),
    micBtn: document.getElementById("mic-btn"),
    micBtnLabel: document.getElementById("mic-btn-label"),
    speechLang: document.getElementById("speech-lang"),
    voiceStatus: document.getElementById("voice-status"),
    senderInput: document.getElementById("sender-input"),
    submitBtn: document.getElementById("submit-btn"),
    resetBtn: document.getElementById("reset-btn"),
    errorBanner: document.getElementById("error-banner"),
    resultSheet: document.getElementById("result-sheet"),
    resultVerdict: document.getElementById("result-verdict"),
    resultScore: document.getElementById("result-score"),
    scoreMeterFill: document.getElementById("score-meter-fill"),
    resultNeighbors: document.getElementById("result-neighbors"),
    senderAlertBox: document.getElementById("sender-alert-box"),
    senderAlertTitle: document.getElementById("sender-alert-title"),
    senderAlertDetail: document.getElementById("sender-alert-detail"),
    resultExplanation: document.getElementById("result-explanation"),
    resultReplies: document.getElementById("result-replies"),
    repliesEmpty: document.getElementById("replies-empty"),
    timelineSummary: document.getElementById("timeline-summary"),
    timelineEmpty: document.getElementById("timeline-empty"),
    timelineList: document.getElementById("timeline-list"),
    senderFilter: document.getElementById("sender-filter"),
    exportBtn: document.getElementById("export-btn"),
    clearHistoryBtn: document.getElementById("clear-history-btn"),
  };

  function verdictSlug(result) {
    if (result === "Likely hurtful") return "likely-hurtful";
    if (result === "Unclear") return "unclear";
    return "no-match";
  }

  function getSelectedExplanationLanguage() {
    const checked = document.querySelector(
      'input[name="explanation_language"]:checked'
    );
    return checked ? checked.value : "English";
  }

  function loadTimeline() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveTimeline() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state.timeline));
    } catch {
      showError("Could not save timeline to browser localStorage.");
    }
  }

  function showError(message) {
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  }

  function clearError() {
    els.errorBanner.textContent = "";
    els.errorBanner.hidden = true;
  }

  function getSenderHistory(sender) {
    const target = sender.trim().toLowerCase();
    if (!target) return [];
    return state.timeline.filter(
      (entry) =>
        typeof entry.sender === "string" &&
        entry.sender.trim().toLowerCase() === target
    );
  }

  function getRecentSenderResults(sender) {
    const windowSize = Number(state.config.sender_alert_window) || 10;
    if (!sender.trim() || windowSize <= 1) return [];
    const matches = getSenderHistory(sender);
    return matches
      .slice(0, windowSize - 1)
      .reverse()
      .map((entry) => entry.result);
  }

  function formatTimestamp(isoString) {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return isoString;
    return date.toLocaleString(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    });
  }

  function renderResult(data, sender) {
    const slug = verdictSlug(data.result);
    const pct = Math.max(0, Math.min(100, Math.round(data.score * 100)));
    els.resultSheet.dataset.verdict = slug;
    els.resultVerdict.textContent = data.result;
    els.resultScore.textContent = `${pct}%`;
    if (els.scoreMeterFill) {
      els.scoreMeterFill.style.width = `${pct}%`;
    }

    els.resultNeighbors.textContent =
      `Matched against ${data.top_k} nearest reference comments: ` +
      `${data.abusive_neighbors} abusive, ${data.non_abusive_neighbors} non-abusive ` +
      `(top similarity ${data.max_similarity.toFixed(2)}).`;

    if (data.sender_alert && data.sender_alert.triggered) {
      const label = sender ? `Sender "${sender}"` : "This sender";
      els.senderAlertTitle.textContent = `Repeated pattern alert for ${label}`;
      els.senderAlertDetail.textContent =
        `${data.sender_alert.flagged_count} of the last ` +
        `${data.sender_alert.window_size} messages from this sender were flagged ` +
        `(alert threshold: ${data.sender_alert.threshold}).`;
      els.senderAlertBox.hidden = false;
    } else {
      els.senderAlertTitle.textContent = "";
      els.senderAlertDetail.textContent = "";
      els.senderAlertBox.hidden = true;
    }

    if (data.explanation) {
      els.resultExplanation.textContent = data.explanation;
      els.resultExplanation.className = "block-body";
    } else {
      els.resultExplanation.textContent =
        data.explanation_language === "hi"
          ? "कोई नजदीकी वाक्यांश-बैंक विवरण उपलब्ध नहीं है।"
          : "No close phrase-bank explanation matched this message.";
      els.resultExplanation.className = "empty-note";
    }

    while (els.resultReplies.firstChild) {
      els.resultReplies.removeChild(els.resultReplies.firstChild);
    }

    if (Array.isArray(data.replies) && data.replies.length > 0) {
      els.repliesEmpty.textContent = "";
      els.repliesEmpty.hidden = true;

      for (const reply of data.replies) {
        const li = document.createElement("li");
        li.className = "reply-item";

        const p = document.createElement("p");
        p.className = "reply-text";
        p.textContent = reply;

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn btn-secondary copy-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(reply);
            copyBtn.textContent = "Copied";
            window.setTimeout(() => {
              copyBtn.textContent = "Copy";
            }, 1500);
          } catch {
            copyBtn.textContent = "Select manually";
          }
        });

        li.appendChild(p);
        li.appendChild(copyBtn);
        els.resultReplies.appendChild(li);
      }
    } else {
      els.repliesEmpty.textContent =
        data.explanation_language === "hi"
          ? "इस संदेश के लिए कोई सुझाया गया उत्तर उपलब्ध नहीं है।"
          : "No suggested replies matched in the phrase bank.";
      els.repliesEmpty.hidden = false;
    }

    els.resultSheet.hidden = false;
  }

  function renderTimeline() {
    const total = state.timeline.length;
    const flaggedTotal = state.timeline.filter((item) => item.isFlagged).length;
    els.timelineSummary.textContent =
      `${total} saved ${total === 1 ? "check" : "checks"} (${flaggedTotal} flagged) in this browser`;

    els.exportBtn.disabled = total === 0;
    els.clearHistoryBtn.disabled = total === 0;

    const filterText = els.senderFilter.value.trim().toLowerCase();
    const visible = filterText
      ? state.timeline.filter(
          (item) =>
            typeof item.sender === "string" &&
            item.sender.toLowerCase().includes(filterText)
        )
      : state.timeline;

    while (els.timelineList.firstChild) {
      els.timelineList.removeChild(els.timelineList.firstChild);
    }

    if (visible.length === 0) {
      els.timelineEmpty.hidden = false;
      els.timelineEmpty.textContent =
        total === 0
          ? "Checks you run appear here so you can spot repeated patterns from the same sender and export a local record."
          : "No saved checks match that sender filter.";
      return;
    }

    els.timelineEmpty.hidden = true;

    for (const entry of visible) {
      const li = document.createElement("li");
      li.className = "timeline-card";
      li.dataset.verdict = verdictSlug(entry.result);

      const head = document.createElement("div");
      head.className = "timeline-card-head";

      const badge = document.createElement("span");
      badge.className = "verdict-badge";
      badge.dataset.verdict = verdictSlug(entry.result);
      badge.textContent = entry.result;

      const meta = document.createElement("span");
      meta.className = "timeline-meta";
      meta.textContent = `${Math.round(entry.score * 100)}% • ${formatTimestamp(entry.timestamp)}`;

      head.appendChild(badge);
      head.appendChild(meta);

      const msg = document.createElement("p");
      msg.className = "timeline-message";
      msg.textContent = entry.message;

      li.appendChild(head);
      li.appendChild(msg);

      if (entry.sender || entry.senderAlertTriggered) {
        const senderRow = document.createElement("div");
        senderRow.className = "timeline-sender-row";

        if (entry.sender) {
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "sender-chip";
          chip.textContent = `Sender: ${entry.sender}`;
          chip.title = "Filter timeline by this sender";
          chip.addEventListener("click", () => {
            els.senderFilter.value = entry.sender;
            renderTimeline();
          });
          senderRow.appendChild(chip);
        }

        if (entry.senderAlertTriggered) {
          const alertText = document.createElement("span");
          alertText.textContent =
            `Alert triggered (${state.config.sender_alert_threshold}+ in last ${state.config.sender_alert_window})`;
          senderRow.appendChild(alertText);
        }

        li.appendChild(senderRow);
      }

      els.timelineList.appendChild(li);
    }
  }

  async function loadConfig() {
    try {
      const response = await fetch("/api/config");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const cfg = await response.json();
      state.config = { ...state.config, ...cfg };
    } catch {
      // Fall back to default client thresholds when offline.
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    clearError();

    const message = els.messageInput.value.trim();
    if (!message) {
      showError("Please enter a message to check.");
      els.messageInput.focus();
      return;
    }

    const sender = els.senderInput.value.trim();
    const explanationLanguage = getSelectedExplanationLanguage();
    const recentResults = getRecentSenderResults(sender);

    els.submitBtn.disabled = true;
    els.submitBtn.textContent = "Checking…";

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          explanation_language: explanationLanguage,
          sender: sender || null,
          recent_results: recentResults,
        }),
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || `Request failed (${response.status})`);
      }

      renderResult(payload, sender);

      const entry = {
        id:
          window.crypto && typeof window.crypto.randomUUID === "function"
            ? window.crypto.randomUUID()
            : String(Date.now()),
        timestamp: new Date().toISOString(),
        sender: sender || null,
        message,
        explanationLanguage,
        result: payload.result,
        score: payload.score,
        isFlagged: Boolean(payload.is_flagged),
        senderAlertTriggered: Boolean(
          payload.sender_alert && payload.sender_alert.triggered
        ),
        explanation: payload.explanation || null,
        replies: Array.isArray(payload.replies) ? payload.replies : [],
      };

      state.timeline.unshift(entry);
      saveTimeline();
      renderTimeline();
    } catch (err) {
      showError(err instanceof Error ? err.message : "Could not check message.");
    } finally {
      els.submitBtn.disabled = false;
      els.submitBtn.textContent = "Check message";
    }
  }

  function handleExport() {
    const payload = {
      exported_at: new Date().toISOString(),
      total_entries: state.timeline.length,
      entries: state.timeline,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `bhashashield-timeline-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function handleClearHistory() {
    if (state.timeline.length === 0) return;
    state.timeline = [];
    saveTimeline();
    els.senderFilter.value = "";
    renderTimeline();
  }

  function updateCharCount() {
    els.charCount.textContent = `${els.messageInput.value.length} / 5000`;
  }

  function setupVoiceInput() {
    const SpeechRecognitionCtor =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (typeof SpeechRecognitionCtor !== "function") {
      els.voiceControls.hidden = true;
      return null;
    }

    els.voiceControls.hidden = false;
    let recognition = null;
    let listening = false;

    function setListeningUI(active, statusText = "") {
      listening = active;
      els.micBtn.setAttribute("aria-pressed", active ? "true" : "false");
      els.micBtnLabel.textContent = active ? "Stop listening" : "Dictate message";
      els.voiceStatus.textContent = statusText;
    }

    function stopListening() {
      if (recognition && listening) {
        recognition.stop();
      }
    }

    els.micBtn.addEventListener("click", () => {
      if (listening) {
        stopListening();
        return;
      }

      clearError();
      recognition = new SpeechRecognitionCtor();
      recognition.lang = els.speechLang.value;
      recognition.interimResults = false;
      recognition.continuous = false;
      recognition.maxAlternatives = 1;

      recognition.onstart = () => {
        setListeningUI(true, `Listening (${els.speechLang.value})…`);
      };

      recognition.onresult = (event) => {
        const transcript =
          event.results &&
          event.results[0] &&
          event.results[0][0] &&
          event.results[0][0].transcript
            ? event.results[0][0].transcript.trim()
            : "";

        if (!transcript) return;

        const existing = els.messageInput.value;
        const needsSpace = existing.length > 0 && !/\s$/.test(existing);
        const combined = existing + (needsSpace ? " " : "") + transcript;
        els.messageInput.value = combined.slice(0, 5000);
        updateCharCount();
        els.messageInput.focus();
      };

      recognition.onerror = (event) => {
        const errorMessages = {
          "not-allowed": "Microphone permission denied.",
          "service-not-allowed": "Speech recognition is blocked by the browser.",
          "no-speech": "No speech detected. Try again.",
          "audio-capture": "No microphone was found.",
          network: "Speech service could not be reached.",
        };
        const msg =
          errorMessages[event.error] || "Voice input could not complete.";
        setListeningUI(false, msg);
      };

      recognition.onend = () => {
        if (listening) {
          setListeningUI(false, "");
        }
      };

      try {
        recognition.start();
      } catch {
        setListeningUI(false, "Could not start voice input.");
      }
    });

    return { stopListening };
  }

  function init() {
    state.timeline = loadTimeline();
    updateCharCount();
    renderTimeline();
    loadConfig();
    const voice = setupVoiceInput();

    els.messageInput.addEventListener("input", updateCharCount);
    els.form.addEventListener("submit", handleSubmit);
    els.resetBtn.addEventListener("click", () => {
      if (voice) voice.stopListening();
      els.form.reset();
      updateCharCount();
      clearError();
      if (els.voiceStatus) els.voiceStatus.textContent = "";
      els.messageInput.focus();
    });
    els.senderFilter.addEventListener("input", renderTimeline);
    els.exportBtn.addEventListener("click", handleExport);
    els.clearHistoryBtn.addEventListener("click", handleClearHistory);
  }

  init();
})();
