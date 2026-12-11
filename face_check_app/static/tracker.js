(() => {
  const $ = (id) => document.getElementById(id);
  const panel = $("trackerPanel");
  let settings;
  let session;
  let sessionTimer;
  let pendingImport;
  let selectedCase;

  const formatTime = new Intl.DateTimeFormat("zh-TW", {
    dateStyle: "medium", timeStyle: "medium", hourCycle: "h23",
  });
  const time = (date) => formatTime.format(new Date(date));
  const toISO = (value) => value ? new Date(value).toISOString() : "";
  const inputTime = (date = new Date()) => {
    const local = new Date(date);
    return new Date(local.getTime() - local.getTimezoneOffset() * 60000).toISOString().slice(0, 19);
  };

  function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function button(label, action) {
    const element = node("button", label, "btn");
    element.type = "button";
    if (action) element.addEventListener("click", action);
    return element;
  }

  function message(text, isError = false) {
    $("trMessage").textContent = text;
    $("trMessage").dataset.error = String(isError);
  }

  function showLock() {
    session = null;
    clearTimeout(sessionTimer);
    selectedCase = null;
    pendingImport = null;
    for (const id of ["trAuthForm", "trCreateForm", "trImportForm", "trMatchForm"]) $(id).reset();
    for (const id of ["trCases", "trMatches"]) $(id).replaceChildren();
    $("trDraft").value = "";
    $("trDraftSection").hidden = true;
    $("trCount").hidden = true;
    $("trWorkspace").hidden = true;
    $("trAuth").hidden = false;
    renderAuth();
  }

  function lockTracker(notice = "已鎖定追蹤簿。") {
    const authorization = session ? { Authorization: `Bearer ${session.token}` } : {};
    showLock();
    fetch("/api/tracker/lock", { method: "POST", headers: authorization, keepalive: true }).catch(() => {});
    message(notice);
  }

  function resetSessionTimer() {
    clearTimeout(sessionTimer);
    sessionTimer = setTimeout(() => lockTracker("一段時間沒操作，追蹤簿已鎖定。"), session.expires_in * 1000);
  }

  async function request(path, method = "GET", data = null, raw = false) {
    const active = session;
    const headers = active ? { Authorization: `Bearer ${active.token}` } : {};
    const json = data !== null && !(data instanceof FormData);
    if (json) headers["Content-Type"] = "application/json";
    const response = await fetch(`/api/tracker${path}`, {
      method, headers, body: json ? JSON.stringify(data) : data, cache: "no-store",
    });
    if (active && active !== session) throw new Error("請重新解鎖後再操作。");
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      if (response.status === 401 && active) showLock();
      throw new Error(error.detail || "操作沒完成。請再試一次。");
    }
    if (active) resetSessionTimer();
    return raw ? response : response.json();
  }

  async function run(control, work) {
    if (control?.disabled) return;
    if (control) control.disabled = true;
    try {
      const result = await work();
      message(result || "");
    } catch (error) {
      message(error.message, true);
    } finally {
      if (control) control.disabled = false;
    }
  }

  function renderAuth() {
    if (!settings) return;
    const creating = !settings.exists;
    $("trAuthForm").hidden = false;
    $("trAuthHeading").textContent = creating ? "建立加密追蹤簿" : "解鎖追蹤簿";
    $("trAuthButton").textContent = creating ? "建立並解鎖" : "解鎖";
    $("trPassword").minLength = creating ? settings.password_min : 1;
    $("trConfirmGroup").hidden = !creating;
    $("trConfirm").required = creating;
    $("trAuthHint").textContent = creating
      ? `請設定至少 ${settings.password_min} 個字元的密碼。忘記密碼將無法開啟案件紀錄。`
      : "輸入密碼就能查看案件。";
  }

  async function openPanel() {
    for (const [control, section] of [
      ["showFace", "facePanel"], ["showFingerprints", "fingerprintPanel"],
      ["showComplaint", "complaintPanel"], ["showTracker", "trackerPanel"],
    ]) {
      $(section).hidden = section !== "trackerPanel";
      $(control).setAttribute("aria-pressed", String(section === "trackerPanel"));
    }
    if (!settings || !session) {
      settings = await request("/setup");
      renderAuth();
    }
  }

  function field(label, input) {
    const wrapper = node("label", "", "cp-field");
    wrapper.append(node("span", label), input);
    return wrapper;
  }

  function dropdown(options) {
    const select = node("select", "", "cp-select");
    for (const [value, label] of Object.entries(options)) select.add(new Option(label, value));
    return select;
  }

  function input(type, value = "") {
    const element = node("input", "", "cp-input");
    element.type = type;
    element.value = value;
    if (type === "datetime-local") element.step = "1";
    if (type === "text") element.maxLength = 2000;
    return element;
  }

  function submit(form, label, action) {
    const control = button(label);
    control.type = "submit";
    const actions = node("div");
    actions.append(control);
    form.append(actions);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      run(control, action);
    });
  }

  function statusForm(record) {
    const form = node("form", "", "cp-form");
    form.autocomplete = "off";
    const options = { ...settings.statuses };
    delete options.pending;
    if (!record.reports.length) {
      delete options.reported;
      delete options.rejected;
      delete options.no_response;
    }
    const status = dropdown(options);
    const placeholder = new Option("選擇狀態", "");
    placeholder.disabled = true;
    status.add(placeholder, 0);
    status.required = true;
    status.value = options[record.status] ? record.status : "";
    const notes = input("text");
    form.append(field("新狀態", status), field("狀態備註（選填）", notes));
    submit(form, "記錄狀態變更", async () => {
      await request(`/cases/${record.id}/status`, "POST", { status: status.value, notes: notes.value });
      await refreshCases(record.id);
      return "已儲存狀態。";
    });
    return form;
  }

  function reportForm(record) {
    const form = node("form", "", "cp-form");
    form.autocomplete = "off";
    const recipient = dropdown(settings.recipients);
    const reported = input("datetime-local", inputTime());
    reported.required = true;
    const received = input("datetime-local");
    const notes = input("text");
    const receiptLabel = node("span");
    const receiptHint = node("p", "", "fp-note");
    const receipt = node("label", "", "cp-field");
    receipt.append(receiptLabel, received, receiptHint);
    function updateReceipt() {
      const isTida = recipient.value === "tida";
      receipt.hidden = !isTida && !(record.content_type === "minor_suspected"
        && ["siarc", "iwin", "other"].includes(recipient.value));
      receiptLabel.textContent = isTida ? "平台收到有效請求的時間（選填）" : "平台收到主管機關正式通知的時間（選填）";
      receiptHint.textContent = isTida
        ? "收件時間未知時，先依送出時間估算 48 小時。"
        : "確認平台收到主管機關的正式通知後再填寫，依該時間追蹤 24 小時。";
    }
    recipient.addEventListener("change", updateReceipt);
    updateReceipt();
    form.append(field("通報對象", recipient), field("通報時間", reported), receipt, field("通報備註（選填）", notes));
    submit(form, "儲存通報紀錄", async () => {
      await request(`/cases/${record.id}/reports`, "POST", {
        recipient: recipient.value, reported_at: toISO(reported.value),
        received_at: receipt.hidden ? "" : toISO(received.value), notes: notes.value,
      });
      await refreshCases(record.id);
      return "已儲存通報紀錄。";
    });
    return {
      form,
      fill(report) {
        recipient.value = report.recipient;
        reported.value = inputTime(report.reported_at);
        received.value = report.received_at ? inputTime(report.received_at) : "";
        notes.value = report.notes;
        updateReceipt();
        received.focus();
      },
    };
  }

  function deadlineNotice(record, item) {
    const text = node("p", "", "tracker-deadline");
    const draft = button("產生追加通知草稿", (event) => run(event.currentTarget, async () => {
      const result = await request(`/cases/${record.id}/reports/${item.report_id}/draft`);
      $("trDraft").value = result.draft;
      $("trDraftSection").hidden = false;
      $("trDraftSection").scrollIntoView({ block: "start" });
      $("trDraft").focus({ preventScroll: true });
      $("trDraft").setSelectionRange(0, 0);
      $("trDraft").scrollTop = 0;
      return "已產生草稿，送出前請確認。";
    }));
    text.dataset.dueAt = item.due_at;
    text.dataset.ruleLabel = settings.deadline_labels[item.rule];
    text.dataset.estimated = String(item.estimated);
    text.dataset.resolved = String(item.resolved);
    draft.hidden = true;
    return [text, draft];
  }

  function updateCountdowns() {
    for (const text of panel.querySelectorAll(".tracker-deadline")) {
      const due = new Date(text.dataset.dueAt);
      const seconds = Math.ceil((due.getTime() - Date.now()) / 1000);
      const estimate = text.dataset.estimated === "true" ? "（依送出時間估算）" : "";
      const resolved = text.dataset.resolved === "true";
      const overdue = !resolved && seconds <= 0;
      const absolute = Math.abs(seconds);
      const duration = `${Math.floor(absolute / 3600)} 小時 ${Math.floor(absolute % 3600 / 60)} 分 ${absolute % 60} 秒`;
      const state = resolved ? "已記錄處置" : overdue ? `逾期 ${duration}` : `剩餘 ${duration}`;
      text.textContent = `${text.dataset.ruleLabel}${estimate}｜${time(due)}｜${state}`;
      text.dataset.overdue = String(overdue);
      text.nextElementSibling.hidden = !overdue;
    }
    for (const badge of panel.querySelectorAll(".tracker-overdue-badge")) {
      badge.hidden = !badge.closest(".tracker-case").querySelector('.tracker-deadline[data-overdue="true"]');
    }
  }

  function renderCase(record, relatedTo, opened) {
    const card = node("details", "", "card tracker-case");
    card.dataset.caseId = record.id;
    card.open = opened;
    const summary = node("summary");
    summary.append(node("strong", record.url),
      node("span", settings.statuses[record.status], "level-pill suspect"));
    if (record.deadlines.length) summary.append(node("span", "有逾期通報", "level-pill high tracker-overdue-badge"));
    const body = node("div", "", "tracker-case-body tracker-stack");
    const discovery = record.discovered_at ? time(record.discovered_at) : record.discovered_at_text || "未記錄";
    const details = node("div");
    const site = record.site_name === record.hostname ? record.hostname : `${record.site_name} · ${record.hostname}`;
    const algorithms = record.fingerprint_algorithms.join("／");
    const fingerprints = `${record.fingerprint_count} 筆關聯指紋${algorithms ? `（${algorithms}）` : ""}`;
    details.append(node("p", `${site}｜發現時間 ${discovery}｜${fingerprints}`, "fp-note"));
    for (const state of ["deindexed", "restricted", "removed"]) {
      const date = record[`${state}_at`];
      if (date) details.append(node("p", `${settings.statuses[state]}｜${time(date)}`, "fp-note"));
    }
    if (relatedTo) details.append(node("p", `關聯原案件｜${relatedTo.url}`, "fp-note"));
    if (record.notes) details.append(node("p", record.notes));

    const reportEditor = reportForm(record);
    const reports = node("div");
    reports.append(node("h3", "通報紀錄"));
    if (!record.reports.length) reports.append(node("p", "尚無通報紀錄。", "fp-note"));
    for (const report of record.reports) {
      const line = node("div");
      line.append(node("p", `${settings.recipients[report.recipient]}｜送出 ${time(report.reported_at)}`));
      if (report.received_at) line.append(node("p", `平台收到通知 ${time(report.received_at)}`, "fp-note"));
      const deadline = record.deadlines.find((item) => item.report_id === report.id);
      if (deadline) line.append(...deadlineNotice(record, deadline));
      if (deadline || (record.content_type === "minor_suspected" && ["siarc", "iwin", "other"].includes(report.recipient))) {
        line.append(button("填寫收件時間", () => reportEditor.fill(report)));
      }
      reports.append(line);
    }
    const history = node("ol", "", "tracker-events");
    for (const event of [...record.history].reverse()) {
      const label = event.kind === "receipt" ? `記錄平台收件時間 ${time(event.received_at)}` : settings.statuses[event.status];
      history.append(node("li", `${time(event.at)}｜${label}${event.notes ? `｜${event.notes}` : ""}`));
    }
    const editors = node("div", "", "tracker-columns");
    const newStatus = node("div");
    newStatus.append(node("h3", "更新狀態"), statusForm(record));
    const newReport = node("div");
    newReport.append(node("h3", "記錄通報"), reportEditor.form);
    editors.append(newStatus, newReport);
    const timeline = node("div");
    timeline.append(node("h3", "狀態歷史"), history);
    body.append(details, reports, editors, timeline);
    card.append(summary, body);
    return card;
  }

  async function refreshCases(openId) {
    const { cases } = await request("/cases");
    const opened = new Set([...$("trCases").querySelectorAll("details[open]")].map((item) => item.dataset.caseId));
    if (openId) {
      opened.add(openId);
      selectedCase = openId;
    }
    const byId = new Map(cases.map((record) => [record.id, record]));
    const cards = cases.map((record) => renderCase(record, byId.get(record.related_case_id), opened.has(record.id)));
    $("trCases").replaceChildren(...(cards.length ? cards : [node("p", "目前沒有案件。", "fp-note")]));
    $("trCount").firstElementChild.textContent = `${cases.length} 筆案件`;
    updateCountdowns();
  }

  function moveToCase() {
    $("trCases").querySelector(`[data-case-id="${selectedCase}"] summary`)?.focus();
  }

  async function finishImport(result) {
    await refreshCases();
    return `新增 ${result.created} 筆、補入指紋 ${result.updated} 筆、已有紀錄 ${result.skipped} 筆、無法匯入 ${result.invalid} 筆。`;
  }

  function showMatches(result) {
    const box = $("trMatches");
    box.replaceChildren();
    if (!result.hits.length) {
      box.append(node("p", `已比對 ${result.checked_entries} 筆指紋。沒有找到相似畫面。`, "fp-note"));
      return;
    }
    box.append(node("p", "可能是同一份畫面再次出現", "level-pill suspect"),
      node("p", "請先看過比對結果、確認新網址，再把它連到原案件。結果不能當證據。", "fp-note"));
    for (const hit of result.hits) {
      const form = node("form", "", "cp-form");
      form.autocomplete = "off";
      const url = input("url");
      url.required = true;
      url.maxLength = 4000;
      const distance = hit.distance_bits
        ? `裁過的畫面可能相同。局部比對相差 ${hit.distance} 點。`
        : `指紋相差 ${hit.distance} 點`;
      form.append(node("p", `原案件 ${hit.url}｜${distance}`, "fp-note"), field("重新出現的網址", url));
      submit(form, "新增並連結原案件", async () => {
        const created = await request("/cases", "POST", {
          url: url.value, related_case_id: hit.case_id, fingerprint_ids: hit.fingerprint_ids,
        });
        form.reset();
        await refreshCases(created.id);
        moveToCase();
        return "已新增網址並連結原案件。";
      });
      box.append(form);
    }
  }

  async function download(format) {
    const response = await request(`/export/${format}`, "GET", null, true);
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = node("a");
    link.download = `takedown_tracker.${format}`;
    link.href = url;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    return format === "html" ? "已匯出離線 HTML 時間線。" : "已匯出 JSON。";
  }

  $("showTracker").addEventListener("click", () => run(null, openPanel));
  document.addEventListener("tracker-import-complaint", (event) => run(null, async () => {
    await openPanel();
    if (!session) {
      pendingImport = event.detail;
      $("trPassword").focus();
      return "解鎖後會將申訴包的網址與選取的指紋加入追蹤簿。";
    }
    return finishImport(await request("/import-current", "POST", event.detail));
  }));

  $("trAuthForm").addEventListener("submit", (event) => {
    event.preventDefault();
    run(event.submitter, async () => {
      const password = $("trPassword").value;
      if (!settings.exists && password !== $("trConfirm").value) throw new Error("兩次輸入的密碼不一致。");
      try {
        session = await request(settings.exists ? "/unlock" : "/setup", "POST", { password });
      } catch (error) {
        settings = await request("/setup");
        renderAuth();
        throw error;
      } finally {
        $("trAuthForm").reset();
      }
      settings.exists = true;
      resetSessionTimer();
      await refreshCases();
      $("trAuth").hidden = true;
      $("trWorkspace").hidden = false;
      $("trCount").hidden = false;
      $("trDiscovered").value = inputTime().slice(0, 16);
      $("trUrl").focus();
      if (pendingImport) {
        const payload = pendingImport;
        pendingImport = null;
        return finishImport(await request("/import-current", "POST", payload));
      }
      return "已解鎖追蹤簿。";
    });
  });

  $("trCreateForm").addEventListener("submit", (event) => {
    event.preventDefault();
    run(event.submitter, async () => {
      const created = await request("/cases", "POST", {
        url: $("trUrl").value, site_name: $("trPlatform").value,
        discovered_at: toISO($("trDiscovered").value), content_type: $("trContent").value, notes: $("trNotes").value,
      });
      $("trCreateForm").reset();
      $("trDiscovered").value = inputTime().slice(0, 16);
      await refreshCases(created.id);
      moveToCase();
      return "已新增網址紀錄。";
    });
  });

  for (const [form, file, endpoint, complete, pending] of [
    ["trImportForm", "trImportFile", "/import", finishImport, "正在匯入申訴包…"],
    ["trMatchForm", "trMedia", "/match", showMatches, "正在本機計算與比對指紋…"],
  ]) {
    $(form).addEventListener("submit", (event) => {
      event.preventDefault();
      run(event.submitter, async () => {
        const body = new FormData();
        body.append("file", $(file).files[0]);
        if (endpoint === "/match") $("trMatches").replaceChildren();
        message(pending);
        try {
          return await complete(await request(endpoint, "POST", body));
        } finally {
          $(form).reset();
        }
      });
    });
  }

  $("trExportJson").addEventListener("click", (event) => run(event.currentTarget, () => download("json")));
  $("trExportHtml").addEventListener("click", (event) => run(event.currentTarget, () => download("html")));
  $("trLock").addEventListener("click", () => {
    lockTracker();
    $("trPassword").focus();
  });
  $("trDraftCopy").addEventListener("click", (event) => run(event.currentTarget, async () => {
    await navigator.clipboard.writeText($("trDraft").value);
    return "已複製草稿。";
  }));
  $("trDraftClose").addEventListener("click", () => {
    $("trDraft").value = "";
    $("trDraftSection").hidden = true;
  });
  window.addEventListener("pagehide", () => {
    if (session || pendingImport) lockTracker("");
  });
  setInterval(() => {
    if (session && !panel.hidden) updateCountdowns();
  }, 1000);
})();
