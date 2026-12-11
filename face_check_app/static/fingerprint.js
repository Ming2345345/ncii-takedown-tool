(() => {
  const byId = (id) => document.getElementById(id);
  const ui = Object.fromEntries([
    "showFace", "showFingerprints", "facePanel", "fingerprintPanel", "fpCount", "fpFileCount",
    "fpFiles", "fpPick", "fpImport", "fpImportPick", "fpLibraryStatus", "fpHide", "fpClear",
    "fpEmpty", "fpLibrary", "fpExports", "fpExportJson", "fpExportLocalFeatures",
    "fpQuery", "fpMatchPick", "fpMatchStatus", "fpResults",
    "fpSampleInterval", "fpSamplingSummary", "fpSamplingHint",
    "fpAllowRotation", "fpMaxRotationAngle", "fpRotationHint",
    "fpEnableStage2Orb", "fpStage2OrbHint",
    "fpSelfStoragePath", "fpSelfStorageEditBtn", "fpSelfStorageEditor", "fpSelfStorageInput",
    "fpSelfStorageSave", "fpSelfStorageReset", "fpSelfStorageCancel", "fpSelfIcloudWarning",
    "fpSelfSource", "fpSelfControl", "fpSelfPick", "fpSelfControlPick", "fpSelfControlClear", "fpSelfRun",
    "fpSelfStatus", "fpSelfSummaryBox", "fpSelfSummaryHeadline", "fpSelfSummarySub", "fpSelfResizeNote",
    "fpSelfToolbar", "fpSelfDownloadAll", "fpSelfRevealFinder", "fpSelfToggleAllBlur", "fpSelfDeleteCurrent",
    "fpSelfResultGroups", "fpSelfVariantResults", "fpSelfControlResults", "fpSelfControlEmpty",
    "fpSelfLimit", "fpSelfHistoryHeading", "fpSelfDeleteAll", "fpSelfHistoryEmpty", "fpSelfHistoryList",
    "fpSelfDownloadModal", "fpSelfDownloadClose", "fpSelfDownloadReminder",
    "fpSelfDownloadTarget", "fpSelfDownloadCancel", "fpSelfDownloadConfirm",
    "fpSelfDeleteModal", "fpSelfDeleteClose", "fpSelfDeleteTitle", "fpSelfDeleteDesc",
    "fpSelfDeleteCancel", "fpSelfDeleteConfirm",
  ].map((id) => [id, byId(id)]));
  const api = "/api/fingerprint";
  const DEFAULT_DOWNLOAD_REMINDER = "這是你原檔的副本，請只存在自己的裝置，不要傳給不信任的人";
  let library = null;
  let busy = false;
  let selfSource = null;
  let selfControl = null;
  let selfTestState = null;
  let selfTestSettings = null;
  let selfTestRecords = [];
  let selfTestLoaded = false;
  let selfTestAllRevealed = false;
  let pendingDownload = null;
  let pendingDelete = null;

  function element(tag, content, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content) node.textContent = content;
    return node;
  }

  function status(node, message, error = false) {
    node.textContent = message;
    node.dataset.error = String(error);
  }

  function formatBytes(num) {
    if (num == null || Number.isNaN(Number(num))) return "未知大小";
    const n = Number(num);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function looksLikeIcloudPath(rawPath) {
    const lower = String(rawPath || "").trim().toLowerCase();
    if (!lower) return false;
    return (
      lower.includes("mobile documents") ||
      lower.includes("com~apple~clouddocs") ||
      lower.includes("icloud drive") ||
      /(^|\/)(desktop|documents)(\/|$)/.test(lower)
    );
  }

  async function request(path, options) {
    let response;
    let data;
    try {
      response = await fetch(`${api}${path}`, { cache: "no-store", ...options });
      data = await response.json();
    } catch {
      throw new Error("連不上工具。請確認工具有開啟，再試一次。");
    }
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "請確認檔案格式後再試一次。");
    }
    return data;
  }

  function updateControls() {
    const hasEntries = Boolean(library?.entry_count);
    ui.fpPick.disabled = busy;
    ui.fpImportPick.disabled = busy;
    ui.fpHide.disabled = busy;
    ui.fpSampleInterval.disabled = busy || !library;
    if (ui.fpAllowRotation) ui.fpAllowRotation.disabled = busy;
    if (ui.fpMaxRotationAngle) {
      ui.fpMaxRotationAngle.disabled = busy || !(ui.fpAllowRotation?.checked ?? true);
    }
    if (ui.fpEnableStage2Orb) ui.fpEnableStage2Orb.disabled = busy;
    ui.fpClear.disabled = busy || !hasEntries;
    ui.fpMatchPick.disabled = busy || !hasEntries;
    ui.fpExports.hidden = !hasEntries || busy;
    ui.fpSelfPick.disabled = busy;
    ui.fpSelfControlPick.disabled = busy;
    ui.fpSelfControlClear.disabled = busy;
    ui.fpSelfControlClear.hidden = !selfControl;
    ui.fpSelfRun.disabled = busy || !selfSource;
    ui.fpSelfPick.textContent = selfSource ? "已選擇原始檔，可更換" : "選擇原始照片或短片";
    ui.fpSelfControlPick.textContent = selfControl ? "已選擇無關照片，可更換" : "選擇無關照片（選填）";
    if (ui.fpSelfStorageEditBtn) ui.fpSelfStorageEditBtn.disabled = busy;
    if (ui.fpSelfStorageSave) ui.fpSelfStorageSave.disabled = busy;
    if (ui.fpSelfStorageReset) ui.fpSelfStorageReset.disabled = busy;
    if (ui.fpSelfDownloadAll) ui.fpSelfDownloadAll.disabled = busy || !selfTestState?.downloadAllUrl;
    if (ui.fpSelfRevealFinder) ui.fpSelfRevealFinder.disabled = busy || !selfTestState?.revealUrl;
    if (ui.fpSelfToggleAllBlur) ui.fpSelfToggleAllBlur.disabled = busy || !selfTestState;
    if (ui.fpSelfDeleteCurrent) ui.fpSelfDeleteCurrent.disabled = busy || !selfTestState?.recordId;
    if (ui.fpSelfDeleteAll) ui.fpSelfDeleteAll.disabled = busy || selfTestRecords.length === 0;
    ui.fpLibrary.querySelectorAll("button").forEach((button) => { button.disabled = busy; });
    ui.fpSelfHistoryList?.querySelectorAll("button").forEach((button) => { button.disabled = busy; });
  }

  function renderRotationSettings() {
    if (!ui.fpAllowRotation || !ui.fpMaxRotationAngle || !ui.fpRotationHint) return;
    const enabled = ui.fpAllowRotation.checked;
    const maxAngle = Number(ui.fpMaxRotationAngle.value || 12);
    if (enabled) {
      ui.fpRotationHint.textContent = `原方向比不到時，每隔 2° 試著轉正，再裁掉空白邊角後比對。最多轉 ±${maxAngle}°。轉正後的比對較嚴格。`;
    } else {
      ui.fpRotationHint.textContent = "已關閉斜角轉正。打開後，畫面歪一點時會先轉正再比。";
    }
  }

  function renderStage2Settings() {
    if (!ui.fpEnableStage2Orb || !ui.fpStage2OrbHint) return;
    const enabled = ui.fpEnableStage2Orb.checked;
    const minSpots = library?.defaults?.stage2_orb_min_inliers ?? 24;
    if (enabled) {
      ui.fpStage2OrbHint.textContent = `第一關比不到時，再找裁切、貼圖遮擋或翻拍的照片與截圖。至少要有 ${minSpots} 處畫面特徵對得上。找到也只能當線索，請看圖確認。第二關資料留在本機，申訴包、追蹤簿和預設匯出檔都不會收錄。`;
    } else {
      ui.fpStage2OrbHint.textContent = "已關閉第二關。打開後，第一關比不到時會再找裁切、貼圖遮擋或翻拍的照片與截圖。";
    }
  }

  function renderSampling() {
    const selected = ui.fpSampleInterval.value;
    const interval = selected === "auto" ? library.defaults.seconds_per_hash : Number(selected);
    const framesPerMinute = Math.round(60 / interval);
    const rotOn = ui.fpAllowRotation ? ui.fpAllowRotation.checked : true;
    const rotMax = ui.fpMaxRotationAngle ? ui.fpMaxRotationAngle.value : "12";
    const rotTag = rotOn ? `小角度 ±${rotMax}°` : "小角度關閉";
    const s2On = ui.fpEnableStage2Orb ? ui.fpEnableStage2Orb.checked : true;
    const s2Tag = s2On ? "第二關開" : "第二關關";
    ui.fpSamplingSummary.textContent = selected === "auto"
      ? `自動（新影片每 ${interval} 秒一張） · ${rotTag} · ${s2Tag}`
      : `每 ${interval} 秒一張 · ${rotTag} · ${s2Tag}`;
    const timeHint = `每分鐘約檢查 ${framesPerMinute} 張畫面。間隔越短，影片比對通常越久。`;
    ui.fpSamplingHint.textContent = selected === "auto"
      ? `為新影片建立指紋時，每 ${interval} 秒取一張。比對時沿用清單中各影片原有的間隔，匯入的指紋也一樣。${timeHint}`
      : `建立指紋和比對影片時，都每 ${interval} 秒取一張畫面。${timeHint}`;
    renderRotationSettings();
    renderStage2Settings();
  }

  function updateExportJsonLink() {
    ui.fpExportJson.href = `${api}/export?format=json${ui.fpExportLocalFeatures.checked ? "&include_local_features=true" : ""}`;
  }

  function renderLibrary(data) {
    library = data;
    ui.fpExportLocalFeatures.checked = false;
    updateExportJsonLink();
    if (ui.fpSampleInterval.options.length === 1) {
      for (const interval of data.defaults.video_sample_intervals) {
        ui.fpSampleInterval.add(new Option(`每 ${interval} 秒一張`, interval));
      }
    }
    renderSampling();
    ui.fpCount.textContent = `${data.total_fingerprints} 枚指紋`;
    ui.fpFileCount.textContent = `來自 ${data.entry_count} 個檔案`;
    ui.fpHide.checked = data.hide_filenames;
    ui.fpEmpty.hidden = Boolean(data.entry_count);
    ui.fpLibrary.replaceChildren(...data.entries.map((entry) => {
      const item = element("li", "", "fp-item");
      const description = element("div");
      const detailParts = [];
      if (entry.media_type === "image") {
        detailParts.push(`照片指紋 ${entry.fingerprint_count} 枚`);
        if (entry.region_count) detailParts.push(`局部畫面 ${entry.region_count} 組`);
        if (entry.has_orb2_features) {
          detailParts.push("可以用第二關比對");
        } else {
          detailParts.push("若要用第二關，請重新加入原照片");
        }
      } else {
        detailParts.push(`${entry.fingerprint_count} 枚指紋，每 ${entry.seconds_per_hash} 秒取一張`);
        detailParts.push(`${entry.high_quality_count} 枚指紋夠清楚`);
        if (entry.crop_region_count) detailParts.push(`可用來比對裁切截圖的指紋 ${entry.crop_region_count} 枚`);
      }
      if (entry.debordered) detailParts.push("已含去邊框");
      description.append(
        element("strong", entry.label),
        element("small", detailParts.join(" · ")),
      );
      const remove = element("button", "移除", "btn btn-ghost");
      remove.type = "button";
      remove.setAttribute("aria-label", `移除 ${entry.label}`);
      remove.addEventListener("click", () => run(ui.fpLibraryStatus, "正在移除…", async () => {
        renderLibrary(await request(`/${encodeURIComponent(entry.id)}`, { method: "DELETE" }));
        clearResults();
        return "已移除指紋。";
      }));
      item.append(description, remove);
      return item;
    }));
    updateControls();
  }

  async function run(target, pending, task) {
    if (busy) return;
    busy = true;
    updateControls();
    status(target, pending);
    try {
      status(target, await task());
    } catch (error) {
      status(target, error.message, true);
    } finally {
      busy = false;
      ui.fpHide.checked = library?.hide_filenames ?? true;
      updateControls();
    }
  }

  function clearResults() {
    ui.fpResults.replaceChildren();
    status(ui.fpMatchStatus, "");
  }

  function renderMatch(data) {
    const { query, params } = data;
    const photo = query.media_type === "image";
    const thresholdNum = params.distance_threshold;
    const rows = data.comparisons.map((comparison) => {
      const row = element("li", "", "fp-item fp-comparison");
      let conclusion = comparison.matched ? "可能是同一份畫面" : "未命中";
      if (comparison.min_distance == null) conclusion = "畫面不夠清楚，無法判定";
      const local = comparison.match_source === "local_geometry";
      const stage2Orb = Boolean(comparison.stage2_orb_matched) || comparison.match_source === "stage2_orb";
      const rotated = Boolean(comparison.rotation_matched) || comparison.match_source === "rotation";
      const targetPhoto = comparison.entry_media_type === "image";
      const unit = photo && targetPhoto ? "同一張" : "同一份";
      if (comparison.matched && stage2Orb) conclusion = "第二關找到相似畫面，請看圖確認";

      let plainLine = "";
      if (comparison.matched && stage2Orb) {
        const spots = comparison.orb2_inliers ?? 0;
        const minSpots = comparison.orb2_threshold ?? params.stage2_orb_min_inliers ?? 24;
        plainLine = comparison.match_detail
          ? `✅ ${comparison.match_detail}`
          : `✅ 第二關認得出來：畫面局部特徵有 ${spots} 處位置對得上（至少 ${minSpots} 處才算達標）。此為疑似結果，請自己再看一眼確認。`;
      } else if (comparison.min_distance == null) {
        plainLine = "無法判定。畫面可能太單調，或明暗差太小。";
      } else if (comparison.matched && rotated) {
        if (comparison.match_detail) {
          plainLine = `✅ 認得出來：${comparison.match_detail}`;
        } else {
          const deg = comparison.estimated_tilt_deg ?? Math.abs(comparison.rotation_angle ?? 0);
          const degText = Number.isInteger(deg) ? String(deg) : String(deg);
          const subject = photo ? "這張圖" : "這段畫面";
          const appliedThr = comparison.rotation_threshold ?? thresholdNum;
          const thrNote = appliedThr < thresholdNum
            ? `轉正時 ${appliedThr} 點以內才算${unit}，比一般 ${thresholdNum} 點更嚴格`
            : `轉正時 ${appliedThr} 點以內才算${unit}`;
          plainLine = `✅ 認得出來：${subject}大約歪了 ${degText}°，轉正後差 ${comparison.min_distance} 點（${thrNote}）`;
        }
      } else if (comparison.matched && local) {
        plainLine = `裁切後的畫面可能相同。有 ${comparison.local_inliers} 組局部畫面對得上。`;
      } else if (comparison.matched) {
        plainLine = `✅ 認得出來：差 ${comparison.min_distance} 點（${thresholdNum} 點以內算${unit}）`;
      } else {
        plainLine = `❌ 認不出來：差 ${comparison.min_distance} 點（須在 ${thresholdNum} 點以內才算${unit}）`;
      }

      const subParts = [];
      if (comparison.matched && !rotated && !local && !stage2Orb && comparison.match_detail) {
        subParts.push(comparison.match_detail);
      }
      if (!comparison.matched && comparison.orb2_missing_features && comparison.orb2_hint) {
        subParts.push(comparison.orb2_hint);
      }
      if (comparison.query_seconds_per_hash != null) {
        subParts.push(`可疑影片每 ${comparison.query_seconds_per_hash} 秒檢查一張畫面`);
      }
      if (comparison.low_quality_warning) {
        subParts.push("部分畫面不夠清楚");
      }

      row.append(
        element("strong", `${comparison.entry_label} · ${conclusion}`),
        element("p", plainLine, "fp-match-plain"),
      );
      if (subParts.length) {
        row.append(element("small", subParts.join(" · ")));
      }
      if (stage2Orb) {
        const tech = element("details", "", "fp-tech-details");
        const minSpots = comparison.orb2_threshold ?? params.stage2_orb_min_inliers ?? 24;
        const pdqTxt = comparison.min_distance != null ? `第一關 PDQ 漢明距離 ${comparison.min_distance} / 256（未達第一關門檻 ≤${thresholdNum}）` : "第一關未命中";
        const medTxt = comparison.orb2_median_distance != null ? `，描述子距離中位數 ${comparison.orb2_median_distance} / 256` : "";
        tech.append(
          element("summary", "技術細節"),
          element("p", `${pdqTxt} · 第二關強化版 ORB 幾何內點 ${comparison.orb2_inliers}（門檻 ≥${minSpots}${medTxt}）。同場景或同背景的不同張照片偶爾也可能達標，請務必自行看圖確認。`),
        );
        row.append(tech);
      }
      if ((!photo || !targetPhoto) && comparison.matched_frames.length) {
        const details = element("details");
        details.open = comparison.matched;
        details.append(element("summary", `相似畫面的時間（${comparison.matched_frames.length} 筆）`));
        const times = element("ul", "", "fp-times");
        for (const frame of comparison.matched_frames) {
          const queryTime = photo ? "可疑照片" : `可疑影片 ${frame.query_timestamp_s.toFixed(2)} 秒`;
          const knownTime = targetPhoto ? "已知照片" : `已知影片 ${frame.target_timestamp_s.toFixed(2)} 秒`;
          const evidence = local
            ? `${frame.local_inliers} 組局部特徵，局部差 ${frame.distance} 點`
            : `差 ${frame.distance} 點`;
          times.append(element("li", `${queryTime} ↔ ${knownTime}（${evidence}）`));
        }
        details.append(times);
        row.append(details);
      }
      return row;
    });
    ui.fpResults.replaceChildren(...rows);
    const checked = `已比對 ${data.checked_entries} 個項目。`;
    if (data.any_match) return `${checked} ${data.hit_count} 個項目可能是同一份畫面。請自行確認，結果不能當證據。`;
    if (data.comparisons.every((item) => item.min_distance == null)) return `${checked} 畫面不夠清楚，無法判定。`;
    return `${checked} 沒有找到相似畫面。`;
  }

  function renderSelfTestSettings(settings) {
    if (!settings) return;
    selfTestSettings = settings;
    ui.fpSelfStoragePath.textContent = settings.records_dir || "";
    ui.fpSelfStorageInput.value = settings.records_dir || "";
    if (settings.is_icloud_risk && settings.icloud_warning) {
      ui.fpSelfIcloudWarning.textContent = settings.icloud_warning;
      ui.fpSelfIcloudWarning.hidden = false;
    } else {
      ui.fpSelfIcloudWarning.textContent = "";
      ui.fpSelfIcloudWarning.hidden = true;
    }
  }

  function renderSelfTestHistory(records) {
    selfTestRecords = Array.isArray(records) ? records : [];
    ui.fpSelfHistoryHeading.textContent = `測試紀錄（共 ${selfTestRecords.length} 筆）`;
    ui.fpSelfHistoryEmpty.hidden = selfTestRecords.length > 0;
    const activeId = selfTestState?.recordId || null;

    ui.fpSelfHistoryList.replaceChildren(...selfTestRecords.map((rec) => {
      const li = element("li", "", "fp-history-item");
      li.dataset.recordId = rec.record_id;
      li.dataset.active = String(rec.record_id === activeId);

      const info = element("div", "", "fp-history-info");
      const top = element("div", "", "fp-history-top");
      top.append(
        element("span", rec.created_at_display || rec.record_id, "fp-history-time"),
        element("span", rec.media_label || (rec.media_type === "video" ? "短片" : "照片"), "fp-history-type"),
      );
      info.append(top, element("p", rec.overall_summary || "", "fp-history-summary"));

      const actions = element("div", "", "fp-history-actions");

      const previewBtn = element("button", "預覽", "btn");
      previewBtn.type = "button";
      previewBtn.addEventListener("click", () => run(ui.fpSelfStatus, "正在載入測試紀錄…", async () => {
        const data = await request(`/self-test/records/${encodeURIComponent(rec.record_id)}`);
        const msg = renderSelfTest(data);
        ui.fpSelfSummaryBox.scrollIntoView({ behavior: "smooth", block: "start" });
        return msg;
      }));

      const finderBtn = element("button", "開啟所在資料夾", "btn");
      finderBtn.type = "button";
      finderBtn.addEventListener("click", () => run(ui.fpSelfStatus, "正在開啟資料夾…", async () => {
        const res = await request(`/self-test/records/${encodeURIComponent(rec.record_id)}/reveal`, { method: "POST" });
        return res.revealed ? `已開啟資料夾：${res.folder_path}` : `資料夾位置：${res.folder_path}`;
      }));

      const zipBtn = element("button", "下載 ZIP", "btn");
      zipBtn.type = "button";
      zipBtn.addEventListener("click", () => {
        openDownloadModal({
          url: `${api}/self-test/records/${encodeURIComponent(rec.record_id)}/download.zip`,
          label: `${rec.created_at_display || rec.record_id} 的全部變形檔與 README.txt（ZIP）`,
          filename: `fingerprint_selftest_${rec.media_type}_${rec.record_id}.zip`,
          reminder: DEFAULT_DOWNLOAD_REMINDER,
        });
      });

      const delBtn = element("button", "刪除", "btn btn-danger-ghost");
      delBtn.type = "button";
      delBtn.addEventListener("click", () => {
        openDeleteModal({
          mode: "single",
          recordId: rec.record_id,
          label: `${rec.created_at_display || rec.record_id}（${rec.media_label || "測試"}）`,
        });
      });

      actions.append(previewBtn, finderBtn, zipBtn, delBtn);
      li.append(info, actions);
      return li;
    }));
    updateControls();
  }

  async function loadSelfTestRecords() {
    try {
      const data = await request("/self-test/records");
      selfTestLoaded = true;
      renderSelfTestSettings(data.settings);
      renderSelfTestHistory(data.records);
    } catch {
      // 略過背景載入錯誤，待使用者操作時再提示
    }
  }

  function choosePanel(showFingerprints) {
    ui.facePanel.hidden = showFingerprints;
    ui.fingerprintPanel.hidden = !showFingerprints;
    const complaintPanel = byId("complaintPanel");
    const showComplaint = byId("showComplaint");
    if (complaintPanel) complaintPanel.hidden = true;
    if (showComplaint) showComplaint.setAttribute("aria-pressed", "false");
    byId("trackerPanel").hidden = true;
    byId("showTracker").setAttribute("aria-pressed", "false");
    ui.showFace.setAttribute("aria-pressed", String(!showFingerprints));
    ui.showFingerprints.setAttribute("aria-pressed", String(showFingerprints));
    if (showFingerprints) {
      if (!library) {
        run(ui.fpLibraryStatus, "正在讀取指紋清單…", async () => {
          renderLibrary(await request("/list"));
          return "";
        });
      }
      if (!selfTestLoaded) {
        loadSelfTestRecords();
      }
    }
  }

  function onFile(input, button, action) {
    button.addEventListener("click", () => input.click());
    input.addEventListener("change", () => {
      const files = Array.from(input.files);
      input.value = "";
      if (files.length) action(files);
    });
  }

  function openDownloadModal({ url, label, filename, reminder }) {
    pendingDownload = { url, filename };
    ui.fpSelfDownloadReminder.textContent = reminder || DEFAULT_DOWNLOAD_REMINDER;
    ui.fpSelfDownloadTarget.textContent = `即將下載：${label}（${filename}）`;
    ui.fpSelfDownloadModal.hidden = false;
    ui.fpSelfDownloadConfirm.focus();
  }

  function closeDownloadModal() {
    pendingDownload = null;
    ui.fpSelfDownloadModal.hidden = true;
  }

  function openDeleteModal({ mode, recordId, label }) {
    pendingDelete = { mode, recordId };
    if (mode === "all") {
      ui.fpSelfDeleteTitle.textContent = "確認刪除全部測試紀錄";
      ui.fpSelfDeleteDesc.textContent = `確定要永久刪除全部 ${selfTestRecords.length} 筆自我測試紀錄嗎？所有測試副本和結果都會刪除，無法復原。`;
    } else {
      ui.fpSelfDeleteTitle.textContent = "確認刪除此筆測試紀錄";
      ui.fpSelfDeleteDesc.textContent = `確定要永久刪除「${label}」嗎？這筆紀錄的副本和結果會立即刪除，無法復原。`;
    }
    ui.fpSelfDeleteModal.hidden = false;
    ui.fpSelfDeleteConfirm.focus();
  }

  function closeDeleteModal() {
    pendingDelete = null;
    ui.fpSelfDeleteModal.hidden = true;
  }

  function triggerDownload(url, filename) {
    const link = document.createElement("a");
    link.href = url;
    link.download = filename || "";
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function setThumbRevealed(button, revealed) {
    button.dataset.revealed = String(revealed);
    button.setAttribute("aria-pressed", String(revealed));
    const img = button.querySelector("img");
    if (img) img.classList.toggle("is-blurred", !revealed);
  }

  function setVideoRevealed(stage, toggleBtn, revealed) {
    stage.dataset.revealed = String(revealed);
    const video = stage.querySelector("video");
    if (video) {
      video.classList.toggle("is-blurred", !revealed);
      if (!revealed && !video.paused) video.pause();
    }
    if (toggleBtn) {
      toggleBtn.textContent = revealed ? "重新模糊" : "顯示畫面";
      toggleBtn.setAttribute("aria-pressed", String(revealed));
    }
  }

  function createBlurThumbFigure(url, captionText, altText) {
    const figure = element("figure", "", "fp-self-figure");
    const btn = element("button", "", "fp-thumb-btn");
    btn.type = "button";
    btn.dataset.revealed = "false";
    btn.setAttribute("aria-pressed", "false");
    btn.title = "預設模糊，點一下切換顯示或模糊";

    const img = document.createElement("img");
    img.src = url;
    img.alt = altText;
    img.loading = "lazy";
    img.className = "is-blurred";

    const mask = element("span", "點一下顯示", "fp-thumb-mask");
    btn.append(img, mask);
    btn.addEventListener("click", () => {
      const next = btn.dataset.revealed !== "true";
      setThumbRevealed(btn, next);
    });

    figure.append(btn, element("figcaption", captionText));
    return figure;
  }

  function createBlurVideoFigure(url, labelText) {
    const figure = element("figure", "", "fp-video-figure");
    const stage = element("div", "", "fp-video-stage");
    stage.dataset.revealed = "false";

    const video = document.createElement("video");
    video.src = url;
    video.controls = true;
    video.playsInline = true;
    video.preload = "metadata";
    video.className = "is-blurred";

    const veil = element("button", "點一下顯示並播放變形短片", "fp-video-veil");
    veil.type = "button";

    const caption = element("figcaption");
    const captionLabel = element("span", labelText);
    const toggleBtn = element("button", "顯示畫面", "fp-mini-link");
    toggleBtn.type = "button";
    toggleBtn.setAttribute("aria-pressed", "false");

    veil.addEventListener("click", () => {
      setVideoRevealed(stage, toggleBtn, true);
      video.play().catch(() => {});
    });
    toggleBtn.addEventListener("click", () => {
      const next = stage.dataset.revealed !== "true";
      setVideoRevealed(stage, toggleBtn, next);
    });

    stage.append(video, veil);
    caption.append(captionLabel, toggleBtn);
    figure.append(stage, caption);
    return figure;
  }

  function resetSelfTestView() {
    selfTestState = null;
    selfTestAllRevealed = false;
    ui.fpSelfSummaryBox.hidden = true;
    ui.fpSelfToolbar.hidden = true;
    ui.fpSelfResultGroups.hidden = true;
    ui.fpSelfVariantResults.replaceChildren();
    ui.fpSelfControlResults.replaceChildren();
    ui.fpSelfControlEmpty.hidden = true;
    ui.fpSelfLimit.hidden = true;
    ui.fpSelfToggleAllBlur.textContent = "全部顯示清晰";
    renderSelfTestHistory(selfTestRecords);
    updateControls();
  }

  function buildSelfTestRow(entry, { mediaType, origDims, testedDims, origSize, reminder }) {
    const row = element("li", "", "fp-self-row");
    const head = element("div", "", "fp-self-row-head");
    const title = element("span", entry.label, "fp-self-row-title");

    let pillClass = "fp-pill-miss";
    if (entry.role === "control") {
      pillClass = !entry.matched && !entry.low_quality ? "fp-pill-hit" : "fp-pill-warn";
    } else if (entry.matched) {
      pillClass = "fp-pill-hit";
    } else if (entry.low_quality) {
      pillClass = "fp-pill-warn";
    }
    const badgeText = entry.status_badge || (entry.matched ? "認得出來" : entry.low_quality ? "無法判定" : "認不出來");
    head.append(title, element("span", badgeText, `level-pill ${pillClass}`));

    const plainText = entry.plain_summary || entry.match_detail || "";
    const plain = element("p", plainText, "fp-self-plain");
    row.append(head, plain);

    const art = entry.artifact || null;
    if (art) {
      const varDims = art.width && art.height ? `${art.width}×${art.height}` : "未知尺寸";
      const varSize = formatBytes(art.file_size);
      const metaParts = [];
      if (entry.role === "variant") {
        if (art.filename) metaParts.push(`檔名：${art.filename}`);
        const base = testedDims ? `測試用 ${testedDims}（原檔 ${origDims}，${origSize}）` : `原檔 ${origDims}（${origSize}）`;
        metaParts.push(`${base}→ 變形後 ${varDims}（${varSize}）`);
      } else {
        if (art.filename) metaParts.push(`檔名：${art.filename}`);
        metaParts.push(`對照照片規格：${varDims}（${varSize}）`);
      }
      if (entry.transform_description) metaParts.push(entry.transform_description);
      row.append(element("p", metaParts.join(" · "), "fp-self-meta"));

      const compare = element("div", "", "fp-self-compare");
      if (art.original_preview_url) {
        const origCap = mediaType === "video" && art.original_timestamp_s != null
          ? `原檔（第 ${Number(art.original_timestamp_s).toFixed(1)} 秒）`
          : "原檔";
        compare.append(createBlurThumbFigure(art.original_preview_url, origCap, `${entry.label} 原檔對照`));
      }
      if (art.preview_url) {
        let varCap = entry.role === "control" ? "無關照片" : "變形後";
        if (mediaType === "video" && entry.role === "variant" && art.variant_timestamp_s != null) {
          varCap = `變形後（第 ${Number(art.variant_timestamp_s).toFixed(1)} 秒）`;
        }
        compare.append(createBlurThumbFigure(art.preview_url, varCap, `${entry.label} 變形預覽`));
      }
      if (mediaType === "video" && entry.role === "variant" && art.variant_url) {
        compare.append(createBlurVideoFigure(art.variant_url, "變形短片播放（預設模糊）"));
      }
      if (compare.childElementCount) row.append(compare);
    }

    const actions = element("div", "", "fp-self-row-actions");
    if (art && art.download_url && entry.role === "variant") {
      const dlBtn = element("button", "下載這個變形檔", "btn");
      dlBtn.type = "button";
      dlBtn.addEventListener("click", () => {
        openDownloadModal({
          url: art.download_url,
          label: entry.label,
          filename: art.filename || entry.key,
          reminder,
        });
      });
      actions.append(dlBtn);
    }

    if (entry.technical_detail) {
      const details = element("details", "", "fp-tech-details");
      details.append(element("summary", "技術細節"), element("p", entry.technical_detail));
      actions.append(details);
    }
    if (actions.childElementCount) row.append(actions);
    return row;
  }

  function renderSelfTest(data) {
    const { rows, media_type: mediaType, distance_threshold: threshold } = data;
    const orig = data.original_info || {};
    const origDims = orig.width && orig.height ? `${orig.width}×${orig.height}` : "未知尺寸";
    const origSize = formatBytes(orig.file_size);
    const testedDims = orig.tested_width && orig.tested_height ? `${orig.tested_width}×${orig.tested_height}` : "";
    const reminder = data.download_reminder || DEFAULT_DOWNLOAD_REMINDER;
    const recordId = data.record_id || data.run_id || null;

    selfTestState = recordId
      ? {
          recordId,
          createdAtDisplay: data.created_at_display || recordId,
          folderPath: data.folder_path || "",
          downloadAllUrl: data.download_all_url,
          revealUrl: data.reveal_url,
          reminder,
          mediaType,
        }
      : null;
    selfTestAllRevealed = false;
    ui.fpSelfToggleAllBlur.textContent = "全部顯示清晰";
    ui.fpSelfToolbar.hidden = !selfTestState;
    ui.fpSelfResultGroups.hidden = false;

    const variants = rows.filter((row) => row.role === "variant");
    const controls = rows.filter((row) => row.role === "control");
    const rowCtx = { mediaType, origDims, testedDims, origSize, reminder };

    ui.fpSelfVariantResults.replaceChildren(...variants.map((entry) => buildSelfTestRow(entry, rowCtx)));
    ui.fpSelfControlResults.replaceChildren(...controls.map((entry) => buildSelfTestRow(entry, rowCtx)));
    ui.fpSelfControlEmpty.hidden = controls.length > 0;

    const summaryText = data.overall_summary || (() => {
      const hitCount = variants.filter((row) => row.matched).length;
      const base = `原檔變形 ${variants.length} 種中認出 ${hitCount} 種`;
      const ctrl = controls[0];
      if (!ctrl) return `${base}（未加選無關照片對照）。`;
      if (ctrl.low_quality) return `${base}；無關照片品質不足無法判定。`;
      return ctrl.matched ? `${base}；注意：無關照片被誤認為相似，請人工確認。` : `${base}；無關照片沒有被誤認。`;
    })();

    ui.fpSelfSummaryHeadline.textContent = summaryText;
    const subParts = [];
    if (data.created_at_display) subParts.push(`測試時間：${data.created_at_display}`);
    subParts.push(`一般比對中，256 個點相差 ${threshold} 點以內，會標成可能是同一份。`);
    if (data.folder_path) subParts.push(`保存資料夾：${data.folder_path}`);
    ui.fpSelfSummarySub.textContent = subParts.join(" · ");
    const resizeNotes = data.resize_notes || [];
    ui.fpSelfResizeNote.textContent = resizeNotes.join(" ");
    ui.fpSelfResizeNote.hidden = resizeNotes.length === 0;
    ui.fpSelfSummaryBox.hidden = false;

    const missed = variants.filter((row) => !row.matched && !row.low_quality);
    const missedNote = missed.length ? `這些版本比不到：${missed.map((row) => row.label).join("、")}。` : "";
    if (mediaType === "image") {
      const rotNote = data.allow_small_rotation && data.max_rotation_angle
        ? `第一關小角度轉正上限 ±${data.max_rotation_angle}°`
        : "第一關小角度轉正已關閉";
      const s2Note = data.enable_stage2_orb !== false
        ? "第二關已開啟。找到的相似結果請自行看圖確認。"
        : "第二關已關閉。";
      ui.fpSelfLimit.textContent = `${missedNote}${rotNote}。${s2Note}`;
    } else {
      ui.fpSelfLimit.textContent = `${missedNote}影片剪得太短或改動太多時，可能會比不到。`;
    }
    ui.fpSelfLimit.hidden = false;

    if (data.settings) renderSelfTestSettings(data.settings);
    if (Array.isArray(data.records)) {
      renderSelfTestHistory(data.records);
    } else {
      renderSelfTestHistory(selfTestRecords);
    }
    updateControls();
    return summaryText;
  }

  function selfTestProgressText(progress, seconds) {
    let doing = "正在本機製作變形檔案並保存測試紀錄";
    if (progress?.running) {
      if (progress.stage === "variant") doing = `正在做第 ${progress.current} / ${progress.total} 種變形`;
      else if (progress.stage === "control") doing = "變形做完了，正在比對無關照片";
      else if (progress.stage === "loading") doing = "正在讀取你選的檔案";
    }
    return `${doing}…（已經過 ${seconds} 秒）`;
  }

  // 每秒更新一次畫面上的進度與秒數；回傳停止函式
  function watchSelfTestProgress() {
    const started = Date.now();
    let latest = null;
    let stopped = false;
    let polling = false;
    const show = () => status(ui.fpSelfStatus, selfTestProgressText(latest, Math.floor((Date.now() - started) / 1000)));
    show();
    const timer = setInterval(async () => {
      show();
      if (polling) return;
      polling = true;
      try {
        const progress = await request("/self-test/progress");
        if (!stopped && progress.running) {
          latest = progress;
          show();
        }
      } catch {
        // 進度查詢失敗不影響測試本身
      } finally {
        polling = false;
      }
    }, 1000);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }

  function upload(path, field, files) {
    const body = new FormData();
    files.forEach((file) => body.append(field, file));
    if ((path === "/add" || path === "/match") && ui.fpSampleInterval.value !== "auto") {
      body.append("seconds_per_hash", ui.fpSampleInterval.value);
    }
    if (path === "/match") {
      const rotOn = ui.fpAllowRotation ? ui.fpAllowRotation.checked : true;
      const rotMax = ui.fpMaxRotationAngle ? ui.fpMaxRotationAngle.value : "12";
      const s2On = ui.fpEnableStage2Orb ? ui.fpEnableStage2Orb.checked : true;
      body.append("allow_small_rotation", String(rotOn));
      body.append("max_rotation_angle", String(rotMax));
      body.append("enable_stage2_orb", String(s2On));
    }
    return request(path, { method: "POST", body });
  }

  ui.showFace.addEventListener("click", () => choosePanel(false));
  ui.showFingerprints.addEventListener("click", () => choosePanel(true));
  ui.fpExportLocalFeatures.addEventListener("change", updateExportJsonLink);
  ui.fpSampleInterval.addEventListener("change", renderSampling);
  ui.fpAllowRotation?.addEventListener("change", () => {
    if (library) renderSampling();
    else renderRotationSettings();
    updateControls();
  });
  ui.fpMaxRotationAngle?.addEventListener("change", () => {
    if (library) renderSampling();
    else renderRotationSettings();
  });
  ui.fpEnableStage2Orb?.addEventListener("change", () => {
    if (library) renderSampling();
    else renderStage2Settings();
  });
  onFile(ui.fpFiles, ui.fpPick, (files) => run(ui.fpLibraryStatus, "正在本機產生指紋…", async () => {
    const data = await upload("/add", "files", files);
    renderLibrary(data);
    clearResults();
    const skipped = data.skipped.length ? ` ${data.skipped.length} 個檔案無法讀取或格式不支援。` : "";
    return `已建立 ${data.added_fingerprints} 枚指紋。${skipped}`;
  }));
  onFile(ui.fpImport, ui.fpImportPick, (files) => run(ui.fpLibraryStatus, "正在讀取指紋檔…", async () => {
    const data = await upload("/import", "file", files);
    renderLibrary(data);
    clearResults();
    return `已匯入 ${data.imported_fingerprints} 枚指紋。`;
  }));
  onFile(ui.fpQuery, ui.fpMatchPick, (files) => {
    clearResults();
    run(ui.fpMatchStatus, "正在本機比對檔案…", async () => renderMatch(await upload("/match", "file", files)));
  });

  // 更換檔案不刪除既有測試紀錄（僅在按刪除時刪除）
  onFile(ui.fpSelfSource, ui.fpSelfPick, ([file]) => {
    selfSource = file;
    updateControls();
  });
  onFile(ui.fpSelfControl, ui.fpSelfControlPick, ([file]) => {
    selfControl = file;
    updateControls();
  });
  ui.fpSelfControlClear.addEventListener("click", () => {
    selfControl = null;
    updateControls();
    ui.fpSelfControlPick.focus();
  });
  ui.fpSelfRun.addEventListener("click", () => run(ui.fpSelfStatus, "正在本機製作變形檔案並保存測試紀錄…", async () => {
    const body = new FormData();
    body.append("source", selfSource);
    if (selfControl) body.append("unrelated_photo", selfControl);
    const rotOn = ui.fpAllowRotation ? ui.fpAllowRotation.checked : true;
    const rotMax = ui.fpMaxRotationAngle ? ui.fpMaxRotationAngle.value : "12";
    const s2On = ui.fpEnableStage2Orb ? ui.fpEnableStage2Orb.checked : true;
    body.append("allow_small_rotation", String(rotOn));
    body.append("max_rotation_angle", String(rotMax));
    body.append("enable_stage2_orb", String(s2On));
    selfSource = null;
    selfControl = null;
    const stopWatching = watchSelfTestProgress();
    try {
      return renderSelfTest(await request("/self-test", { method: "POST", body }));
    } finally {
      stopWatching();
    }
  }));

  ui.fpSelfStorageEditBtn.addEventListener("click", () => {
    const opening = ui.fpSelfStorageEditor.hidden;
    ui.fpSelfStorageEditor.hidden = !opening;
    if (opening) {
      ui.fpSelfStorageInput.value = selfTestSettings?.records_dir || "";
      ui.fpSelfStorageInput.focus();
    }
  });
  ui.fpSelfStorageCancel.addEventListener("click", () => {
    ui.fpSelfStorageEditor.hidden = true;
    if (selfTestSettings) renderSelfTestSettings(selfTestSettings);
  });
  ui.fpSelfStorageInput.addEventListener("input", () => {
    if (looksLikeIcloudPath(ui.fpSelfStorageInput.value)) {
      ui.fpSelfIcloudWarning.textContent = "警告：你輸入的路徑看起來位於 Desktop、Documents 或 iCloud Drive，可能會被 iCloud 自動同步到雲端。私密影像建議改存在家目錄底下（例如預設的 ~/性影像追蹤_自我測試紀錄）。";
      ui.fpSelfIcloudWarning.hidden = false;
    } else if (!selfTestSettings?.is_icloud_risk) {
      ui.fpSelfIcloudWarning.hidden = true;
    }
  });
  ui.fpSelfStorageSave.addEventListener("click", () => run(ui.fpSelfStatus, "正在更新紀錄存放位置…", async () => {
    const data = await request("/self-test/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records_dir: ui.fpSelfStorageInput.value.trim(), reset_default: false }),
    });
    renderSelfTestSettings(data);
    renderSelfTestHistory(data.records);
    ui.fpSelfStorageEditor.hidden = true;
    return data.is_icloud_risk
      ? "已更新存放位置（請注意上方的 iCloud 同步風險警告）。"
      : "已更新測試紀錄存放位置。";
  }));
  ui.fpSelfStorageReset.addEventListener("click", () => run(ui.fpSelfStatus, "正在恢復預設存放位置…", async () => {
    const data = await request("/self-test/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records_dir: "", reset_default: true }),
    });
    renderSelfTestSettings(data);
    renderSelfTestHistory(data.records);
    ui.fpSelfStorageEditor.hidden = true;
    return "已恢復預設存放位置（家目錄底下，權限 0700）。";
  }));

  ui.fpSelfDownloadAll.addEventListener("click", () => {
    if (!selfTestState?.downloadAllUrl) return;
    openDownloadModal({
      url: selfTestState.downloadAllUrl,
      label: "全部變形檔與 README.txt（ZIP）",
      filename: `fingerprint_selftest_${selfTestState.mediaType}_${selfTestState.recordId}.zip`,
      reminder: selfTestState.reminder,
    });
  });
  ui.fpSelfRevealFinder.addEventListener("click", () => {
    if (!selfTestState?.revealUrl) return;
    run(ui.fpSelfStatus, "正在開啟資料夾…", async () => {
      const res = await request(`/self-test/records/${encodeURIComponent(selfTestState.recordId)}/reveal`, { method: "POST" });
      return res.revealed ? `已開啟資料夾：${res.folder_path}` : `資料夾位置：${res.folder_path}`;
    });
  });
  ui.fpSelfToggleAllBlur.addEventListener("click", () => {
    selfTestAllRevealed = !selfTestAllRevealed;
    ui.fpSelfResultGroups.querySelectorAll(".fp-thumb-btn").forEach((btn) => {
      setThumbRevealed(btn, selfTestAllRevealed);
    });
    ui.fpSelfResultGroups.querySelectorAll(".fp-video-figure").forEach((fig) => {
      const stage = fig.querySelector(".fp-video-stage");
      const toggleBtn = fig.querySelector(".fp-mini-link");
      if (stage) setVideoRevealed(stage, toggleBtn, selfTestAllRevealed);
    });
    ui.fpSelfToggleAllBlur.textContent = selfTestAllRevealed ? "全部重新模糊" : "全部顯示清晰";
  });
  ui.fpSelfDeleteCurrent.addEventListener("click", () => {
    if (!selfTestState?.recordId) return;
    openDeleteModal({
      mode: "single",
      recordId: selfTestState.recordId,
      label: `${selfTestState.createdAtDisplay}（${selfTestState.mediaType === "video" ? "短片" : "照片"}）`,
    });
  });
  ui.fpSelfDeleteAll.addEventListener("click", () => {
    if (!selfTestRecords.length) return;
    openDeleteModal({ mode: "all" });
  });

  ui.fpSelfDownloadCancel.addEventListener("click", closeDownloadModal);
  ui.fpSelfDownloadClose.addEventListener("click", closeDownloadModal);
  ui.fpSelfDownloadModal.addEventListener("click", (ev) => {
    if (ev.target === ui.fpSelfDownloadModal) closeDownloadModal();
  });
  ui.fpSelfDownloadConfirm.addEventListener("click", () => {
    const target = pendingDownload;
    closeDownloadModal();
    if (target) triggerDownload(target.url, target.filename);
  });

  ui.fpSelfDeleteCancel.addEventListener("click", closeDeleteModal);
  ui.fpSelfDeleteClose.addEventListener("click", closeDeleteModal);
  ui.fpSelfDeleteModal.addEventListener("click", (ev) => {
    if (ev.target === ui.fpSelfDeleteModal) closeDeleteModal();
  });
  ui.fpSelfDeleteConfirm.addEventListener("click", () => {
    const target = pendingDelete;
    closeDeleteModal();
    if (!target) return;
    if (target.mode === "all") {
      run(ui.fpSelfStatus, "正在永久刪除全部測試紀錄…", async () => {
        const res = await request("/self-test/records", { method: "DELETE" });
        selfTestRecords = res.records || [];
        resetSelfTestView();
        return `已永久刪除全部 ${res.deleted_count} 筆測試紀錄。`;
      });
    } else {
      run(ui.fpSelfStatus, "正在永久刪除該筆測試紀錄…", async () => {
        const res = await request(`/self-test/records/${encodeURIComponent(target.recordId)}`, { method: "DELETE" });
        selfTestRecords = res.records || [];
        if (selfTestState?.recordId === target.recordId) {
          resetSelfTestView();
        } else {
          renderSelfTestHistory(selfTestRecords);
        }
        return "已永久刪除該筆測試紀錄。";
      });
    }
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!ui.fpSelfDownloadModal.hidden) closeDownloadModal();
      if (!ui.fpSelfDeleteModal.hidden) closeDeleteModal();
    }
  });

  ui.fpHide.addEventListener("change", () => run(ui.fpLibraryStatus, "正在更新檔名設定…", async () => {
    const data = await request("/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hide_filenames: ui.fpHide.checked }),
    });
    renderLibrary(data);
    clearResults();
    return "";
  }));
  ui.fpClear.addEventListener("click", () => {
    if (!window.confirm("清空這次工作階段中的指紋？已匯出的檔案會保留。")) return;
    run(ui.fpLibraryStatus, "正在清空指紋…", async () => {
      renderLibrary(await request("/clear", { method: "POST" }));
      clearResults();
      return "已清空指紋清單。";
    });
  });
})();
