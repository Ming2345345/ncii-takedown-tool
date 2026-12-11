(() => {
  const byId = (id) => document.getElementById(id);
  const ui = Object.fromEntries([
    "showFace", "showFingerprints", "showComplaint",
    "facePanel", "fingerprintPanel", "complaintPanel",
    "fpGoComplaint",
    "cpSummaryCount", "cpSummaryDetail",
    "cpUrls", "cpSiteName", "cpDiscoveredAt", "cpContentType", "cpUploader", "cpNotes",
    "cpHideFilenames", "cpIncludeFp", "cpIncludeFace", "cpRunDns",
    "cpDnsBtn", "cpPreviewBtn", "cpExportBtn", "cpTrackBtn", "cpStatus",
    "cpAutoSummary", "cpDnsResults",
    "cpTemplateTabs", "cpTemplateBadge", "cpTemplatePortal", "cpTemplateCopy", "cpTemplatePre",
  ].map((id) => [id, byId(id)]));

  if (!ui.showComplaint || !ui.complaintPanel) return;

  let busy = false;
  let latestPack = null;
  let activeTemplateId = "tw_mohw_siarc";

  function nowLocalString() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}（本機時間）`;
  }

  if (ui.cpDiscoveredAt && !ui.cpDiscoveredAt.value) {
    ui.cpDiscoveredAt.value = nowLocalString();
  }

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function setStatus(msg, isError = false) {
    ui.cpStatus.textContent = msg;
    ui.cpStatus.dataset.error = String(isError);
  }

  function updateBusy(nextBusy) {
    busy = nextBusy;
    [ui.cpDnsBtn, ui.cpPreviewBtn, ui.cpExportBtn].forEach((btn) => {
      if (btn) btn.disabled = busy;
    });
  }

  function collectPayload(overrideDns) {
    return {
      urls: ui.cpUrls.value || "",
      site_name: ui.cpSiteName.value || "",
      discovered_at: ui.cpDiscoveredAt.value || "",
      content_type: ui.cpContentType.value || "ncii_adult",
      uploader_account: ui.cpUploader.value || "",
      notes: ui.cpNotes.value || "",
      hide_filenames: ui.cpHideFilenames.checked,
      include_fingerprints: ui.cpIncludeFp.checked,
      include_face_match: ui.cpIncludeFace.checked,
      run_dns_lookup: overrideDns !== undefined ? overrideDns : ui.cpRunDns.checked,
    };
  }

  async function apiJson(path, options) {
    let resp;
    let data;
    try {
      resp = await fetch(`/api/complaint${path}`, { cache: "no-store", ...options });
      data = await resp.json();
    } catch {
      throw new Error("連不上工具。請確認工具有開啟，再試一次。");
    }
    if (!resp.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "操作沒完成。請檢查填寫的內容後再試。");
    }
    return data;
  }

  function renderSummary(data) {
    const fpEntries = data.fingerprint_entry_count || 0;
    const fpHits = data.fingerprint_match_hit_count || 0;
    const faceSegs = data.face_match ? (data.face_match.segment_count || 0) : 0;
    ui.cpSummaryCount.textContent = `${fpEntries} 筆指紋 · ${faceSegs} 段人臉`;
    ui.cpSummaryDetail.textContent = fpHits
      ? `最近指紋比對有 ${fpHits} 筆可能命中`
      : "不含影像、縮圖與臉部特徵";

    const items = [
      `已加入 ${fpEntries} 個項目，共 ${data.fingerprint_total_hashes || 0} 枚基本指紋。這些指紋無法還原畫面。`,
      fpHits ? `會附上最近比對的 ${fpHits} 筆相似結果。` : "目前沒有指紋比對結果。仍可填網址產生草稿。",
      data.face_match
        ? `會附上 ${faceSegs} 段人臉比對的時間和相似度，已排除 ${data.face_match.excluded_segment_count || 0} 段。有 ${data.face_match.pending_review_count || 0} 段待人工複核，確認前不會放入申訴包。來源為 ${data.face_match.source_label}。`
        : "完成影片人臉比對後，這裡會帶入片段時間。",
      "申訴包不含原始照片、影片、縮圖或臉部特徵。",
    ];
    ui.cpAutoSummary.replaceChildren(...items.map((txt) => el("li", txt)));
  }

  function renderDnsList(results) {
    if (!results || !results.length) {
      ui.cpDnsResults.replaceChildren(
        el("li", "還沒查詢網域。需要時，填好網址後點「查詢網域」。", "fp-note"),
      );
      return;
    }
    ui.cpDnsResults.replaceChildren(...results.map((r) => {
      const li = el("li", "", "fp-item cp-dns-item");
      const wrap = el("div");
      const cdnTag = r.cdn_detected ? `CDN：${r.cdn_detected}` : "未辨識為常見 CDN";
      wrap.append(
        el("strong", `${r.hostname} · ${cdnTag}`),
        el("small", `系統 DNS 解析 IP：${r.ips && r.ips.length ? r.ips.join(", ") : "無解析紀錄"}`),
      );
      if (r.nameservers && r.nameservers.length) {
        wrap.append(el("small", `NS：${r.nameservers.slice(0, 4).join(", ")}`));
      }
      if (r.note || r.error) {
        wrap.append(el("small", r.note || r.error));
      }
      if (r.is_cloudflare || r.cloudflare_abuse_url) {
        const linkP = el("small");
        linkP.append("官方管道（不做穿透）：");
        const a = el("a", r.is_cloudflare ? "開啟 Cloudflare 官方 Abuse 表單" : "Cloudflare 官方 Abuse 表單（若經其代理）");
        a.href = r.cloudflare_abuse_url || "https://abuse.cloudflare.com/";
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        linkP.append(a);
        wrap.append(linkP);
      }
      li.append(wrap);
      return li;
    }));
  }

  function renderTemplates(pack) {
    latestPack = pack;
    const templates = pack.templates || [];
    if (!templates.length) return;
    if (!templates.some((t) => t.id === activeTemplateId)) {
      activeTemplateId = templates[0].id;
    }

    ui.cpTemplateTabs.replaceChildren(...templates.map((tpl) => {
      const btn = el("button", tpl.short_title, "btn");
      btn.type = "button";
      btn.setAttribute("aria-pressed", String(tpl.id === activeTemplateId));
      btn.addEventListener("click", () => {
        activeTemplateId = tpl.id;
        renderTemplates(latestPack);
      });
      return btn;
    }));

    const current = templates.find((t) => t.id === activeTemplateId) || templates[0];
    ui.cpTemplateBadge.textContent = current.badge || "草稿，送出前請確認";
    ui.cpTemplatePortal.href = current.portal_url;
    ui.cpTemplatePortal.textContent = current.portal_url;
    ui.cpTemplatePre.textContent = current.content;
    ui.cpTemplateCopy.disabled = false;
  }

  async function refreshSummaryAndPreview(silent = false) {
    try {
      const summary = await apiJson("/summary");
      renderSummary(summary);
      if (!latestPack) {
        const pack = await apiJson("/preview", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(collectPayload(false)),
        });
        renderTemplates(pack);
        renderDnsList(pack.dns_cdn_checks);
      }
    } catch (err) {
      if (!silent) setStatus(err.message, true);
    }
  }

  function openComplaintPanel() {
    ui.facePanel.hidden = true;
    ui.fingerprintPanel.hidden = true;
    byId("trackerPanel").hidden = true;
    byId("showTracker").setAttribute("aria-pressed", "false");
    ui.complaintPanel.hidden = false;
    ui.showFace.setAttribute("aria-pressed", "false");
    ui.showFingerprints.setAttribute("aria-pressed", "false");
    ui.showComplaint.setAttribute("aria-pressed", "true");
    refreshSummaryAndPreview(true);
  }

  ui.showComplaint.addEventListener("click", openComplaintPanel);
  ui.cpTrackBtn.addEventListener("click", () => {
    const payload = collectPayload(false);
    if (!payload.urls.trim()) {
      setStatus("請先輸入至少一筆涉案網址。", true);
      ui.cpUrls.focus();
      return;
    }
    document.dispatchEvent(new CustomEvent("tracker-import-complaint", { detail: payload }));
  });
  if (ui.fpGoComplaint) {
    ui.fpGoComplaint.addEventListener("click", openComplaintPanel);
  }

  ui.cpDnsBtn.addEventListener("click", async () => {
    if (busy) return;
    updateBusy(true);
    setStatus("正在查詢網域。工具不會開啟該網頁。");
    try {
      const data = await apiJson("/dns-check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ urls: ui.cpUrls.value || "" }),
      });
      renderDnsList(data.results);
      ui.cpRunDns.checked = true;
      // 同步刷新草稿讓 DNS 結果寫進預覽
      const pack = await apiJson("/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectPayload(true)),
      });
      renderTemplates(pack);
      setStatus(`已查完 ${data.results.length} 個網域。草稿已更新。`);
    } catch (err) {
      setStatus(err.message, true);
    } finally {
      updateBusy(false);
    }
  });

  ui.cpPreviewBtn.addEventListener("click", async () => {
    if (busy) return;
    updateBusy(true);
    setStatus("正在本機更新四份繁中＋英文申訴草稿…");
    try {
      const summary = await apiJson("/summary");
      renderSummary(summary);
      const pack = await apiJson("/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectPayload()),
      });
      renderTemplates(pack);
      renderDnsList(pack.dns_cdn_checks);
      setStatus("草稿已更新。送出前請確認內容。");
    } catch (err) {
      setStatus(err.message, true);
    } finally {
      updateBusy(false);
    }
  });

  ui.cpExportBtn.addEventListener("click", async () => {
    if (busy) return;
    updateBusy(true);
    setStatus("正在本機打包離線申訴包（ZIP，不含影像、縮圖與臉部特徵）…");
    try {
      const payload = collectPayload();
      const resp = await fetch("/api/complaint/export", {
        method: "POST",
        cache: "no-store",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        let detail = "匯出申訴包失敗。";
        try {
          const errJson = await resp.json();
          if (typeof errJson.detail === "string") detail = errJson.detail;
        } catch {}
        throw new Error(detail);
      }
      const blob = await resp.blob();
      const cd = resp.headers.get("Content-Disposition") || "";
      const match = cd.match(/filename="([^"]+)"/);
      const filename = match ? match[1] : "offline_complaint_pack.zip";
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      setStatus(`已下載離線申訴包：${filename}（內含離線 HTML、JSON 與四份繁中＋英文純文字草稿）。`);
    } catch (err) {
      setStatus(err.message, true);
    } finally {
      updateBusy(false);
    }
  });

  ui.cpTemplateCopy.addEventListener("click", async () => {
    if (!ui.cpTemplatePre.textContent) return;
    try {
      await navigator.clipboard.writeText(ui.cpTemplatePre.textContent);
      setStatus("已複製目前顯示的申訴草稿（送出前請再次確認內容與個資欄位）。");
    } catch {
      setStatus("無法自動複製。請選取文字手動複製，或下載申訴包。", true);
    }
  });
})();
