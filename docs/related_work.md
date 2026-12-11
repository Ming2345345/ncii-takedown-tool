# 相關研究與產品調查

1. 截至 2026 年 11 月 30 日，主要技術與工作流程各有先例，尚未找到公開可核實、同時涵蓋本人臉部資料留在裝置、已知照片與影片的感知雜湊及自我測試、台美離線申訴包的被害人端工具。
2. 首爾市的 AI 刪除支援最接近整體任務，已結合新素材搜尋、複本追查及下架協助，並公開說明使用人臉與物件辨識。被害人是否須交臉照以及臉部資料是否離開裝置，未能確認。
3. Loti AI 最接近商用的身分搜尋與下架流程，會收集臉部掃描並建立樣板。Raksha Hash 的公開程式已結合本機 PDQ（照片及影片單幀）與印度報案草稿，其實際平台串接未能確認。
4. 本專案可主張的差異是把待確認影片的本機軌跡比對、PDQ／vPDQ 副本核對及自我測試，接到台美申訴文件流程。範圍限於使用者已可取得的素材，相似度命中須經人工確認。
5. Boddeti、HERS、CryptoMask 等已做過密文人臉比對。BFV／CKKS 的研究空間在於量化對低畫質換臉片軌跡判定的影響、結果只由授權方解密的端到端設計，以及防止冒用與大量查詢。

## 範圍與判讀

本文以官方文件、法規、論文及作者程式庫為主。NCII 指未經同意的私密影像，涵蓋原始或合成影像。表中的「新換臉片」指缺少這支合成片的已知副本仍有機會處理。以本人身分找候選片段、判斷是否經過合成、承認未經同意及作成下架決定，各需要不同的證據。已知影像欄指檔案或內容匹配，僅依既有網址受理的服務另列在下架欄。公開程式碼與開源授權分開標示，未操作正式服務、提交個案或獨立驗證廠商成效。

本機原型 README 已列出 SCRFD＋ArcFace 軌跡投票、PDQ／vPDQ、副本比對及自我測試。原型 README 另列出已交付的離線申訴包（衛福部性影像處理中心、iWIN、美國 TAKE IT DOWN Act、StopNCII／NCMEC 四份繁中＋英文草稿，匯出為不含影像與臉部特徵的 ZIP）；2026-12-01 更正，先前版本誤記為未交付。BFV／CKKS 為研究方向。此處「本機」包含瀏覽器送檔至同一裝置的服務。 [本機原型說明](../face_check_app/README.md) · [架構文件](privacy_architecture.md)

## 比較表

| 產品／研究 | 是否需上傳臉或照片 | 新換臉片 | 已知影像 | 下架或通報 | 開源 | 適用地區／範圍 |
|---|---|---|---|---|---|---|
| 本專案 | 臉照、明文特徵留在裝置 | 本機找本人疑似片段 | 本機 PDQ／vPDQ、自我測試 | 離線申訴包（四份台美草稿，已交付） | 未確認對外授權 | 台灣、美國申訴格式 |
| StopNCII.org | 檔案留在裝置，送雜湊 | 已持有的合成片可登錄 | 照片 PDQ／PhotoDNA、影片 MD5 | 合作平台審核與處置 | PDQ 開源，服務未確認 | 跨國、成人、合作平台 |
| NCMEC Take It Down | 檔案留在裝置，送雜湊 | 已持有素材可比對，無身分搜尋 | 正式服務為影像／影片雜湊 | 合作平台處置 | 服務未能確認 | 跨國、影像拍攝時未滿 18 歲 |
| Meta HMA／ThreatExchange | 部署方處理候選素材，無被害人臉照建檔流程 | 可比已知合成素材 | PDQ／TMK+PDQF／vPDQ 等 | 平台自行設定處置 | 是 | 各地平台自建 |
| PimEyes | 上傳含臉照片 | 可找公開網頁圖片，影片辨識未能確認 | 臉部相似圖片 | 索引排除與部分方案代理申請 | 未公開 | 其公開網頁圖片索引 |
| FaceCheck.ID | 上傳含臉照片 | 可找公開圖片，影片辨識未能確認 | 臉部相似圖片 | 移除自家索引 | 未公開 | 其公開網頁圖片索引 |
| Loti AI | 提交臉部掃描，服務建立並保有樣板 | 宣稱可找真實及 AI 內容 | 臉部及脈絡匹配 | 受委託發出移除請求 | 未公開 | 成人及公眾人物，實際市場未能確認 |
| Ceartas | 深偽功能建立生物特徵，另有證據上傳 | 宣稱搜尋、辨識合成及支援移除 | 內容匹配及外流監測 | 受委託發通知／去索引 | 未公開 | 創作者、品牌及代理商，跨站 |
| Rulta | 人臉搜尋需上傳照片，部分驗證要求自拍或替代方式 | 深偽可申訴，自動搜尋新換臉影片未能確認 | 反向圖片搜尋及外流監測 | DMCA／平台申訴 | 未公開 | 創作者及代理商，跨站 |
| Alecto AI | 指引從案情與連結開始，附件是否必要未能確認 | 已知案件支援 | 無內容匹配功能的公開證據 | 起草及經授權代送部分請求 | 未公開 | 影像性暴力被害人，跨國指引 |
| 韓國 NCDSCR | 依個案提交資料，臉部參考是否必填未能確認 | 官方確認監測中偵測合成物 | 搜尋及監測再散布 | 機構刪除支援，部分通知自動化 | 未公開 | 韓國全國 |
| 首爾市 AI 刪除支援 | 臉部資料的提交及處理位置未能確認 | 官方稱可搜部分無原檔的涉案素材 | 原件、複本及變形素材 | 公部門自動刪除通報與協助 | 未公開，公布免費技術移轉 | 首爾服務，向韓國其他單位移轉 |
| 台灣性影像處理中心 | 線上入口要求相關事證，未列必須上傳臉照 | 可申訴已知不實性影像 | 依案件受理，未查得公開比對功能 | 通知限制瀏覽或移除 | 未公開 | 台灣 |
| 台灣 iWIN | 網址、事由及相關事證，未列必須上傳臉照 | 性影像散布導向性影像處理中心 | 依分工受理網路內容 | 受理有害兒少網路內容並轉介 | 未公開 | 台灣 |
| 台灣展翅協會 | 計畫面向持有素材的兒少案件，臉照要求未能確認 | 未能確認 | 兒少性影像轉碼比對 | 協助移除 | 未公開 | 台灣、兒少案件 |
| YouTube Likeness detection | 身分證件及自拍影片 | 在 YouTube 找疑似經 AI 變造的人像 | 人像匹配 | 平台內隱私申訴 | 未公開 | 合格 YouTube 創作者，部分對象擴大試辦 |
| Google Search 移除工具 | 可從結果及網址提出，另可附辨識事證 | 可申訴已知真實或合成內容 | 可依申訴選擇過濾相似結果 | 搜尋去索引 | 未公開 | Google 搜尋，地區依上線範圍 |
| AntiNCII | 檔案留在裝置，送雜湊；可另提供網址 | 已持有素材可登錄 | 照片 PDQ、影片 MD5 | 申訴指引／提交協助，實際合作名單未能確認 | 服務未能確認 | 成人、提供跨國資源 |
| Asmita | 依網址提交案件資料，本機 PDQ 規劃中 | 未見人臉搜尋 | 已知照片雜湊規劃中 | 印度通知路由 | Apache-2.0 | 印度 |
| Raksha Hash | 本機 PDQ，可送雜湊或案件資料 | 未見人臉搜尋 | 已知照片及影片單幀 | 印度報案草稿及入口指引 | 公開程式碼，授權未能確認 | 印度 |
| Forensics Pipeline | 上傳參考圖片 | 未能確認 | 宣稱可找已知外流 | 產生申訴 | 公開程式碼，授權未能確認 | 印度情境 |
| ID-Reveal／POI-Forensics | 作者程式可在自有環境跑 | 結合參考素材判斷身分動態異常 | 不適用 | 無 | 有公開程式碼 | 研究原型，無地區限制 |
| Boddeti／HERS／CryptoMask／CryptoFace | 依協定送密文或祕密分享 | 提供比對元件，未驗證本案換臉流程 | 輸入為人臉或其特徵 | 無 | 部分有公開程式碼 | 研究原型，無地區限制 |
| IDFace／MLP-Hash | 比對受保護的模板 | 未評估本案情境 | 臉部模板匹配 | 無 | 見論文，完整實作未確認 | 研究原型，無地區限制 |
| NCII 通報與移除研究 | 不適用 | 研究受理真實或合成案件的程序 | 有研究分析重傳與移除 | 研究工作流程及政策 | 不適用 | 依研究樣本與平台 |

## A. 產品與服務

### 既有副本及平台基礎設施

- **StopNCII.org（SWGfL）**。免費成人工具，申請者須為影像中的人、拍攝時已滿 18 歲，並持有影像檔案。裝置端產生雜湊，再把雜湊分享給合作平台。官方 FAQ 明列照片 PDQ／PhotoDNA、影片 MD5。MD5 針對位元完全相同的影片，不能比照本專案逐幀的 vPDQ。合作平台依各自政策處置，StopNCII 公開建案頁採選檔流程，未見接受外部 vPDQ 或 JSON／CSV 匯入的介面。 [運作方式](https://stopncii.org/how-it-works/) · [FAQ](https://stopncii.org/faq/) · [建案](https://stopncii.org/create-your-case/)
- **NCMEC Take It Down**。免費，可在美國境外使用。依素材拍攝時年齡判定，當時未滿 18 歲者成年後仍適用。裝置端計算且僅送雜湊，官方 FAQ 未指名本服務使用的雜湊演算法。適用於參與平台的公開或未加密範圍。官方明示不要為了登錄而下載或轉傳素材，缺少原裝置檔案可循 CyberTipline 求助。 [FAQ](https://takeitdown.ncmec.org/faq/)
- **Meta HMA／ThreatExchange**。面向平台 Trust & Safety 團隊的免費開源元件，包含 PDQ 圖片感知雜湊及 TMK+PDQF、vPDQ 影片工具。HMA 是自行部署的計算、匹配與處置流程，平台設定候選素材來源及執行動作，運算與託管成本由部署方承擔。儲存庫也列出新版 Open Media Match。 [Meta 發布公告](https://about.fb.com/news/2022/12/meta-launches-new-content-moderation-tool/) · [GitHub](https://github.com/meta/ThreatExchange)

### 網路圖片搜尋與商用移除

- **PimEyes**。面向一般用戶的公開網頁圖片人臉搜尋，查詢時要交含臉照片。它能用臉部相似度找不同照片，也提供自家索引排除方案及特定付費方案的外站移除協助。公開價格頁提供分級訂閱，實際價格依頁面顯示。影片整段追蹤及 NCII 合作平台雜湊通報未能確認。 [產品](https://pimeyes.com/en) · [方案](https://pimeyes.com/en/pricing)
- **FaceCheck.ID**。上傳臉照後對公開圖片索引做身分相似度搜尋，通常回顯來源連結。以點數收費，查閱時官方列出以加密貨幣支付、每次搜尋耗 3 點，頁面所列方案有 US$47 等級。移除請求處理 FaceCheck 索引。臉部樣板及完整影片追蹤的實作未公開。 [搜尋及移除入口](https://facecheck.id/) · [說明](https://facecheck.id/en/Face-Search/FAQ) · [點數](https://facecheck.id/en/buy)
- **Loti AI**。為成年個人提供免費持續監測，藝人、公眾人物、品牌及代理商有付費方案，固定付費價未能確認。條款列出 facial and contextual recognition。生物特徵政策說明消費者方案收集臉部掃描，並儲存與身分關聯的 face signature，下架前會與身分證件照片比對。可監測未經授權使用的肖像，包括 AI 內容，並由服務發起移除。適用於其涵蓋網站，以美國服務商運作，台灣實際可用性未能確認。 [產品](https://www.lotiai.com/) · [服務條款](https://www.lotiai.com/terms-of-service) · [生物特徵政策](https://www.lotiai.com/biometric-privacy-policy) · [適用年齡](https://www.lotiai.com/additional-resources)
- **Ceartas**。面向創作者、品牌及其代理商，結合 AI 搜尋、內容匹配、人工審核、DMCA 及平台申訴。深偽頁面描述建立生物特徵及搜尋新合成內容，管理型服務頁列證據上傳。臉部原檔保留及參考資料的最低要求未能確認。公開方案有付費訂閱，列有 Deepfake Removals 的加值級距查閱時標示續費 US$349／月。網站數及成效屬廠商自述。 [深偽功能](https://www.ceartas.io/deepfake-removal) · [管理型服務](https://ceartas.beehiiv.com/p/deepfake-removal-service) · [價格](https://www.ceartas.io/pricing)
- **Rulta**。創作者外流監測與 DMCA 代送服務，使用名稱、反向圖片和 AI 人臉搜尋查找內容。使用臉部搜尋時要上傳照片，開啟帳戶時官方文件列出自拍或替代驗證選項，而持續人臉辨識設定列為選用。基本流程也能以創作者帳號或名稱監測，已知外流可從儀表板送出移除請求。公開訂閱分級及免費初掃；本次未確認其人臉搜尋可分析完整新換臉片。 [產品](https://www.rulta.com/) · [照片搜尋](https://help.rulta.com/en/article/how-does-ai-face-search-work-ys7wfu/) · [設定與驗證](https://help.rulta.com/en/article/setting-up-your-dashboard-tfpivu/) · [費用](https://www.rulta.com/pricing/)

### 公部門、非營利與新工具

- **Alecto AI**。免費，面向外流、性勒索、偷拍及合成私密影像被害人。官網展示用 AI 整理案情、草擬各站下架信、搜尋移除、報案及律師文件，部分請求經授權後可代送。沒有看見必須建臉部樣板的公開工作流程，也未能確認是否有自動人臉搜尋、可比對的內容索引、各國代送覆蓋及所有流程的附件要求。 [服務](https://alectoai.com/) · [深偽求助流程](https://alectoai.com/help/ai-nudes-deepfakes)
- **韓國 NCDSCR（중앙디지털성범죄피해자지원센터）**。公共被害人服務提供諮詢、刪除協助、事後監測及法醫療轉介，中心申請未見向被害人收取服務費。韓國政府 2026 年公告已把疑似合成物偵測接到主動監測，把部分刪除請求及後續狀態自動化，並與 NCMEC、Cloudflare 串接。公開資訊支持「找出被害人尚不知道的合成物」，尚不足以重建其本人身分檢索方式、臉照是否必填或資料流。 [中心](https://d4u.stop.or.kr/en/main) · [刪除支援](https://d4u.stop.or.kr/ko/support/delete/info) · [2026 年政府公告](https://www.korea.kr/news/policyNewsView.do?newsId=148961884)
- **首爾市 AI 刪除支援**。首爾市的在地服務與中央 NCDSCR 各有角色。2025 年政策頁說明自動偵測及刪除通報，2026 年市府公告表示可用影片、聲音、文字三種訊號尋找原檔未交付的涉案影片或其複本，並以人臉與物件辨識連結同一被害人的不同素材。市府宣布向其他韓國支援單位免費移轉技術。申請端是否交本人臉照、資料是否留在裝置、跨換臉器與低畫質準確率均未能確認。 [2025 年政策頁](https://scpm.seoul.go.kr/seoul-policy/evt0142) · [2026 年技術公告](https://www.seoul.go.kr/news/news_report.do?bbsNo=158&cntPerPage=10&curPage=1&nttNo=453170)
- **台灣衛福部性影像處理中心**。公共申訴與諮詢服務，未見申訴費用。受理包括合成不實性影像，申訴頁要求有效電子信箱、事由、具體訴求、網址與事證，未列人臉建檔要求。由中心協助通知限制瀏覽或移除，其公開入口未見提供民眾自助人臉或感知雜湊查詢。 [申訴](https://siarc.mohw.gov.tw/appeal.php) · [服務](https://siarc.mohw.gov.tw/service.php) · [刑法第 319 條之 4](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0000001&flno=319-4)
- **台灣 iWIN**。依《兒童及少年福利與權益保障法》第 46 條受理有害兒少身心的網路內容，入口要求網址及事由等資料，未見使用費或臉照建檔要求。現行入口明確把「性影像被散布於網路」導向性影像處理中心。台灣的申訴包應反映這項分工。 [iWIN 服務與轉介](https://i.win.org.tw/) · [兒少權法第 46 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=D0050001&flno=46)
- **台灣展翅協會的兒少性影像轉碼比對移除計畫**。台灣已有以轉碼進行比對及移除的兒少支援先例。衛福部性影像處理中心公開介紹該計畫，並另為成人介紹 StopNCII。展翅計畫的演算法細節、原檔與模板的完整資料流、個別案件費用未能確認。 [展翅計畫](https://www.ecpat.org.tw/Service.aspx?ID=51) · [性影像處理中心介紹](https://siarc.mohw.gov.tw/post_detail.php?poid=9)
- **YouTube Likeness detection（2025–2026）**。合格成年頻道持有人／管理員可用平台功能主動找 AI 生成或變造本人臉部的 YouTube 影片，查看命中後提出隱私申訴。驗證須交政府證件及自拍影片，並同意 YouTube 使用生物辨識。官方說明也會使用站內的本人圖像。2026 年公告擴大至部分公共領袖與記者。未見獨立使用費。 [功能與資格](https://support.google.com/youtube/answer/16440338?hl=en) · [擴大試辦公告](https://blog.youtube/news-and-events/expanding-likeness-detection-civic-leaders-journalists/)
- **Google Search 移除工具（2026）**。可一次申請移除多筆 NCII 搜尋結果，透過 Results about you 追蹤案件，並選擇過濾之後相似的搜尋結果。涵蓋真實及合成性影像。官方回報說明要求姓名與網址，另可附截圖或其他辨識事證。Google 也宣布與 StopNCII 合作，直接申訴與合作雜湊為不同路徑。服務沒有公開申請費。搜尋去索引只改變 Google 的顯示，來源網站仍須各自處理。 [產品更新](https://blog.google/products-and-platforms/products/search/remove-explicit-images/) · [回報說明](https://support.google.com/accounts/answer/17045517?hl=en-ST) · [StopNCII 合作公告](https://blog.google/products-and-platforms/products/search/stopncii-program-partnership/)
- **AntiNCII（2026）**。面向成人，公開建案頁支援提交已知連結，或從本機產生照片 PDQ、影片 MD5，原檔不離開裝置。官方說明描述代送報告與可能的雜湊分享，也提醒站外應依各平台程序提出。未能確認固定合作清單、去除成效及完整費用條件。 [服務首頁](https://antincii.org/) · [運作說明](https://antincii.org/publ/how-antincii-will-work) · [隱私告知](https://antincii.org/privacy)

### 申訴與法律流程先例

台灣成人案件可依《性侵害犯罪防治法》第 13 條的主管通報與平台處置流程，兒少案件適用《兒童及少年性剝削防制條例》第 8 條的 24 小時規定。美國 *TAKE IT DOWN Act* 的平台通知程序自 2026 年 5 月 19 日接受 FTC 執法，受涵蓋平台收到有效請求後須在 48 小時內移除，並在期限內合理努力找出、移除已知相同副本。該法涵蓋符合定義的數位偽造，和 NCMEC 的同名雜湊服務是兩個入口。美方可依有效通知要求，準備足以定位素材的資訊、未經同意的善意聲明、簽名及聯絡方式。離線申訴包可備妥欄位及提交資訊，提交後由受理機關或平台審查。 [性侵害犯罪防治法第 13 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=D0080079&flno=13) · [兒少性剝削防制條例第 8 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=D0050023&flno=8) · [美國公法 119-12](https://www.govinfo.gov/app/details/PLAW-119publ12) · [FTC 平台指引](https://www.ftc.gov/business-guidance/resources/complying-take-it-down-act)

## B. 學術研究（2018–2026）

### 隱私保護人臉比對

- **Vishnu Naresh Boddeti（2018），*Secure Face Matching Using Fully Homomorphic Encryption*，IEEE BTAS。** 對深度人臉特徵執行密文距離比對，已建立此專案 BFV／CKKS 路線的直接先例。原文及作者程式庫可查。 [作者研究頁](https://hal.cse.msu.edu/papers/secure-face-matching/) · [論文](https://arxiv.org/abs/1805.00577) · [程式庫](https://github.com/human-analysis/secure-face-matching)
- **Joshua J. Engelsma、Anil K. Jain、Vishnu Naresh Boddeti（2022），*HERS: Homomorphically Encrypted Representation Search*，IEEE Transactions on Biometrics, Behavior, and Identity Science。** 對表示向量降維再做同態加密檢索，比較臉部等大型特徵庫。這是把單次密文比對外推到大規模候選集合的直接先例。arXiv 版於 2020 年上傳。 [期刊版作者存檔](https://biometrics.cse.msu.edu/Publications/Fingerprint/EngelsmaJainBoddeti_HERS.pdf) · [arXiv](https://arxiv.org/abs/2003.12197) · [程式庫](https://github.com/human-analysis/hers-encrypted-image-search)
- **Hao Chen、Ilaria Chillotti、Yihe Dong、Oxana Poburinnaya、Ilya Razenshteyn、M. Sadegh Riazi（2020），*SANNS: Scaling Up Secure Approximate k-Nearest Neighbors Search*，USENIX Security。** 結合多種密碼元件保護向量近鄰查詢與結果，可作為一對多檢索的比較基準。 [USENIX 論文頁](https://www.usenix.org/conference/usenixsecurity20/presentation/chen-hao)
- **Jianli Bai、Xiaowu Zhang、Xiangfu Song、Hang Shao、Qifan Wang、Shujie Cui、Giovanni Russello（2023），*CryptoMask: Privacy-Preserving Face Recognition*，ICICS。** 結合 HE 與 MPC，比對時將閾值判定納入協定，回傳是否有人臉符合的資訊。適用於比較要讓查詢端取得哪一種輸出。 [出版資訊](https://research.monash.edu/en/publications/cryptomask-privacy-preserving-face-recognition/) · [論文](https://arxiv.org/abs/2307.12010)
- **Wei Ao、Vishnu Naresh Boddeti（2025），*CryptoFace: End-to-End Encrypted Face Recognition*，IEEE/CVF CVPR。** 把 FHE 保護範圍延伸到臉部影像輸入與特徵抽取。相較之下，本專案研究規格由被害人裝置先抽取特徵，再傳密文樣板，運算成本、信任邊界和傳輸資料均有差異。 [作者研究頁](https://hal.cse.msu.edu/papers/cryptoface-end-to-end-encrypted-face-recognition/) · [論文](https://arxiv.org/abs/2509.00332)
- **Yijia Chen、Fei Duan、Yuhui Zhao、Tailin Han、Jun Hu、Xuan Liu、Jialin Chen、Dong Bai（2025），*Efficient face information encryption and verification scheme based on full homomorphic encryption*，Scientific Reports 15, 11388。** 將特徵降維及混合式加密整合到加密域相似度計算，研究重心為臉部驗證。 [期刊論文](https://www.nature.com/articles/s41598-025-95383-2)
- **Davide Carnemolla、Dario Catalano、Mario Di Raimondo（2026），*GhostFaceMPC: Privacy-Preserving Face Recognition with Multi-Party Computation*，arXiv 預印本，未能確認同儕審查。** 由三台伺服器對分割分享的資料共同計算深度特徵、樣板相似度及門檻，重心為一對一身分驗證。其隱私性取決於協定的伺服器信任假設。 [預印本](https://arxiv.org/abs/2610.29987)

本專案的伺服器可見性須由完整協定定義。若被害方持有解密金鑰、伺服器接收密文樣板並回傳密文分數，伺服器可被限制在看不到樣板明文與分數明文。伺服器仍可能觀察查詢時間、數量、候選範圍及後續請求。若要保持「伺服器也看不到命中結果」，還需說明排序、閾值、回傳項目、查詢後行為及去識別紀錄的洩漏模型。密文比對也無法單獨驗證登錄的人臉屬於申請者。 [本專案密文比對架構](privacy_architecture.md) · [SANNS 的查詢與結果隱私問題](https://www.usenix.org/conference/usenixsecurity20/presentation/chen-hao)

### 生物特徵模板保護

- **Guangcan Mai、Kai Cao、Pong C. Yuen、Anil K. Jain（2019），*On the Reconstruction of Face Images from Deep Face Templates*，IEEE Transactions on Pattern Analysis and Machine Intelligence。** 在實驗條件下從深度臉部模板重建可供辨識的臉部圖像。原始 embedding 應視為敏感生物特徵，與 PDQ 等內容指紋的用途不同。 [作者論文](https://arxiv.org/abs/1703.00832)
- **Hatef Otroshi Shahreza、Vedrana Krivokuća Hahn、Sébastien Marcel（2023），*MLP-Hash: Protecting Face Templates via Hashing of Randomized Multi-Layer Perceptron*，EUSIPCO。** 以使用者特定的隨機 MLP 建立可撤銷模板，討論辨識效能及模板的不可連結性。此處的「雜湊」用於人臉模板保護。 [會議論文](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0000605.pdf)
- **Sunpill Kim、Seunghun Paik、Chanwoo Hwang、Dongsoo Kim、Junbum Shin、Jae Hong Seo（2025），*IDFace: Face Template Protection for Efficient and Secure Identification*，IEEE/CVF ICCV。** 以臉部模板保護支援一對多身分識別，提供比較模板設計在大庫識別下效能與安全假設的基準。 [論文與會議資訊](https://arxiv.org/abs/2507.12050)

### 依人物身分偵測影片深偽

- **Davide Cozzolino、Andreas Rössler、Justus Thies、Matthias Nießner、Luisa Verdoliva（2021），*ID-Reveal: Identity-Aware DeepFake Video Detection*，IEEE/CVF ICCV。** 從真實參考影片學習個人臉部動態，再找候選影片中與該人物不一致的表情及運動，證明身分條件與時間訊號的組合已有先例。 [會議論文](https://openaccess.thecvf.com/content/ICCV2021/papers/Cozzolino_ID-Reveal_Identity-Aware_DeepFake_Video_Detection_ICCV_2021_paper.pdf) · [程式庫](https://github.com/grip-unina/id-reveal)
- **Davide Cozzolino、Alessandro Pianese、Matthias Nießner、Luisa Verdoliva（2023），*Audio-Visual Person-of-Interest DeepFake Detection*，IEEE/CVF CVPR Workshops。** POI-Forensics 從參考影片學習聲音與臉部動態的身分表示，用跨片段的身分異常偵測視覺或聲音深偽。專案的靜態本人照與 ArcFace 軌跡投票回答待確認影片哪裡疑似出現本人，POI-Forensics 則檢驗影片對既有真實動態參考的相容性。 [會議論文](https://openaccess.thecvf.com/content/CVPR2023W/WMF/papers/Cozzolino_Audio-Visual_Person-of-Interest_DeepFake_Detection_CVPRW_2023_paper.pdf) · [程式庫](https://github.com/grip-unina/poi-forensics)

### NCII 偵測、移除與被害人支援

- **Clare McGlynn、Kelly Johnson、Erika Rackley、Nicola Henry、Nicola Gavey、Asher Flynn、Anastasia Powell（2021），*‘It’s Torture for the Soul’: The Harms of Image-Based Sexual Abuse*，Social & Legal Studies 30(4)。** 訪談呈現反覆外流與失去控制帶來的持續傷害，支持在工具中減少必須反覆查看素材與重複敘說的設計。 [大學典藏論文](https://kar.kent.ac.uk/83057/1/0964663920947791.pdf)
- **Antoinette Raffaela Huber、Zara Ward（2025，2024 年先行上線），*Non-consensual intimate image distribution: Nature, removal, and implications for the Online Safety Act*，European Journal of Criminology。** 分析英國 Revenge Porn Helpline 個案與平台分布、移除情形，顯示個案跨多種平台及通報制度，應把找到候選、去索引及來源下架各自記錄。 [期刊論文](https://journals.sagepub.com/doi/10.1177/14773708241255821)
- **Li Qiwei、Katelyn Kennon、Nicole Bedera、Asia A. Eaton、Eric Gilbert、Sarita Schoenebeck（2026），*Platforms as Crime Scene, Judge, and Jury: How Victim-Survivors of Non-Consensual Intimate Imagery Report Abuse Online*，ACM CHI。** 透過 13 位被害人的訪談，找出表單受限、處理不透明、回應不一致及重複蒐證等障礙。本專案的離線草稿、確認後才匯出與預設模糊，可對應其中部分負擔。 [作者全文](https://arxiv.org/html/2512.13500)
- **QayemDigital Research（2026），*Findable: A Biometric Measurement of Intimate Imagery Beyond the Reach of Ordinary Search*，Zenodo 預印本，未能確認同儕審查。** 以成人平台樣本研究影片中可搜尋人物文字及人臉群聚，描述純文字搜尋的涵蓋缺口。研究未判定樣本是否為 NCII，亦未展示隱私保護的被害人端檢索。 [預印本](https://zenodo.org/records/21895855)
- **Center for Democracy & Technology（2026），*Digital Fingerprints, Human Stakes: Governing NCII Hash-Matching*，研究報告。** 訪談產業、民間與被害人倡議者，整理平台內雜湊與跨平台雜湊分享的治理差異。英國 Ofcom 另公布主管機關的雜湊實施工具包，說明命中後處置、適用服務及 StopNCII 資料庫範圍。 [CDT 報告](https://cdt.org/insights/digital-fingerprints-human-stakes-governing-ncii-hash-matching/) · [Ofcom 工具包](https://www.ofcom.org.uk/online-safety/illegal-and-harmful-content/how-to-implement-hash-matching/intimate-image-abuse-hash-matching-toolkit)

## C. 開源與公開程式碼

- **Meta ThreatExchange**。PDQ、TMK+PDQF、vPDQ 與 HMA 的開源先例。可用來核對圖片、完整影片及片段副本匹配的不同範圍。本專案採用現成演算法，差異落在本機工作流程與使用者自我測試。 [GitHub](https://github.com/meta/ThreatExchange)
- **Raksha Hash**。可從公開程式確認瀏覽器端 WebAssembly PDQ，以及印度 First Information Report（FIR）草稿 PDF 匯出。照片直接產生指紋，影片在瀏覽器抽一幀再計算 PDQ。README 描述 Hindi／English 流程。授權、部署成效、直接通報及跨平台封鎖未能確認。這是本機指紋加申訴文書的直接先例。本專案 vPDQ 對整支影片取樣，可比較畫面序列中的副本片段。 [GitHub](https://github.com/examvijeta/Raksha-Hash) · [本機計算原始碼](https://raw.githubusercontent.com/examvijeta/Raksha-Hash/HEAD/components/ImageHasher.jsx) · [報案草稿原始碼](https://raw.githubusercontent.com/examvijeta/Raksha-Hash/HEAD/app/legal/page.jsx)
- **Asmita**。Apache-2.0，面向印度的 NCII 網址申訴及通知路由，可見期限與案件追蹤設計。設計文件把瀏覽器端 PDQ 與預防性寄送標成第二階段建置中，因此以「有申訴路由、規劃本機雜湊」納入比較。 [GitHub](https://github.com/saquibreja7-hash/Asmita) · [設計文件](https://github.com/saquibreja7-hash/Asmita/blob/master/ncii-india-system-design.md)
- **Forensics Pipeline**。印度情境的公開儲存庫，README 自述以前端上傳一張參考圖、發現外流和產生下架申請為主。它證明「搜尋後接申訴」已有公開方案。全本機處理、可換臉追蹤、授權與部署成效未能確認。 [GitHub](https://github.com/icancodefyi/forensics-pipeline)
- **ID-Reveal／POI-Forensics**。兩個研究團隊程式庫可下載，在自己的環境以參考影片分析候選素材。涵蓋身分動態或多模態臉部軌跡；用於其他場景前需逐一檢查程式、模型與資料授權。 [ID-Reveal GitHub](https://github.com/grip-unina/id-reveal) · [POI-Forensics GitHub](https://github.com/grip-unina/poi-forensics)
- **Secure Face Matching／HERS**。作者公開了密文向量匹配與大型表示庫搜尋的研究程式，適合核對輸入、伺服器計算及回傳資料的威脅模型。 [Secure Face Matching GitHub](https://github.com/human-analysis/secure-face-matching) · [HERS GitHub](https://github.com/human-analysis/hers-encrypted-image-search)

## D. 數位鑑識應用

CSAM 指兒少性虐待素材。以下的授權對象包含平台、非營利機構、警察及數位鑑識人員。工作範圍從已知素材比對、鑑識證物分類，到向託管商送出移除通知，各項工具有各自的資料與權限界線。

### 比對基礎設施與鑑識工具

- **Microsoft PhotoDNA**。對影像產生可用來匹配已知素材的特徵指紋。PhotoDNA Cloud Service 對符合資格並通過審核的客戶及開發者免費，官方另提供用無害樣本驗證整合的測試環境。這種相似影像比對可作為已知素材辨識的先例，命中指的是近似內容。 [產品](https://www.microsoft.com/en-us/PhotoDNA) · [FAQ](https://www.microsoft.com/en-us/PhotoDNA/FAQ)
- **Project VIC International**。提供執法與鑑識生態系使用的 VICS 資料模型和素材雜湊交換規格，讓不同鑑識產品互通並輔助同類案件辨識。官方有公開規格及開發資源，已知素材庫僅供適格合作方。 [計畫](https://www.projectvic.org/) · [FAQ](https://www.projectvic.org/contact) · [公開資源](https://github.com/Project-VIC-International)
- **英國 CAID（Child Abuse Image Database）**。Home Office 的受限鑑識資料庫，供英國指定執法機關處理影像、影片、雜湊及相關紀錄。適合比較跨案去重、既有分類重用、有限存取及資料治理。 [Home Office 隱私告知](https://www.gov.uk/government/publications/child-abuse-image-database/child-abuse-image-database-caid-privacy-notice--2)
- **Griffeye（Magnet Griffeye）**。面向數位鑑識與執法團隊的影像／影片大量分析工具，結合 NCMEC 與 Project VIC 的雜湊資料識別已知素材，另可分類、去重與視覺檢閱。 [產品](https://www.magnetforensics.com/products/magnet-griffeye/)
- **Magnet AXIOM**。以案內依法取得的數位資料做復原、索引與分析。Magnet 官方文件明列用雜湊集協助媒體分類，並能處理 Project VIC／CAID 鑑識工作流程。 [產品功能說明](https://www.magnetforensics.com/resources/overhauling-media-categorization-in-magnet-axiom-3-0-with-new-project-vic-caid-features/)
- **Cellebrite UFED／Physical Analyzer**。面向依法取得裝置的行動數位鑑識，官方版本文件列出多媒體鑑識和雜湊集相關支援。採購及授權條款依產品、用途和司法管轄區而異。公開資料未能確認台灣特定案件的採用與配置。 [Cellebrite 版本文件](https://media.cellebrite.com/wp-content/uploads/2019/06/ReleaseNotes_UFED_PA_7.20.pdf)
- **Thorn Safer**。供平台搭配專有感知雜湊、已知雜湊集及預測式 AI 辨識疑似 CSAM，支援 Trust & Safety 審查流程。平台在自身監管範圍內處置。 [產品](https://safer.io/solutions/) · [服務條款](https://safer.io/safer-products-services-terms-and-conditions/)
- **Project Arachnid**。Canadian Centre for Child Protection 經營的偵測與通知服務，利用網路掃描、雜湊比對及專業人員確認來找已知 CSAM，向託管業者送出移除通知。Shield 提供適格業者預先檢查。 [計畫及 Shield](https://www.projectarachnid.com/en/) · [隱私告知](https://projectarachnid.com/en/privacy-statement/)
- **台灣內政部警政署刑事警察局**。2025 年發布的《兒童及少年被害人性影像數位鑑識資料庫管理使用辦法》規定由刑事警察局建置管理，使用須經教育訓練，將查獲素材的指定雜湊用於既有案件驗證，資料庫本身依內政部說明不儲存性影像原檔及被害人身分。官方明示其目標是確認完全相同且未經變造的素材，公開資料未載明指定雜湊演算法，亦未能確認使用本專案的 PDQ／vPDQ 或臉部辨識。另有刑事局公開的深偽性影像偵辦資訊，未見揭露該案比對演算法。 [管理使用辦法](https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=D0080231) · [內政部說明](https://www.moi.gov.tw/News_Content.aspx?n=145&s=331334) · [刑事警察局公告](https://www.cib.npa.gov.tw/ch/app/news/view?id=1887&module=news&serno=848f2e17-d105-416c-8331-a7dc90d6f2f8)

### 依法取得、權限與濫用防範

- **他人電腦、帳號或媒體**。《刑法》第 358 條涵蓋無故輸入他人帳號密碼、破解保護措施或利用漏洞而入侵他人電腦或相關設備。第 359 條涵蓋無故取得、刪除或變更他人電磁紀錄，且致生損害。第 360 條涵蓋無故以程式或其他電磁方式干擾他人設備，且致生損害。軟體的安裝權限、自己是影像中的人、能猜到密碼，都不足以單獨授權查閱他人的裝置或帳號。 [刑法第 358 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0000001&flno=358) · [第 359 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0000001&flno=359) · [第 360 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0000001&flno=360)
- **網路與通訊**。《通訊保障及監察法》依第 3 條判斷受保障的通訊範圍，第 5 條規定刑事偵查通訊監察的門檻與監察書程序。第 11 條之 1 對通信紀錄、通訊使用者資料及網路流量紀錄另定調取條件。私人請求下架不會授與攔截第三人通訊或查閱私人帳號的權力。 [通保法第 3 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=K0060044&flno=3) · [第 5 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=K0060044&flno=5) · [第 11 條之 1](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=K0060044&flno=11-1)
- **刑事搜索及扣押**。《刑事訴訟法》第 122 條含電磁紀錄，搜索第三人須有相當理由；第 128 條就搜索票及應載明範圍作規定。例外依個別條件辦理，例如第 131 條之 1 的自願同意與記錄要求。第 133 條規定可為證據或得沒收之物得扣押。鑑識工具須在合法取得、明確許可的範圍內使用。 [刑訴法第 122 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0010001&flno=122) · [第 128 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0010001&flno=128) · [第 131 條之 1](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0010001&flno=131-1) · [第 133 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=C0010001&flno=133)
- **本專案的設計邊界**。一般使用者只分析自己合法持有且選取的檔案。共同裝置、第三人帳號、遠端主機或通訊的存取須有相應合法權限。公開報告與申訴包採最少必要欄位，案件間隔離，匯出前人工確認。依法承辦的鑑識用途另有案號、權限範圍、可追溯稽核、證據保全與保管鏈。針對未來遠端密文查詢，可用案件授權、本人證明、查詢速率限制與不回傳全庫結果減少冒用，並將解密金鑰及稽核資料分權處理。涉及兒少影像時，應由有權單位依法處理，避免為測試或通報另行下載、持有或轉傳影像。 [兒少性剝削防制條例第 39 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode=D0050023&flno=39) · [NCMEC 取用指引](https://takeitdown.ncmec.org/faq/) · [台灣兒少性影像鑑識資料庫規範](https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=D0080231)
