# TW-stock-pattern：台股價量型態探勘

只用「價」與「量」，從台股上市、上櫃普通股中自動找出：

- **進場型態**：3–20 個交易日的 K 棒與成交量組合，之後「先漲 2 單位、才跌 1 單位」的比例高於 50%。
- **出場型態**：已經走出一段波段的股票，2–5 個交易日的 K 棒與成交量組合，之後「先跌 1 單位、才漲 0.5 單位」的比例高於 50%。

型態不是預先指定的（不是酒田戰法的清單），而是從 948 個進場條件、235 個出場條件的組合中自動搜尋。每個交易日收盤後自動抓資料、重新探勘、用新結果更新每個型態的追蹤勝率，然後列出勝率高於 50% 的型態與今天符合型態的股票。出場型態是獨立的「該出場」訊號，不與進場配對成交易。資料只用證交所與櫃買中心免費公開的資料。

> 本專案輸出的是統計結果，不是投資建議。

---

## 目錄

1. [每日流程](#1-每日流程)
2. [資料來源與查證紀錄](#2-資料來源與查證紀錄)
3. [成交量口徑](#3-成交量口徑)
4. [參考價、除權息與斷點](#4-參考價除權息與斷點)
5. [股票範圍](#5-股票範圍)
6. [日波動、波段與標籤](#6-日波動波段與標籤)
7. [型態語言](#7-型態語言)
8. [探勘與統計檢定](#8-探勘與統計檢定)
9. [每日自我學習與型態狀態](#9-每日自我學習與型態狀態)
10. [輸出檔案與欄位](#10-輸出檔案與欄位)
11. [安裝與執行](#11-安裝與執行)
12. [目錄結構](#12-目錄結構)
13. [模組相依圖](#13-模組相依圖)
14. [測試](#14-測試)
15. [已知限制](#15-已知限制)

---

## 1. 每日流程

```mermaid
flowchart LR
    A[證交所 / 櫃買中心<br>免費 JSON API] --> B[原始回應快取<br>raw/*.json.gz]
    B --> C[日資料表<br>panel.parquet]
    A --> D[除權息・減資<br>events.parquet]
    A --> E[處置股<br>disposal.parquet]
    D --> C
    C --> F[寬表 Grid<br>σ・斷點・母體]
    E --> F
    F --> G[波段標籤]
    F --> H[948 / 235 個條件]
    G --> I[訓練期 beam search]
    H --> I
    I --> J[驗證期檢定<br>兩向群聚標準誤 + BH]
    J --> K[型態庫<br>library/patterns.json]
    K --> L[追蹤期貝氏更新<br>試用・正式・淘汰]
    L --> M[報告<br>reports/ + docs/]
```

週一至週五台北時間 17:31（GitHub Actions `31 9 * * 1-5` UTC）執行 `python -m twpv daily`：

1. 從資料表最後一天的下一天開始抓到今天。資料還沒公布齊全（例如 17:00 前）就停在最後一個完整的交易日。
2. 有新交易日時重新探勘一次（含陰性對照）；沒有新交易日就不重跑，避免重複計數。
3. 用新的結果更新每個型態的追蹤勝率與狀態。
4. 產生 `reports/latest.md`、`reports/latest.json`、`docs/index.html`，提交回 repo。

---

## 2. 資料來源與查證紀錄

所有端點都在 2026 年 12 月實際呼叫過。回補期間的兩端都驗證過：2026-12-18（最近）與 2021-12-01（回補起點）的回應格式、欄位名稱相同，解析程式不需要分年處理。

### 證交所（`https://www.twse.com.tw/rwd/zh`）

| 資料 | 端點 | 用途 | 查證結果 |
|---|---|---|---|
| 每日收盤行情 | `afterTrading/MI_INDEX?date=YYYYMMDD&type=ALLBUT0999&response=json` | 開高低收、成交股數、成交筆數、漲跌、最後揭示買賣價量 | 股票表位於 `tables`，標題含「每日收盤行情」。2026-12-18 的成交股數與個股日成交資訊 STOCK_DAY 相同：2344 為 123,077,159 股、2330 為 54,350,348 股、3150 為 53,002 股、3257 為 149,544 股、9945 為 17,222,184 股。漲跌欄是 HTML（`<p style= color:green>-</p>`、`+`），除權息日為 `X`：2330 在 2026-12-10 顯示 X、0.00 |
| 休市日 | 同上 | 判斷非交易日 | 回傳 `{"stat":"很抱歉，沒有符合條件的資料!"}` |
| 鉅額交易（單一證券） | `block/BFIAUU?date=YYYYMMDD&selectType=S&response=json` | 扣除鉅額 | 同時包含逐筆交易與配對交易兩種鉅額 |
| 鉅額交易（組合） | `block/BFIAUU?date=YYYYMMDD&selectType=M&response=json`，明細 `block/BFIAUU?sub=N&stockType=T&buyNo=B&date=YYYYMMDD&response=json` | 扣除組合鉅額中的個股股數 | 組合鉅額不可忽略：2026-12-14 合計 23,348,000 股；2026-12-18 有 3 筆組合共 5,551,000 股，其中第 1 筆含 9945 共 352,000 股、第 3 筆含 2395 共 3,000 股。2021-12-01 的組合明細為 5 檔（1321、1907、2108、2357、2409）合計 591,000 股，與組合清單的成交總股數一致 |
| 盤後定價 | `afterTrading/BFT41U?date=YYYYMMDD&selectType=ALL&response=json` | 扣除盤後定價 | 成交數量單位為「千股」 |
| 盤後零股 | `afterTrading/TWT53U?date=YYYYMMDD&selectType=ALLBUT0999&response=json` | 扣除盤後零股 | 單位為股，合計 1,392 檔（含 ETF，不含權證） |
| 盤中零股 | `afterTrading/TWTC7U?date=YYYYMMDD&selectType=ALLBUT0999&response=json` | 扣除盤中零股 | 單位為股，含當日最高／最低，合計 1,392 檔 |
| 除權除息計算結果 | `exRight/TWT49U?startDate=YYYYMMDD&endDate=YYYYMMDD&response=json` | 除權息日參考價 | 2330 在 2026-12-10 的除權息參考價 2,112.99 |
| 減資恢復買賣 | `reducation/TWTAUU?startDate=YYYYMMDD&endDate=YYYYMMDD&response=json` | 減資後恢復買賣參考價 | 欄位「恢復買賣日期」「恢復買賣參考價」 |
| 處置有價證券 | `announcement/punish?startDate=YYYYMMDD&endDate=YYYYMMDD&response=json` | 處置股清單 | 以「處置期間與查詢區間重疊」為準，可查詢未來日期（已公告、尚未開始的處置也查得到） |

**MI_INDEX 的成交股數含哪些交易**

- 個股日成交資訊 STOCK_DAY 的附註寫明當日統計資訊含一般、零股、盤後定價、鉅額交易，不含拍賣、標購；MI_INDEX 的成交股數與 STOCK_DAY 逐檔相同（見上表），所以口徑一致。
- 鉅額確實被算進去：1235 興泰在 2021-12-01 的 MI_INDEX 成交股數 504,849 股、成交金額 24,400,981 元；同日有一筆鉅額逐筆交易 439,000 股、21,489,050 元，成交價 48.95 元，高於當天一般交易的最高價 45.15 元。扣除鉅額後剩 65,849 股、2,911,931 元，均價 44.22 元，落在當天 44.05–45.15 元之間。
- 零股確實被算進去：扣除兩種零股後一定剩整張。2344 在 2026-12-18 為 123,077,159 − 4,392,000（鉅額）− 435,000（盤後定價）− 24,917（盤後零股）− 982,242（盤中零股）= 117,243,000 股；2330 同日扣除後為 48,878,000 股。回補起點 2021-12-01：2330 為 30,119,408 − 16,404 − 243,004 = 29,860,000 股，2344 為 74,075,518 − 11,556 − 92,962 = 73,971,000 股，都是 1,000 的倍數。

**舊資料格式**：2021-12-01 的 MI_INDEX（`tables`、16 個欄位）、TWT53U、TWTC7U、BFT41U、BFIAUU（S 與 M）、2021-12 的 TWT49U（資料日期為「110年12月02日」格式）、2022 上半年的 TWTAUU（「111/01/06」格式）、2021-12 的處置公告（「110/11/24～110/12/07」格式）都與目前相同。

### 櫃買中心（`https://www.tpex.org.tw/www/zh-tw`）

| 資料 | 端點 | 用途 | 查證結果 |
|---|---|---|---|
| 上櫃股票每日收盤行情（不含定價） | `afterTrading/otc?date=YYYY/MM/DD&type=EW&response=json` | 開高低收、成交股數、成交筆數、最後買賣價量 | `EW` 為「所有證券（不含權證、牛熊證）」，2021-12-01 與 2026-12-18 都查得到。成交股數不含鉅額、零股：3259 鑫創 2026-12-18 漲停鎖住（開高低收皆 8.34），otc 為 64,000 股、19 筆、533,760 元；dailyQuotes 為 3,272,983 股、22 筆、26,205,957 元。差額 3,208,983 股、3 筆、25,672,197 元，等於 3,208,000 股以 8.00 元成交（一般交易當天只有 8.34 一個價）再加 983 股零股。1264 德麥差額 2,852 股、81 筆，均價 250.7 元，落在當天 250–253 元之間，為零股 |
| 上櫃股票行情 | `afterTrading/dailyQuotes?date=YYYY/MM/DD&id=&response=json` | 次日參考價（作為隔天的參考價） | `tables[0]` 為上櫃股票行情、`tables[1]` 為管理股票。成交股數含零股與鉅額。次日參考價已反映除權息：00697B 收盤 36.35，次日參考價 36.02。2021-12-01 的欄位寫成「次日 參考價」「最後買量(千股)」，2026 為「次日 參考價」「最後買量(張數)」，解析時會去掉空白與括號內文字，兩者都能對上 |
| 零股不影響開高低收 | 同上 | 證明 otc 的 OHLC 只來自整股 | 2026-12-18 的 1259 安心、1788 杏昌、2235 謚源、3095 及成，以及 2021-12-01 的 3064 泰偉（52 股、1 筆），當天只有零股成交，開高低收皆為 `---` |
| 盤後定價 | `afterTrading/fixPricing?date=YYYY/MM/DD&id=&response=json` | 查證用（otc 已不含定價，故未使用） | 欄位已確認 |
| 處置有價證券 | `bulletin/disposal?startDate=YYYY/MM/DD&endDate=YYYY/MM/DD&response=json` | 處置股清單 | 以重疊為準：查詢 2026/12/20–2027/01/10 回傳 15 筆，含處置期間 115/12/18~115/12/24 的 6241 與 12/18 公布、12/21 才開始的 8272。查詢 2027/01/01–2027/01/31 回傳 `stat: ok`、0 筆，不會報錯。查詢 2021/12/01 單日回傳期間涵蓋該日的處置（如 110/11/16~110/12/01 的 3508），欄位與現在相同 |
| 休市日 | otc / dailyQuotes | 判斷非交易日 | `stat` 為 `ok`、`totalCount` 為 0 |

---

## 3. 成交量口徑

只使用**一般交易時段的整股成交**，排除鉅額、盤後定價、盤中零股、盤後零股。

| 市場 | 公式 |
|---|---|
| 上市 | `MI_INDEX 成交股數 − 單一證券鉅額 − 組合鉅額明細 − 盤後定價 × 1000 − 盤後零股 − 盤中零股` |
| 上櫃 | `otc（不含定價）成交股數`（本身只含整股） |

成交筆數也用同樣方式扣除，用於「每筆成交股數」條件。

---

## 4. 參考價、除權息與斷點

每日報酬一律用「收盤價 ÷ 當日參考價」計算，不用前一日收盤價，因此除權息、減資不會變成假的跌幅。

| 市場 | 參考價 |
|---|---|
| 上市 | `收盤價 − 漲跌符號 × 漲跌價差`。漲跌欄為 `X` 時，改用 TWT49U 的除權息參考價或 TWTAUU 的恢復買賣參考價；兩者都查無資料時標記為斷點 |
| 上櫃 | 前一個交易日 dailyQuotes 的「次日參考價」；沒有時退回 `收盤價 − 漲跌` |

把每日報酬累加成「還原收盤價」`P`。下列情況視為**斷點**：當天報酬設為 0、之後的資料屬於新的區段，標籤與型態視窗都不跨越斷點：

- 參考價無法取得；
- 單日報酬絕對值超過 11.5%（台股漲跌幅 10%，超過代表資料或事件不連續；新上市櫃前五日無漲跌幅限制，此期間也還不滿 80 日，本來就不在母體內）；
- 股票缺席一段時間後再出現（例如停止買賣、管理股票等）；
- 股票換市場（上櫃轉上市、上市轉上櫃）。

最後兩條讓程式不需要依賴「停止買賣期間交易所是否列出該股」「otc EW 是否包含管理股票」「轉市場首日的漲跌以何為基準」這些細節：無論哪一種情況，資料都不會被接錯。

---

## 5. 股票範圍

- 上市 + 上櫃，證券代號為 4 位數 1000–9999 的股票（含 -KY）。
- 排除：興櫃、ETF／ETN（00 開頭）、權證（6 位數）、可轉債（5 位數）、特別股（如 2881A）、TDR（名稱含 DR；BFT41U 對外國股票第二上市的單位與本國股不同）。
- 下市股票在它存在的日子仍在資料中（資料逐日從全市場表抓取），沒有倖存者偏差。

---

## 6. 日波動、波段與標籤

### 為什麼要用日波動 σ

同樣漲 5%，對每天平均波動 1% 的股票是大事，對每天波動 4% 的股票只是日常。用各股自己的日波動當單位，所有條件與標籤才能跨股票比較，也才能把幾百檔股票的樣本放在一起統計。

- `σ` = 含當日在內最近 60 個交易日、相對參考價的對數報酬標準差（至少 40 個有成交且非斷點的日子，下限 0.5%）。
- 波段單位 `x = 4σ`。

### 進場標籤

母體：今天有成交、有 σ、上市櫃滿 80 個交易日、近 60 日有成交的比例 ≥ 80%、近 20 列內沒有斷點。

從今天收盤起，用還原收盤價判斷：

| 結果 | 標籤 |
|---|---|
| 先漲到 `+2x` | 1（成功） |
| 先跌到 `−1x` | 0 |
| 120 個交易日內都沒碰到 | 0 |
| 遇到斷點或資料還不夠 120 日而尚未分出結果 | 不計入 |

### 出場標籤

母體：進場母體中，收盤價已比近 60 日最低點高出 `2x` 以上（已走出波段），且近 60 列內沒有斷點。

| 結果 | 標籤 |
|---|---|
| 先跌到 `−1x` | 1（該出場） |
| 先漲到 `+0.5x` | 0 |
| 60 個交易日內都沒碰到 | 0 |

**判讀參考**：若價格是沒有趨勢的隨機漫步，先碰到 `+2x` 再碰到 `−1x` 的機率為 1/(2+1) ≈ 33%；出場標籤同理也是 0.5/(1+0.5) ≈ 33%。所以「勝率 50%」已明顯高於隨機。報告另外列出同一時期、同一母體的實際基準勝率作為比較。

---

## 7. 型態語言

一個型態是最多 4 個條件的「且」組合。D0 為今天，D-k 為 k 個交易日前。進場條件涵蓋 D0～D-19（最長 20 日），出場條件涵蓋 D0～D-4（最長 5 日）。

| 類別 | 代號 | 條件 | 門檻 | 進場數 | 出場數 |
|---|---|---|---|---|---|
| 單根 K 棒 | `ret@k` | 報酬（σ 為單位） | ≥ +0.3、+1、+2；≤ −0.3、−1、−2 | 120 | 30 |
| | `body@k` | 實體（收盤 − 開盤，σ） | 同上 | 120 | 30 |
| | `gap@k` | 開盤跳空（開盤 − 參考價，σ） | ≥ +0.5、+1.5；≤ −0.5、−1.5 | 80 | 20 |
| | `ush@k` / `lsh@k` | 上影線／下影線（σ） | ≥ 0.5、1.5 | 40 + 40 | 10 + 10 |
| 成交量 | `vr@k` | ln((成交量+1000)/(前 20 日均量+1000)) | ≥ 0.4、1.0、1.6（1.49、2.72、4.95 倍）；≤ −0.4、−1.0 | 100 | 25 |
| | `lot@k` | ln(每筆成交股數 / 前 20 日均值) | ≥ 0.5；≤ −0.5 | 40 | 10 |
| 旗標 | `lu@k` / `ld@k` | 收盤漲停／跌停且鎖住（無反向委託） | — | 20 + 20 | 5 + 5 |
| | `nt@k` | 整股無成交 | — | 20 | 5 |
| | `disp@k` | 處置期間 | — | 20 | 5 |
| 兩日比較 | `cl/hi/lo@a>b` | 收盤／最高／最低，D-a 比 D-b 高或低至少 0.25σ | (D0, D-j) 與相鄰兩日 | 74 × 3 | 14 × 3 |
| | `vol@a>b` | D-a 成交量比 D-b 多或少至少 1.49 倍 | 同上 | 74 | 14 |
| 多日彙總 | `cumN` | 近 N 日累積報酬（σ） | ≥ +2、+4；≤ −2、−4 | 16 | 12 |
| | `highN` / `lowN` | 收盤高於前 N−1 日最高價／低於最低價 | N = 3、5、10、20（出場 2、3、5） | 4 + 4 | 3 + 3 |
| | `volmaxN` / `volminN` | 成交量大於／小於前 N−1 日每一天 | 同上 | 4 + 4 | 3 + 3 |
| **合計** | | | | **948** | **235** |

同一天、同一個量只能出現一個門檻（例如不會同時出現「D0 報酬 ≥ +1σ」和「D0 報酬 ≥ +2σ」）。型態的天數 = 條件涵蓋的最遠一天 + 1，進場型態必須在 3–20 日之間，出場型態在 2–5 日之間。

---

## 8. 探勘與統計檢定

### 時間切分（每次探勘都重新切）

```
|←———— 訓練期 65% ————→|← 隔離 120 日 →|←—— 驗證期 35% ——→|← 最後 120 日（標籤未定）→|
                                                                ↑ 追蹤期從這裡開始
```

- 出場型態的「最後未定期」為 60 日。
- 隔離期避免訓練期最後幾天的標籤（最長看 120 日）與驗證期重疊。

### 搜尋（只用訓練期）

1. 所有條件轉成以「交易日」分段的位元向量，計數用 `np.bitwise_count`。
2. 每個型態以「日期群聚」標準誤計算勝率下界 `p − 1.96·SE`（同一天的股票高度相關，不能當作獨立樣本）。
3. Beam search：寬度 150、每個父型態最多 15 個子型態、最多 4 個條件；子型態的下界至少比父型態高 0.3 個百分點；至少 300 個樣本、100 個交易日。
4. 依下界排序，用 Jaccard 相似度 ≥ 0.5 去除幾乎重複的型態，取前 400 個進入驗證。

### 檢定（只用驗證期）

- 每個候選型態計算勝率 `p` 與基準勝率 `q`（同一天、同一母體的平均），標準誤同時對「日期」與「股票」兩向群聚。
- 單尾檢定兩件事：`p > 50%` 與 `p > q`，取兩個 p 值中較大者。
- 400 個候選以 Benjamini–Hochberg 控制偽發現率 q = 0.10。
- 至少 60 個樣本、30 個交易日。
- 通過者為「試用期」；未通過但訓練期與驗證期點估計都 > 50% 者為「觀察」。

### 陰性對照

每次探勘都把標籤在同一天內隨機打亂（保留每天的基準勝率，切斷型態與結果的關係），再跑一次完整流程。報告最後一段列出陰性對照找到的正式型態數，正常應為 0。以合成資料自我測試（400 檔 × 900 日、植入一個「爆量長紅後續漲」效應）：植入的型態被找到，陰性對照正式型態 0 個，出場（未植入效應）正式型態 0 個。

---

## 9. 每日自我學習與型態狀態

每天有新交易日時：

1. **重新探勘**：用到今天為止的所有資料重跑第 8 節，新型態加入型態庫。
2. **追蹤更新**：對每個型態，用「追蹤期」中已有結果的樣本更新勝率。每個交易日的結果先取當天符合股票的平均，再以 Beta 分佈累積；先驗取該型態進入試用時的驗證期勝率，權重最多相當於 30 個交易日。
3. **狀態轉換**：

| 狀態 | 條件 |
|---|---|
| 觀察 | 訓練期與驗證期點估計都 > 50%，未通過 BH。連續 3 次探勘沒再出現即移除 |
| 試用期 | 通過 BH，開始 91 天試用。進入試用時的驗證期結果被凍結，之後的探勘只更新「最新一次」欄位，不影響追蹤先驗 |
| 正式 | 試用期滿、追蹤期有結果的交易日 ≥ 20、追蹤勝率後驗平均 > 50% |
| 淘汰 | 追蹤期有結果的交易日 ≥ 20，且後驗機率 P(勝率 > 50%) < 20%。淘汰後即使再被探勘到也不會復活 |

**追蹤期的定義**：驗證期之後的所有資料，包括找型態當下標籤還沒定（最後 120 日）的樣本，以及型態被找到之後才出現的訊號。這些樣本都沒有參與挑選型態。由於下跌的關卡較近、較早分出結果，追蹤期初期的勝率會偏低，屬於保守方向的偏誤。

---

## 10. 輸出檔案與欄位

| 檔案 | 位置 | 是否提交到 repo | 內容 |
|---|---|---|---|
| `reports/latest.md` | repo | 是 | 日報（處置股、進出場型態、今日符合股票） |
| `docs/index.html` | repo | 是 | 同上，供 GitHub Pages 顯示 |
| `reports/latest.json` | repo | 是 | 完整資料（報告表格只列前 30 個型態） |
| `library/patterns.json` | repo | 是 | 型態庫 |
| `history/YYYY-MM-DD.json` | 資料夾 | 否 | 每日報告快照 |
| `panel.parquet` | 資料夾 | 否 | 日資料表 |
| `events.parquet` / `disposal.parquet` | 資料夾 | 否 | 除權息減資事件、處置股 |
| `raw/` | 資料夾 | 否 | 原始 API 回應快取（gzip JSON） |

### 報告表格欄位

| 欄位 | 說明 |
|---|---|
| 編號 | `E-` 進場、`X-` 出場，後接型態內容的雜湊 |
| 狀態 | 正式／試用期／觀察 |
| 條件 | 型態的全部條件 |
| 天數 | 型態涵蓋的交易日數 |
| 訓練期勝率（基準） | 搜尋時的勝率；括號內為同期基準 |
| 驗證期勝率 95%CI（基準） | 進入試用（或觀察）時的驗證期勝率與兩向群聚 95% 信賴區間 |
| 追蹤期勝率 90%區間（日數） | Beta 後驗平均與 90% 區間；日數為有結果的交易日數 |
| 今日符合 | 今天符合型態的股票（最多列 20 檔；「處置中」會標註） |

### `reports/latest.json`

| 欄位 | 說明 |
|---|---|
| `as_of` | 資料日期 |
| `stocks` | 上市、上櫃股票數 |
| `eligible_today` | 今天進場母體與出場母體的股票數 |
| `disposal_active` / `disposal_upcoming` | 處置中／已公告未開始：`market` `code` `name` `start` `end` `announced` `reason` |
| `entry` / `exit` | 型態列表，欄位如下 |
| `last_run` | 最近一次探勘的期間、候選數、正式與觀察數、陰性對照結果 |
| `settings` | 波段單位、標籤關卡、FDR |

型態列表欄位：

| 欄位 | 說明 |
|---|---|
| `short_id` / `id` | 短編號／完整編號（條件代號以 `&` 串接） |
| `kind` / `status` / `status_name` | 進場或出場／狀態代碼／中文狀態 |
| `text` / `span` | 條件文字／天數 |
| `train_p` `train_base` `train_n` `train_dates` | 訓練期勝率、基準、樣本數、交易日數 |
| `holdout_p` `holdout_lo` `holdout_hi` `holdout_base` `holdout_n` `holdout_dates` `holdout_pval` | 驗證期勝率、95% 區間、基準、樣本數、交易日數、p 值 |
| `live_mean` `live_lo` `live_hi` `live_dates` `live_prob_above_half` | 追蹤期後驗平均、90% 區間、交易日數、P(勝率 > 50%) |
| `first_seen` / `live_start` | 第一次被找到的日期／追蹤期起點 |
| `matches` | 今日符合股票：`code` `name` `market` `close` `disposal` |

### `library/patterns.json`

| 欄位 | 說明 |
|---|---|
| `updated` / `live_as_of` | 最近一次探勘日／最近一次追蹤更新日 |
| `runs` | 最近 60 次探勘摘要 |
| `patterns[].literals` | 條件代號 |
| `patterns[].train` / `holdout` | 進入試用（或觀察）時凍結的訓練期、驗證期結果 |
| `patterns[].latest` | 最近一次被探勘到時的結果 |
| `patterns[].live` | 追蹤期：有結果的交易日數、樣本數、出現次數、後驗 |
| `patterns[].probation_since` `probation_until` `confirmed_on` `retired_on` | 狀態日期 |
| `patterns[].missed_runs` / `rediscovered` | 連續未被探勘到的次數／淘汰後又被探勘到的次數 |

### `panel.parquet`

| 欄位 | 說明 |
|---|---|
| `date` `code` `name` `market` | 日期、代號、名稱、`TSE` 或 `OTC` |
| `open` `high` `low` `close` | 整股開高低收（無成交為空值） |
| `ref` | 當日參考價 |
| `vol` `trades` | 整股成交股數、成交筆數（第 3 節口徑） |
| `bid_p` `bid_v` `ask_p` `ask_v` | 最後揭示買賣價與量（判斷漲跌停是否鎖住） |
| `event` | 0 一般；1 參考價經除權息／減資調整；2 參考價未知（斷點） |
| `next_ref` | 上櫃次日參考價 |
| `vol_total` | 交易所原始總成交股數（含鉅額、零股等，供查核） |

---

## 11. 安裝與執行

### 需求

- Windows self-hosted runner、git。workflow 用 `actions/setup-python` 安裝 Python 3.11，用內建的 Windows PowerShell 執行指令，不需要另外安裝 PowerShell 7。
- 記憶體約 2 GB。以全市場規模的合成資料（1,850 檔 × 1,215 日）實測：進場探勘約 53 秒、出場約 10 秒，峰值記憶體約 1.4 GB；含陰性對照約為兩倍時間

### 設定

1. 建立 **private** repo。GitHub 建議 self-hosted runner 只搭配 private repo，避免公開 repo 的 fork 透過 pull request 在你的電腦上執行程式。
2. 為這個 repo 註冊 runner。repo 層級的 runner 只服務一個 repo，已經服務其他 repo 的 runner 不能共用；同一台電腦可以另開一個資料夾再裝一個。做法與現有的選股機器人 runner 相同：

   ```cmd
   mkdir C:\runners\pattern
   ```

   repo → Settings → Actions → Runners → New self-hosted runner → Windows，依頁面指示在 `C:\runners\pattern` 下載並執行 `config.cmd`，再用排程工作開機自動啟動：

   ```powershell
   $action    = New-ScheduledTaskAction -Execute "cmd.exe" `
                  -Argument '/c "cd /d C:\runners\pattern\actions-runner && run.cmd"' `
                  -WorkingDirectory "C:\runners\pattern\actions-runner"
   $trigger   = New-ScheduledTaskTrigger -AtStartup
   $settings  = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 `
                  -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
   $principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -RunLevel Highest
   Register-ScheduledTask -TaskName "GitHub Runner Pattern" `
     -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force
   Start-ScheduledTask -TaskName "GitHub Runner Pattern"
   ```

   確認 runner 狀態為 **Idle**。
3. Settings → Secrets and variables → Actions → Variables 新增 `TWPV_DATA_DIR`，例如 `C:\runners\twpv-data`。runner 以 SYSTEM 身分執行時，家目錄在系統資料夾內，不設定會把資料寫到那裡。
4. Workflow permissions 不用改：workflow 檔已宣告 `permissions: contents: write`。
5. 報告直接看 repo 裡的 `reports/latest.md`。GitHub Pages 在免費方案只能用於 public repo；若有 GitHub Pro，可到 Settings → Pages → Deploy from a branch → `main` / `/docs` 開啟。

### 第一次：回補五年資料

Actions → **backfill** → Run workflow（預設從 2021-12-01 到今天）。

- 約 1,200 個交易日、每日約 8–11 個請求（組合鉅額明細視當天筆數而定），證交所請求間隔 2.5 秒，全部約 7–9 小時。
- 原始回應會快取，中斷後再執行一次會從中斷處接續（workflow 顯示「本次回補尚未完成」時再按一次即可）。
- 回補完成後自動探勘並產生第一份報告。

### 之後：每日自動執行

**daily** workflow 週一至週五台北時間 17:31 自動執行，也可手動執行：

| 選項 | 作用 |
|---|---|
| `skip_fetch` | 不抓新資料，只用現有資料重算 |
| `force` | 即使沒有新交易日也重新探勘 |

### 命令列

```powershell
python -m pip install -r requirements.txt
$env:TWPV_DATA_DIR = "D:\twpv-data"

python -m twpv backfill --start 2021-12-01 --max-minutes 690
python -m twpv daily
python -m twpv daily --skip-fetch --no-discover
python -m twpv discover --skip-null
python -m twpv report
python -m twpv selftest
```

| 命令 | 作用 | 結束碼 |
|---|---|---|
| `backfill` | 抓取指定期間資料 | 0 完成；75 未完成（再執行一次會接續） |
| `daily` | 抓資料 → 探勘 → 追蹤 → 報告 | 0；1 表示還沒有任何資料 |
| `discover` | 只探勘並產生報告 | 0；3 表示資料長度不足 |
| `report` | 只更新追蹤與報告 | 0；1 表示還沒有任何資料 |
| `selftest` | 合成資料端到端測試 | 0 通過；2 失敗 |

可用環境變數調整：`TWPV_DATA_DIR`、`TWPV_START`、`TWPV_TWSE_INTERVAL`、`TWPV_TPEX_INTERVAL`、`TWPV_BEAM`、`TWPV_CHILDREN`、`TWPV_DEPTH`、`TWPV_CANDIDATES`。

---

## 12. 目錄結構

```
TW-stock-pattern/
├── .github/
│   └── workflows/
│       ├── daily.yml          每日：收集、探勘、追蹤、報告、提交
│       └── backfill.yml       手動：回補歷史資料（可續傳）
├── twpv/
│   ├── __init__.py
│   ├── __main__.py            python -m twpv 入口
│   ├── cli.py                 命令列：backfill / daily / discover / report / selftest
│   ├── settings.py            所有參數
│   ├── util.py                數字、民國日期、代號範圍等工具
│   ├── fetch.py               HTTP、節流、重試、原始回應快取
│   ├── sources.py             證交所與櫃買中心端點與解析
│   ├── build.py               單日資料表：成交量扣除、參考價
│   ├── store.py               parquet / JSON 讀寫
│   ├── collect.py             逐日收集、除權息與處置資料更新
│   ├── grid.py                寬表、σ、斷點、母體
│   ├── labels.py              波段標籤
│   ├── literals.py            型態條件定義與計算
│   ├── bits.py                位元索引與逐日計數
│   ├── stats.py               群聚標準誤、BH、Wilson、Beta
│   ├── search.py              beam search 與去重
│   ├── discover.py            切分、搜尋、驗證、陰性對照
│   ├── library.py             型態庫與狀態轉換
│   ├── live.py                追蹤期更新與今日符合股票
│   ├── report.py              Markdown / HTML / JSON 報告
│   └── synthetic.py           合成資料（自我測試用）
├── tests/
│   ├── fixtures/              依官方回應結構建立的 18 個 JSON
│   ├── helpers.py
│   ├── test_parse.py          解析器
│   ├── test_build.py          成交量扣除與參考價
│   ├── test_collect.py        收集流程（不連網）
│   ├── test_grid.py           斷點規則
│   ├── test_core.py           標籤、統計、條件數量
│   ├── test_library.py        型態狀態轉換
│   └── test_pipeline.py       合成資料端到端
├── library/
│   └── patterns.json          型態庫
├── reports/                   latest.md、latest.json（workflow 產生）
├── docs/                      index.html（workflow 產生，GitHub Pages）
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 13. 模組相依圖

```mermaid
graph TD
    main[__main__] --> cli
    cli --> collect
    cli --> discover
    cli --> library
    cli --> live
    cli --> report
    cli --> grid
    cli --> store
    cli --> fetch
    cli --> util
    collect --> sources
    collect --> build
    collect --> store
    collect --> fetch
    sources --> fetch
    sources --> util
    build --> sources
    build --> util
    store --> build
    store --> sources
    discover --> labels
    discover --> literals
    discover --> search
    discover --> bits
    discover --> stats
    search --> stats
    literals --> grid
    live --> discover
    live --> literals
    live --> library
    live --> stats
    live --> util
    library --> store
    library --> util
    report --> store
    report --> util
    synthetic --> build
```

`settings` 集中所有參數，`cli`、`collect`、`fetch`、`util`、`store`、`grid`、`labels`、`literals`、`search`、`discover`、`library`、`live`、`report` 都直接讀取它，圖中省略這些連線。

---

## 14. 測試

```powershell
python -m unittest discover -s tests -t tests
python -m twpv selftest
```

- 解析與單日建表的測試使用 `tests/fixtures/`，欄位與格式依 2026-12-18 等日的官方回應建立，驗算第 2、3 節的數字（例如 2344 扣除後 117,243,000 股、2330 除權息日參考價 2,112.99）。
- 收集流程以假的 HTTP 層測試：休市日略過、組合鉅額明細有被抓、第二次執行不重抓。
- 斷點測試：缺席後再出現、換市場、新上市首日。
- 端到端：合成資料中植入的效應能被找到、陰性對照為 0、報告與快照都有產生。

---

## 15. 已知限制

1. **只看收盤價**判斷是否碰到關卡，盤中觸及但收盤回來不算。
2. **TDR 排除**；除權息、減資以外的參考價調整（例如面額變更、合併）若兩個事件表都查無資料，會被當成斷點，該股少掉一段樣本。
3. **處置期間**以公告的起訖日為準；若因停止買賣而順延，順延部分不會反映。
4. **追蹤期初期偏保守**（見第 9 節）。
5. **每日重新探勘的多重比較**：每次探勘內以 BH 控制；跨日累積的偽發現由「試用期 + 追蹤期 + 淘汰不復活」處理，試用期型態在報告中會明確標示。
6. **勝率不等於報酬**：標籤只看先碰到哪一個關卡，未計交易成本、滑價、漲跌停買不到或賣不掉等情況。
7. **依賴官方 API 格式**：證交所或櫃買中心改版時解析會失敗；`tests/fixtures/` 可協助快速定位是哪個欄位變了。
