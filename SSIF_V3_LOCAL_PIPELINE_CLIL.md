# SSIF_V3 本機訓練流程與論文寫作指南
# SSIF_V3 Local Training Pipeline and Journal-Writing Guide

> **學習方式 Learning approach:** 本文件採用 **CLIL（Content and Language Integrated Learning，內容與語言整合學習）**。每個重要概念先用繁體中文說明，再提供英文術語、句型與可用於論文的表達方式。  
> The document uses **CLIL**: technical content is learned together with academic English.

---

## 1. 研究問題與系統目的
## 1. Research Question and System Purpose

### 繁體中文

SSIF_V3 的核心任務，是根據地震發生後早期時間窗（early warning window, EW），利用多測站的震度觀測資料，預測每個測站在固定標籤時間範圍內可能達到的最大震度，並判斷是否達到操作上重要的 **CWA intensity >= 4** 警戒門檻。

本系統不是只做單純的十分類。它同時學習：

1. **十級震度分類**：預測 `0, 1, 2, 3, 4, 5-, 5+, 6-, 6+, 7`。
2. **警戒二分類**：預測是否達到震度 4 以上。
3. **序位／連續強度估計**：由分類機率計算 expected class，並限制預測的序位合理性。

### English

The primary task of SSIF_V3 is to predict the maximum shaking intensity at each station from an early-warning observation window after an earthquake begins. The model also determines whether the predicted final intensity reaches the operational alert threshold of **CWA intensity >= 4**.

The system is a multitask learning framework rather than a simple ten-class classifier. It jointly learns:

- ten-class intensity classification;
- binary alert detection;
- ordinal intensity estimation based on the expected class.

### CLIL vocabulary

| 中文 | English | Meaning |
|---|---|---|
| 早期時間窗 | early warning window | 震波早期可用的觀測時間，例如 EW10 |
| 最終震度 | final intensity | 標籤時間範圍內的最大有效震度 |
| 警戒門檻 | alert threshold | 觸發警報的分類或機率門檻 |
| 多任務學習 | multitask learning | 同時最佳化多個相關任務 |
| 序位預測 | ordinal prediction | 考慮類別順序的預測 |

### Journal sentence pattern

> **繁中：** 本研究提出一個多任務深度學習模型，以早期震度觀測資料同時進行震度分類與警戒偵測。  
> **English:** *We propose a multitask deep learning model that jointly performs intensity classification and operational alert detection from early-warning observations.*

---

## 2. 程式的整體流程
## 2. Overall Program Procedure

`ssif_v3_local_training.py` 是一個流程控制器（pipeline orchestrator）。真正的神經網路定義與單視窗訓練邏輯位於同步取得的上游 repository：

```text
_vendor/SSIF_V3_repo/
  ssif_core.py
  train_ssif_v3.py
  prepare_ssif_dataset.py
```

本機 runner 的主要責任是資料準備、版本固定、訓練啟動、進度保存與恢復。

### 程式執行順序 Execution order

```text
1. Validate dataset paths and file counts
2. Synchronize the pinned upstream repository
3. Import the upstream data/model modules
4. Record Python, PyTorch, CUDA, and GPU information
5. Build a symlink-based staged archive
6. Validate the archive with the training loader
7. Load or create the frozen formal split
8. Load or create the quick diagnostic split
9. Run or skip the quick EW10 diagnostic
10. Train formal EW10-EW40 windows
11. Validate artifacts and aggregate metrics
12. Save the run inventory
```

### 2.1 驗證資料路徑與數量
### 2.1 Validate Paths and Counts

預設資料位置：

```text
Data_formodel/
  training/       773 JSON event files
  validation/     193 JSON event files
```

程式會檢查這兩個數量。這是一個研究可重現性（reproducibility）的保護措施：如果資料數量改變，舊有的 split fingerprint 可能不再適用。

The runner checks the expected file counts before training. This prevents accidental training on an incomplete or silently modified dataset.

### 2.2 固定上游 repository 版本
### 2.2 Pin the Upstream Repository Version

程式使用：

```python
REPO_URL = "https://github.com/oceanicdayi/SSIF_V3.git"
REPO_REF = "a775fd87442057188fbee3769d9cd68882081aeb"
```

這代表研究實驗不是使用任意最新版本，而是使用固定 commit。論文中應記錄：

- repository URL;
- commit hash;
- training script version;
- environment specification;
- random seed.

### Journal sentence pattern

> *To ensure reproducibility, all experiments were conducted using a pinned repository commit (`a775fd87442057188fbee3769d9cd68882081aeb`) and a fixed random seed (`20260803`).*

### 2.3 建立 staging archive
### 2.3 Build the Staged Archive

程式不複製或修改原始 JSON，而是在：

```text
local_workspace/staged_archive/
```

建立 symbolic links（符號連結）。這樣可以：

- 保持原始資料不變；
- 將 training 與 validation 檔案集中到單一 archive；
- 使用相同的 loader 驗證與訓練；
- 透過 SHA-256 inventory 追蹤檔案是否被修改。

### 2.4 資料驗證
### 2.4 Data Validation

`ssif_core.load_station_records()` 將 event-level JSON 轉換為 station-level records。資料驗證包括：

- intensity 是否存在；
- station time series 是否達到最小長度；
- 是否滿足 120 秒 label horizon；
- 有效觀測比例是否達到 `0.80`；
- 缺失值是否被正確標記；
- train、validation、calibration、test 是否符合 event-disjoint 要求。

### 2.5 Frozen formal split
### 2.5 Frozen Formal Split

正式資料切分遵守：

```text
training source    -> train
validation source  -> validation / calibration / test

validation pool ratio:
  validation  = 50%
  calibration = 25%
  test        = 25%
```

validation pool 依 0.5 magnitude bins 分層，並使用 seed `20260803`。這種設計避免同一個 physical event 同時出現在訓練與測試資料中。

**重要科學原則：**

- validation 用於選擇最佳 epoch；
- calibration 用於選擇 operational alert threshold；
- test 只在模型與 threshold 固定後使用；
- test 不應用於模型選擇。

### Journal sentence pattern

> *The data were partitioned at the event level to prevent information leakage across stations from the same earthquake. The validation-source events were further divided into validation, calibration, and locked test subsets using stratified sampling over 0.5-magnitude bins.*

---

## 3. 資料表示與標籤
## 3. Data Representation and Labels

### 3.1 JSON event schema

每個 event JSON 主要包含：

```text
times
stids
intensity
epicenter_distance
variables
eq_info
```

其中 `intensity[station_id]` 是一段時間序列，通常長度至少為 120；每一個 station 在一個 event 中形成一筆 station-level sample。

### 3.2 Fixed label horizon

模型的 ground-truth label 是：

```text
final_class = maximum valid intensity within the first 120 seconds
```

也就是說，不同 event 不應使用不同的觀測長度來定義 final intensity。固定 horizon 讓標籤具有一致的物理意義。

### 3.3 Input channels

每個 sample 的輸入有兩個 channel：

1. `input_values`：intensity 除以 9，將 CWA intensity 映射至約 `0-1`；
2. `valid_mask`：指出每個時間點是否為有效觀測。

模型不把缺失值當作真正的零震度，而是使用 mask 明確表示 missingness。

### CLIL vocabulary

| 中文 | English |
|---|---|
| 標籤時間範圍 | label horizon |
| 有效比例 | valid fraction |
| 缺失值遮罩 | missing-value mask |
| 資料洩漏 | data leakage |
| 事件層級切分 | event-level split |
| 測站層級樣本 | station-level sample |

### Journal sentence pattern

> *For each station, the input consists of a normalized intensity sequence and an explicit validity mask. The target label is defined as the maximum valid intensity observed within the fixed 120-s label horizon.*

---

## 4. 模型結構
## 4. Model Architecture

### 4.1 Configuration

正式訓練的主要參數：

```text
input channels       = 2
maximum window       = 40
hidden size          = 192
convolution channels = 96 -> 192 -> 192
Transformer layers   = 4
attention heads      = 4
feed-forward factor  = 2
dropout              = 0.1
classes              = 10
```

### 4.2 Architecture flow

```text
(B, T) intensity sequence
        +
(B, T) validity mask
        |
        v
Stack into (B, 2, T)
        |
        v
1D convolution blocks
  Conv1d -> GroupNorm -> GELU -> Dropout
  2 -> 96 -> 192 -> 192 channels
        |
        v
Transpose to (B, T, C)
        |
        v
Linear projection to hidden size 192
        |
        v
Learnable positional embedding
        |
        v
Mask-aware Transformer encoder
  4 layers, 4 attention heads
        |
        v
Masked mean pooling over valid time points
        |
        +--------------------+
        |                    |
        v                    v
Class head              Alert head
10 logits               1 logit
        |                    |
        v                    v
Intensity classes       P(I >= 4)
```

### 4.3 Convolutional front-end
### 4.3 卷積前端

The convolutional blocks capture **local temporal patterns** such as short-term increases, plateaus, and abrupt changes in intensity.

卷積層適合先擷取局部時間特徵。`Conv1d` 保留時間軸，`GroupNorm` 提供較穩定的 normalization，`GELU` 提供非線性表達能力。

### 4.4 Transformer encoder
### 4.4 Transformer 編碼器

The Transformer models **long-range temporal dependencies**. For example, the importance of an early intensity pattern may depend on a later change in the same window.

Transformer 使用 learnable positional embedding，並以 `src_key_padding_mask` 忽略無效時間點。這使模型不會將缺失觀測當作正常訊號參與 attention。

### 4.5 Masked pooling
### 4.5 遮罩平均池化

有效時間點的 hidden states 會進行 masked mean pooling：

```text
pooled = sum(hidden_state * valid_mask) / sum(valid_mask)
```

因此不同時間窗內的有效資料比例不會直接造成平均值偏移。

### 4.6 Two output heads
### 4.6 雙輸出 head

#### Classification head

The classification head outputs ten logits. Softmax converts them into a probability distribution over the ten CWA intensity classes.

#### Alert head

The alert head outputs one logit. Sigmoid converts it into an independent probability of `I >= 4`.

模型同時保留：

- `class_alert_prob`：將 class probabilities 中 4 以上的類別相加；
- `alert_prob`：由獨立 alert head 產生。

兩者之間的 consistency loss 會鼓勵它們保持一致。

### 4.7 Expected class

分類機率可計算 expected class：

```text
expected_class = sum(class_probability[k] * k)
```

這提供比單純 argmax 更平滑的震度估計，也能搭配 ordinal loss。

### Journal sentence pattern

> *The proposed architecture combines a convolutional temporal feature extractor with a mask-aware Transformer encoder. The shared representation is passed to two task-specific heads for ten-class intensity classification and binary alert detection.*

---

## 5. 多任務損失函數
## 5. Multitask Objective

總損失為：

```text
L_total =
  0.45 L_cls
+ 0.35 L_alert
  + 0.15 L_ordinal
  + 0.05 L_consistency
```

### 5.1 Classification loss

`L_cls` 是帶 class weights 的 cross-entropy，用於十級震度分類。class weights 用於降低類別不平衡的影響。

### 5.2 Alert loss

`L_alert` 是帶 positive weight 的 binary cross-entropy with logits，用於預測 `I >= 4`。

### 5.3 Ordinal loss

`L_ordinal` 使用 expected class 與真實 class 的 Smooth L1 loss。它讓錯誤距離具有意義：預測 3 而真實 4，應比預測 0 而真實 4 受到較小懲罰。

### 5.4 Consistency loss

`L_consistency` 比較：

```text
sigmoid(alert_logit)
與
sum(softmax(class_logits)[4:])
```

這可避免獨立 alert head 與十分類 head 對相同樣本產生互相矛盾的判斷。

### CLIL vocabulary

| 中文 | English |
|---|---|
| 類別權重 | class weight |
| 正樣本權重 | positive-class weight |
| 交叉熵 | cross-entropy |
| 平滑 L1 損失 | Smooth L1 loss |
| 一致性損失 | consistency loss |
| 類別不平衡 | class imbalance |

### Journal sentence pattern

> *The training objective combines classification, alert-detection, ordinal-regression, and consistency terms. The loss weights were set to 0.45, 0.35, 0.15, and 0.05, respectively.*

---

## 6. 訓練策略與進度保存
## 6. Training Strategy and Progress Persistence

### 6.1 One EW window at a time

每個 EW 視窗都是一個獨立模型：

```text
EW10, EW15, EW20, EW25, EW30, EW35, EW40
```

每個視窗會建立自己的 output directory：

```text
local_workspace/models/ssif_v3_seed_20260803/EW10/
```

### 6.2 Epoch-level process

每一個 epoch 包含：

1. 建立 mini-batches；
2. forward pass；
3. 計算 multitask loss；
4. backpropagation；
5. gradient clipping；
6. optimizer update；
7. learning-rate scheduler update；
8. 在 validation split 上推論；
9. 計算 average precision 與 alert metrics；
10. 如果 validation AP 改善，保存 provisional checkpoint。

### 6.3 Early stopping

預設：

```text
epochs   = 30
patience = 6
```

最佳 epoch 由 validation average precision 決定，不是由 test score 決定。

### 6.4 Checkpoint artifacts

一個完整 EW 視窗必須有：

```text
best.pt
history.json
metrics.json
```

runner 會檢查這三個檔案，並確認 checkpoint 的 data fingerprint 與目前 formal split 一致。只有通過檢查的視窗才會在下次執行時跳過。

### 6.5 Resume limitation

目前恢復機制是 **window-level resume**，不是 **mid-epoch resume**：

- 已完成 EW 視窗：跳過；
- 正在訓練但未完成的 EW 視窗：重新開始；
- 不會從某個 epoch 或 batch 接續。

如果要實作 mid-epoch resume，checkpoint 必須額外保存：

- model state；
- optimizer state；
- scheduler state；
- AMP GradScaler state；
- current epoch；
- batch index；
- random generator states；
- data sampler state。

### 6.6 Multi-GPU mode

使用：

```bash
python ssif_v3_local_training.py \
  --gpu-ids 0 1 2 \
  --parallel-windows 3
```

這是 **independent-window parallelism**：不同 GPU 同時訓練不同 EW 模型。它不是 data parallelism，也不是把一個 EW 模型切分到三張卡。

### Journal sentence pattern

> *The seven early-warning windows were trained as independent models. When multiple GPUs were available, independent windows were executed concurrently, with one subprocess assigned to each GPU through `CUDA_VISIBLE_DEVICES`.*

---

## 7. 評估設計與指標解讀
## 7. Evaluation Design and Metric Interpretation

### 7.1 Validation

Validation 用於：

- 選擇最佳 epoch；
- 監控 average precision；
- 觀察 class accuracy、F1、POD 等訓練期間指標。

### 7.2 Calibration

Calibration 不用於更新模型權重，而是選擇 alert probability threshold。程式要求：

```text
minimum precision = 0.90
```

因此最後 threshold 不一定是 0.5，而是根據 calibration data 找出符合 precision constraint 的 operating point。

### 7.3 Locked test

Test 應只在：

1. model epoch 已由 validation 選定；
2. alert threshold 已由 calibration 選定；
3. 所有模型設定已固定；

之後執行一次。論文中不可用 test 結果反覆調整模型，否則 test 不再是 unbiased evaluation。

### 7.4 Core metrics

| 指標 | English | 解讀 |
|---|---|---|
| 精確率 | precision | 發出的警報中，有多少是真正正樣本 |
| 命中率／偵測率 | POD / recall | 所有正樣本中，有多少被偵測 |
| F1 | F1 score | precision 與 recall 的調和平均 |
| 誤報率 | false positive rate | 負樣本被誤報的比例 |
| Average Precision | AP | precision-recall curve 的整體摘要 |
| 類別準確率 | class accuracy | 十級震度分類正確比例 |
| Off-by-one accuracy | off-1 accuracy | 預測誤差不超過一級的比例 |
| MAE class index | class-index MAE | 震度類別索引的平均絕對誤差 |

### 7.5 Operational interpretation

對早期警報系統而言，只報告 accuracy 不夠。應同時討論：

- precision 與 false alarm；
- POD 與 missed alerts；
- alert lead time；
- event-level performance；
- station-level 與 event-level 結果是否一致。

### Journal sentence pattern

> *Because false alarms and missed alerts have different operational consequences, performance was evaluated using precision, probability of detection, F1 score, false-positive rate, average precision, and event-level metrics.*

---

## 8. 論文方法章節應記錄的內容
## 8. What to Report in the Methods Section

### Dataset

- data source and collection period;
- number of source JSON files;
- number of unique physical events;
- number of stations or station-level records;
- missing-value treatment;
- label horizon;
- event filtering rules;
- training/validation/calibration/test counts.

### Split policy

- event-level or station-level split;
- random seed;
- magnitude-bin definition;
- source role of each split;
- data fingerprint;
- leakage prevention procedure.

### Model

- input channels;
- intensity scaling;
- convolutional layers;
- normalization;
- activation function;
- Transformer layers and heads;
- positional encoding;
- pooling method;
- output heads;
- number of output classes.

### Optimization

- optimizer: AdamW;
- learning rate: `3e-4`;
- weight decay: `1e-2`;
- warmup ratio: `0.10`;
- batch size: `16`;
- evaluation batch size: `64`;
- maximum epochs: `30`;
- early-stopping patience: `6`;
- gradient clipping;
- AMP usage;
- random seed.

### Evaluation

- validation metric for epoch selection;
- calibration rule;
- minimum precision constraint;
- locked-test policy;
- confidence intervals or repeated-seed analysis;
- baseline methods.

---

## 9. 論文中不能過度宣稱的事項
## 9. Claims That Should Not Be Overstated

### 不要把 high accuracy 等同於 operational usefulness

類別分布不平衡時，accuracy 可能很高，但 high-intensity events 仍可能被漏報。必須報告 confusion matrix、POD、precision、F1 與 event-level results。

### 不要把 station-level samples 當作 independent earthquakes

同一個 earthquake 會產生許多 station-level records。統計推論與 train/test split 應以 event 為單位，否則會高估泛化能力。

### 不要把 calibration threshold 當成 model probability truth

threshold 是根據 operational precision constraint 選出的 operating point，不代表模型輸出的 probability 已經完美 calibrated。

### 不要把多 GPU 當作模型本身更強

多 GPU 平行化只縮短 wall-clock training time，不會自動提高模型準確率。

### 不要忽略單一 seed

目前設定使用固定 seed `20260803`。正式期刊研究最好增加多個 seeds，報告 mean +/- standard deviation 或 confidence intervals。

### 不要忽略 warning

Transformer nested-tensor warning 通常是效能提示。Learning-rate scheduler warning 則應在正式研究前確認其原因，因為 AMP 可能跳過 optimizer step，進而造成 scheduler 的第一步不同步。

---

## 10. 建議的研究增強實驗
## 10. Recommended Research Experiments

### Ablation studies

建議至少測試：

1. 移除 validity mask；
2. 移除 convolutional front-end；
3. 移除 Transformer；
4. 移除 alert head；
5. 移除 ordinal loss；
6. 移除 consistency loss；
7. 不使用 class weighting；
8. 不使用 magnitude-stratified split。

### Baselines

可比較：

- persistence baseline；
- logistic regression；
- random forest；
- 1D CNN；
- GRU/LSTM；
- CNN-only model；
- Transformer-only model。

### Sensitivity analysis

改變：

- early window length；
- label horizon；
- minimum valid fraction；
- precision constraint；
- batch size；
- alert threshold selection rule；
- missing-data proportion。

### Statistical analysis

建議：

- multiple random seeds；
- bootstrap confidence intervals；
- event-level paired comparison；
- per-magnitude-bin performance；
- per-distance-bin performance；
- performance versus lead time。

---

## 11. 從程式輸出到論文表格
## 11. From Program Outputs to Journal Tables

### Essential output files

```text
local_workspace/
  models/ssif_v3_seed_20260803/
    EW10/
      best.pt
      history.json
      metrics.json
    ...
    EW40/
    summary.json
  reports/training_seed_20260803/
    archive_validation.json
    environment.json
    full_training_progress.json
    full_training_live.log
    local_pipeline_state.json
    run_inventory.json
    model_performance_by_window.csv
```

### Recommended paper tables

#### Table 1: Dataset summary

```text
Split | Events | Station records | Magnitude range | Positive rate
```

#### Table 2: Model configuration

```text
Component | Setting
```

#### Table 3: Performance by early window

```text
Window | Best epoch | Threshold | Precision | POD | F1 | FPR | N
```

#### Table 4: Ablation results

```text
Model variant | Precision | POD | F1 | AP | Event-level F1
```

### Recommended figures

- PR curves by EW window;
- confusion matrices;
- F1 and POD versus early window;
- event-level lead-time distribution;
- performance by magnitude bin;
- performance by epicentral-distance bin;
- calibration or reliability diagram.

---

## 12. CLIL 學習活動
## 12. CLIL Learning Activities

### Activity A: Explain the pipeline

用英文完成句子：

> *The local runner first ______ the dataset, then ______ a staged archive, and finally ______ independent EW models.*

Suggested answers:

```text
validates / builds / trains
```

### Activity B: Explain data leakage

用自己的話完成：

> *Event-level splitting is important because ______.*

Expected concept:

```text
stations from the same earthquake are correlated and must not be distributed across training and test sets.
```

### Activity C: Explain the architecture

請用以下句型描述：

> *The model consists of a convolutional front-end followed by a Transformer encoder. The shared representation is aggregated using ______ and is passed to ______ task-specific heads.*

Answers:

```text
masked mean pooling / two
```

### Activity D: Explain the evaluation protocol

> *Validation is used for ______, calibration is used for ______, and the locked test set is used for ______.*

Answers:

```text
epoch selection / threshold selection / final unbiased evaluation
```

---

## 13. 論文英文詞彙表
## 13. Academic English Glossary

| Term | 中文解釋 | Example |
|---|---|---|
| reproducibility | 可重現性 | *The experiment was designed for reproducibility.* |
| data leakage | 資料洩漏 | *Event-level splitting prevents data leakage.* |
| early-warning window | 早期警報時間窗 | *The model was evaluated across seven early-warning windows.* |
| operational threshold | 操作門檻 | *The threshold was selected under a precision constraint.* |
| locked test set | 凍結測試集 | *The locked test set was not used for model selection.* |
| ablation study | 消融實驗 | *An ablation study quantified the contribution of each component.* |
| generalization | 泛化能力 | *The event-disjoint split provides a stricter test of generalization.* |
| calibration | 校準 | *Calibration selected the operational alert threshold.* |
| false alarm | 誤報 | *False alarms may reduce user trust in an early-warning system.* |
| missed detection | 漏報 | *Missed detections are particularly important for high-intensity events.* |

---

## 14. 建議的論文方法段落草稿
## 14. Suggested Methods Paragraph

### English draft

> We developed a multitask neural network for early earthquake-intensity prediction and operational alert detection. For each station, the model receives a normalized intensity sequence together with an explicit validity mask. The input is processed by a one-dimensional convolutional feature extractor and a mask-aware Transformer encoder. The resulting representation is aggregated by masked mean pooling and passed to two task-specific heads: a ten-class intensity classification head and a binary alert-detection head for the condition \(I \geq 4\). The training objective combines weighted cross-entropy, positive-weighted binary cross-entropy, ordinal regression, and prediction-consistency losses. Models were trained independently for EW10, EW15, EW20, EW25, EW30, EW35, and EW40.

### 繁體中文對照

> 本研究建立一個用於早期地震震度預測與操作性警戒偵測的多任務神經網路。對每一個測站，模型輸入經正規化的震度時間序列以及明確的有效性遮罩。輸入資料先經過一維卷積特徵擷取器，再輸入具有遮罩機制的 Transformer 編碼器。所得表示透過遮罩平均池化進行彙整，並傳入兩個任務專用輸出 head：十級震度分類 head，以及判斷 \(I \geq 4\) 的二元警戒偵測 head。訓練目標結合加權交叉熵、帶正樣本權重的二元交叉熵、序位迴歸損失與預測一致性損失。模型分別針對 EW10、EW15、EW20、EW25、EW30、EW35 與 EW40 進行獨立訓練。

---

## 15. 實驗前檢查清單
## 15. Pre-publication Checklist

- [ ] Dataset counts are recorded and reproducible.
- [ ] Event-level split is documented.
- [ ] No earthquake event occurs in multiple split roles.
- [ ] Label horizon is explicitly defined.
- [ ] Missing-value handling is described.
- [ ] Model configuration is fully reported.
- [ ] Loss weights are reported.
- [ ] Random seeds are reported.
- [ ] GPU and software versions are recorded.
- [ ] Validation, calibration, and test roles are separated.
- [ ] Test results are not used for model selection.
- [ ] Multiple seeds or uncertainty estimates are considered.
- [ ] Baselines and ablations are included.
- [ ] Operational meaning of precision and POD is discussed.
- [ ] All warnings affecting optimization are investigated.
- [ ] Checkpoints and data fingerprints are archived.

---

## 16. 最重要摘要
## 16. Key Takeaways

1. **Runner 與 model code 是分開的。**  
   The local runner orchestrates the experiment; `ssif_core.py` defines the model and data representation.

2. **資料切分必須以 event 為單位。**  
   Event-level splitting is essential because station samples from the same earthquake are correlated.

3. **模型是 CNN + mask-aware Transformer + two heads。**  
   The architecture combines local temporal feature extraction, long-range temporal attention, and multitask outputs.

4. **Validation、calibration、test 的角色不同。**  
   Validation selects the epoch, calibration selects the operational threshold, and test provides final evaluation.

5. **目前可從完成的 EW 視窗續跑，但不能從 batch 中間續跑。**  
   The current resume mechanism is window-level rather than mid-epoch.

6. **多 GPU 主要是平行訓練不同 EW 視窗。**  
   Multi-GPU execution reduces wall-clock time but does not distribute one model across multiple GPUs.

7. **論文必須同時報告 predictive performance 與 operational meaning。**  
   A journal paper should connect precision, POD, false alarms, missed detections, and lead time to real warning-system requirements.

