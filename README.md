# Name That LLM

My work on the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm): given a short passage (40–250 words), predict which of 18 large language models wrote it.

- **Task:** 18-class text classification (authorship attribution)
- **Metric:** balanced accuracy (every model counts equally)
- **Key difficulty:** test prompts are unseen, so topic words don't help; the model has to learn writing style

## Table of contents

- [Project files](#project-files)
- [EDA findings](#eda-findings)
  - [1. Sentence length (weak signal)](#1-sentence-length-weak-signal)
  - [2. Punctuation (strongest signal for families)](#2-punctuation-strongest-signal-for-families)
  - [3. Overused words (best clue for some twins)](#3-overused-words-best-clue-for-some-twins)
- [Part 1: N-gram features + linear classifiers](#part-1-n-gram-features--linear-classifiers)
  - [Results with official train data only](#results-with-official-train-data-only)
  - [Results after adding external data](#results-after-adding-external-data)
- [Part 2: Encoder model (two-stage ModernBERT)](#part-2-encoder-model-two-stage-modernbert)
- [Part 3: Decoder LLM (two-stage Qwen3-8B with QLoRA)](#part-3-decoder-llm-two-stage-qwen3-8b-with-qlora)
- [Comparing the three parts (out-of-fold)](#comparing-the-three-parts-out-of-fold)

## Project files

| File | What it is |
|---|---|
| `data/train.csv` | 2,699 labelled passages: `id`, `prompt_id`, `text`, `model` |
| `eda.ipynb` | eda notebook: EDA, charts |
| `data/nlm-matched-clean/nlm_pool_v5.parquet` | external passages from Dhruv Tibarewal's public Kaggle dataset [nlm-matched-clean](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean) |
| `part1.ipynb`| part 1 notebook: model training (N-gram features + linear classifiers), C tuning with Optuna, training with external data |
| `part2.ipynb` | part 2 notebook: two-stage ModernBERT (stage 1 on the external pool, stage 2 on the official passages), training runs on kaggle |
| `part3.ipynb` | part 3 notebook: cleaning the external pool for Qwen, then two-stage fine tuning with QLoRA (stage 1 on the external pool, stage 2 on the official passages), training runs on kaggle |

150 prompts, each answered by all 18 models (150 passages per model; `claude-fable-5` has 149).

## EDA findings

### 1. Sentence length (weak signal)

- Average sentence length is similar across models (20.7–26.9 words), and so is the average number of sentences per passage (4.3–5.8).
- How much sentence length **varies** is more useful:
  - Steady, even sentences: `gemini-3.1-pro-preview`, `gpt-6-astra` (std 7.3), `qwen3.8-max` (7.4).
  - Mix of very long and very short: `claude-opus-5` (12.7), `claude-opus-4-6` (11.8), `kimi-k3` (11.4), `glm-5.3` (11.0).
- `gpt-6-astra`, `gemini-3.1-pro-preview` and `qwen3.8-max` never write a sentence longer than about 50 words. Every other model except `gpt-5.6-luna` (68) has at least one sentence of 93+ words.
- `gemini-3.1-pro-preview` and `gpt-6-astra` never write a one-sentence passage. `gpt-5.5` does it most often (8 passages).
- Prompt `p076` produced mostly single-sentence answers (1.6 sentences on average vs a median of 4.8), so some prompts force a structure.

### 2. Punctuation (strongest signal for families)

Measured per 100 words, because passage length is random.

- **Apostrophes split the families.** Claude and GLM never use curly `’` (0.00), only straight `'`. GPT-5.6 is the opposite. Kimi is the only model that mixes both.
- **Quotes mirror apostrophes:** curly `“` mainly from GPT and Kimi, straight `"` mainly from Claude and GLM.
- **Em-dashes (`—`):** heavy for Claude and GLM (0.87–1.55), moderate for GPT, almost zero for Gemini and Qwen.
- **Spaced em-dash (` — `):** only `claude-opus-4-6`, `claude-opus-5` and the two GLMs ever use it.
- **Gemini uses the least punctuation:** fewest colons (0.16–0.18) and hyphens. `gemini-3.1-pro-preview` uses the most full stops and fewest commas.
- **Twins differ only slightly:**
  - GPT-5.6: Luna uses the most em-dashes and brackets, Sol the most curly quotes and semicolons, Terra the most colons.
  - GLM-flash uses more semicolons than GLM (0.54 vs 0.38).
  - Claude: Opus 4.6 uses the fewest semicolons, Opus 5 the most; Sonnet uses the most straight apostrophes and hyphens.
  - Gemini flash: 3.6 uses more straight than curly apostrophes; 3.7 and 3.8 use more curly.

### 3. Overused words (best clue for some twins)

Words each model uses much more often than the other 17, keeping only words used across at least 10 prompts.

- **Gemini has the most distinctive vocabulary** (top words used 4–12× more than other models). Claude and `gpt-5.5` have the weakest word habits (mostly 2–3×).
- **Family fingerprints:**
  - Gemini: `profound`, `colossal`, `vibrant`, `abyss` (almost never used by other families).
  - GPT-5.6 and Astra: `therefore`, `familiar`, `seem`.
  - Claude and GLM: `nearly`. Gemini almost never hedges with `perhaps`.
- **Twins:**
  - Gemini: 3.6-flash sounds upbeat (`dynamic`, `vibrant`), 3.7-flash cosmic (`celestial`, `primordial`), 3.8-flash dark (`abyss`, `void`), 3.1-pro violent (`jagged`, `chaotic`).
  - Claude: Fable uses absolutes (`everything`, `nothing`), Opus 4.6 sounds scientific (`roughly`, `molecular`), Opus 4.8 gentle (`quietly`, `you`), Opus 5 tells stories with numbers (`thing`, `ten`, `he`), Sonnet talks about minds (`structure`, `intelligence`).
  - GPT-5.6: the twins share most of their top words (Sol and Terra share 7 of 15). Each has one strong tell: Luna `gathers`, Sol `travel`, Terra `crowded`.
  - GLM: glm-5.3 is about time and scale (`billion`, `instant`), glm-5.3-flash sounds explanatory (`scientists`, `whether`).
- Caveat: a few topic words still slip through (`weather`, `cathedral`, `mathematics`).

### Summary

- **Families are easy to tell apart,** mainly through punctuation.
- **Twins are the hard part.** Word choice helps for the Gemini and Claude models, but the GPT-5.6 twins and the two GLMs share both punctuation and vocabulary.
- Sentence length adds a little, mainly for the "steady sentence" models (`gemini-3.1-pro-preview`, `gpt-6-astra`, `qwen3.8-max`).

## Model training

### Part 1: N-gram features + linear classifiers

Each passage is turned into numbers by a vectorizer, then a linear classifier learns which patterns belong to which model. No text cleaning is done (no lowercasing, punctuation removal, stopword removal or lemmatising), because the EDA showed that punctuation and small words are the signal.

#### Vectorizers

Both vectorizers combine two views with `make_union`:

| View | What it captures | Linked EDA finding |
|---|---|---|
| **Character n-grams** (2–5 characters) | punctuation and typing habits, e.g. `’s`, ` — `, `; t` | punctuation separates the families |
| **Word n-grams** (single words and pairs, punctuation kept as tokens) | vocabulary and phrasing | word choice helps separate some twins |

- **TF-IDF** weights each pattern by how often it appears, scales each passage for its length, and down-weights patterns every passage uses.
- **Count** uses raw counts, with no length scaling or down-weighting.

#### Classifiers

- **LinearSVC** (`C=0.5`): a linear support vector machine, the standard choice for large sparse text features.
- **Logistic regression** (`C=10`, `max_iter=2000`): also linear, and it outputs probabilities, which will be needed later for blending models.
- Both use `class_weight='balanced'`, so all 18 models count equally, matching the balanced-accuracy metric.

#### Validation

- **5-fold GroupKFold on `prompt_id`:** each fold holds out whole prompts, so the model is always tested on questions it has never seen, just like the real test set.
- Every passage gets one out-of-fold prediction, and balanced accuracy is computed over all 2,699 of them.

#### Results with official train data only

| Vectorizer | Classifier | Balanced accuracy |
|---|---|---|
| TF-IDF | Logistic regression | **0.346** |
| TF-IDF | LinearSVC | 0.338 |
| Count | Logistic regression | 0.307 |
| Count | LinearSVC | 0.293 |

Random guessing scores about 0.056.

Recall per model (share of its passages predicted correctly), sorted by the best combination:

| Model | TF-IDF + LR | TF-IDF + SVM | Count + LR | Count + SVM |
|---|---|---|---|---|
| `claude-opus-5` | 0.65 | 0.67 | 0.45 | 0.39 |
| `gemini-3.1-pro-preview` | 0.65 | 0.74 | 0.67 | 0.64 |
| `gpt-6-astra` | 0.49 | 0.54 | 0.49 | 0.50 |
| `gemini-3.6-flash` | 0.45 | 0.43 | 0.37 | 0.35 |
| `gemini-3.7-flash` | 0.45 | 0.43 | 0.39 | 0.36 |
| `claude-opus-4-6` | 0.41 | 0.42 | 0.37 | 0.33 |
| `gpt-5.6-luna` | 0.37 | 0.28 | 0.22 | 0.17 |
| `qwen3.8-max` | 0.37 | 0.35 | 0.31 | 0.31 |
| `claude-sonnet-5` | 0.36 | 0.35 | 0.27 | 0.30 |
| `gemini-3.8-flash` | 0.33 | 0.31 | 0.32 | 0.28 |
| `gpt-5.5` | 0.31 | 0.28 | 0.26 | 0.27 |
| `kimi-k3` | 0.29 | 0.29 | 0.23 | 0.23 |
| `gpt-5.6-sol` | 0.23 | 0.21 | 0.15 | 0.17 |
| `gpt-5.6-terra` | 0.23 | 0.23 | 0.26 | 0.24 |
| `glm-5.3` | 0.19 | 0.17 | 0.22 | 0.22 |
| `claude-opus-4-8` | 0.18 | 0.14 | 0.23 | 0.20 |
| `glm-5.3-flash` | 0.17 | 0.16 | 0.17 | 0.15 |
| `claude-fable-5` | 0.11 | 0.08 | 0.13 | 0.16 |

**What the results show:**
- **TF-IDF beats Count by about 0.04** with both classifiers. Passage length is random (40–250 words), and raw counts let long passages look different just because they are long. TF-IDF's length scaling removes that.
- **Logistic regression and LinearSVC score almost the same** (0.346 vs 0.338). A difference this small is within the noise of a 150-prompt dataset. Logistic regression is kept as the main model because it gives probabilities.
- **The same models are easy or hard in every combination.** `gemini-3.1-pro-preview` (0.64–0.74) and `gpt-6-astra` (0.49–0.54) are always recognised best, matching their distinctive style in the EDA. `claude-fable-5`, `glm-5.3-flash`, `claude-opus-4-8` and the GPT-5.6 twins are always among the worst. The weak classes come from the data, not from the choice of model.
- **`claude-opus-5` is a catch-all with TF-IDF.** Its recall is high (0.65–0.67) but its precision is low (0.35–0.37): many Claude and GLM passages get labelled as Opus 5. With Count features its recall drops to 0.39–0.45 and the other Claude and GLM models rise slightly, but the overall score is lower.

**Why the scores are limited:**

- **Little data:** each model has only 150 passages, and about 120 per fold for training.
- **Near-identical twins:** some models share both punctuation and vocabulary, leaving few patterns to separate them.
- **Short passages:** at 40 words, many style clues simply don't appear.
- **Surface patterns only:** n-grams count characters and words, but don't capture sentence structure or tone.
- **Comparison:** public notebooks report about 0.43 for this kind of model, but trained on the official data plus large community-generated datasets.

**Score on test data (on Kaggle):** TF-IDF + Logistic Regression scored 0.35 on test data

**Tuning C with Optuna (TF-IDF + logistic regression):** 

Only the classifier's `C` was tuned; the vectorizer was left unchanged. 30 Optuna trials searched `C` from 0.01 to 70 on a log scale, starting from the current `C=10`. Each trial was scored with the same 5-fold GroupKFold and the overall out-of-fold balanced accuracy, so the numbers compare directly with the results table above. **Best: `C ≈ 31.5`, balanced accuracy 0.349**, against 0.346 at `C=10`.

#### Results after adding external data

**Data:** `nlm_pool_v5.parquet` has 119,899 passages covering all 18 models and 14,964 prompt keys. They are written under the competition's own protocol (one user message asking for a single paragraph of about N words), deduplicated, and filtered against `train.csv`. Checks run before use:
- all labels match the 18 competition names
- no exact or near-duplicate overlap with `train.csv`
- about 0.5% of external passages look like they answer one of the 150 train prompts, so topic leakage into validation is negligible
- the classes are imbalanced (for example `gpt-5.6-luna` 11,022, `gemini-3.7-flash` 4,797, `claude-opus-5` 3,123)

**Setup:**
- The external rows are added to the **training side of each fold only**. Validation is still the held-out official passages, so the score stays comparable with the results above.
- The model is TF-IDF + logistic regression with `C ≈ 31.5`, `class_weight='balanced'` and the same 5-fold GroupKFold.

**Result: balanced accuracy 0.462**, up from 0.349 with official data only:

Recall per model, compared with TF-IDF + LR on official data only (`C=10`; per-model recall for the tuned `C` was not computed), sorted by the new recall:

| Model | Official only | + `nlm_pool_v5` | Change |
|---|---|---|---|
| `gemini-3.1-pro-preview` | 0.65 | 0.71 | +0.06 |
| `gemini-3.6-flash` | 0.45 | 0.68 | +0.23 |
| `gemini-3.8-flash` | 0.33 | 0.65 | +0.32 |
| `claude-opus-4-6` | 0.41 | 0.65 | +0.24 |
| `claude-sonnet-5` | 0.36 | 0.60 | +0.24 |
| `gpt-6-astra` | 0.49 | 0.57 | +0.08 |
| `gpt-5.6-luna` | 0.37 | 0.55 | +0.18 |
| `qwen3.8-max` | 0.37 | 0.54 | +0.17 |
| `claude-opus-5` | 0.65 | 0.52 | −0.13 |
| `gpt-5.6-terra` | 0.23 | 0.42 | +0.19 |
| `gpt-5.5` | 0.31 | 0.38 | +0.07 |
| `gpt-5.6-sol` | 0.23 | 0.38 | +0.15 |
| `kimi-k3` | 0.29 | 0.32 | +0.03 |
| `claude-opus-4-8` | 0.18 | 0.31 | +0.13 |
| `glm-5.3-flash` | 0.17 | 0.31 | +0.14 |
| `claude-fable-5` | 0.11 | 0.27 | +0.16 |
| `gemini-3.7-flash` | 0.45 | 0.26 | −0.19 |
| `glm-5.3` | 0.19 | 0.20 | +0.01 |

**What changed:**
- **16 of 18 models improved.** The biggest gains are among twins that were hard before: `gemini-3.8-flash` (+0.32), `claude-opus-4-6` and `claude-sonnet-5` (+0.24), `gemini-3.6-flash` (+0.23), and the GPT-5.6 twins (+0.15 to +0.19).
- **The weakest models improved, but are still weak.** `claude-fable-5` went from 0.11 to 0.27, and `claude-opus-4-8` and `glm-5.3-flash` both reached 0.31.
- **`claude-opus-5` is less of a catch-all.** Its recall fell from 0.65 to 0.52, as the classifier now separates the other Claude and GLM models better instead of defaulting to Opus 5. This is likely a healthy change rather than a loss.
- **`gemini-3.7-flash` got worse** (0.45 → 0.26). It has fewer external passages than its twins (4,797 vs 9,088 for 3.8-flash and 6,521 for 3.6-flash), so the other flash models may now absorb it. The confusion matrix should confirm where its passages go.
- **`glm-5.3` barely moved** (0.19 → 0.20) despite 8,046 external passages, and is now the weakest model. It is likely still being confused with `glm-5.3-flash` and Claude.
- **`kimi-k3` gained little** (+0.03).

**Score on test data (on Kaggle):** 0.429

### Part 2: Encoder model (two-stage ModernBERT)

Part 1 counts characters and words. An encoder model reads the whole passage, so it can also pick up sentence structure and tone. With only 150 official passages per model, it's trained in two stages: first on the large external pool, then on the official passages.

#### Model and setup

- **Model:** `answerdotai/ModernBERT-base` (about 150M parameters) with an 18-class classification head.
- **Input:** passages are tokenized with no cleaning and cut at 384 tokens. 250 words is about 330 tokens, so almost nothing is lost.
- **Hardware:** Kaggle T4 GPU (fp16).
- **Kaggle notebooks:** [stage 1](https://www.kaggle.com/code/alvinwongster/ntllm-alvinwongster-modernbert-stage1) runs in its own notebook (internet on, to download ModernBERT). [Stage 2](https://www.kaggle.com/code/alvinwongster/ntllm-alvinwongster-modernbert-stage2) runs in the submission notebook (internet off) and loads the stage-1 weights from the first notebook's output.

#### Stage 1: training on the external pool

- **Data:** `nlm_pool_v5` (119,899 passages).
- **Hold-out for early stopping:** 107 prompts (10% of the 1,069 prompts answered by all 18 models), giving 3,690 passages. Every passage of a chosen prompt goes to the hold-out, so no prompt is on both sides. All 18 models appear (107–326 passages each). The other 116,209 passages are used for training.
- **Training:** learning rate 1e-5, batch size 16, up to 10 epochs. Balanced accuracy on the hold-out is checked every 500 steps; training stops after 3 checks without improvement, and the best checkpoint is kept.

#### Checking for leakage

`nlm_pool_v5` has no passages from `train.csv`, but a source could have rerun the 150 train prompts, giving new passages on the same topics. To check, each prompt was averaged into one content-word TF-IDF vector and compared:

| Comparison | 10th pct | Median | 90th pct |
|---|---|---|---|
| Same train prompt (half of its passages vs the other half) | 0.58 | 0.73 | 0.83 |
| Train prompt vs closest *other* train prompt | 0.10 | 0.17 | 0.34 |
| Train prompt vs closest pool prompt | 0.22 | 0.31 | 0.41 |

No train prompt matched a pool prompt above 0.58; the five highest matches were 0.44–0.49. Pool prompts score a bit higher than other train prompts because there are thousands of them on similar topics. Caveat: most pool prompts are small (median 3 passages, a quarter have 1), which makes this check less sensitive for them. A passage-level check pointed the same way (median closest-pool similarity 0.17, below the 0.23 median for two passages on the same prompt).

#### Stage 2: fine-tuning on the official passages
- **Submission:** trains on all 2,699 official passages (learning rate 1e-5, 10 epochs), then predicts `test.csv`.

#### Part 2 score on test data
- **Kaggle test score: 0.468**

### Part 3: Decoder LLM (two-stage Qwen3-8B with QLoRA)

ModernBERT has about 150M parameters. A decoder LLM such as Qwen3-8B is about 50 times larger and was trained on far more text, so it may pick up finer differences in style. The top public notebooks all use LoRA-tuned Qwen and Llama models. The plan is the same two stages as Part 2: first the external pool, then the official passages.

#### Model and setup

- **Model:** `Qwen/Qwen3-8B` loaded with `AutoModelForSequenceClassification`, which replaces the next-word head with an 18-class `score` head. The head reads the hidden state of the last real token, because Qwen reads left to right and only that token has seen the whole passage.
- **Cut to 24 of 36 layers:** the config is edited with `AutoConfig` before loading (`num_hidden_layers = 24`), so layers 25–36 are never loaded. This saves about a third of the compute; Dhruv Tibarewal's top public notebook also uses 24 layers.
- **QLoRA:** the frozen weights are stored in 4-bit (NF4) and computed in fp16, because an 8B model in fp16 doesn't leave enough room on a 15 GB T4. Only small LoRA adapters (rank 16, alpha 32, dropout 0.05) on all 7 projection matrices are trained, plus the `score` head in full: about 29M trainable weights, roughly 0.5% of the model.
- **Input:** passages cut at 384 tokens. Padding is added per batch rather than up front, and batches group passages of similar length, so little time is spent on padding.
- **Hardware:** one Kaggle T4 (fp16), with gradient checkpointing to save memory.
- **Kaggle notebooks:** [stage 1](https://www.kaggle.com/code/alvinwongster/ntllm-alvinwongster-qwen3-8b-stage1) runs in its own notebook (internet on). [stage 2](https://www.kaggle.com/code/alvinwongster/ntllm-alvinwongster-qwen3-8b-stage2) runs in the submission notebook (internet off), so the Qwen3-8B base model is attached from Kaggle Models and `bitsandbytes` / `peft` are installed from a wheels dataset.

#### Stage 1 data: cleaning the external pool

Part 2 trained on the whole pool. Qwen is much slower per passage, so stage 1 uses a cleaned, balanced sample instead:

1. **Fix placeholder prompt keys.** 2,470 rows have no real prompt key: `''` for Dhruv's own generations (`own_gen`, 1,223 rows) and `dhruvtibarewal:` with nothing after the colon (1,247 rows from his earlier pool). Left as they are, each placeholder counts as one giant prompt. Each row instead takes the key of its most similar passage that has a key (content-word TF-IDF, cosine ≥ 0.3), or gets its own key if nothing is that similar: 2,262 matched, 208 got their own key. Two passages written for the same prompt typically score about 0.3, and matches checked by eye at 0.30–0.45 were clearly the same prompt. Most `own_gen` rows turned out to be second answers to prompts already in the pool.
2. **Keep 40–250 words**, the test set's range.
3. **One answer per model per prompt.** Where a model answered the same prompt twice, keep the row with the higher `w_host` weight (Dhruv weights `own_gen` 2.0 and other sources 1.0), then a row with a real prompt key over a borrowed one. 89,501 rows remain.
4. **Hold-out:** 142 prompts (15% of the 946 prompts answered by all 18 models), giving 2,556 passages, exactly one per model per prompt. There are fewer complete prompts than in Part 2 (1,069) because the length filter and duplicate removal took some answers away.
5. **Training sample:** 2,000 random passages per model from the rest, 36,000 in total, so every model has equal weight.

#### Stage 1: training on the cleaned pool

- **Training:** 
  - Learning rate 1e-4 (LoRA needs a higher rate than full fine-tuning) 
  - Cosine schedule
  - Effective batch 32 (4 × 8 gradient accumulation)
  - 2 epochs. 
  
  Balanced accuracy on the hold-out is checked 5 times; training stops after 2 checks without improvement, and the best checkpoint is kept.
- **Why 24 layers and 2 epochs:** a first run on all 36 layers for 1 epoch took 6 h 42 min and was still improving at the last check. Cutting to 24 layers makes each epoch about a third faster, so 2 epochs (estimated ~9 h) fit inside Kaggle's 12-hour limit.
- **Reading the logs:** in this transformers version the logged training loss is multiplied by the gradient accumulation steps. Divide it by 8 to compare it with the validation loss.
- **Hold-out balanced accuracy:** 0.498 with 24 layers and 2 epochs, against 0.475 for the first run (36 layers, 1 epoch) on the same 142 hold-out prompts.

#### Stage 2: fine-tuning on the official passages

- **Model:** the same 24-layer base, loaded in 4-bit exactly as in stage 1, with the stage-1 adapter on top. Stage 2 keeps training the same LoRA weights and head rather than adding new ones.
- **Training:** 
  - All 2,699 official passages
  - Learning rate 5e-5, cosine schedule
  - Effective batch 16
  - 2 epochs
- **Output:** `submission.parquet`, plus the 18 test probabilities per passage (`qwen_test_probs.parquet`) for blending with the other models later.

#### Part 3 score on test data
- **Kaggle test score: 0.541**

### Comparing the three parts (out-of-fold)

The Kaggle score is one number per approach. This section shows which of the 18 models each part recognises best.

**Kaggle notebooks:** [TF-IDF](https://www.kaggle.com/code/alvinwongster/ntllm-alvinwongster-oof-tfidf), [ModernBERT, Qwen and the comparison](https://www.kaggle.com/code/alvinwongster/ntllm-alvinwongster-oof-comparison)

**How the recall per model is calculated:**

1. The 2,699 official passages are split into 5 folds with GroupKFold on `prompt_id`, the same folds for all three parts.
2. For each fold, each part trains on the other 4 folds and predicts the held-out one. TF-IDF also trains on the full external pool. ModernBERT and Qwen restart from their stage-1 weights every fold, with the same stage-2 settings as their submissions.
3. After 5 folds, every passage has one prediction, made by a classifier that did not train on any official passage from its prompt. The predicted model is the one with the highest probability.
4. Recall for a model is the share of its own passages (about 150) that were predicted correctly. For example, 0.83 for `gpt-6-astra` means 83% of its passages were recognised.
5. Balanced accuracy is the average of the 18 recalls.

Recall per model, sorted by Part 3 ("Best" is the part with the highest recall; an exact tie goes to the earlier part):

| Model | Part 1: TF-IDF + pool | Part 2: ModernBERT | Part 3: Qwen3-8B | Best |
|---|---|---|---|---|
| `gpt-6-astra` | 0.57 | 0.73 | 0.83 | Part 3 |
| `claude-opus-5` | 0.50 | 0.79 | 0.81 | Part 3 |
| `gemini-3.1-pro-preview` | 0.73 | 0.75 | 0.81 | Part 3 |
| `claude-opus-4-6` | 0.62 | 0.59 | 0.74 | Part 3 |
| `qwen3.8-max` | 0.56 | 0.54 | 0.74 | Part 3 |
| `claude-sonnet-5` | 0.58 | 0.54 | 0.63 | Part 3 |
| `claude-opus-4-8` | 0.33 | 0.41 | 0.62 | Part 3 |
| `gemini-3.8-flash` | 0.67 | 0.43 | 0.61 | Part 1 |
| `gemini-3.6-flash` | 0.67 | 0.57 | 0.56 | Part 1 |
| `gpt-5.6-luna` | 0.55 | 0.49 | 0.55 | Part 1 |
| `gpt-5.5` | 0.40 | 0.53 | 0.51 | Part 2 |
| `kimi-k3` | 0.33 | 0.43 | 0.46 | Part 3 |
| `gpt-5.6-terra` | 0.46 | 0.36 | 0.43 | Part 1 |
| `gpt-5.6-sol` | 0.36 | 0.36 | 0.40 | Part 3 |
| `gemini-3.7-flash` | 0.25 | 0.44 | 0.39 | Part 2 |
| `glm-5.3-flash` | 0.29 | 0.26 | 0.35 | Part 3 |
| `claude-fable-5` | 0.28 | 0.24 | 0.34 | Part 3 |
| `glm-5.3` | 0.21 | 0.21 | 0.24 | Part 3 |
| **Balanced accuracy** | 0.463 | 0.482 | **0.556** | Part 3 |

- **Qwen is best overall and on 12 of 18 models.** Its clearest leads over the next-best part are `claude-opus-4-8` (+0.21) and `qwen3.8-max` (+0.18).
- **TF-IDF is still best on 4 models:** `gemini-3.6-flash`, `gemini-3.8-flash`, `gpt-5.6-terra` and `gpt-5.6-luna` (level with Qwen at two decimals). ModernBERT leads on `gemini-3.7-flash` and `gpt-5.5`. The parts have different strengths, so blending them is worth testing.
- **The hardest models are hard for all three:** `glm-5.3`, `claude-fable-5` and `glm-5.3-flash` never get above 0.35.
- **Small gaps may be noise:** with about 150 passages per model, each recall has a standard error of up to 0.04.

**Out-of-fold vs Kaggle test score:** the ranking is the same on both.

| Approach | Out-of-fold | Kaggle test |
|---|---|---|
| TF-IDF + LR (official data only) | 0.346 | 0.35 |
| TF-IDF + LR + `nlm_pool_v5` | 0.463 | 0.429 |
| ModernBERT, two stages | 0.482 | 0.468 |
| Qwen3-8B QLoRA, two stages | **0.556** | **0.541** |
